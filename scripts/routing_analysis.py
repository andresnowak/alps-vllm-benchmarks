"""What a routing profile (routing.py) says about expert parallelism.

Inputs are the routes of one point and phase: (tokens, MoE layers, top_k) expert IDs. Expert
placement is vLLM's default linear one: rank r of EP size n holds experts [r E/n, (r+1) E/n).

- Imbalance: in every MoE layer the all-to-all waits for the busiest rank, so a step takes
  sum over layers of the busiest rank's load instead of the mean rank's. `multiplier` is that ratio
  (1.0 is perfect balance): the factor on the MoE part of the step.
- Steps: the same multiplier for one step, from batches drawn out of the captured tokens. A decode
  step takes `batch` output tokens at random (one per running request); a prefill step takes `batch`
  consecutive prompt tokens. Few tokens per step balance worse than the whole profile.
- Fan-out: the EP ranks the top_k experts of a token reach. DeepEP sends a token once per rank, so
  this sets the all-to-all volume.
- EPLB: the multiplier after vLLM's own EPLB placement (with redundant experts) of these counts.
"""

from __future__ import annotations

from typing import Any

import numpy as np

EP_SIZES = (2, 4, 8, 16, 32, 64)
DECODE_BATCHES = (8, 32, 64, 128, 256)
PREFILL_CHUNKS = (2048, 8192)
STEPS = 100
REDUNDANT = (0, 16, 32)
TOP = 8


def ep_sizes(experts: int) -> list[int]:
    return [size for size in EP_SIZES if experts % size == 0]


# Tokens per (layer, expert).
def expert_counts(routes: np.ndarray, experts: int) -> np.ndarray:
    layers = routes.shape[1]
    ids = routes.transpose(1, 0, 2).reshape(layers, -1).astype(np.int64)
    ids += np.arange(layers)[:, None] * experts
    return np.bincount(ids.ravel(), minlength=layers * experts).reshape(layers, experts)


def rank_loads(counts: np.ndarray, ep: int) -> np.ndarray:
    return counts.reshape(counts.shape[0], ep, -1).sum(axis=-1)


def multiplier(loads: np.ndarray) -> float:
    return float(loads.max(axis=1).sum() / loads.mean(axis=1).sum())


def imbalance(counts: np.ndarray, ep: int) -> dict[str, Any]:
    loads = rank_loads(counts, ep)
    per_layer = loads.max(axis=1) / loads.mean(axis=1)
    return {"multiplier": round(multiplier(loads), 4), "worst_layer": int(per_layer.argmax()),
            "worst_layer_ratio": round(float(per_layer.max()), 4)}


# The hottest experts: per layer the busiest expert against the mean expert, and the top ones.
def hot_experts(counts: np.ndarray, layer_ids: np.ndarray) -> dict[str, Any]:
    ratio = counts.max(axis=1) / counts.mean(axis=1)
    order = np.argsort(-counts, axis=1)[:, :TOP]
    share = np.take_along_axis(counts, order, axis=1) / counts.sum(axis=1, keepdims=True)
    return {
        "max_over_mean_by_layer": [round(float(v), 3) for v in ratio],
        "top_by_layer": {int(layer): [[int(e), round(float(s), 4)] for e, s in zip(experts, shares, strict=True)]
                         for layer, experts, shares in zip(layer_ids, order, share, strict=True)},
    }


def percentiles(values: list[float]) -> dict[str, float]:
    p50, p90, p99 = np.percentile(values, (50, 90, 99))
    return {"p50": round(float(p50), 4), "p90": round(float(p90), 4), "p99": round(float(p99), 4)}


# Step multipliers per EP size for steps of `size` tokens: random tokens (decode) or a window of
# consecutive tokens (prefill chunk).
def step_multipliers(routes: np.ndarray, experts: int, size: int, consecutive: bool,
                     rng: np.random.Generator) -> dict[int, dict[str, float]] | None:
    if routes.shape[0] < size:
        return None
    results: dict[int, list[float]] = {ep: [] for ep in ep_sizes(experts)}
    for _ in range(STEPS):
        if consecutive:
            start = rng.integers(0, routes.shape[0] - size + 1)
            batch = routes[start:start + size]
        else:
            batch = routes[rng.choice(routes.shape[0], size, replace=False)]
        counts = expert_counts(batch, experts)
        for ep, values in results.items():
            values.append(multiplier(rank_loads(counts, ep)))
    return {ep: percentiles(values) for ep, values in results.items()}


# Mean EP ranks a token's top_k experts reach in one layer.
def fan_out(routes: np.ndarray, experts: int, ep: int) -> float:
    ranks = np.sort(routes // (experts // ep), axis=-1)
    return float((1 + (np.diff(ranks, axis=-1) != 0).sum(axis=-1)).mean())


# Multiplier after vLLM's EPLB places `experts + redundant` physical experts by these counts.
# The tokens of an expert split evenly over its replicas. None outside a vLLM install.
def eplb_multiplier(counts: np.ndarray, ep: int, redundant: int) -> float | None:
    try:
        from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
    except ImportError:
        return None
    layers, experts = counts.shape
    physical = experts + redundant
    if physical % ep:
        return None
    phy2log = DefaultEplbPolicy.rebalance_experts_hierarchical(counts.astype(float), physical, 1, 1, ep)
    replicas = np.stack([np.bincount(row, minlength=experts) for row in phy2log])
    rows = np.arange(layers)[:, None]
    load = counts[rows, phy2log] / replicas[rows, phy2log]
    return round(multiplier(load.reshape(layers, ep, -1).sum(axis=-1)), 4)


# Everything for one point and phase.
# counts: expert_counts(routes, experts).
def summarize(routes: np.ndarray, counts: np.ndarray, lengths: np.ndarray, layer_ids: np.ndarray,
              phase: str, seed: int = 0) -> dict[str, Any]:
    if routes.shape[0] == 0:
        return {"tokens": 0}
    experts = counts.shape[1]
    rng = np.random.default_rng(seed)
    sample = routes[rng.choice(routes.shape[0], min(routes.shape[0], 50_000), replace=False)]
    sizes, consecutive = (PREFILL_CHUNKS, True) if phase == "prefill" else (DECODE_BATCHES, False)
    return {
        "tokens": int(routes.shape[0]),
        "requests": len(lengths),
        "hot_experts": hot_experts(counts, layer_ids),
        "imbalance": {ep: imbalance(counts, ep) for ep in ep_sizes(experts)},
        "steps": {size: step_multipliers(routes, experts, size, consecutive, rng) for size in sizes},
        "fan_out": {ep: round(fan_out(sample, experts, ep), 3) for ep in ep_sizes(experts)},
        "eplb": {ep: {r: eplb_multiplier(counts, ep, r) for r in REDUNDANT} for ep in ep_sizes(experts)},
    }


# Jensen-Shannon divergence (bits, 0 to 1) between two count tables, mean over layers.
def js_divergence(a: np.ndarray, b: np.ndarray) -> float:
    p = a / a.sum(axis=1, keepdims=True)
    q = b / b.sum(axis=1, keepdims=True)
    m = (p + q) / 2

    def kl(x: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x > 0, x * np.log2(x / m), 0.0).sum(axis=1)

    return float(((kl(p) + kl(q)) / 2).mean())


# How far apart the datasets route: JS divergence of every pair of count tables.
def distances(tables: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {a: {b: round(js_divergence(ta, tb), 5) for b, tb in tables.items()} for a, ta in tables.items()}
