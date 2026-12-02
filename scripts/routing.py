"""Routing profile of an MoE model: the experts each token goes to, in every MoE layer.

A routing point sends `prompts` prompts of one dataset (random token IDs, or one real-text prompt
file) to a server started with the routing-capture layer (`enable-return-routed-experts`). vLLM
then returns, with every non-streamed completion, the top-k expert IDs of every forwarded token in
every layer (routed_experts: base64 .npy of shape (prompt + output - 1, layers, top_k)). Prompt
rows are the prefill routing; output rows (temperature 0) are the decode routing. Dense layers
return all-zero rows and are dropped.

Routing depends on the weights and the tokens, not on the layout, so one profile of a model gives
the expert load of every expert-parallel size (routing_analysis.py). Per-token routing is not
bit-exact across DP ranks and batches (near-tied router scores; about 81% of (token, layer) rows
had the same expert set on Chonk DP4, job 5506622), but the per-layer expert histograms agree
within 0.1%, so the profile reports aggregates. The capture costs no measurable throughput.

vLLM refuses the flag with pipeline parallelism and with KV connectors (PD), and needs the prefix
cache; every request has its own cache_salt, so nothing is served from the cache.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

DRIVER = "routing"
COLUMNS = ("input_len", "output_len", "prompts", "concurrency")
PHASES = ("prefill", "decode")
# The raw routes of a run (about 100 MB per point), relative to a root that can move, as notes are.
RAW = {"root_env": "ROUTING_RAW_ROOT", "default_root": "/ritom/scratch/cscs/$USER/alps-vllm-benchmarks/routing-raw"}
# config.json keys for the routed expert count, by model family.
EXPERT_KEYS = ("n_routed_experts", "num_experts", "num_local_experts")
# Long enough for a 4k prompt and 256 output tokens on a busy server.
REQUEST_TIMEOUT = 900
SEED = 0


def parse_row(row: dict[str, str], point: dict[str, Any], line: int) -> None:
    missing = [column for column in COLUMNS if not (row.get(column) or "").strip()]
    if missing:
        raise ValueError(f"line {line}: routing points need {', '.join(missing)}")
    for column in COLUMNS:
        point[column] = int(row[column])
        if point[column] <= 0:
            raise ValueError(f"line {line}: {column} must be positive")
    point["driver"] = DRIVER
    # One capture; aggregates over hundreds of prompts do not need passes.
    point["passes"] = 1


def raw_root() -> Path:
    return Path(os.path.expandvars(os.getenv(RAW["root_env"]) or RAW["default_root"]))


def expert_count(model: Path) -> int:
    config = json.loads((model / "config.json").read_text())
    for key in EXPERT_KEYS:
        if config.get(key):
            return int(config[key])
    raise ValueError(f"{model}/config.json names no routed expert count ({', '.join(EXPERT_KEYS)}); not an MoE model?")


# Random prompts: token IDs drawn uniformly from the tokenizer, without special tokens.
def random_prompts(model: str, prompts: int, length: int, seed: int = SEED) -> list[list[int]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    allowed = np.setdiff1d(np.arange(len(tokenizer)), tokenizer.all_special_ids)
    return np.random.default_rng(seed).choice(allowed, size=(prompts, length)).tolist()


def text_prompts(path: Path, prompts: int) -> list[str]:
    with path.open() as stream:
        rows = [json.loads(line)["prompt"] for line in stream if line.strip()]
    return rows[:prompts]


def request(base_url: str, body: dict[str, Any]) -> dict[str, Any]:
    call = urllib.request.Request(
        f"{base_url}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(call, timeout=REQUEST_TIMEOUT) as response:
        return json.load(response)


# Split one completion into its prompt rows and output rows, (tokens, layers, top_k) each. The
# last sampled token is never forwarded, so it has no row.
def split_routing(response: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    encoded = response["choices"][0].get("routed_experts")
    if encoded is None:
        raise RuntimeError("the server returned no routed_experts; is the routing-capture layer on?")
    routes = np.load(io.BytesIO(base64.b64decode(encoded)))
    prompt = response["usage"]["prompt_tokens"]
    expected = prompt + response["usage"]["completion_tokens"] - 1
    if routes.shape[0] != expected:
        raise RuntimeError(f"routed_experts has {routes.shape[0]} rows, expected {expected}")
    return routes[:prompt], routes[prompt:]


# Layers whose rows are all zero are dense: an MoE row holds top_k distinct experts.
def moe_layers(routes: np.ndarray) -> np.ndarray:
    return np.flatnonzero(routes.any(axis=(0, 2)))


# Send every prompt of a point and gather its routing: prefill and decode rows of the MoE layers,
# concatenated over requests, with the row count of each request.
def capture(
    base_url: str, model_name: str, prompts: list[Any], point: dict[str, Any], salt: str
) -> dict[str, Any]:
    def one(index: int) -> tuple[np.ndarray, np.ndarray]:
        body = {
            "model": model_name, "prompt": prompts[index], "max_tokens": point["output_len"],
            "temperature": 0.0, "cache_salt": f"{salt}-{point['name']}-{index}",
        }
        return split_routing(request(base_url, body))

    with ThreadPoolExecutor(point["concurrency"]) as pool:
        parts = list(pool.map(one, range(len(prompts))))
    layers = moe_layers(np.concatenate([prefill for prefill, _ in parts]))
    record: dict[str, Any] = {"moe_layers": layers}
    for phase, rows in zip(PHASES, zip(*parts, strict=True), strict=True):
        record[phase] = np.concatenate(rows)[:, layers, :]
        record[f"{phase}_lengths"] = np.array([len(r) for r in rows])
    return record
