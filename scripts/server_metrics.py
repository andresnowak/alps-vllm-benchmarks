"""vLLM's Prometheus metrics around one benchmark invocation.

The client sees only the whole TTFT. The server also splits it: how long each request waited
before it started running (queue time) and how long its prefill took. It also records how long
each request spent decoding, which separates decode from queueing and prefill in throughput.
scripts/benchmark.py reads these histograms from every engine's /metrics before and after an
invocation and keeps the difference, so each point records what its own requests saw. During
the invocation a Sampler reads the gauges every second (running and waiting requests, waiting by
reason, KV-cache use): they show whether the sequence cap or the KV cache binds. The run keeps the
whole time series too (Sampler.write: one JSON line per server and second, raw/<point>/), so bursts,
queue growth and the drain at the end of a step stay visible, not only their mean and max.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import threading
import time
from pathlib import Path
from typing import Any
from urllib.request import urlopen

# Request-latency histograms, by the name the summary uses.
HISTOGRAMS = {
    "queue": "vllm:request_queue_time_seconds",
    "prefill": "vllm:request_prefill_time_seconds",
    "ttft": "vllm:time_to_first_token_seconds",
    # From the first output token to the last, on the engine that decodes the request.
    "decode": "vllm:request_decode_time_seconds",
}
# Histograms counted in tokens, not seconds: tokens per engine step (the step budget binds when it
# sits at max-num-batched-tokens).
TOKEN_HISTOGRAMS = {"step_tokens": "vllm:iteration_tokens_total"}
COUNTERS = {"prefix_cache_queries": "vllm:prefix_cache_queries", "prefix_cache_hits": "vllm:prefix_cache_hits",
            "preemptions": "vllm:num_preemptions"}
# Gauges, summed over a server's engines; KV-cache use is a fraction, so the busiest engine counts.
GAUGES = {"running": "vllm:num_requests_running", "waiting": "vllm:num_requests_waiting"}
KV_USAGE = "vllm:kv_cache_usage_perc"
WAITING_BY_REASON = "vllm:num_requests_waiting_by_reason"
_REASON = re.compile(r'reason="([^"]+)"')
_ENGINE = re.compile(r'engine="([^"]+)"')
SAMPLE_SECONDS = 1.0
_LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})? (\S+)$")
_LE = re.compile(r'le="([^"]+)"')


# The engines whose metrics count: the server itself, or both PD roles (the proxy has none).
def endpoints(base_url: str) -> dict[str, str]:
    if os.environ.get("SERVING_MODE") == "disaggregated":
        roles = {}
        for role in ("prefill", "decode"):
            head = os.environ.get(f"{role.upper()}_HEAD_IP")
            port = os.environ.get(f"{role.upper()}_API_PORT")
            if head and port:
                roles[role] = f"http://{head}:{port}"
        if roles:
            return roles
    return {"server": base_url}


# The /metrics series of one server as (name, labels, value); None if unreachable.
def series(url: str) -> list[tuple[str, str, float]] | None:
    try:
        with urlopen(f"{url.rstrip('/')}/metrics", timeout=10) as response:
            text = response.read().decode()
    except (OSError, ValueError):
        return None
    return [(m[1], m[2] or "", float(m[3])) for m in filter(None, map(_LINE.match, text.splitlines()))]


# Sum every engine's series of the histograms and counters above; None if unreachable.
def scrape(url: str) -> dict[str, Any] | None:
    found = series(url)
    if found is None:
        return None
    histograms = {key: {"sum": 0.0, "count": 0.0, "buckets": {}} for key in HISTOGRAMS | TOKEN_HISTOGRAMS}
    counters = {key: 0.0 for key in COUNTERS}
    names = {name: key for key, name in (HISTOGRAMS | TOKEN_HISTOGRAMS).items()}
    counter_names = {name: key for key, name in COUNTERS.items()}
    for name, labels, value in found:
        for suffix in ("_sum", "_count", "_bucket"):
            base = name.removesuffix(suffix)
            if base != name and base in names:
                entry = histograms[names[base]]
                if suffix == "_bucket":
                    le = _LE.search(labels)
                    if le:
                        bound = float(le[1])
                        entry["buckets"][bound] = entry["buckets"].get(bound, 0.0) + value
                else:
                    entry[suffix[1:]] += value
                break
        else:
            base = name.removesuffix("_total")
            if base in counter_names:
                counters[counter_names[base]] += value
    return {"histograms": histograms, "counters": counters}


# The gauges of one server now, and each engine's (DP rank's) running, waiting and KV use; None if
# unreachable.
def gauges(url: str) -> dict[str, Any] | None:
    found = series(url)
    if found is None:
        return None
    values: dict[str, Any] = {key: 0.0 for key in GAUGES} | {"kv_usage": 0.0, "waiting_by_reason": {}, "engines": {}}
    names = {name: key for key, name in GAUGES.items()}
    for name, labels, value in found:
        key = names.get(name, "kv_usage" if name == KV_USAGE else None)
        if key and (engine := _ENGINE.search(labels)):
            values["engines"].setdefault(engine[1], {})[key] = value
        if name in names:
            values[names[name]] += value
        elif name == KV_USAGE:
            values["kv_usage"] = max(values["kv_usage"], value)
        elif name == WAITING_BY_REASON and (reason := _REASON.search(labels)):
            values["waiting_by_reason"][reason[1]] = values["waiting_by_reason"].get(reason[1], 0.0) + value
    return values


# Requests running now on every engine of one server; 0 if unreachable. A profile window waits
# for this, so it records steps under load.
def running(url: str) -> float:
    return (gauges(url) or {}).get("running", 0.0)


def _spread(values: list[float]) -> dict[str, float]:
    return {"mean": round(statistics.fmean(values), 3), "max": round(max(values), 3)}


# How unevenly the engines (DP ranks) of a server carry the load: the busiest engine's mean running
# requests over the mean of all engines (1.0 even), from per-engine spreads; None with one engine.
def dp_imbalance(engines: dict[str, dict[str, dict[str, float]]]) -> float | None:
    means = [e["running"]["mean"] for e in engines.values() if "running" in e]
    if len(means) < 2 or not statistics.fmean(means):
        return None
    return round(max(means) / statistics.fmean(means), 3)


class Sampler:
    """Read every server's gauges each SAMPLE_SECONDS until stop(); stop() returns, per role, the
    mean and max of running and waiting requests, waiting by reason, and KV-cache use, each engine's
    (DP rank's) too, and how unevenly the engines carry the load. Means use only the samples with
    requests in the server, so the client's start-up does not dilute them. Each sample carries its
    Unix time `t`; write() saves them all."""

    def __init__(self, urls: dict[str, str]) -> None:
        self.urls, self.samples = urls, {role: [] for role in urls}
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, name="metrics-sampler", daemon=True)
        self.thread.start()

    def run(self) -> None:
        while not self.done.is_set():
            for role, url in self.urls.items():
                value = gauges(url)
                if value is not None:
                    self.samples[role].append({"t": round(time.time(), 3), **value})
            self.done.wait(SAMPLE_SECONDS)

    def stop(self) -> dict[str, dict[str, Any] | None]:
        self.done.set()
        self.thread.join()
        result: dict[str, dict[str, Any] | None] = {}
        for role, samples in self.samples.items():
            samples = [s for s in samples if s["running"] + s["waiting"] > 0] or samples
            if not samples:
                result[role] = None
                continue
            reasons = sorted({reason for sample in samples for reason in sample["waiting_by_reason"]})
            engines = {
                engine: {key: _spread([s["engines"][engine][key] for s in samples
                                       if key in s.get("engines", {}).get(engine, {})])
                         for key in (*GAUGES, "kv_usage")
                         if any(key in s.get("engines", {}).get(engine, {}) for s in samples)}
                for engine in sorted({e for s in samples for e in s.get("engines", {})})
            }
            result[role] = {
                "samples": len(samples),
                **{key: _spread([sample[key] for sample in samples]) for key in (*GAUGES, "kv_usage")},
                "waiting_by_reason": {r: _spread([s["waiting_by_reason"].get(r, 0.0) for s in samples]) for r in reasons},
                "engines": engines, "dp_imbalance": dp_imbalance(engines),
            }
        return result


    # Every sample, one JSON line each ({"role", "t", running, waiting, kv_usage, waiting_by_reason,
    # engines}), in time order. Call it after stop().
    def write(self, path: Path) -> None:
        rows = sorted(({"role": role, **sample} for role, samples in self.samples.items() for sample in samples),
                      key=lambda row: row.get("t", 0.0))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def _quantile(buckets: dict[float, float], count: float, q: float) -> float | None:
    # Linear interpolation inside the cumulative bucket that holds the quantile.
    if count <= 0:
        return None
    target, low, below = q * count, 0.0, 0.0
    for bound in sorted(buckets):
        cumulative = buckets[bound]
        if cumulative >= target:
            if bound == float("inf"):
                return low
            share = (target - below) / (cumulative - below) if cumulative > below else 1.0
            return low + share * (bound - low)
        low, below = bound, cumulative
    return low


# What one invocation's requests saw: mean and estimated p50/p90/p99 per histogram (ms for times,
# tokens per step for step_tokens), and counter increases. The percentiles come from vLLM's
# buckets, so they are approximate.
def difference(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any] | None:
    if before is None or after is None:
        return None
    result: dict[str, Any] = {}
    for key in HISTOGRAMS | TOKEN_HISTOGRAMS:
        a, b = before["histograms"][key], after["histograms"][key]
        count = b["count"] - a["count"]
        buckets = {bound: b["buckets"][bound] - a["buckets"].get(bound, 0.0) for bound in b["buckets"]}
        scale, unit, counted = (1000, "_ms", "requests") if key in HISTOGRAMS else (1, "", "steps")
        quantiles = {p: _quantile(buckets, count, p / 100) for p in (50, 90, 99)}
        result[key] = {counted: count, f"mean{unit}": (b["sum"] - a["sum"]) / count * scale if count > 0 else None,
                       **{f"p{p}{unit}": None if v is None else v * scale for p, v in quantiles.items()}}
    result["counters"] = {key: after["counters"][key] - before["counters"][key] for key in COUNTERS}
    return result


# Prefix cache hits / queries (tokens) over the counters of several passes; None without queries.
def hit_rate(counters: list[dict[str, float]]) -> float | None:
    queries = sum(counter.get("prefix_cache_queries", 0.0) for counter in counters)
    return sum(counter.get("prefix_cache_hits", 0.0) for counter in counters) / queries if queries else None


def scrape_all(urls: dict[str, str]) -> dict[str, Any]:
    return {role: scrape(url) for role, url in urls.items()}


def difference_all(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {role: difference(before.get(role), after.get(role)) for role in after}
