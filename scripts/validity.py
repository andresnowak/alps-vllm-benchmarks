"""Validity flags of one measured point: what to know before trusting its numbers.

Each flag is {id, level, value, threshold, detail}. Level "invalid": the number describes the
harness or a broken run. Level "warn": the number is real but holds only under a condition. A
point's status is its worst level, or "ok".
"""

from __future__ import annotations

import statistics
from itertools import pairwise
from typing import Any

# Prefix-cache hit rate this far under the rate the prompts allow points at eviction or routing,
# not at the prompts. SemiAnalysis InferenceX warns at the same gap.
KV_HIT_GAP = 0.25
# A pass this many times longer than the fastest one stalled: GLM-5.3 PD passes took about 500 s
# instead of 45 s (jobs 5438919, 5438920).
SLOW_PASS = 2.0
# Every pass faster than the one before by this share: still warming up (job 5438918,
# prefill-16k-mixed, 10.9k, 12.2k, 13.8k total tok/s).
RISING = 0.05
# Served requests per second under this share of the offered Poisson rate: the server is
# overloaded, TTFT grows with the run, and only the throughput (capacity) holds.
OVERLOAD = 0.9
LEVELS = ("ok", "warn", "invalid")


def flag(flag_id: str, level: str, value: Any, threshold: Any, detail: str) -> dict[str, Any]:
    return {"id": flag_id, "level": level, "value": value, "threshold": threshold, "detail": detail}


# results: the vLLM bench result of each pass; metrics: the server metrics of each pass
# ({role: record or None}); prompt_role: the role that schedules prompts (prefill in PD).
def point_validity(
    point: dict[str, Any],
    results: list[dict[str, Any]],
    metrics: list[dict[str, Any] | None],
    prompt_role: str,
) -> dict[str, Any]:
    flags = []
    failed = sum(int(result.get("failed") or 0) for result in results)
    if failed:
        flags.append(flag("failed_requests", "invalid", failed, 0, "requests that did not complete"))

    missing = sorted({role for record in metrics for role, value in (record or {"all": None}).items() if not value})
    if missing:
        flags.append(flag("server_metrics_missing", "warn", missing, [],
                          "no /metrics scrape for these roles, so the server-side checks are blind"))

    if "request_rate" in point:
        served = statistics.fmean(float(result["request_throughput"]) for result in results)
        share = served / point["request_rate"]
        if share < OVERLOAD:
            flags.append(flag("overloaded", "warn", round(share, 3), OVERLOAD,
                              "served / offered requests per second; latencies grow with the run"))

    durations = [float(result["duration"]) for result in results if result.get("duration")]
    if len(durations) >= 2 and max(durations) > SLOW_PASS * min(durations):
        flags.append(flag("slow_pass", "warn", round(max(durations) / min(durations), 2), SLOW_PASS,
                          "slowest / fastest pass duration; one pass stalled"))

    totals = [float(result["total_token_throughput"]) for result in results]
    if len(totals) >= 3 and all(later > earlier * (1 + RISING) for earlier, later in pairwise(totals)):
        flags.append(flag("rising_passes", "warn", [round(total) for total in totals], RISING,
                          "every pass faster than the last; the warmup was too short"))

    if "random_prefix_len" in point:
        expected = point["random_prefix_len"] / (point["random_prefix_len"] + point["input_len"])
        counters = [((record or {}).get(prompt_role) or {}).get("counters") or {} for record in metrics]
        queries = sum(counter.get("prefix_cache_queries", 0.0) for counter in counters)
        if queries:
            measured = sum(counter.get("prefix_cache_hits", 0.0) for counter in counters) / queries
            if expected - measured > KV_HIT_GAP:
                flags.append(flag("kv_hit_gap", "warn", round(measured, 3), round(expected - KV_HIT_GAP, 3),
                                  f"prefix cache hit rate; the shared prefix allows about {expected:.2f}"))

    status = max((item["level"] for item in flags), key=LEVELS.index, default="ok")
    return {"status": status, "flags": flags}


# The run's status (its worst point) and the flag ids of each flagged point.
def run_validity(points: dict[str, dict[str, Any]]) -> dict[str, Any]:
    flagged = {name: [item["id"] for item in record["flags"]] for name, record in points.items() if record["flags"]}
    status = max((record["status"] for record in points.values()), key=LEVELS.index, default="ok")
    return {"status": status, "flagged_points": flagged}
