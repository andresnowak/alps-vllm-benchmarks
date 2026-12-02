#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Where a run stands on the Pareto frontier of its workload: what is possible, and whether it moved.

A workload is a model and a suite file (its SHA-256, so a suite that changed how it measures, such
as fixed to spread lengths, starts a new frontier). Weights (BF16, FP8) are a setup choice, so a
model's profiles share a frontier. Each request shape of the workload (dataset, prompt and output
lengths, client) has its own frontier, swept over the load (concurrency or arrival rate); within
one shape every throughput measure ranks points the same way. Every point is one candidate, kept only within the serving targets: TTFT < 1 s, mean TPOT < 50 ms and P99 ITL < 50 ms.
P99 ITL comes from the raw vllm bench results; P99 TPOT, a per-request average that hides ITL
spikes, stands in only where a client reports no ITL (run 5504917 conc-c16: P99 TPOT 26 ms, P99 ITL
102 ms). The axes: tok/s per user (1000 / mean
TPOT) and output tok/s per GPU (all GPUs of the deployment), both higher is better.

A point's gain is its output per GPU against the best other point at the same or a higher
per-user speed. A run moved the frontier if a point gains more than MIN_GAIN; it is dominated if
every point loses more than MIN_GAIN; else it is within noise.

usage: frontier.py RUN_ID   (prints the run's position as JSON)
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TTFT_TARGET_MS = 1000.0
TPOT_TARGET_MS = 50.0
# The smallest change that counts: about the pass-to-pass spread of real-text points.
MIN_GAIN = 0.05
DEFAULT_MODEL_PROFILE = "glm-5.3"


def manifests() -> list[dict[str, Any]]:
    return [json.loads(Path(p).read_text()) for p in glob.glob(str(RESULTS / "*" / "manifest.json"))]


def workload(manifest: dict[str, Any]) -> tuple[str, str]:
    model = manifest["scenario"].get("model_profile", DEFAULT_MODEL_PROFILE).removesuffix("-fp8")
    return model, manifest["suite"]["sha256"]


# The run's points within the targets: per-user speed, output per GPU, and where they came from.
# P99 ITL of a point: the mean over its passes' raw results, or None where the client has none.
def p99_itl(manifest: dict[str, Any], point: dict[str, Any]) -> float | None:
    values = []
    for repetition in point.get("repetitions") or []:
        path = RESULTS / manifest["run_id"] / repetition.get("raw_result", "")
        if path.is_file():
            value = json.loads(path.read_text()).get("p99_itl_ms")
            if value is not None:
                values.append(float(value))
    return sum(values) / len(values) if values else None


def points(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    gpus = manifest["topology"]["nodes"] * manifest["topology"]["gpus_per_node"]
    found = []
    for point in manifest["points"]:
        mean = {key: value["mean"] for key, value in (point.get("aggregate") or {}).items()}
        if not mean or (point.get("validity") or {}).get("status") == "invalid":
            continue
        itl = p99_itl(manifest, point)
        tail = itl if itl is not None else mean["p99_tpot_ms"]
        if mean["mean_ttft_ms"] >= TTFT_TARGET_MS or max(mean["mean_tpot_ms"], tail) >= TPOT_TARGET_MS:
            continue
        shape = "/".join(str(point.get(k, "")) for k in ("driver", "dataset", "input_len", "output_len"))
        found.append({"run_id": manifest["run_id"], "point": point["name"], "gpus": gpus, "shape": shape,
                      "user": 1000.0 / mean["mean_tpot_ms"], "per_gpu": mean["output_throughput"] / gpus})
    return found


def frontier(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best, front = float("-inf"), []
    for point in sorted(candidates, key=lambda p: (-p["user"], -p["per_gpu"])):
        if point["per_gpu"] > best:
            front.append(point)
            best = point["per_gpu"]
    return front


# Gain of one point over the best other point at the same or a higher per-user speed.
def gain(point: dict[str, Any], others: list[dict[str, Any]]) -> tuple[float | None, dict[str, Any] | None]:
    rivals = [o for o in others if o["shape"] == point["shape"] and o["user"] >= point["user"]]
    if not rivals:
        return None, None
    rival = max(rivals, key=lambda o: o["per_gpu"])
    return point["per_gpu"] / rival["per_gpu"] - 1, rival


def position(run_id: str, runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    runs = [m for m in (runs if runs is not None else manifests()) if m.get("status") == "complete"]
    target = next(m for m in runs if m["run_id"] == run_id)
    key = workload(target)
    others = [p for m in runs if m["run_id"] != run_id and workload(m) == key for p in points(m)]
    mine = points(target)
    rows = []
    for point in mine:
        change, rival = gain(point, others)
        rows.append({"point": point["point"], "user_tok_s": round(point["user"], 1),
                     "out_tok_s_per_gpu": round(point["per_gpu"], 1),
                     "gain": None if change is None else round(change, 3),
                     "against": None if rival is None else f"{rival['run_id']}:{rival['point']}"})
    gains = [row["gain"] for row in rows if row["gain"] is not None]
    if not others:
        verdict = "first run of this workload"
    elif not rows:
        verdict = "no point within the targets"
    elif any(g is None or g > MIN_GAIN for g in [row["gain"] for row in rows]):
        verdict = "moved the frontier"
    elif gains and all(g < -MIN_GAIN for g in gains):
        verdict = "dominated"
    else:
        verdict = "within noise"
    shapes = {p["shape"] for p in mine}
    return {
        "run_id": run_id, "workload": {"model": key[0], "suite_sha256": key[1], "suite": target["suite"]["path"]},
        "verdict": verdict, "points": rows,
        "frontier": {shape: [{"point": f"{p['run_id']}:{p['point']}", "user_tok_s": round(p["user"], 1),
                              "out_tok_s_per_gpu": round(p["per_gpu"], 1), "gpus": p["gpus"]}
                             for p in frontier([q for q in others + mine if q["shape"] == shape])]
                     for shape in sorted(shapes)},
    }


if __name__ == "__main__":
    print(json.dumps(position(sys.argv[1]), indent=1))
