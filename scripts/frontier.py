#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Where a run stands on the Pareto frontier of its model and request shape, and whether it moved it.

Rules (shapes, judging suites, targets, gain, score and bands): docs/harness.md, "Judging a run";
the numbers are settings (loop_config.py). P99 ITL comes from the raw vllm bench results; P99
TPOT, a per-request average that hides ITL spikes, stands in only where a client reports no ITL
(run 5504917 conc-c16: P99 TPOT 26 ms, P99 ITL 102 ms).

usage: frontier.py RUN_ID [--target general|chat|agentic|rl|eval]   (prints the run's position as JSON)
"""

from __future__ import annotations

import argparse
import glob
import json
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any

import quality
import scenario
from loop_config import settings
from script_utils import DEFAULT_MODEL_PROFILE, UNIFORM_ROUTING

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# Point fields that set the load or record a measurement, not the request shape.
LOAD_KEYS = {"name", "scenario", "concurrency", "request_rate", "prompts", "warmup_prompts", "passes",
             "effective_input_len", "duration", "warmup_duration", "conversations", "active", "prefix_cache_hit_rate"}


def manifests() -> list[dict[str, Any]]:
    return [json.loads(Path(p).read_text()) for p in glob.glob(str(RESULTS / "*" / "manifest.json"))]


def model(manifest: dict[str, Any]) -> str:
    return manifest["scenario"].get("model_profile", DEFAULT_MODEL_PROFILE).removesuffix("-fp8")


# A point's request shape, as a readable key: client/dataset/input/output/arrival (other fields).
# A run with simulated uniform routing (routing-uniform) is on its own frontier: its MoE balance is
# not the model's.
def shape(point: dict[str, Any], manifest: dict[str, Any] | None = None) -> str:
    fields = {k: v for k, v in point.items()
              if k not in LOAD_KEYS and v is not None and not isinstance(v, (dict, list))}
    head = [str(fields.pop("driver", "serve")), *(str(fields.pop(k, "")) for k in ("dataset", "input_len", "output_len"))]
    extra = ",".join(f"{k}={v}" for k, v in sorted(fields.items()))
    uniform = UNIFORM_ROUTING in ((manifest or {}).get("scenario") or {}).get("components", [])
    return ("/".join([*head, "poisson" if point.get("request_rate") else "closed"]) + (f" ({extra})" if extra else "")
            + (" [uniform routing]" if uniform else ""))


# P99 ITL of a point: the mean over its passes' raw results, or None where the client has none.
def p99_itl(manifest: dict[str, Any], point: dict[str, Any]) -> float | None:
    values = []
    for repetition in point.get("repetitions") or []:
        path = RESULTS / manifest["run_id"] / repetition.get("raw_result", "")
        if path.is_file():
            data = json.loads(path.read_text())
            # Multi-turn raw files are per-request lists, without P99 ITL: P99 TPOT stands in.
            value = data.get("p99_itl_ms") if isinstance(data, dict) else None
            if value is not None:
                values.append(float(value))
    return sum(values) / len(values) if values else None


# The run's points within the targets: per-user speed, output per GPU, and where they came from.
# An RL rollout point (driver rollout) has no latency target: its speed is that of its slowest
# rollouts (1000 / P99 TPOT), which sets how long the step's tail runs and how stale the samples
# get, and its output per GPU is over the whole step, tail included. A pretraining-eval point
# (driver eval) is batch work too, mostly prompt tokens: it counts input and output tokens per GPU
# over the pass, against the speed of its slowest generations (they finish the pass).
def points(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    gpus = manifest["topology"]["nodes"] * manifest["topology"]["gpus_per_node"]
    config = settings()
    found = []
    for point in manifest["points"]:
        mean = {key: value["mean"] for key, value in (point.get("aggregate") or {}).items()}
        # Prefill-only points (one output token) have no per-user speed.
        if not mean or (point.get("validity") or {}).get("status") == "invalid" or not mean.get("mean_tpot_ms"):
            continue
        if point.get("driver") in ("rollout", "eval", "agentic-rollout"):
            user = 1000.0 / mean["p99_tpot_ms"]
        else:
            itl = p99_itl(manifest, point)
            tail = itl if itl is not None else mean["p99_tpot_ms"]
            if mean["mean_ttft_ms"] >= config["ttft_target_ms"] or max(mean["mean_tpot_ms"], tail) >= config["tpot_target_ms"]:
                continue
            user = 1000.0 / mean["mean_tpot_ms"]
        found.append({"run_id": manifest["run_id"], "point": point["name"], "gpus": gpus, "shape": shape(point, manifest),
                      "user": user, "per_gpu": mean["total_token_throughput" if point.get("driver") == "eval" else "output_throughput"] / gpus})
    return found


def frontier(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best, front = float("-inf"), []
    for point in sorted(candidates, key=lambda p: (-p["user"], -p["per_gpu"])):
        if point["per_gpu"] > best:
            front.append(point)
            best = point["per_gpu"]
    return front


# Gain of one point over the best other point of its shape at the same or a higher per-user speed;
# a point faster than all others is a new top speed (None) only when it is more than min_gain faster.
def gain(point: dict[str, Any], others: list[dict[str, Any]], min_gain: float) -> tuple[float | None, dict[str, Any] | None]:
    same = [o for o in others if o["shape"] == point["shape"]]
    rivals = [o for o in same if o["user"] >= point["user"]]
    if not rivals:
        fastest = max(same, key=lambda o: o["user"], default=None)
        if fastest is None or point["user"] > fastest["user"] * (1 + min_gain):
            return None, None
        rivals = [fastest]
    rival = max(rivals, key=lambda o: o["per_gpu"])
    return point["per_gpu"] / rival["per_gpu"] - 1, rival


# The curve at a per-user speed: the best point at that speed or faster, or None.
def best_at(candidates: list[dict[str, Any]], user: float) -> dict[str, Any] | None:
    return max((p for p in candidates if p["user"] >= user), key=lambda p: p["per_gpu"], default=None)


# Mean output per GPU over score_range: the curve is a staircase, constant between point speeds.
def score(candidates: list[dict[str, Any]], config: dict[str, Any]) -> float:
    low, high = config["score_range"]
    edges = sorted({low, high, *(p["user"] for p in candidates if low < p["user"] < high)})
    area = sum((b - a) * ((best_at(candidates, b) or {}).get("per_gpu", 0.0)) for a, b in pairwise(edges))
    return round(area / (high - low), 1)


def bands(candidates: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    low, high = config["score_range"]
    rows, start = [], low
    while start < high:
        stop = min(start + config["band"], high)
        best = best_at(candidates, start)
        rows.append({"user_tok_s": f"{start:g}-{stop:g}", "best_out_tok_s_per_gpu": round(best["per_gpu"], 1) if best else 0,
                     "from": f"{best['run_id']}:{best['point']}" if best else None,
                     "measured": any(start <= p["user"] < stop for p in candidates)})
        start = stop
    return rows


def checked(manifest: dict[str, Any]) -> Path | None:
    path = RESULTS / manifest["run_id"] / quality.FILE
    return path if (manifest.get("quality") or {}).get("file") and path.is_file() else None


@lru_cache(maxsize=256)
def compared(path: Path, reference: Path) -> dict[str, Any]:
    return quality.compare(quality.load(path), quality.load(reference))


# The output check of a run's serving setup against its model's reference run (quality.py): its own
# check, else the newest of another run of the same model profile and scenario.
def quality_of(me: dict[str, Any], runs: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    profile, scenario = me["scenario"].get("model_profile", DEFAULT_MODEL_PROFILE), me["scenario"].get("id")
    reference_id = config["quality_reference"].get(profile)
    if not reference_id:
        return {"status": "no reference", "reasons": [f"no quality_reference for {profile}"]}
    same = [m for m in [me, *sorted(runs, key=lambda m: m["run_id"], reverse=True)]
            if m["scenario"].get("model_profile", DEFAULT_MODEL_PROFILE) == profile and m["scenario"].get("id") == scenario]
    mine = next(((m["run_id"], path) for m in same if (path := checked(m))), None)
    reference = next((checked(m) for m in [me, *runs] if m["run_id"] == reference_id), None)
    if mine is None or reference is None:
        why = "no output check of this scenario" if mine is None else f"reference {reference_id} has no output check"
        return {"status": "unchecked", "reasons": [why], "reference": reference_id}
    if mine[0] == reference_id:
        return {"status": "passed", "reasons": ["the reference run"], "from": reference_id, "reference": reference_id}
    try:
        why = quality.incomplete(quality.load(mine[1]), mine[0]) or quality.incomplete(quality.load(reference), reference_id)
        comparison = None if why else compared(mine[1], reference)
    except (OSError, EOFError, ValueError) as error:  # a damaged file: the setup is unchecked
        why, comparison = f"unreadable check: {error!r}"[:300], None
    if comparison is None:
        return {"status": "unchecked", "reasons": [why], "from": mine[0], "reference": reference_id}
    status, reasons = quality.judge(comparison, config)
    return {"status": status, "reasons": reasons, "from": mine[0], "reference": reference_id, **comparison}


def blocked(manifest: dict[str, Any]) -> str | None:
    profile = manifest["scenario"].get("model_profile", DEFAULT_MODEL_PROFILE)
    roles = scenario.unsupported_fp8_kv(manifest["scenario"], profile)
    return f"FP8 KV cache ({', '.join(roles)}), which {profile} is not known to support" if roles else None


# The shapes that judge a target: those of the runs of its suites (and of this run, if it is one).
def judged_shapes(target: str | None, runs: list[dict[str, Any]], mine: dict[str, Any],
                  config: dict[str, Any]) -> set[str] | None:
    if target is None:
        return None
    suites = config["target_suites"].get(target, [])  # a target this loop does not judge: diagnostic
    return {shape(point, m) for m in [*runs, mine] if m["suite"]["path"] in suites for point in m["points"]}


def verdict_of(rows: list[dict[str, Any]], judged_others: list[dict[str, Any]], judging: bool, min_gain: float) -> str:
    gains = [row["gain"] for row in rows]
    if not judging:
        return "diagnostic"
    if not judged_others:
        return "first run of this shape"
    if not rows:
        return "no point within the targets"
    if any(g is None or g > min_gain for g in gains):
        return "moved the frontier"
    if all(g < -min_gain for g in gains):
        return "dominated"
    return "within noise"


def position(run_id: str, runs: list[dict[str, Any]] | None = None, target: str | None = None) -> dict[str, Any]:
    config = settings()
    runs = [m for m in (runs if runs is not None else manifests()) if m.get("status") == "complete"]
    me = next(m for m in runs if m["run_id"] == run_id)
    runs = [m for m in runs if m["run_id"] != run_id and model(m) == model(me)]
    everything = runs
    # A setup whose outputs failed the check, or that is blocked, is not a rival: its speed does not count.
    runs = [m for m in runs if not blocked(m) and quality_of(m, everything, config)["status"] != "failed"]
    checked_me = quality_of(me, everything, config)
    judged = judged_shapes(target, runs, me, config)
    my_shapes = {shape(point, me) for point in me["points"]}
    judging = judged is None or bool(my_shapes & judged)
    counts = (lambda s: True) if judged is None else (lambda s: s in judged)
    others = [p for m in runs for p in points(m)]
    mine = points(me)
    rows = []
    for point in mine:
        change, rival = gain(point, others, config["min_gain"])
        rows.append({"point": point["point"], "shape": point["shape"], "judged": counts(point["shape"]),
                     "user_tok_s": round(point["user"], 1), "out_tok_s_per_gpu": round(point["per_gpu"], 1),
                     "gain": None if change is None else round(change, 3),
                     "against": None if rival is None else f"{rival['run_id']}:{rival['point']}"})
    judged_rows = [row for row in rows if row["judged"]]
    judged_others = [p for p in others if counts(p["shape"]) and p["shape"] in my_shapes]
    shapes = {}
    for name in sorted(my_shapes):
        before = [p for p in others if p["shape"] == name]
        after = before + [p for p in mine if p["shape"] == name]
        shapes[name] = {
            "judged": counts(name), "score_before": score(before, config), "score_after": score(after, config), "bands": bands(after, config),
            "frontier": [{"point": f"{p['run_id']}:{p['point']}", "user_tok_s": round(p["user"], 1),
                          "out_tok_s_per_gpu": round(p["per_gpu"], 1), "gpus": p["gpus"]} for p in frontier(after)],
        }
    verdict = verdict_of(judged_rows, judged_others, judging, config["min_gain"])
    if verdict != "diagnostic" and (why := blocked(me)):
        verdict = f"blocked: {why}"  # never a move
    elif verdict != "diagnostic" and checked_me["status"] == "failed":
        verdict = "output check failed: " + "; ".join(checked_me["reasons"])  # never a move
    elif verdict.startswith(("moved", "first run")) and checked_me["status"] == "unchecked":
        verdict += f" (output check: {checked_me['reasons'][0]})"
    return {
        "run_id": run_id, "model": model(me), "target": target, "suite": me["suite"]["path"],
        "judging_suites": config["target_suites"].get(target), "score_range_user_tok_s": config["score_range"],
        "min_gain": config["min_gain"], "verdict": verdict, "quality": checked_me, "points": rows, "shapes": shapes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_id")
    parser.add_argument("--target", choices=list(settings()["target_suites"]))
    args = parser.parse_args()
    print(json.dumps(position(args.run_id, target=args.target), indent=1))


if __name__ == "__main__":
    main()
