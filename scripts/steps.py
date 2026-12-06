"""The run's step log: cut it into a pass, and summarize it.

vLLM's API server writes one JSON line per engine step to STEP_LOG_DIR (tools/vllm-step-log, which
lists the fields; sbatch/serve.sbatch turns it on). After each measured pass and profile replay,
benchmark.py copies the lines of that time span to raw/<point>/steps-*.jsonl.gz, in full, and puts
summary() in the run record. The summary is a starting point; the lines are the data.

With several API servers (api-server-count > 1) each one writes its own file, and vLLM sends a
step's scheduler stats to one of them only: an engine's steps are spread over the files of its host,
so they are put back together per host and engine. The output counts of a line (generated,
finished) cover only the requests of the API server that wrote it.
"""

from __future__ import annotations

import gzip
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

PREFIX = "steps-"
# The plugin's written-up-to mark beside each server's log (tools/vllm-step-log).
MARK_SUFFIX = ".written"
# Step kinds by what the scheduler put in them: decode only, prefill only, or both (mixed).
KINDS = ("decode", "mixed", "prefill")


def directory() -> Path | None:
    path = os.environ.get("STEP_LOG_DIR")
    return Path(path) if os.environ.get("STEP_LOG") == "1" and path else None


def _time(line: str) -> float | None:
    # Lines start with {"t":<seconds>, so the time is read without parsing the whole line.
    try:
        return float(line[5:line.index(",")])
    except ValueError:
        return None


def _mark(path: Path) -> float:
    try:
        return float(path.read_text())
    except (OSError, ValueError):
        return 0.0


# Wait until every server that wrote its mark since `start` has its lines up to `end` in its file
# (the plugin writes them from a queue, behind when the file system is slow). False on a timeout.
def wait_written(folder: Path, start: float, end: float, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while any(start <= _mark(p) < end for p in folder.glob(f"{PREFIX}*{MARK_SUFFIX}")):
        if time.monotonic() >= deadline:
            return False
        time.sleep(1.0)
    return True


# The lines of every server's log with start <= t <= end, in time order; `server` names the file
# (steps-<host>-<pid>.jsonl). A line cut off by a write in progress is skipped.
def read(folder: Path, start: float, end: float) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(folder.glob(f"{PREFIX}*.jsonl")):
        server = path.stem.removeprefix(PREFIX)
        with path.open() as stream:
            for line in stream:
                t = _time(line)
                if t is None or not start <= t <= end:
                    continue
                try:
                    rows.append({**json.loads(line), "server": server})
                except json.JSONDecodeError:
                    continue
    return sorted(rows, key=lambda row: row["t"])


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as stream:
        stream.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)


# The host of a line: API servers on one host share its engines; PD roles run on different hosts.
def host(row: dict[str, Any]) -> str:
    return row["server"].rsplit("-", 1)[0]


def kind(row: dict[str, Any]) -> str:
    if not row.get("ctx_reqs"):
        return "decode"
    return "mixed" if row.get("gen_reqs") else "prefill"


def _percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    return {"mean": round(statistics.fmean(ordered), 2), "p50": round(pick(0.5), 2),
            "p90": round(pick(0.9), 2), "p99": round(pick(0.99), 2), "max": round(ordered[-1], 2)}


# Per host: the steps, the time between consecutive steps of an engine (interval_ms, the step time
# the clients see; not after a step that left the engine without requests, which is idle time), and
# per step kind the count, share of the time, mean interval, requests and tokens; with
# --cudagraph-metrics, the graph modes and the share of padded tokens.
def summary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    result = {}
    for name in sorted({host(row) for row in rows}):
        steps = sorted((row for row in rows if host(row) == name and "step" in row and not row.get("dummy")),
                       key=lambda row: (row["engine"], row["step"]))
        if not steps:
            continue
        intervals: list[tuple[str, float]] = []
        last: dict[int, dict[str, Any]] = {}
        for row in steps:
            before = last.get(row["engine"])
            if before is not None and before["running"] > 0:
                intervals.append((kind(row), 1000 * (row["t"] - before["t"])))
            last[row["engine"]] = row
        total = sum(ms for _, ms in intervals) or 1.0
        by_kind = {}
        for step_kind in KINDS:
            mine = [row for row in steps if kind(row) == step_kind]
            if not mine:
                continue
            times = [ms for k, ms in intervals if k == step_kind]
            by_kind[step_kind] = {"steps": len(mine), "time_share": round(sum(times) / total, 3),
                             "mean_interval_ms": round(statistics.fmean(times), 2) if times else None,
                             "mean_requests": round(statistics.fmean(r["ctx_reqs"] + r["gen_reqs"] for r in mine), 1),
                             "mean_tokens": round(statistics.fmean(r["ctx_tokens"] + r["gen_tokens"] for r in mine), 1)}
        graphs = [row for row in steps if "padded" in row]
        padded = sum(row["padded"] for row in graphs)
        result[name] = {
            "steps": len(steps), "engines": len(last),
            "interval_ms": _percentiles([ms for _, ms in intervals]) if intervals else None,
            "engine_ms": _percentiles([row["engine_ms"] for row in steps]),
            "by_kind": by_kind,
            "graph_modes": dict(Counter(row["graph"] for row in graphs)) or None,
            "padding_share": round(1 - sum(row["tokens"] for row in graphs) / padded, 3) if padded else None,
            "preempted": sum(row.get("preempted", 0) for row in steps),
        }
    return result or None
