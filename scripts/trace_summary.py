#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Summarize vLLM torch-profiler traces: where each GPU's time went during a profile window.

For every trace file (one per rank and window, from scripts/profiling.py) it reports the window
span, the time the GPU was busy (some kernel, copy or memset running; the union over streams), the
kernel time by class (copies and memsets are the class `copy`), the top kernels, and the idle gaps:
a histogram of their lengths, their kind (between steps, inside a step, before a collective, before
a PP transfer, window start or end, server idle), and the longest ones with the operation before
and after them and their step.
Steps come from vLLM's step labels when the trace has them (the profiler records CPU activity;
scripts/serve-worker.sh): each engine step's model run is a GPU range named with the requests and
tokens in prefill and decode (and their KV lengths); every labelled step is a row of steps.jsonl,
with its GPU time, busy and communication time. Without labels they come from the trace itself: a
step ends with its device-to-host copy of the sampled tokens, and its forward pass starts with the
first kernel of its CUDA graph launch (or, eager, its first model kernel). A gap between a step's
end and the next forward pass is the GPU waiting for the CPU to prepare the next step.
Classes come from kernel names (CLASSES; first match
wins). It then compares the ranks of each window (`windows`): every rank records the same number
of engine steps, so their times compare directly. Fast ranks wait for a slow one inside the
collective kernels, so a straggler shows as more compute (non-communication kernel time) and less
communication; the comparison names it and says how much more it computes than the mean, for MoE
alone too. Pipeline stages hold different layers, so they are compared stage by stage instead. The traces are large, so serve.sbatch runs this at the end of a job, on the compute node,
and writes summary.json next to them; the analysis agent reads that file.

usage: trace_summary.py DIR [--output FILE]   (DIR: a run's profile folder, searched recursively)
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import collectives
import steps as step_log

# Kernel classes by name, in order; the first pattern that matches wins.
CLASSES = (
    # dispatch/combine as whole words (DeepEP's deep_ep::...::combine), not vLLM's _combine_sampled_... prep kernel.
    ("communication", (r"nccl|deep_?ep|uccl|all_?reduce|all_?gather|reduce_?scatter|sendrecv|cross_device"
                       r"|(?<![A-Za-z_])(?:dispatch|combine)(?![A-Za-z_])")),
    # DeepGEMM names its kernels by GEMM type: the grouped ones (1 contiguous, 2 masked) are the
    # MoE expert GEMMs; type 0 (normal) is a dense GEMM (job 5515556).
    ("moe", r"fused_moe|moe|expert|deep_gemm::.*GemmType\)[12]\b|GemmType::\w*Grouped|m_grouped"),
    ("attention", r"flash|fmha|attn|attention|paged|mla"),
    ("linear_attention", r"kda|gated_delta|gla|causal_conv|recurrent|mamba|ssm"),
    ("gemm", r"gemm|nvjet|cutlass|cublas|xmma|wgmma|_mm_|\bmm\b|matmul|triton_\w*mm"),
    ("quant_routing", r"quant|topk|sort|scatter|gather|align"),
)
PATTERNS = [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in CLASSES]
# Idle gaps at least this long are counted and classified (us); the histogram starts at HISTOGRAM_US.
GAP_US = 20.0
HISTOGRAM_US = 5.0
HISTOGRAM = ((5.0, 20.0), (20.0, 100.0), (100.0, 1000.0), (1000.0, float("inf")))
LONGEST = 10
CAPTURE_TRACES = "capture_traces"  # vLLM capture_torch_profiler writes here, under torch_profiler_dir
STEPS_FROM = ("device-to-host copies after GEMM/MoE work (approximate: on a last PP stage it can count more "
              "forward passes than engine steps)")
LABELS_FROM = "vLLM step labels (the model run of each engine step)"
# vLLM's step label: execute_context_<requests>(<tokens>)_generation_<requests>(<tokens>), or with
# detailed_trace_annotation execute_<tokens>_context_<requests>(sq<tokens>sk<kv>sqsq<n>sqsk<n>)_generation_...
# sk is the summed sequence length (KV tokens attended), sqsk the summed query x sequence length.
_PHASE = r"{0}_(?P<{0}_reqs>\d+)\((?:sq)?(?P<{0}_tokens>\d+)(?:sk(?P<{0}_kv>\d+)sqsq(?P<{0}_qq>\d+)sqsk(?P<{0}_qk>\d+))?\)"
STEP_LABEL = re.compile(r"^execute_(?:\d+_)?" + _PHASE.format("context") + "_" + _PHASE.format("generation") + "$")
LABEL_KEYS = {"context": "ctx", "generation": "gen"}
# No engine step is this slow (us): a longer gap is the server without work, not a cost of a step.
IDLE_US = 50_000.0
COPY = "copy"
# Classes that mark a forward pass: every forward runs GEMMs; KDA bookkeeping after sampling
# (postprocess_mamba_fused_kernel, class linear_attention) does not start one.
MODEL = ("moe", "gemm")
PP_TRANSFER = re.compile(r"send|recv", re.IGNORECASE)
TOP = 10
RANK = re.compile(r"(dp\d+_pp\d+_tp\d+(?:_dcp\d+)?_ep\d+_rank\d+)")
STAGE = re.compile(r"_pp(\d+)_")


def kernel_class(name: str) -> str:
    return next((label for label, pattern in PATTERNS if pattern.search(name)), "other")


# The GPU operations of a trace (kernels, copies, memsets), in time order, and its labelled steps.
def load(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    ops = sorted((e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("ph") == "X"
                  and "dur" in e), key=lambda e: e["ts"])
    return ops, labelled_steps(events)


# vLLM's step ranges on the GPU timeline, in time order: {start, end, ctx_reqs, ctx_tokens, gen_reqs,
# gen_tokens, and with detailed labels ctx_kv, ctx_qq, ctx_qk, gen_kv, ...}. The profiler writes one
# range per GPU stream a step used; those of one step (same External id, else same label and
# overlapping) become one, from the first start to the last end.
def labelled_steps(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found: dict[Any, dict[str, Any]] = {}
    for event in sorted((e for e in events if e.get("cat") == "gpu_user_annotation" and e.get("ph") == "X" and "dur" in e),
                        key=lambda e: e["ts"]):
        match = STEP_LABEL.match(event["name"])
        if not match:
            continue
        start, end = event["ts"], event["ts"] + event["dur"]
        external = (event.get("args") or {}).get("External id")
        key = ("id", external) if external is not None else ("label", event["name"])
        step = found.get(key)
        if step is not None and (external is not None or start <= step["end"]):
            step["start"], step["end"] = min(step["start"], start), max(step["end"], end)
            continue
        if step is not None:  # the same label again later: a new step
            found[(*key, start)] = found.pop(key)
        found[key] = {"start": start, "end": end, **{f"{LABEL_KEYS[phase]}_{field}": int(value)
                                                     for name, value in match.groupdict().items() if value is not None
                                                     for phase, field in [name.split("_", 1)]}}
    return sorted(found.values(), key=lambda step: step["start"])


def op_class(event: dict[str, Any]) -> str:
    return kernel_class(event["name"]) if event["cat"] == "kernel" else COPY


# Busy time (union of the operations over all streams) and every idle gap of at least HISTOGRAM_US,
# as (start, length, operation before, operation after).
def busy_and_gaps(ops: list[dict[str, Any]]) -> tuple[float, list[tuple[float, float, dict[str, Any], dict[str, Any]]]]:
    busy, gaps, end, last = 0.0, [], None, None
    for op in ops:
        start, stop = op["ts"], op["ts"] + op["dur"]
        if end is None or start > end:
            if end is not None and start - end >= HISTOGRAM_US:
                gaps.append((end, start - end, last, op))
            busy += stop - start
            end, last = stop, op
        elif stop > end:
            busy += stop - end
            end, last = stop, op
    return busy, gaps


# The union of the operations' intervals, as sorted disjoint (starts, ends).
def merged(ops: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    starts: list[float] = []
    ends: list[float] = []
    for op in ops:  # in start order
        start, stop = op["ts"], op["ts"] + op["dur"]
        if ends and start <= ends[-1]:
            ends[-1] = max(ends[-1], stop)
        else:
            starts.append(start)
            ends.append(stop)
    return starts, ends


# Step ends (device-to-host copies; copies with no GEMM or MoE kernel between them end one step, as
# the last PP stage's several copies of its sampled tokens) and forward starts (first kernel of each CUDA graph
# launch, by its correlation id; after a step end with no graph, its first model kernel).
def step_marks(ops: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    ends: list[float] = []
    computed = False  # a model kernel ran since the last step end
    for op in ops:
        if op["cat"] == "kernel" and op_class(op) in MODEL:
            computed = True
        elif op["cat"] == "gpu_memcpy" and "DtoH" in op["name"]:
            stop = op["ts"] + op["dur"]
            if ends and not computed:
                ends[-1] = max(ends[-1], stop)
            else:
                ends.append(stop)
                computed = False
    graphs: dict[Any, float] = {}
    for op in ops:
        args = op.get("args") or {}
        if op["cat"] == "kernel" and args.get("graph id"):  # 0 outside a CUDA graph
            graphs.setdefault(args.get("correlation"), op["ts"])
    forwards = set(graphs.values())
    model = [op["ts"] for op in ops if op["cat"] == "kernel" and op_class(op) in MODEL]
    for boundary in ends:
        index = bisect.bisect_left(model, boundary)
        if index < len(model):
            forwards.add(model[index])
    return ends, sorted(forwards)


def gap_kind(start: float, length: float, after: dict[str, Any], ends: list[float], forwards: list[float]) -> str:
    last_end = bisect.bisect_right(ends, start) - 1
    next_forward = bisect.bisect_left(forwards, start)
    if next_forward == 0:
        return "window_start"  # before the window's first forward pass: the profiler started mid-step
    if next_forward == len(forwards) and last_end == len(ends) - 1:
        return "window_end"  # after the last step: the profiler stops at the next step's first operation
    if length >= IDLE_US:
        return "server_idle"
    if op_class(after) == "communication":
        return "before_pp_transfer" if PP_TRANSFER.search(after["name"]) else "before_collective"
    if last_end >= 0 and forwards[next_forward - 1] < ends[last_end]:
        return "between_steps"  # after the step's results came back, before the next forward pass
    return "inside_step"


def gap_report(gaps: list[tuple[float, float, dict[str, Any], dict[str, Any]]], ops: list[dict[str, Any]],
               labelled: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    if labelled:
        ends, forwards = [step["end"] for step in labelled], [step["start"] for step in labelled]
    else:
        ends, forwards = step_marks(ops)
    counted = [g for g in gaps if g[1] >= GAP_US]
    histogram = {f"{low:g}-{high:g}us" if high != float("inf") else f">{low:g}us":
                 {"count": len(x := [g for g in gaps if low <= g[1] < high]), "ms": round(sum(g[1] for g in x) / 1000, 3)}
                 for low, high in HISTOGRAM}
    kinds: dict[str, dict[str, float]] = {}
    longest = []
    for start, length, before, after in sorted(counted, key=lambda g: -g[1]):
        kind = gap_kind(start, length, after, ends, forwards)
        row = kinds.setdefault(kind, {"count": 0, "ms": 0.0})
        row["count"] += 1
        row["ms"] = round(row["ms"] + length / 1000, 3)
        if len(longest) < LONGEST:
            longest.append({"us": round(length, 1), "kind": kind, "step": bisect.bisect_right(ends, start),
                            "after": before["name"][:80], "before": after["name"][:80]})
    return {"threshold_us": GAP_US, "count": len(counted), "total_ms": round(sum(g[1] for g in counted) / 1000, 3),
            "max_ms": round(max((g[1] for g in counted), default=0) / 1000, 3), "histogram": histogram,
            "by_kind": kinds, "steps": len(ends), "steps_from": LABELS_FROM if labelled else STEPS_FROM, "longest": longest}


# One row per labelled step: its label fields, GPU range (start_us, ms) and, inside it, the time some
# operation ran (busy_ms) and some communication kernel ran (comm_ms).
def step_rows(labelled: list[dict[str, Any]], ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    busy = merged(ops)
    comm = merged([op for op in ops if op["cat"] == "kernel" and op_class(op) == "communication"])
    return [{**{k: v for k, v in step.items() if k not in ("start", "end")}, "kind": step_log.kind(step),
             "start_us": step["start"], "ms": round((step["end"] - step["start"]) / 1000, 3),
             "busy_ms": round(collectives.covered(busy, step["start"], step["end"]) / 1000, 3),
             "comm_ms": round(collectives.covered(comm, step["start"], step["end"]) / 1000, 3)} for step in labelled]


# The labelled steps of a trace by kind (decode, mixed, prefill): count, mean GPU time and tokens.
def step_kinds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for name in step_log.KINDS:
        mine = [row for row in rows if row["kind"] == name]
        if mine:
            result[name] = {"steps": len(mine), "mean_ms": round(sum(r["ms"] for r in mine) / len(mine), 3),
                            "mean_busy_ms": round(sum(r["busy_ms"] for r in mine) / len(mine), 3),
                            "mean_tokens": round(sum(r["ctx_tokens"] + r["gen_tokens"] for r in mine) / len(mine), 1)}
    return result


def summarize_file(path: Path) -> dict[str, Any] | None:
    ops, labelled = load(path)
    kernels = [op for op in ops if op["cat"] == "kernel"]
    if not kernels:
        return None
    span = max(op["ts"] + op["dur"] for op in ops) - min(op["ts"] for op in ops)
    busy, gaps = busy_and_gaps(ops)
    by_class, by_name = Counter(), Counter()
    for op in ops:
        by_class[op_class(op)] += op["dur"]
        by_name[op["name"][:120]] += op["dur"]
    total = sum(by_class.values())
    rank = RANK.search(path.name)
    return {
        "file": str(path), "rank": rank[1] if rank else path.stem, "kernels": len(kernels),
        "span_ms": round(span / 1000, 2), "busy_ms": round(busy / 1000, 2), "busy_pct": round(100 * busy / span, 1),
        "idle_gaps": gap_report(gaps, ops, labelled),
        "steps": step_kinds(rows) if (rows := step_rows(labelled, ops)) else None,
        "kernel_time_pct": {label: round(100 * t / total, 1) for label, t in by_class.most_common()},
        "compute_ms": round((total - by_class["communication"]) / 1000, 2),
        "communication_ms": round(by_class["communication"] / 1000, 2), "moe_ms": round(by_class["moe"] / 1000, 2),
        "top_kernels": [{"name": n, "pct": round(100 * t / total, 1)} for n, t in by_name.most_common(TOP)],
        # Communication kernels (operation, start, end) and the merged intervals of all other GPU work
        # (starts, ends) for collectives.py; summarize() drops them.
        "_comm": [(collectives.operation(op["name"]), op["ts"], op["ts"] + op["dur"])
                  for op in kernels if op_class(op) == "communication"],
        "_compute": merged([op for op in ops if op_class(op) != "communication"]),
        "_steps": rows,  # for steps.jsonl
    }


def spread(values: dict[str, float]) -> dict[str, Any]:
    mean = sum(values.values()) / len(values)
    slowest = max(values, key=values.get)
    return {"max_over_mean": round(values[slowest] / mean, 3) if mean else None, "slowest": slowest}


# The ranks of each window side by side: window k of a role (decode, prefill, single) is the k-th
# trace of each of its ranks, in file-name (time) order.
def compare_ranks(traces: list[dict[str, Any]], raw: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    by_rank: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for trace in traces:
        role = Path(trace["file"]).parent.parent.name.split("-node")[0]
        by_rank.setdefault((role, trace["rank"]), []).append(trace)
    windows: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for (role, _), mine in sorted(by_rank.items()):
        for index, trace in enumerate(sorted(mine, key=lambda t: Path(t["file"]).name)):
            windows.setdefault((role, index), []).append(trace)
    rows: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    clocks: list[tuple[dict[str, float], str]] = []
    sink = raw if raw is not None else []
    for (role, index), ranks in sorted(windows.items()):
        if len(ranks) < 2:
            continue
        stages: dict[str, list[dict[str, Any]]] = {}
        for trace in ranks:
            stage = STAGE.search(trace["rank"])
            stages.setdefault(stage[1] if stage else "0", []).append(trace)
        row: dict[str, Any] = {"role": role, "window": index, "ranks": len(ranks),
                               "waiting_share": {t["rank"]: round(t["communication_ms"] / (t["compute_ms"] + t["communication_ms"]), 3)
                                                 for t in ranks if t["compute_ms"] + t["communication_ms"]}}
        if len(stages) > 1:
            row["stage_compute_ms"] = {s: round(sum(t["compute_ms"] for t in ts) / len(ts), 2) for s, ts in sorted(stages.items())}
            row["slowest_stage"] = max(row["stage_compute_ms"], key=row["stage_compute_ms"].get)
        peers = max(stages.values(), key=len)  # ranks of one stage that must keep pace: EP, DP or TP
        if len(peers) > 1:
            row["compute"] = spread({t["rank"]: t["compute_ms"] for t in peers})
            row["moe"] = spread({t["rank"]: t["moe_ms"] for t in peers}) if any(t["moe_ms"] for t in peers) else None
        # Communication split into transfer and wait (collectives.py); the pipeline comes after all
        # windows, as a window without a cross-node collective takes another window's clock.
        found, clock, clock_from = collectives.group_collectives(ranks, sink, {"role": role, "window": index})
        if found:
            row["collectives"] = found
        if clock:
            clocks.append((clock, f"{clock_from}, window {index}"))
        rows.append((row, ranks))
    for row, ranks in rows:
        clock, clock_from = next(((c, f) for c, f in clocks if f.endswith(f"window {row['window']}")), clocks[0] if clocks else (None, None))
        if found := collectives.pipeline(ranks, sink, {"role": row["role"], "window": row["window"]}, clock, clock_from):
            row["pipeline"] = found
    return [row for row, _ in rows]


# The summary, one row per matched collective or PP transfer (`instances`, for collectives.jsonl), and
# one row per labelled step of every trace (`step_sink`, for steps.jsonl).
def summarize(directory: Path, instances: list[dict[str, Any]] | None = None,
              step_sink: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    # capture_traces/ holds vLLM's CUDA graph capture traces (TORCH_PROFILE_CAPTURE), not windows.
    files = sorted(p for p in directory.rglob("*") if p.name.endswith((".pt.trace.json", ".pt.trace.json.gz"))
                   and CAPTURE_TRACES not in p.parts)
    traces = [s for s in map(summarize_file, files) if s]
    windows = compare_ranks(traces, instances)
    for trace in traces:
        trace.pop("_comm", None)
        trace.pop("_compute", None)
        for row in trace.pop("_steps", []):
            if step_sink is not None:
                step_sink.append({"file": trace["file"], "rank": trace["rank"], **row})
    return {
        # The rank comparison first: the analysis agent reads only the start of a long summary.
        "windows": windows, "classes": dict(CLASSES) | {COPY: "gpu_memcpy and gpu_memset events"},
        "gap_us": GAP_US, "traces": traces,
        "note": "busy = some kernel, copy or memset running on the GPU (any stream); kernel_time_pct shares sum "
                "operation durations (copies and memsets as `copy`), "
                "so overlapping streams can count twice. NCCL and DeepEP kernels spin while they wait for their "
                "peer, so communication time includes waiting: a PP stage waiting for the one before it, or fast EP "
                "ranks waiting for a slow one, shows as communication, not idle. Files of one rank are its windows "
                "in time order. windows: per role and window, compute (non-communication kernel time) and MoE time "
                "of the slowest of the ranks that must keep pace (max / mean, 1.0 even), each rank's share of time "
                "in communication (waiting included), and with pipeline stages each stage's compute. "
                "collectives (per TP or DP/EP group and operation): the same collective matched on every rank by "
                "its end time; wait_ms per rank = time spinning until the last rank arrived (overlapped_share = the "
                "part of it other kernels kept the GPU busy: a side-stream collective overlaps compute, one on "
                "the compute stream blocks it), transfer_ms = from the "
                "last arrival to the end (the data movement), last = how often each rank arrived last (the "
                "straggler), unmatched = kernels cut off by the window, clock_offsets_us when the group spans nodes. "
                "pipeline (per stage pair): SendRecv pairs; receiver_wait = the stage waiting for the one before "
                "it (the bubble), sender_wait = back-pressure from the next stage. Every instance, per rank, is in "
                "collectives.jsonl next to this file. idle_gaps: "
                "gaps of at least gap_us; between_steps = after a step's device-to-host copy, before the next forward "
                "pass (the GPU waits for the CPU); window_start = before the window's first forward pass (the profiler "
                "started mid-step; not a steady-state cost); window_end = after the window's last step (the profiler "
                "stops at the next step's first operation, so the wait for it shows; not a cost); server_idle = at least 50 ms, the server had no work; "
                "before_collective / before_pp_transfer = the next operation is a "
                "collective / a send or receive; inside_step = the rest (launch overhead, CPU syncs); step = steps "
                "ended before the gap in that window. steps: the trace's labelled steps by kind (decode only, "
                "mixed, prefill only) with their mean GPU time (ms: from the step's first to its last operation of "
                "its model run; sampling is outside), busy time and tokens; every step is a row of steps.jsonl "
                "next to this file (requests, tokens and KV lengths per phase, busy_ms, comm_ms).",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    instances: list[dict[str, Any]] = []
    step_sink: list[dict[str, Any]] = []
    summary = json.dumps(summarize(args.directory, instances, step_sink), indent=1)
    if args.output:
        args.output.write_text(summary + "\n")
        # Every matched collective and PP transfer, per rank (start, end in us), for full analysis.
        (args.output.parent / "collectives.jsonl").write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in instances))
        # Every labelled step of every trace, when the traces have vLLM's step labels.
        if step_sink:
            (args.output.parent / "steps.jsonl").write_text(
                "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in step_sink))
    else:
        print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
