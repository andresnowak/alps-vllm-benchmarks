#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Summarize vLLM torch-profiler traces: where each GPU's time went during a profile window.

For every trace file (one per rank and window, from scripts/profiling.py) it reports the window
span, the time some kernel ran (the union over streams), the idle share and idle gaps, the
kernel time by class, and the top kernels. Classes come from kernel names (CLASSES; first match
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
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Kernel classes by name, in order; the first pattern that matches wins.
CLASSES = (
    ("communication", r"nccl|deep_?ep|uccl|all_?reduce|all_?gather|reduce_?scatter|sendrecv|cross_device|dispatch|combine"),
    # DeepGEMM names its kernels by GEMM type: the grouped ones (1 contiguous, 2 masked) are the
    # MoE expert GEMMs; type 0 (normal) is a dense GEMM (job 5515556).
    ("moe", r"fused_moe|moe|expert|deep_gemm::.*GemmType\)[12]\b|GemmType::\w*Grouped|m_grouped"),
    ("attention", r"flash|fmha|attn|attention|paged|mla"),
    ("linear_attention", r"kda|gated_delta|gla|causal_conv|recurrent|mamba|ssm"),
    ("gemm", r"gemm|nvjet|cutlass|cublas|xmma|wgmma|_mm_|\bmm\b|matmul|triton_\w*mm"),
    ("quant_routing", r"quant|topk|sort|scatter|gather|align"),
)
PATTERNS = [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in CLASSES]
# Idle gaps at least this long are counted (us).
GAP_US = 1000.0
TOP = 10
RANK = re.compile(r"(dp\d+_pp\d+_tp\d+(?:_dcp\d+)?_ep\d+_rank\d+)")
STAGE = re.compile(r"_pp(\d+)_")


def kernel_class(name: str) -> str:
    return next((label for label, pattern in PATTERNS if pattern.search(name)), "other")


def load(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    return [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X" and "dur" in e]


# Busy time (union of kernel intervals over all streams) and idle gaps of at least GAP_US.
def busy_and_gaps(kernels: list[dict[str, Any]]) -> tuple[float, list[float]]:
    busy, gaps, end = 0.0, [], None
    for start, stop in sorted((k["ts"], k["ts"] + k["dur"]) for k in kernels):
        if end is None or start > end:
            if end is not None and start - end >= GAP_US:
                gaps.append(start - end)
            busy += stop - start
            end = stop
        elif stop > end:
            busy += stop - end
            end = stop
    return busy, gaps


def summarize_file(path: Path) -> dict[str, Any] | None:
    kernels = load(path)
    if not kernels:
        return None
    span = max(k["ts"] + k["dur"] for k in kernels) - min(k["ts"] for k in kernels)
    busy, gaps = busy_and_gaps(kernels)
    by_class, by_name = Counter(), Counter()
    for k in kernels:
        by_class[kernel_class(k["name"])] += k["dur"]
        by_name[k["name"][:120]] += k["dur"]
    total = sum(by_class.values())
    rank = RANK.search(path.name)
    return {
        "file": str(path), "rank": rank[1] if rank else path.stem, "kernels": len(kernels),
        "span_ms": round(span / 1000, 2), "busy_ms": round(busy / 1000, 2), "busy_pct": round(100 * busy / span, 1),
        "idle_gaps": {"count": len(gaps), "total_ms": round(sum(gaps) / 1000, 2),
                      "max_ms": round(max(gaps, default=0) / 1000, 2)},
        "kernel_time_pct": {label: round(100 * t / total, 1) for label, t in by_class.most_common()},
        "compute_ms": round((total - by_class["communication"]) / 1000, 2),
        "communication_ms": round(by_class["communication"] / 1000, 2), "moe_ms": round(by_class["moe"] / 1000, 2),
        "top_kernels": [{"name": n, "pct": round(100 * t / total, 1)} for n, t in by_name.most_common(TOP)],
    }


def spread(values: dict[str, float]) -> dict[str, Any]:
    mean = sum(values.values()) / len(values)
    slowest = max(values, key=values.get)
    return {"max_over_mean": round(values[slowest] / mean, 3) if mean else None, "slowest": slowest}


# The ranks of each window side by side: window k of a role (decode, prefill, single) is the k-th
# trace of each of its ranks, in file-name (time) order.
def compare_ranks(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_rank: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for trace in traces:
        role = Path(trace["file"]).parent.parent.name.split("-node")[0]
        by_rank.setdefault((role, trace["rank"]), []).append(trace)
    windows: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for (role, _), mine in sorted(by_rank.items()):
        for index, trace in enumerate(sorted(mine, key=lambda t: Path(t["file"]).name)):
            windows.setdefault((role, index), []).append(trace)
    rows = []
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
        rows.append(row)
    return rows


def summarize(directory: Path) -> dict[str, Any]:
    files = sorted(p for p in directory.rglob("*") if p.name.endswith((".pt.trace.json", ".pt.trace.json.gz")))
    traces = [s for s in map(summarize_file, files) if s]
    return {
        # The rank comparison first: the analysis agent reads only the start of a long summary.
        "windows": compare_ranks(traces), "classes": dict(CLASSES), "gap_us": GAP_US, "traces": traces,
        "note": "busy = some kernel running on the GPU (any stream); kernel_time_pct shares sum kernel durations, "
                "so overlapping streams can count twice. NCCL and DeepEP kernels spin while they wait for their "
                "peer, so communication time includes waiting: a PP stage waiting for the one before it, or fast EP "
                "ranks waiting for a slow one, shows as communication, not idle. Files of one rank are its windows "
                "in time order. windows: per role and window, compute (non-communication kernel time) and MoE time "
                "of the slowest of the ranks that must keep pace (max / mean, 1.0 even), each rank's share of time "
                "in communication (waiting included), and with pipeline stages each stage's compute.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = json.dumps(summarize(args.directory), indent=1)
    if args.output:
        args.output.write_text(summary + "\n")
    else:
        print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
