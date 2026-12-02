#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Summarize vLLM torch-profiler traces: where each GPU's time went during a profile window.

For every trace file (one per rank and window, from scripts/profiling.py) it reports the window
span, the time some kernel ran (the union over streams), the idle share and idle gaps, the
kernel time by class, and the top kernels. Classes come from kernel names (CLASSES; first match
wins). The traces are large, so serve.sbatch runs this at the end of a job, on the compute node,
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
    ("moe", r"fused_moe|moe|expert"),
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
        "top_kernels": [{"name": n, "pct": round(100 * t / total, 1)} for n, t in by_name.most_common(TOP)],
    }


def summarize(directory: Path) -> dict[str, Any]:
    files = sorted(p for p in directory.rglob("*") if p.name.endswith((".pt.trace.json", ".pt.trace.json.gz")))
    traces = [s for s in map(summarize_file, files) if s]
    return {
        "classes": dict(CLASSES), "gap_us": GAP_US, "traces": traces,
        "note": "busy = some kernel running on the GPU (any stream); kernel_time_pct shares sum kernel durations, "
                "so overlapping streams can count twice. NCCL and DeepEP kernels spin while they wait for their "
                "peer, so communication time includes waiting: a PP stage waiting for the one before it, or fast EP "
                "ranks waiting for a slow one, shows as communication, not idle. Files of one rank are its windows "
                "in time order.",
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
