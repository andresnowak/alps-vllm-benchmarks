#!/usr/bin/env -S uv run --no-project --python 3.12 --with numpy -- python
"""Summarize Nsight Systems reports with GPU hardware metrics: achieved bandwidth and utilisation.

A run with the nsys and nsys-gpu-metrics layers leaves one report per node
($PROFILE_ROOT/run-<job>/<role>-node<N>/nsys/server.nsys-rep): every kernel, and GPU counters sampled
about every millisecond (DRAM read and write, SM and tensor-core activity, NVLink, C2C and PCIe
traffic, clocks), as % of peak. This script exports each report to SQLite next to it (kept: the
analysis agent queries the full data from it) and writes nsys-summary.json in the run folder.

Per GPU it gives the window, kernel busy time, the mean and max of each metric (bandwidths also in
GB/s, from the GPU's peak memory bandwidth), and per kernel class (trace_summary.CLASSES) its share
of kernel time and its achieved DRAM bandwidth and SM / tensor-core activity. Kernels last
microseconds and a sample covers about 1 ms, so a sample mixes classes. Two estimates per class:
- `weighted`: each sample's value weighted by the class's share of that sample's time; simple,
  blurred toward the classes that run next to it.
- `fit`: least squares, sample value = sum over classes (and idle) of share x the class's level. It
  separates classes when their mix changes from sample to sample; `fit_r2` says how well the model
  explains the samples (near 1: trust the split; low: use `weighted`).

usage: nsys_summary.py DIR [--output FILE]   (DIR: a run's profile folder, searched recursively)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from trace_summary import CLASSES, kernel_class

# The metrics summarized, by name prefix in TARGET_INFO_GPU_METRICS; all are % of peak except clocks.
METRICS = {
    "dram_read_pct": "DRAM Read Bandwidth", "dram_write_pct": "DRAM Write Bandwidth",
    "gr_active_pct": "GR Active", "sm_active_pct": "SMs Active", "sm_issue_pct": "SM Issue",
    "tensor_active_pct": "Tensor Active", "gpc_clock_mhz": "GPC Clock Frequency",
    "nvlink_rx_pct": "NVLink RX Responses User Data", "nvlink_tx_pct": "NVLink TX Responses User Data",
    "c2c_rx_pct": "CTC RX Throughput User Data", "c2c_tx_pct": "CTC TX Throughput User Data",
    "pcie_rx_pct": "PCIe RX Throughput", "pcie_tx_pct": "PCIe TX Throughput",
}
# The metrics attributed to kernel classes.
PER_CLASS = ("dram_read_pct", "dram_write_pct", "sm_active_pct", "sm_issue_pct", "tensor_active_pct")
LABELS = [label for label, _ in CLASSES] + ["other"]
TOP = 15
# Below this sample-to-sample variation of the class mix, the per-class split is reported as
# unresolved. Chonk EP4 decode sampled at 1 kHz gives 0.29: each 1 ms sample holds several whole
# layers, and every class gets the same weighted bandwidth. Samples shorter than most kernels
# approach one class each (variation well above 1).
MIN_MIX_VARIATION = 0.5
GPU_BITS = 0xFF  # the low byte of a GPU_METRICS typeId is the GPU's pwGpuId


def export(report: Path) -> Path:
    database = report.with_suffix(".sqlite")
    if database.is_file() and database.stat().st_mtime >= report.stat().st_mtime:
        return database
    if not shutil.which("nsys"):
        raise RuntimeError(f"nsys is not on PATH: cannot export {report}")
    subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(database), str(report)],
                   check=True, capture_output=True, text=True)
    return database


def metric_ids(db: sqlite3.Connection) -> dict[str, int]:
    names = dict(db.execute("select distinct metricName, metricId from TARGET_INFO_GPU_METRICS").fetchall())
    found = {}
    for key, prefix in METRICS.items():
        match = next((mid for name, mid in names.items() if name.startswith(prefix)), None)
        if match is not None:
            found[key] = match
    return found


# Each GPU's samples: timestamps (ns) and one column per metric, rows sorted by time.
def samples(db: sqlite3.Connection, ids: dict[str, int]) -> dict[int, tuple[np.ndarray, dict[str, np.ndarray]]]:
    keys = {mid: key for key, mid in ids.items()}
    rows = db.execute(f"select typeId & {GPU_BITS}, timestamp, metricId, value from GPU_METRICS "
                      f"where metricId in ({','.join(map(str, keys))}) order by 1, 2").fetchall()
    by_gpu: dict[int, dict[int, dict[str, float]]] = {}
    for gpu, stamp, mid, value in rows:
        by_gpu.setdefault(gpu, {}).setdefault(stamp, {})[keys[mid]] = value
    result = {}
    for gpu, stamps in by_gpu.items():
        times = np.array(sorted(stamps), dtype=np.int64)
        result[gpu] = (times, {key: np.array([stamps[t].get(key, np.nan) for t in times], dtype=float) for key in ids})
    return result


# Each class's kernel time inside each sample interval (t[i-1], t[i]]: a sample's value covers the
# interval that ends at its timestamp. Returns (bins x classes) time in ns.
def class_time(starts: np.ndarray, ends: np.ndarray, classes: np.ndarray, times: np.ndarray) -> np.ndarray:
    shares = np.zeros((len(times), len(LABELS)))
    first = np.searchsorted(times, starts, side="left")
    last = np.searchsorted(times, ends, side="left")
    inside = (first == last) & (first < len(times)) & (first > 0)
    np.add.at(shares, (first[inside], classes[inside]), (ends - starts)[inside])
    for index in np.flatnonzero(~inside):  # kernels across sample boundaries, or outside the samples
        for b in range(max(first[index], 1), min(last[index], len(times) - 1) + 1):
            overlap = min(ends[index], times[b]) - max(starts[index], times[b - 1])
            if overlap > 0:
                shares[b, classes[index]] += overlap
    return shares


def attribute(shares: np.ndarray, values: np.ndarray) -> tuple[dict[str, float | None], dict[str, float | None], float | None]:
    keep = ~np.isnan(values)
    shares, values = shares[keep], values[keep]
    idle = np.clip(1.0 - shares.sum(axis=1), 0.0, None)
    weighted = {label: (float((shares[:, c] * values).sum() / shares[:, c].sum()) if shares[:, c].sum() > 0 else None)
                for c, label in enumerate(LABELS)}
    used = [c for c in range(len(LABELS)) if shares[:, c].sum() > 0]
    design = np.column_stack([shares[:, used], idle])
    if len(values) <= design.shape[1]:
        return weighted, dict.fromkeys(LABELS), None
    level, *_ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ level
    total = ((values - values.mean()) ** 2).sum()
    fit = dict.fromkeys(LABELS)
    for position, c in enumerate(used):
        fit[LABELS[c]] = float(np.clip(level[position], 0.0, 100.0))
    return weighted, fit, (float(1 - (residual ** 2).sum() / total) if total > 0 else None)


def spread(values: np.ndarray) -> dict[str, float] | None:
    values = values[~np.isnan(values)]
    return {"mean": round(float(values.mean()), 2), "max": round(float(values.max()), 2)} if len(values) else None


def summarize_report(report: Path) -> list[dict[str, Any]]:
    database = export(report)
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        return []
    gpus = dict(db.execute("select pwGpuId, id from TARGET_INFO_GPU").fetchall()) if "TARGET_INFO_GPU" in tables else {}
    peak = dict(db.execute("select id, memoryBandwidth from TARGET_INFO_GPU").fetchall()) if "TARGET_INFO_GPU" in tables else {}
    names = dict(db.execute("select id, value from StringIds").fetchall())
    ids = metric_ids(db) if {"GPU_METRICS", "TARGET_INFO_GPU_METRICS"} <= tables else {}
    metrics = samples(db, ids) if ids else {}
    rows = db.execute("select deviceId, start, [end], demangledName from CUPTI_ACTIVITY_KIND_KERNEL order by deviceId, start").fetchall()
    label_of = {name_id: LABELS.index(kernel_class(names.get(name_id, ""))) for name_id in {r[3] for r in rows}}
    role = report.parent.parent.name
    results = []
    for device in sorted({r[0] for r in rows}):
        mine = [r for r in rows if r[0] == device]
        starts = np.array([r[1] for r in mine], dtype=np.int64)
        ends = np.array([r[2] for r in mine], dtype=np.int64)
        classes = np.array([label_of[r[3]] for r in mine], dtype=np.int64)
        span = int(ends.max() - starts.min())
        order = np.argsort(starts)
        busy, end = 0, None
        for s, e in zip(starts[order], ends[order], strict=True):  # union of kernel intervals
            if end is None or s > end:
                busy, end = busy + int(e - s), int(e)
            elif e > end:
                busy, end = busy + int(e - end), int(e)
        by_class = Counter()
        by_name = Counter()
        for r, c in zip(mine, classes, strict=True):
            by_class[LABELS[c]] += r[2] - r[1]
            by_name[names.get(r[3], "?")[:120]] += r[2] - r[1]
        total = sum(by_class.values())
        entry: dict[str, Any] = {
            "report": str(database), "role": role, "gpu": device, "window_s": round(span / 1e9, 3), "kernels": len(mine),
            "busy_pct": round(100 * busy / span, 1) if span else None,
            "kernel_time_pct": {label: round(100 * t / total, 1) for label, t in by_class.most_common()},
            "top_kernels": [{"name": n, "class": kernel_class(n), "pct": round(100 * t / total, 1)} for n, t in by_name.most_common(TOP)],
        }
        gpu_metrics = next((m for pw, m in metrics.items() if gpus.get(pw, pw) == device), None)
        if gpu_metrics is not None:
            times, values = gpu_metrics
            window = (times >= starts.min()) & (times <= ends.max())
            times, values = times[window], {k: v[window] for k, v in values.items()}
            bandwidth = peak.get(device)
            entry["samples"] = len(times)
            entry["metrics"] = {key: spread(column) for key, column in values.items()}
            if bandwidth:
                entry["peak_dram_GBps"] = round(bandwidth / 1e9)
                for key in ("dram_read_pct", "dram_write_pct"):
                    if entry["metrics"].get(key):
                        entry["metrics"][key.replace("_pct", "_GBps")] = {
                            s: round(v * bandwidth / 1e11) for s, v in entry["metrics"][key].items()}
            if len(times) > 2:
                shares = class_time(starts, ends, classes, times)[1:] / np.diff(times)[:, None]
                # How much the class mix changes from sample to sample (time-weighted coefficient of
                # variation of the class shares). Near 0, every sample holds the same mix: no split.
                mean = shares.mean(axis=0)
                variation = float((shares.std(axis=0) * mean).sum() / (mean ** 2).sum()) if mean.any() else 0.0
                resolved = variation >= MIN_MIX_VARIATION
                entry["class_split"] = {
                    "sample_us": round(float(np.median(np.diff(times))) / 1e3, 1), "mix_variation": round(variation, 3),
                    "resolved": resolved,
                    **({} if resolved else {"note": "every sample holds about the same mix of kernel classes, so the "
                                                    "per-class values below cannot be told apart; sample faster "
                                                    "(nsys-gpu-metrics --gpu-metrics-frequency) to split them"}),
                }
                per_class: dict[str, dict[str, Any]] = {label: {} for label in LABELS if by_class[label]}
                for key in PER_CLASS:
                    if key not in values:
                        continue
                    weighted, fit, r2 = attribute(shares, values[key][1:])
                    for label, row in per_class.items():
                        row[key] = {"weighted": None if weighted[label] is None else round(weighted[label], 1),
                                    "fit": None if fit[label] is None else round(fit[label], 1)}
                    entry.setdefault("fit_r2", {})[key] = None if r2 is None else round(r2, 3)
                if bandwidth:
                    for label, row in per_class.items():
                        for key in ("dram_read_pct", "dram_write_pct"):
                            if key in row:
                                row[key.replace("_pct", "_GBps")] = {
                                    s: None if v is None else round(v * bandwidth / 1e11) for s, v in row[key].items()}
                entry["classes"] = per_class
        results.append(entry)
    return results


def summarize(directory: Path) -> dict[str, Any]:
    reports = sorted(directory.rglob("*.nsys-rep"))
    gpus, errors = [], []
    for report in reports:
        try:
            gpus.extend(summarize_report(report))
        except (OSError, RuntimeError, sqlite3.Error, subprocess.CalledProcessError) as error:
            errors.append(f"{report}: {error!r}"[:400])
    return {
        "gpus": gpus, "errors": errors, "classes": dict(CLASSES),
        "note": "Raw data: each report's .sqlite next to it (tables CUPTI_ACTIVITY_KIND_KERNEL, GPU_METRICS with "
                "TARGET_INFO_GPU_METRICS for metric names and TARGET_INFO_GPU for the GPUs; a metric's typeId & 0xFF "
                "is the GPU's pwGpuId; names in StringIds). Metrics are % of peak, sampled about every ms; a sample "
                "covers the interval that ends at its timestamp. Per class: `weighted` blurs toward neighbouring "
                "classes; `fit` is a least-squares split, trustworthy when fit_r2 is high. GB/s use the GPU's peak "
                "memory bandwidth (TARGET_INFO_GPU.memoryBandwidth).",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(summarize(args.directory), indent=1)
    if args.output:
        args.output.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
