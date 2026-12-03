from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import nsys_summary
import numpy as np

BANDWIDTH = 4_000_000_000_000  # B/s
READ, TENSOR = 18, 5  # metric ids, as nsys numbers them on GH200


# A report with two kernel classes on GPU 0: a GEMM reading DRAM at 80% and a quant kernel at 20%,
# alternating per 1 ms sample when `alternate`, or both inside every sample otherwise.
def report(folder: Path, alternate: bool) -> Path:
    path = folder / "decode-node0" / "nsys" / "server.sqlite"
    path.parent.mkdir(parents=True)
    db = sqlite3.connect(path)
    db.executescript("""
        create table StringIds (id integer, value text);
        create table TARGET_INFO_GPU (id integer, pwGpuId integer, memoryBandwidth integer);
        create table TARGET_INFO_GPU_METRICS (typeId integer, metricId integer, metricName text);
        create table GPU_METRICS (typeId integer, timestamp integer, metricId integer, value real);
        create table CUPTI_ACTIVITY_KIND_KERNEL (deviceId integer, start integer, [end] integer, demangledName integer);
    """)
    db.executemany("insert into StringIds values (?, ?)", [(1, "nvjet_sm90_gemm"), (2, "per_token_group_quant_8bit")])
    db.execute("insert into TARGET_INFO_GPU values (0, 0, ?)", (BANDWIDTH,))
    type_id = 0x1000100000000  # low byte 0: GPU 0
    db.executemany("insert into TARGET_INFO_GPU_METRICS values (?, ?, ?)",
                   [(type_id, READ, "DRAM Read Bandwidth [Throughput %]"), (type_id, TENSOR, "Tensor Active [Throughput %]")])
    ms, kernels, metrics = 1_000_000, [], []
    rng = np.random.default_rng(0)
    for i in range(200):
        start = i * ms
        gemm_share = (1.0 if i % 2 else 0.0) if alternate else 0.5
        if gemm_share:
            kernels.append((0, start, start + int(gemm_share * ms) - 1, 1))
        if gemm_share < 1:
            kernels.append((0, start + int(gemm_share * ms), start + ms - 1, 2))
        read = 80 * gemm_share + 20 * (1 - gemm_share) + rng.normal(0, 0.5)
        metrics += [(type_id, start + ms, READ, read), (type_id, start + ms, TENSOR, 30 * gemm_share)]
    db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?, ?)", kernels)
    db.executemany("insert into GPU_METRICS values (?, ?, ?, ?)", metrics)
    db.commit()
    rep = path.with_suffix(".nsys-rep")
    rep.touch()
    os.utime(rep, (0, 0))  # older than its export, so no nsys is needed
    return rep


class NsysSummaryTests(unittest.TestCase):
    def test_alternating_classes_are_split_by_their_bandwidth(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            gpu = nsys_summary.summarize_report(report(Path(folder), alternate=True))[0]
        self.assertTrue(gpu["class_split"]["resolved"])
        gemm, quant = gpu["classes"]["gemm"], gpu["classes"]["quant_routing"]
        self.assertAlmostEqual(gemm["dram_read_pct"]["fit"], 80, delta=2)
        self.assertAlmostEqual(quant["dram_read_pct"]["fit"], 20, delta=2)
        self.assertAlmostEqual(gemm["dram_read_GBps"]["fit"], 3200, delta=80)
        self.assertGreater(gpu["fit_r2"]["dram_read_pct"], 0.95)
        self.assertEqual(gpu["metrics"]["dram_read_GBps"]["mean"], round(gpu["metrics"]["dram_read_pct"]["mean"] * 40))

    def test_an_unchanging_mix_is_reported_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            gpu = nsys_summary.summarize_report(report(Path(folder), alternate=False))[0]
        self.assertFalse(gpu["class_split"]["resolved"])
        self.assertIn("sample faster", gpu["class_split"]["note"])

    def test_a_report_without_nsys_or_export_is_an_error_not_a_crash(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            rep = Path(folder) / "decode-node0" / "nsys" / "server.nsys-rep"
            rep.parent.mkdir(parents=True)
            rep.touch()
            result = nsys_summary.summarize(Path(folder))
        self.assertEqual(result["gpus"], [])
        self.assertIn("nsys is not on PATH", result["errors"][0])


if __name__ == "__main__":
    unittest.main()
