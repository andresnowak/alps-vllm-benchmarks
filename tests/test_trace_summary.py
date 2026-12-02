from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import trace_summary


def kernel(name: str, ts: float, dur: float, tid: int = 7) -> dict:
    return {"cat": "kernel", "ph": "X", "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": tid}


class TraceSummaryTests(unittest.TestCase):
    def test_busy_time_classes_and_gaps(self) -> None:
        events = [kernel("fused_moe_kernel", 0, 400), kernel("ncclDevKernel_SendRecv", 200, 400, tid=9),
                  kernel("flash_fwd_kernel", 3000, 100), kernel("nvjet_sm90_tst", 3100, 100),
                  {"cat": "cuda_runtime", "ph": "X", "name": "cudaLaunchKernel", "ts": 0, "dur": 5}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "w" / "dp0_pp1_tp0_dcp0_ep0_rank1.123.pt.trace.json.gz"
            path.parent.mkdir()
            with gzip.open(path, "wt") as stream:
                json.dump({"traceEvents": events}, stream)
            summary = trace_summary.summarize(Path(directory))
        trace = summary["traces"][0]
        self.assertEqual(trace["rank"], "dp0_pp1_tp0_dcp0_ep0_rank1")
        self.assertEqual((trace["span_ms"], trace["busy_ms"]), (3.2, 0.8))
        self.assertEqual(trace["idle_gaps"], {"count": 1, "total_ms": 2.4, "max_ms": 2.4})
        self.assertEqual(trace["kernel_time_pct"], {"moe": 40.0, "communication": 40.0, "attention": 10.0, "gemm": 10.0})

    def test_kernel_classes(self) -> None:
        cases = {"chunk_kda_fwd_kernel_h": "linear_attention", "deep_gemm::fp8_gemm_kernel": "gemm",
                 "void at::native::sbtopk::gatherTopK": "quant_routing", "_sssglu_and_mul_kernel": "other",
                 "deep_ep::internode::dispatch": "communication"}
        for name, label in cases.items():
            self.assertEqual(trace_summary.kernel_class(name), label, name)


if __name__ == "__main__":
    unittest.main()
