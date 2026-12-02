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

    def test_ranks_are_compared_per_window_and_stages_apart(self) -> None:
        def trace(role: str, rank: str, stamp: int, compute: float, comm: float, moe: float) -> dict:
            return {"file": f"/p/{role}-node0/torch/{rank}.{stamp}.pt.trace.json", "rank": rank,
                    "compute_ms": compute, "communication_ms": comm, "moe_ms": moe}
        ep = [trace("decode", f"dp{i}_pp0_tp0_ep{i}_rank0", 1, c, 12 - c, c / 2) for i, c in enumerate((8, 8, 10, 6))]
        pp = [trace("prefill", f"dp0_pp{i}_tp0_ep0_rank{i}", 1, c, 1, 0) for i, c in enumerate((10, 14))]
        decode, prefill = trace_summary.compare_ranks(ep + pp)
        self.assertEqual(decode["compute"], {"max_over_mean": 1.25, "slowest": "dp2_pp0_tp0_ep2_rank0"})
        self.assertEqual(decode["waiting_share"]["dp3_pp0_tp0_ep3_rank0"], 0.5)
        self.assertEqual((prefill["slowest_stage"], prefill["stage_compute_ms"]), ("1", {"0": 10.0, "1": 14.0}))
        self.assertNotIn("compute", prefill)

    def test_kernel_classes(self) -> None:
        cases = {"chunk_kda_fwd_kernel_h": "linear_attention", "deep_gemm::fp8_gemm_kernel": "gemm",
                 "void at::native::sbtopk::gatherTopK": "quant_routing", "_sssglu_and_mul_kernel": "other",
                 "deep_ep::internode::dispatch": "communication",
                 # DeepGEMM's grouped GEMMs are the MoE experts; its normal ones are dense (job 5515556).
                 "void deep_gemm::sm90_fp8_gemm_1d2d_impl<(cute::UMMA::Major)0, 0u, 3840u, 1792u, 132u, "
                 "(deep_gemm::GemmType)1, cutlass::bfloat16_t>": "moe",
                 "void deep_gemm::sm90_fp8_gemm_1d2d_impl<(cute::UMMA::Major)0, 0u, 1792u, 1920u, 132u, "
                 "(deep_gemm::GemmType)2, cutlass::bfloat16_t>": "moe",
                 "void deep_gemm::sm90_fp8_gemm_1d2d_impl<(cute::UMMA::Major)0, 0u, 3840u, 3584u, 132u, "
                 "(deep_gemm::GemmType)0, cutlass::bfloat16_t>": "gemm"}
        for name, label in cases.items():
            self.assertEqual(trace_summary.kernel_class(name), label, name)


if __name__ == "__main__":
    unittest.main()
