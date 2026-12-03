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


def kernel(name: str, ts: float, dur: float, tid: int = 7, graph: int = 0, correlation: int = 0) -> dict:
    return {"cat": "kernel", "ph": "X", "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": tid,
            "args": {"graph id": graph, "correlation": correlation}}


def copy(name: str, ts: float, dur: float) -> dict:
    return {"cat": "gpu_memcpy", "ph": "X", "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": 7}


def write(directory: str, events: list[dict]) -> Path:
    path = Path(directory) / "w" / "dp0_pp1_tp0_dcp0_ep0_rank1.123.pt.trace.json.gz"
    path.parent.mkdir()
    with gzip.open(path, "wt") as stream:
        json.dump({"traceEvents": events}, stream)
    return path


class TraceSummaryTests(unittest.TestCase):
    def test_busy_time_classes_and_gaps(self) -> None:
        events = [kernel("fused_moe_kernel", 0, 400), kernel("ncclDevKernel_SendRecv", 200, 400, tid=9),
                  kernel("flash_fwd_kernel", 3000, 100), kernel("nvjet_sm90_tst", 3100, 100),
                  {"cat": "cuda_runtime", "ph": "X", "name": "cudaLaunchKernel", "ts": 0, "dur": 5}]
        with tempfile.TemporaryDirectory() as directory:
            write(directory, events)
            summary = trace_summary.summarize(Path(directory))
        trace = summary["traces"][0]
        self.assertEqual(trace["rank"], "dp0_pp1_tp0_dcp0_ep0_rank1")
        self.assertEqual((trace["span_ms"], trace["busy_ms"]), (3.2, 0.8))
        gaps = trace["idle_gaps"]
        self.assertEqual((gaps["count"], gaps["total_ms"], gaps["max_ms"]), (1, 2.4, 2.4))
        self.assertEqual(gaps["histogram"][">1000us"], {"count": 1, "ms": 2.4})
        self.assertEqual(gaps["by_kind"], {"window_start": {"count": 1, "ms": 2.4}})  # before any forward pass
        self.assertEqual(trace["kernel_time_pct"], {"moe": 40.0, "communication": 40.0, "attention": 10.0, "gemm": 10.0})

    def test_gaps_are_told_apart_by_where_they_fall_in_the_step(self) -> None:
        events = [
            kernel("nvjet_sm90_tst", 0, 100, graph=5, correlation=1),          # step 1's forward pass (graph)
            copy("Memcpy DtoH (Device -> Pinned)", 100, 10),                   # its sampled tokens: step 1 ends
            kernel("_prepare_pos_seq_lens_kernel", 160, 10),                   # 50 us later: input prep (CPU)
            copy("Memcpy HtoD (Pinned -> Device)", 200, 10),                   # 30 us later
            kernel("nvjet_sm90_tst", 230, 70, graph=5, correlation=2),         # 20 us later: step 2's forward
            kernel("fused_moe_kernel", 340, 60, graph=5, correlation=2),       # 40 us later: inside the step
            kernel("ncclDevKernel_AllGather_RING_LL", 425, 25, graph=5, correlation=2),   # 25 us: before a collective
            kernel("ncclDevKernel_SendRecv", 480, 20, graph=5, correlation=2),            # 30 us: before a PP transfer
            kernel("nvjet_sm90_tst", 60_500, 100, graph=5, correlation=3),     # 60 ms: the server had no work
            copy("Memcpy DtoH (Device -> Pinned)", 60_600, 10),                # step 3 ends: the window's last step
            kernel("ncclDevKernel_SendRecv", 900_000, 20),                     # the profiler stops at the next op
        ]
        with tempfile.TemporaryDirectory() as directory:
            trace = trace_summary.summarize_file(write(directory, events))
        gaps = trace["idle_gaps"]
        self.assertEqual({kind: row["count"] for kind, row in gaps["by_kind"].items()},
                         {"between_steps": 3, "inside_step": 1, "before_collective": 1, "before_pp_transfer": 1,
                          "server_idle": 1, "window_end": 1})
        self.assertEqual(gaps["steps"], 2)  # two device-to-host copies, each after model work: two step ends
        self.assertEqual([g["kind"] for g in gaps["longest"][:2]], ["window_end", "server_idle"])
        self.assertEqual(gaps["longest"][2], {"us": 50.0, "kind": "between_steps", "step": 1,
                                              "after": "Memcpy DtoH (Device -> Pinned)", "before": "_prepare_pos_seq_lens_kernel"})
        self.assertEqual(gaps["histogram"]["20-100us"]["count"], 6)
        self.assertIn("copy", trace["kernel_time_pct"])  # copies count as busy

    def test_vllm_step_labels_give_the_steps_and_a_row_each(self) -> None:
        def label(name: str, ts: float, dur: float, tid: int, external: int | None) -> dict:
            return {"cat": "gpu_user_annotation", "ph": "X", "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": tid,
                    "args": {} if external is None else {"External id": external}}
        decode = "execute_64_context_0(sq0sk0sqsq0sqsk0)_generation_64(sq64sk70000sqsq64sqsk70000)"
        mixed = "execute_4064_context_2(sq4000sk4100sqsq8000000sqsk8100000)_generation_64(sq64sk70064sqsq64sqsk70064)"
        events = [
            label(decode, 0, 300, 7, 11), label(decode, 100, 250, 9, 11),       # one step on two streams
            kernel("nvjet_sm90_tst", 0, 200, graph=5, correlation=1),
            kernel("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", 100, 100, tid=9, graph=5, correlation=1),
            kernel("nvjet_sm90_tst", 250, 50, graph=5, correlation=1),
            copy("Memcpy DtoH (Device -> Pinned)", 320, 10),                      # sampling, outside the label
            label(mixed, 400, 1000, 7, None),                                    # an older trace: no External id
            kernel("flash_fwd_kernel", 400, 400), kernel("fused_moe_kernel", 900, 500),
            {"cat": "gpu_user_annotation", "ph": "X", "name": "ProfilerStep#3", "ts": 0, "dur": 2000, "pid": 0, "tid": 7},
        ]
        with tempfile.TemporaryDirectory() as directory:
            write(directory, events)
            sink: list[dict] = []
            summary = trace_summary.summarize(Path(directory), [], sink)
        trace = summary["traces"][0]
        self.assertEqual(trace["idle_gaps"]["steps_from"], trace_summary.LABELS_FROM)
        self.assertEqual(trace["idle_gaps"]["steps"], 2)
        self.assertEqual(trace["steps"]["decode"], {"steps": 1, "mean_ms": 0.35, "mean_busy_ms": 0.26, "mean_tokens": 64.0})
        first, second = sink
        self.assertEqual({k: first[k] for k in ("kind", "gen_reqs", "gen_kv", "ctx_reqs", "start_us", "ms", "busy_ms", "comm_ms")},
                         {"kind": "decode", "gen_reqs": 64, "gen_kv": 70000, "ctx_reqs": 0, "start_us": 0, "ms": 0.35,
                          "busy_ms": 0.26, "comm_ms": 0.1})  # the sampling copy at 320 us is inside
        self.assertEqual((second["kind"], second["ctx_tokens"], second["ctx_qk"], second["busy_ms"]), ("mixed", 4000, 8100000, 0.9))
        self.assertEqual(first["rank"], "dp0_pp1_tp0_dcp0_ep0_rank1")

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
                 "deep_ep::internode::dispatch": "communication", "void deep_ep::intranode::combine<bf16>": "communication",
                 "_combine_sampled_and_draft_tokens_kernel": "other",  # vLLM input prep, not DeepEP's combine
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
