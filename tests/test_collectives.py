from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import collectives


def rank(name: str, node: int, comm: list[tuple[str, float, float]], compute: tuple[list[float], list[float]] = ([], []),
         role: str = "single") -> dict:
    return {"rank": name, "file": f"/p/{role}-node{node}/torch/{name}.1.pt.trace.json", "_comm": comm,
            "_compute": compute, "span_ms": 10.0}


class CollectiveTests(unittest.TestCase):
    def test_wait_is_spinning_for_the_last_rank_and_transfer_the_rest(self) -> None:
        # Three DP ranks, one all-gather each 1 ms: starts 0 / 10 / 30 us, all end at 50 us. Rank 0 also
        # has a kernel the others cut off (outside their window).
        def gathers(start: float) -> list[tuple[str, float, float]]:
            return [("AllGather", i * 1000 + start, i * 1000 + 50) for i in range(5)]
        ranks = [rank("dp0_pp0_tp0_ep0_rank0", 0, [("AllGather", -1000, -950), *gathers(0)], compute=([0.0], [20.0])),
                 rank("dp1_pp0_tp0_ep1_rank0", 0, gathers(10)), rank("dp2_pp0_tp0_ep2_rank0", 0, gathers(30))]
        raw: list[dict] = []
        found, clock, _ = collectives.group_collectives(ranks, raw, {"window": 0})
        gather = found["dp-tp0-pp0"]["AllGather"]
        self.assertEqual((gather["instances"], gather["unmatched"]), (5, 1))
        self.assertEqual(gather["wait_ms"], {"dp0_pp0_tp0_ep0_rank0": 0.15, "dp1_pp0_tp0_ep1_rank0": 0.1,
                                             "dp2_pp0_tp0_ep2_rank0": 0.0})
        self.assertEqual(gather["transfer_ms"], 0.1)  # 20 us x 5
        self.assertEqual(gather["last"], {"dp2_pp0_tp0_ep2_rank0": 5})
        self.assertEqual(gather["overlapped_share"], 0.08)  # 20 us of compute in 250 us of waiting (all ranks)
        self.assertIsNone(clock)  # one node
        self.assertEqual(len(raw), 5)

    def test_a_broadcast_spans_nodes_and_sets_the_clock(self) -> None:
        # Two nodes; node 1's clock runs 500 us ahead. Broadcasts end together in real time.
        def casts(ahead: float, start: float) -> list[tuple[str, float, float]]:
            return [("Broadcast", i * 100_000 + start + ahead, i * 100_000 + 1000 + ahead) for i in range(6)]
        ranks = [rank("dp0_pp0_tp0_ep0_rank0", 0, casts(0, 0)), rank("dp0_pp1_tp0_ep0_rank1", 1, casts(500, 990))]
        found, clock, source = collectives.group_collectives(ranks, [], {"window": 0})
        cast = found["all"]["Broadcast"]
        self.assertEqual(cast["instances"], 6)
        self.assertEqual(clock, {"single-node0": 0.0, "single-node1": -500.0})
        self.assertEqual(source, "Broadcast (all)")
        self.assertEqual(cast["wait_ms"]["dp0_pp0_tp0_ep0_rank0"], 5.94)  # 990 us x 6: waiting for the root

    def test_pipeline_transfers_pair_by_the_network_latency(self) -> None:
        # Stage 0 sends (start 100, end 300); stage 1's receive starts at 50 and ends 160 us after the
        # send, as the data crosses the network. Stage 1 also sends on to a stage that is not here.
        sends = [("SendRecv", i * 10_000 + 100, i * 10_000 + 300) for i in range(8)]
        receives = [("SendRecv", i * 10_000 + 50, i * 10_000 + 460) for i in range(8)]
        onward = [("SendRecv", i * 10_000 + 5000, i * 10_000 + 5200) for i in range(8)]
        ranks = [rank("dp0_pp0_tp0_ep0_rank0", 0, sends), rank("dp0_pp1_tp0_ep0_rank1", 1, receives + onward)]
        found = collectives.pipeline(ranks, [], {"window": 0}, {"single-node0": 0.0, "single-node1": 0.0}, "Broadcast")
        pair = found["pp0->pp1"]
        self.assertEqual((pair["pairs"], pair["latency_us"]), (8, 160.0))
        self.assertEqual(pair["receiver_wait_ms"], 0.4)  # 50 us x 8: stage 1 waited for stage 0
        self.assertEqual(pair["sender_wait_ms"], 0.0)
        self.assertEqual(pair["transfer_ms"], 2.88)  # (460 - 100) x 8
        self.assertEqual(found["clock"]["from"], "Broadcast")

    def test_operations_and_layouts_from_names(self) -> None:
        self.assertEqual(collectives.operation("ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL"), "ReduceScatter")
        self.assertEqual(collectives.operation("ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)"), "SendRecv")
        self.assertEqual(collectives.operation("void deep_ep::intranode::combine<bf16>"), "deepep_combine")
        self.assertEqual(collectives.layout("dp1_pp3_tp2_dcp0_ep1_rank14"), (1, 3, 2))


if __name__ == "__main__":
    unittest.main()
