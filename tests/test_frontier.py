from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import frontier


def run(run_id: str, points: dict[str, tuple[float, float]], nodes: int = 1, profile: str = "chonk",
        suite: str = "s1", ttft: float = 300.0) -> dict:
    """points: name -> (mean TPOT ms, output tok/s of the deployment); all 1024 in, 128 out."""
    return {
        "run_id": run_id, "status": "complete", "scenario": {"model_profile": profile},
        "suite": {"sha256": suite, "path": "benchmarks/x.tsv"}, "topology": {"nodes": nodes, "gpus_per_node": 4},
        "points": [{"name": name, "dataset": "random", "input_len": 1024, "output_len": 128,
                    "aggregate": {"mean_tpot_ms": {"mean": tpot}, "p99_tpot_ms": {"mean": tpot * 1.2},
                                  "mean_ttft_ms": {"mean": ttft}, "output_throughput": {"mean": out}}}
                   for name, (tpot, out) in points.items()],
    }


BASE = run("base", {"c1": (10.0, 100.0), "c16": (20.0, 1600.0), "c64": (40.0, 4000.0)})


class FrontierTests(unittest.TestCase):
    def test_a_better_point_at_the_same_user_speed_moves_the_frontier(self) -> None:
        new = run("new", {"c16": (20.0, 2000.0)})
        result = frontier.position("new", [BASE, new])
        self.assertEqual(result["verdict"], "moved the frontier")
        self.assertEqual(result["points"][0]["gain"], 0.25)
        self.assertEqual(result["points"][0]["against"], "base:c16")

    def test_more_gpus_for_the_same_throughput_is_dominated(self) -> None:
        bigger = run("big", {"c16": (20.0, 1600.0), "c64": (40.0, 4000.0)}, nodes=2)
        self.assertEqual(frontier.position("big", [BASE, bigger])["verdict"], "dominated")

    def test_a_small_change_is_within_noise(self) -> None:
        close = run("close", {"c16": (20.0, 1620.0)})
        self.assertEqual(frontier.position("close", [BASE, close])["verdict"], "within noise")

    def test_points_outside_the_targets_do_not_count(self) -> None:
        slow = run("slow", {"c16": (60.0, 9000.0)})
        self.assertEqual(frontier.position("slow", [BASE, slow])["verdict"], "no point within the targets")
        late = run("late", {"c16": (20.0, 9000.0)}, ttft=1500.0)
        self.assertEqual(frontier.position("late", [BASE, late])["verdict"], "no point within the targets")

    def test_workloads_are_kept_apart(self) -> None:
        other_suite = run("spread", {"c16": (20.0, 100.0)}, suite="s2")
        self.assertEqual(frontier.position("spread", [BASE, other_suite])["verdict"], "first run of this workload")
        fp8 = run("fp8", {"c16": (20.0, 100.0)}, profile="chonk-fp8")
        self.assertEqual(frontier.position("fp8", [BASE, fp8])["verdict"], "dominated")

    def test_the_frontier_keeps_only_undominated_points(self) -> None:
        worse = run("worse", {"c32": (30.0, 1000.0)})
        front = frontier.position("worse", [BASE, worse])["frontier"]["/random/1024/128"]
        self.assertEqual([p["point"] for p in front], ["base:c1", "base:c16", "base:c64"])


if __name__ == "__main__":
    unittest.main()
