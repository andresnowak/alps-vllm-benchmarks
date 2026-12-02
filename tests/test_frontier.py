from __future__ import annotations

import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import frontier
import loop_config


def run(run_id: str, points: dict[str, tuple[float, float]], nodes: int = 1, profile: str = "chonk",
        suite: str = "benchmarks/x.tsv", ttft: float = 300.0, output_len: int = 128) -> dict:
    """points: name -> (mean TPOT ms, output tok/s of the deployment); all 1024 in."""
    return {
        "run_id": run_id, "status": "complete", "scenario": {"model_profile": profile},
        "suite": {"sha256": suite, "path": suite}, "topology": {"nodes": nodes, "gpus_per_node": 4},
        "points": [{"name": name, "dataset": "random", "input_len": 1024, "output_len": output_len, "concurrency": 8,
                    "aggregate": {"mean_tpot_ms": {"mean": tpot}, "p99_tpot_ms": {"mean": tpot * 1.2},
                                  "mean_ttft_ms": {"mean": ttft}, "output_throughput": {"mean": out}}}
                   for name, (tpot, out) in points.items()],
    }


# Per user 100 / 50 / 25 tok/s; per GPU 25 / 400 / 1000 tok/s.
BASE = run("base", {"c1": (10.0, 100.0), "c16": (20.0, 1600.0), "c64": (40.0, 4000.0)})
SHAPE = "serve/random/1024/128/closed"


class FrontierTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = unittest.mock.patch.object(loop_config, "PATH", Path("/nonexistent/config.json"))
        patcher.start()
        self.addCleanup(patcher.stop)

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

    def test_a_new_top_speed_must_be_clearly_faster(self) -> None:
        barely = run("barely", {"c1": (9.8, 80.0)})   # 2% faster than base:c1, less per GPU
        self.assertEqual(frontier.position("barely", [BASE, barely])["verdict"], "dominated")
        faster = run("faster", {"c1": (8.0, 80.0)})   # 25% faster
        self.assertEqual(frontier.position("faster", [BASE, faster])["verdict"], "moved the frontier")

    def test_frontiers_are_per_shape_across_suite_files_and_weights(self) -> None:
        other_file = run("file", {"c16": (20.0, 100.0)}, suite="benchmarks/y.tsv", profile="chonk-fp8")
        self.assertEqual(frontier.position("file", [BASE, other_file])["verdict"], "dominated")
        longer = run("longer", {"c16": (20.0, 100.0)}, output_len=512)
        self.assertEqual(frontier.position("longer", [BASE, longer])["verdict"], "first run of this shape")

    def test_a_measured_hit_rate_is_not_part_of_the_shape(self) -> None:
        point = {"driver": "rollout", "dataset": "rl-coding-16k", "concurrency": 64}
        self.assertEqual(frontier.shape({**point, "prefix_cache_hit_rate": 0.44}),
                         frontier.shape({**point, "prefix_cache_hit_rate": 0.12}))

    def test_a_target_judges_only_the_shapes_of_its_suites(self) -> None:
        judging = loop_config.DEFAULTS["target_suites"][0]["general"][0]
        judge = run("judge", {"c16": (20.0, 1000.0)}, suite=judging, output_len=512)
        same_shape = run("same", {"c16": (20.0, 2000.0)}, output_len=512)
        runs = [BASE, judge, same_shape]
        self.assertEqual(frontier.position("base", runs, "general")["verdict"], "diagnostic")
        self.assertEqual(frontier.position("same", runs, "general")["verdict"], "moved the frontier")
        self.assertEqual(frontier.position("same", runs)["shapes"]["serve/random/1024/512/closed"]["judged"], True)

    def test_a_raw_file_without_p99_itl_falls_back_to_p99_tpot(self) -> None:
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "r" / "raw").mkdir(parents=True)
        (directory / "r" / "raw" / "chat.json").write_text("[]")  # a multi-turn raw file: per-request stats
        with unittest.mock.patch.object(frontier, "RESULTS", directory):
            self.assertIsNone(frontier.p99_itl({"run_id": "r"}, {"repetitions": [{"raw_result": "raw/chat.json"}]}))

    def test_uniform_routing_runs_have_their_own_frontier(self) -> None:
        uniform = run("uniform", {"c16": (20.0, 9000.0)})
        uniform["scenario"]["components"] = ["min-nodes-1", "routing-uniform"]
        self.assertEqual(frontier.position("uniform", [BASE, uniform])["verdict"], "first run of this shape")

    def test_the_score_is_the_mean_of_the_staircase_and_bands_show_unmeasured_speeds(self) -> None:
        shape = frontier.position("base", [BASE])["shapes"][SHAPE]
        # 20-25: 1000, 25-50: 400, 50-100: 25 per GPU, over 80 tok/s per user.
        self.assertEqual(shape["score_after"], round((5 * 1000 + 25 * 400 + 50 * 25) / 80, 1))
        self.assertEqual([b["measured"] for b in shape["bands"]], [True, True, False, False])
        self.assertEqual([p["point"] for p in shape["frontier"]], ["base:c1", "base:c16", "base:c64"])


if __name__ == "__main__":
    unittest.main()
