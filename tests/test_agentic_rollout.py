from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import agentic_rollout
import frontier
from benchmark import chat_only_points, load_suite, make_warmup_point


class AgenticRolloutTests(unittest.TestCase):
    def test_the_suite_loads_as_steps_of_whole_groups_without_a_chat_template(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "rl-agentic.tsv")
        self.assertTrue(all(p["driver"] == agentic_rollout.DRIVER for p in points))
        self.assertEqual([p["concurrency"] for p in points], [128, 256, 512, 200])
        self.assertEqual(make_warmup_point(points[0])["prompts"], 8)
        self.assertEqual(chat_only_points(points, ROOT / "datasets"), [])
        for point in points:
            agentic_rollout.check(point, {"group_size": 8})
        with self.assertRaisesRegex(ValueError, "group size"):
            agentic_rollout.check({**points[0], "prompts": 12}, {"group_size": 8})

    def test_invocations_take_disjoint_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eps.jsonl"
            path.write_text("{}\n" * 20)
            self.assertEqual((agentic_rollout.take(path, 8), agentic_rollout.take(path, 8)), (0, 8))
            with self.assertRaisesRegex(ValueError, "unused episodes"):
                agentic_rollout.take(path, 8)

    def test_the_step_lasts_until_the_slowest_episode_and_a_failure_fails_it(self) -> None:
        records = [{"episode": 0, "turn": 0, "start": 0.0, "first": 0.5, "end": 1.5, "prompt_tokens": 100, "completion_tokens": 11},
                   {"episode": 1, "turn": 0, "start": 0.0, "first": 0.2, "end": 9.0, "prompt_tokens": 100, "completion_tokens": 89}]
        spans = [{"episode": 0, "group": 0, "elapsed_s": 1.5, "turns": 1, "tool_s": 0},
                 {"episode": 1, "group": 0, "elapsed_s": 9.0, "turns": 1, "tool_s": 0}]
        result = agentic_rollout.summarize(records, spans, [], 2, 2)
        self.assertEqual((result["duration"], result["total_output_tokens"], result["episodes"]["elapsed_max_s"]), (9.0, 100, 9.0))
        self.assertEqual(result["mean_tpot_ms"], 100.0)
        failed = agentic_rollout.summarize(records, spans[:1], ["episode 1: x"], 2, 2)
        with self.assertRaisesRegex(RuntimeError, "completed=1/2, failed=1"):
            path = ROOT / "tests" / "_agentic_result.json"
            try:
                path.write_text(__import__("json").dumps(failed))
                agentic_rollout.load_result(path, {"name": "g8"})
            finally:
                path.unlink(missing_ok=True)

    def test_its_speed_axis_is_the_slowest_rollouts(self) -> None:
        manifest = {"run_id": "r", "scenario": {"model_profile": "chonk-fp8"}, "topology": {"nodes": 1, "gpus_per_node": 4},
                    "points": [{"name": "rl-agentic-g64", "driver": agentic_rollout.DRIVER, "dataset": "rl-agentic-32k",
                                "aggregate": {"mean_tpot_ms": {"mean": 20.0}, "p99_tpot_ms": {"mean": 50.0},
                                              "mean_ttft_ms": {"mean": 5000.0}, "output_throughput": {"mean": 4000.0}}}]}
        point = frontier.points(manifest)[0]  # a long TTFT does not drop it: no latency target
        self.assertEqual((point["user"], point["per_gpu"]), (20.0, 1000.0))


if __name__ == "__main__":
    unittest.main()
