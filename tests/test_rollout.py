from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import frontier
import loop_config
import rollout
from benchmark import load_suite


class RolloutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.dir / "rl-test.jsonl"
        rows = [{"prompt": f"p{g}", "output_tokens": 100 + i, "prompt_tokens": 10, "group": g}
                for g in range(4) for i in range(4)]
        self.file.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.enterContext(mock.patch.object(rollout, "_used", {}))

    def test_the_rl_suites_load_as_rollout_bursts(self) -> None:
        for suite in ("rl-coding.tsv", "rl-reasoning.tsv"):
            points = load_suite(ROOT / "benchmarks" / suite)
            self.assertTrue(all(p["driver"] == rollout.DRIVER and p["concurrency"] == p["prompts"] for p in points))

    def test_invocations_take_disjoint_rows_and_stop_when_the_file_runs_out(self) -> None:
        first, start = rollout.take(self.file, 8)
        second, again = rollout.take(self.file, 8)
        self.assertEqual((start, again), (0, 8))
        self.assertEqual({r["group"] for r in first} & {r["group"] for r in second}, set())
        with self.assertRaisesRegex(ValueError, "unused rows"):
            rollout.take(self.file, 4)

    def test_requests_must_keep_groups_whole(self) -> None:
        with self.assertRaisesRegex(ValueError, "multiple of the group size"):
            rollout.check({"name": "x", "prompts": 24, "warmup_prompts": 16}, {"group_size": 16})

    def test_each_request_must_generate_its_own_length(self) -> None:
        rows, _ = rollout.take(self.file, 4)
        result = self.dir / "result.json"
        result.write_text(json.dumps({"completed": 4, "failed": 0, "total_output_tokens": 406, "total_input_tokens": 44}))
        self.assertEqual(rollout.load_result(result, {"name": "x"}, rows, overhead=1)[1], 44)
        result.write_text(json.dumps({"completed": 4, "failed": 0, "total_output_tokens": 400, "total_input_tokens": 44}))
        with self.assertRaisesRegex(RuntimeError, "ask for 406"):
            rollout.load_result(result, {"name": "x"}, rows)


class RolloutFrontierTests(unittest.TestCase):
    def test_a_rollout_point_has_no_latency_target_and_its_speed_is_the_slowest_rollouts(self) -> None:
        manifest = {"run_id": "r", "topology": {"nodes": 1, "gpus_per_node": 4}, "points": [{
            "name": "rl-coding-g64", "driver": "rollout", "dataset": "rl-coding-16k",
            "aggregate": {"mean_tpot_ms": {"mean": 40.0}, "p99_tpot_ms": {"mean": 80.0},
                          "mean_ttft_ms": {"mean": 60000.0}, "output_throughput": {"mean": 8000.0}}}]}
        with mock.patch.object(loop_config, "PATH", Path("/nonexistent/config.json")):
            [point] = frontier.points(manifest)
        self.assertEqual((point["user"], point["per_gpu"]), (12.5, 2000.0))


if __name__ == "__main__":
    unittest.main()
