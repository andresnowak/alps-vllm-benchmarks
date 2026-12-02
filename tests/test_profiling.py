from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import profiling
from benchmark import load_suite


class ProfilingTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {"TORCH_PROFILE": "1"})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("PROFILE_POINTS", None)

    def names(self, suite: str, profiler: str | None = "torch") -> list[str]:
        points = load_suite(ROOT / "benchmarks" / suite)
        return [point["name"] for point in profiling.chosen_points(points, profiler)]

    def test_the_lowest_and_highest_load_points_are_profiled(self) -> None:
        self.assertEqual(self.names("standard.tsv"), ["conc-c1", "conc-c64"])
        self.assertEqual(self.names("poisson-decode.tsv")[-1], "poisson-decode-r100")

    def test_nsys_records_one_window_on_the_highest_load(self) -> None:
        self.assertEqual(self.names("standard.tsv", "nsys"), ["conc-c64"])

    def test_points_can_be_named_or_switched_off(self) -> None:
        os.environ["PROFILE_POINTS"] = "decode-512"
        self.assertEqual(self.names("standard.tsv"), ["decode-512"])
        os.environ["PROFILE_POINTS"] = "none"
        self.assertEqual(self.names("standard.tsv"), [])
        os.environ["PROFILE_POINTS"] = "conc-c999"
        with self.assertRaisesRegex(ValueError, "conc-c999"):
            self.names("standard.tsv")

    def test_other_clients_and_unprofiled_servers_get_no_window(self) -> None:
        self.assertEqual(self.names("routing.tsv"), [])
        self.assertEqual(self.names("standard.tsv", None), [])

    def test_driver_suites_are_profiled_with_their_own_driver_but_not_agentx(self) -> None:
        self.assertEqual(self.names("rl-coding.tsv"), ["rl-coding-g8", "rl-coding-g64"])
        self.assertEqual(self.names("chat.tsv"), ["chat-c16", "chat-c256"])
        self.assertEqual(self.names("eval.tsv"), ["eval-c8", "eval-c64"])
        self.assertEqual(self.names("agentx.tsv"), [])
        rollout = load_suite(ROOT / "benchmarks" / "rl-coding.tsv")[0]
        self.assertEqual(profiling.replay_point(rollout), rollout)  # the whole step, on fresh rows
        self.assertTrue(profiling.replay_point(load_suite(ROOT / "benchmarks" / "eval.tsv")[0])["warmup"])

    def test_a_closed_loop_replay_outlasts_the_window(self) -> None:
        point = {"concurrency": 64, "prompts": 640, "warmup_prompts": 64}
        self.assertEqual(profiling.replay_point(point)["prompts"], 256)
        poisson = {"concurrency": 2048, "prompts": 2000, "warmup_prompts": 100, "request_rate": 20.0}
        self.assertEqual(profiling.replay_point(poisson)["prompts"], 100)

    def test_the_profiler_follows_the_scenario(self) -> None:
        self.assertEqual(profiling.kind({"server": {"profiler-config": {"profiler": "cuda"}}}), "nsys")
        self.assertEqual(profiling.kind({"server": {}}), "torch")
        os.environ["TORCH_PROFILE"] = "0"
        self.assertIsNone(profiling.kind({"server": {}}))


if __name__ == "__main__":
    unittest.main()
