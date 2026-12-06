from __future__ import annotations

import json
import os
import sys
import tempfile
import time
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



def gauges(running: float, waiting: float = 0.0, engines: tuple[float, ...] = ()) -> dict:
    return {"running": running, "waiting": waiting, "kv_usage": 0.5, "waiting_by_reason": {},
            "engines": {str(i): {"running": r} for i, r in enumerate(engines)}}


class WindowTests(unittest.TestCase):
    def windows(self, **options: object) -> profiling.Windows:
        options = {"cap": 128, "drain": True, "traces": None, "min_load": 0.0} | options
        windows = profiling.Windows({"server": "http://s:8000"}, "torch", {}, **options)
        windows.load_started = time.time() - 100
        return windows

    def test_the_peak_is_a_full_cap_a_plateau_or_the_first_fall(self) -> None:
        w = self.windows()
        now = time.time()
        w.history = [(now - 1, 400.0), (now, 500.0)]
        self.assertEqual(w.peak(gauges(500, engines=(125, 123, 128, 124))), "cap")
        self.assertIsNone(w.peak(gauges(500, engines=(125, 90, 128, 124))))  # one engine not full, still growing
        w.history = [(now - 4 + t / 4, 300.0) for t in range(17)]
        self.assertEqual(w.peak(gauges(300)), "plateau")
        w.history = [(now - 1, 100.0), (now, 80.0)]
        self.assertEqual(w.peak(gauges(80)), "after-peak")
        late = self.windows(min_load=60.0)
        late.load_started = time.time()
        late.history = [(now - 4 + t / 4, 300.0) for t in range(17)]
        self.assertIsNone(late.peak(gauges(300)))  # a rollout's first minute is its prompts' prefill

    def test_the_drain_is_the_tail_with_nothing_waiting(self) -> None:
        w = self.windows()
        w.history = [(time.time(), 400.0)]
        self.assertEqual(w.drained(gauges(90)), "drain")
        self.assertIsNone(w.drained(gauges(90, waiting=5)))
        self.assertIsNone(w.drained(gauges(0)))  # the load has ended: nothing to record
        self.assertIsNone(w.drained(gauges(150)))

    def test_a_replay_gets_a_peak_and_a_drain_window_and_keeps_its_gauges(self) -> None:
        loads = iter([gauges(0)] * 2 + [gauges(400, 100, (100, 100, 100, 100))] * 3 + [gauges(n) for n in (300, 200, 90)])
        last = [gauges(90)]

        def reading(url: str) -> dict:
            last[0] = next(loads, last[0])
            return last[0]

        with tempfile.TemporaryDirectory() as folder:
            traces = Path(folder) / "run-1"
            traces.mkdir()

            def start(urls: dict, path: str) -> dict:
                if path == "start_profile":
                    (traces / f"rank0.{time.monotonic_ns()}.pt.trace.json").write_text("{}")
                return {"server": 200}

            record: dict = {}
            with mock.patch.object(profiling.server_metrics, "gauges", reading), mock.patch.object(profiling, "post", start), \
                    mock.patch.multiple(profiling, POLL_SECONDS=0.0, PLATEAU_SECONDS=0.0, TRACE_SETTLE_SECONDS=0.0):
                windows = profiling.Windows({"server": "http://s:8000"}, "torch", record, cap=100, drain=True, traces=traces,
                                            min_load=0.0)
                windows.start()
                windows.join(timeout=10)
                windows.finish(Path(folder) / "raw" / "profile-gauges.jsonl")
                rows = [json.loads(line) for line in (Path(folder) / "raw" / "profile-gauges.jsonl").read_text().splitlines()]
        self.assertNotIn("error", record)
        self.assertEqual([(w["kind"], w["trigger"], w["traces"]) for w in record["windows"]],
                         [("peak", "cap", 1), ("drain", "drain", 1)])
        # Ranks still recording once the traces settle are stopped.
        self.assertTrue(all("stopped_late" in w for w in record["windows"]))
        self.assertEqual(record["windows"][0]["gauges_start"]["server"]["waiting"], 100)
        self.assertTrue(rows and all("t" in row and "server" in row for row in rows))

    def test_a_replay_that_ends_first_records_why_there_is_no_window(self) -> None:
        record: dict = {}
        with mock.patch.object(profiling.server_metrics, "gauges", lambda url: gauges(0)), \
                mock.patch.object(profiling, "POLL_SECONDS", 0.0):
            windows = profiling.Windows({"server": "http://s:8000"}, "torch", record, cap=100, drain=True, traces=None)
            windows.start()
            windows.finish()
        self.assertEqual(record["windows"], [{"kind": "peak", "skipped": "the replay ended before any request ran"}])

    def test_a_window_the_replay_outlives_is_stopped_so_its_steps_are_kept(self) -> None:
        calls: list[str] = []
        with tempfile.TemporaryDirectory() as folder:
            traces = Path(folder)

            def post(urls: dict, path: str) -> dict:
                calls.append(path)
                if path == "stop_profile":  # only a stop writes this window's traces
                    (traces / "rank0.1.pt.trace.json").write_text("{}")
                return {"server": 200}

            record: dict = {}
            with mock.patch.object(profiling.server_metrics, "gauges", lambda url: gauges(50, engines=(25, 25))), \
                    mock.patch.object(profiling, "post", post), \
                    mock.patch.multiple(profiling, POLL_SECONDS=0.0, TRACE_SETTLE_SECONDS=0.0):
                windows = profiling.Windows({"server": "http://s:8000"}, "torch", record, cap=25, drain=False, traces=traces)
                windows.start()
                while not record["windows"]:
                    time.sleep(0.01)
                windows.finish()
        self.assertEqual(calls, ["start_profile", "stop_profile"])
        self.assertEqual(record["windows"][0]["traces"], 1)
        self.assertIn("stopped_early", record["windows"][0])

    def test_the_cap_comes_from_the_scenario_but_not_for_pd(self) -> None:
        self.assertEqual(profiling.engine_cap({"server": {"max-num-seqs": 128}}), 128)
        self.assertIsNone(profiling.engine_cap({"mode": "disaggregated", "server": {"max-num-seqs": 16}}))


if __name__ == "__main__":
    unittest.main()
