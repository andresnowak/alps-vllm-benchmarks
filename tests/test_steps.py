from __future__ import annotations

import gzip
import importlib
import io
import json
import logging
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import steps


def step(t: float, index: int, ctx: tuple[int, int] = (0, 0), gen: tuple[int, int] = (64, 64), **more) -> dict:
    return {"t": t, "engine": 0, "running": 64, "waiting": 0, "kv": 0.5, "step": index, "ctx_reqs": ctx[0],
            "ctx_tokens": ctx[1], "gen_reqs": gen[0], "gen_tokens": gen[1], "engine_ms": 9.0, **more}


class StepLogTests(unittest.TestCase):
    def test_a_span_is_cut_from_every_server_file_in_time_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "steps-nid1-10.jsonl").write_text(
                "".join(json.dumps(step(t, i)) + "\n" for i, t in enumerate((99.0, 100.5, 102.0)))
                + '{"t":101.0,"engine":0,"run')  # a line still being written
            (folder / "steps-nid2-20.jsonl").write_text(json.dumps(step(101.5, 0)) + "\n")
            rows = steps.read(folder, 100.0, 101.9)
            self.assertEqual([(row["t"], row["server"]) for row in rows], [(100.5, "nid1-10"), (101.5, "nid2-20")])
            steps.write(folder / "out" / "steps.jsonl.gz", rows)
            with gzip.open(folder / "out" / "steps.jsonl.gz", "rt") as stream:
                self.assertEqual(len(stream.readlines()), 2)

    def test_the_summary_splits_steps_by_kind_and_counts_padding(self) -> None:
        rows = [step(0.00, 0, tokens=64, padded=64, graph="FULL"),
                step(0.01, 1, tokens=64, padded=64, graph="FULL"),
                step(0.05, 2, ctx=(2, 4000), tokens=4064, padded=4096, graph="PIECEWISE"),  # 40 ms mixed
                step(0.06, 3, ctx=(1, 100), gen=(0, 0), tokens=100, padded=128, graph="PIECEWISE", preempted=1)]
        for i, row in enumerate(rows):
            row["server"] = f"nid1-{10 + i % 2}"  # two API servers of one host share the engine's steps
        rows.append({**step(9.0, 4), "server": "nid1-10"})  # after an idle server: no interval
        rows[3]["running"] = 0
        result = steps.summary(rows)["nid1"]
        self.assertEqual(result["steps"], 5)
        self.assertEqual(result["by_kind"]["mixed"], {"steps": 1, "time_share": 0.667, "mean_interval_ms": 40.0,
                                                      "mean_requests": 66.0, "mean_tokens": 4064.0})
        self.assertEqual(result["by_kind"]["decode"]["steps"], 3)
        self.assertEqual(result["by_kind"]["prefill"]["mean_tokens"], 100.0)
        self.assertEqual(result["graph_modes"], {"FULL": 2, "PIECEWISE": 2})
        self.assertEqual(result["padding_share"], round(1 - 4292 / 4352, 3))
        self.assertEqual(result["preempted"], 1)
        self.assertEqual(result["interval_ms"]["max"], 40.0)

    def test_off_without_the_switch(self) -> None:
        with mock.patch.dict(os.environ, {"STEP_LOG": "0", "STEP_LOG_DIR": "/x"}):
            self.assertIsNone(steps.directory())
        with mock.patch.dict(os.environ, {"STEP_LOG": "1", "STEP_LOG_DIR": "/x"}):
            self.assertEqual(steps.directory(), Path("/x"))

    def test_a_span_waits_for_servers_that_are_behind_but_not_for_gone_ones(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / f"steps-a-1{steps.MARK_SUFFIX}").write_text("50.0")  # stopped before the span: ignored
            behind = folder / f"steps-a-2{steps.MARK_SUFFIX}"
            behind.write_text("150.0")
            self.assertFalse(steps.wait_written(folder, 100.0, 200.0, timeout=0.0))
            behind.write_text("200.5")
            self.assertTrue(steps.wait_written(folder, 100.0, 200.0, timeout=0.0))


class PluginTests(unittest.TestCase):
    """tools/vllm-step-log against a stand-in for vLLM's logger base class."""

    def setUp(self) -> None:
        fake: dict[str, object] = {name: types.ModuleType(name) for name in ("vllm", "vllm.v1", "vllm.v1.metrics")}
        fake["vllm.v1.metrics.loggers"] = SimpleNamespace(AggregateStatLoggerBase=type("AggregateStatLoggerBase", (), {}))
        patcher = mock.patch.dict(sys.modules, fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.path.insert(0, str(ROOT / "tools" / "vllm-step-log"))
        self.addCleanup(sys.path.remove, str(ROOT / "tools" / "vllm-step-log"))
        sys.modules.pop("vllm_step_log", None)
        self.plugin = importlib.import_module("vllm_step_log")

    def test_the_entry_point_names_the_plugin(self) -> None:
        text = (ROOT / "tools/vllm-step-log/vllm_step_log-1.0.dist-info/entry_points.txt").read_text()
        self.assertIn("[vllm.stat_logger_plugins]\nstep_log = vllm_step_log:StepLog", text)

    def test_a_step_is_one_line_and_the_per_step_server_log_lines_go(self) -> None:
        stats = SimpleNamespace(
            num_running_reqs=64, num_waiting_reqs=3, kv_cache_usage=0.51234,
            iteration_details=SimpleNamespace(iteration_index=7, num_ctx_requests=1, num_ctx_tokens=500,
                                              num_generation_requests=63, num_generation_tokens=63,
                                              elapsed_ms=12.3456, is_dummy=False),
            cudagraph_stats=SimpleNamespace(num_unpadded_tokens=563, num_padded_tokens=576, runtime_mode="CUDAGraphMode.PIECEWISE"),
            prefix_cache_stats=SimpleNamespace(queries=500, hits=256))
        iteration = SimpleNamespace(num_generation_tokens=63, finished_requests=[1, 2], num_preempted_reqs=0)
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"STEP_LOG_DIR": directory}):
            logger = self.plugin.StepLog(None, [0])
            logger.record(stats, iteration, engine_idx=0)
            logger.record(None, iteration)  # no scheduler stats: nothing
            logger.close()  # the writer thread writes what is queued
            [path] = Path(directory).glob("steps-*.jsonl")
            [line] = path.read_text().splitlines()
            [mark] = Path(directory).glob("steps-*.written")
            self.assertGreater(float(mark.read_text()), json.loads(line)["t"] - 2 * self.plugin.MARK_SECONDS)
        row = json.loads(line)
        self.assertEqual({k: v for k, v in row.items() if k != "t"},
                         {"engine": 0, "running": 64, "waiting": 3, "kv": 0.5123, "step": 7, "ctx_reqs": 1,
                          "ctx_tokens": 500, "gen_reqs": 63, "gen_tokens": 63, "engine_ms": 12.346, "tokens": 563,
                          "padded": 576, "graph": "PIECEWISE", "generated": 63, "finished": 2,
                          "cache_queries": 500, "cache_hits": 256})
        self.assertTrue(line.startswith('{"t":'))  # steps.read takes the time from the line's start
        filters = logging.getLogger("vllm.v1.metrics.loggers").filters
        silence = next(f for f in filters if isinstance(f, self.plugin._Silence))
        self.addCleanup(logging.getLogger("vllm.v1.metrics.loggers").removeFilter, silence)
        record = lambda msg: logging.LogRecord("vllm.v1.metrics.loggers", logging.INFO, "", 0, msg, (), None)
        self.assertFalse(silence.filter(record("%sIteration(%d): %d context requests")))
        self.assertFalse(silence.filter(record("**CUDAGraph Config Settings:**")))
        self.assertTrue(silence.filter(record("%sAvg prompt throughput: %.1f tokens/s")))

    def test_a_blocked_write_does_not_hold_back_the_server(self) -> None:
        stats = SimpleNamespace(num_running_reqs=1, num_waiting_reqs=0, kv_cache_usage=0.1, iteration_details=None,
                                cudagraph_stats=None, prefix_cache_stats=None)
        release, written = threading.Event(), []

        class Stalled(io.StringIO):  # a file system that does not answer until `release`
            def write(self, text: str) -> int:
                release.wait()
                written.append(text)
                return len(text)

        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"STEP_LOG_DIR": directory}), \
                mock.patch.object(self.plugin, "open", lambda *a, **k: Stalled(), create=True):
            logger = self.plugin.StepLog(None, [0])
            began = time.monotonic()
            for _ in range(100):
                logger.record(stats, None)
            self.assertLess(time.monotonic() - began, 1.0)
            release.set()
            logger.close()
        self.assertEqual(sum(text.endswith("\n") for text in written), 100)  # the marks have no newline


if __name__ == "__main__":
    unittest.main()
