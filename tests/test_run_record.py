from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark import stage_seconds
from failures import classify


class FailureTests(unittest.TestCase):
    def test_known_failures_are_classified_with_their_line(self) -> None:
        error = classify("measurement", [("benchmark.py", "RuntimeError('decode-c256: completed=510/512, failed=2')")])
        self.assertEqual((error["type"], error["retriable"]), ("failed-requests", True))
        self.assertIn("completed=510/512", error["evidence"])

        log = "INFO loading\nValueError: No available memory for the cache blocks. Try increasing\nINFO done\n"
        error = classify("readiness", [("serve-prefill-node0.log", log)])
        self.assertEqual(error["type"], "gpu-out-of-memory")
        self.assertEqual(error["evidence"], "ValueError: No available memory for the cache blocks. Try increasing")

    def test_a_container_that_did_not_start_is_retried(self) -> None:
        err = ("error: pyxis: container start failed with error code: 1\n"
               "error: pyxis:     [ERROR] Failed to mount: /ritom/x.sqsh after 6 attempts, the filesystem seems to be too slow/\n")
        error = classify("readiness", [("job-event", "a serving or proxy step exited before prefill instance readiness"),
                                       ("serve.err", err)])
        self.assertEqual((error["type"], error["retriable"]), ("container-start", True))

    def test_unknown_errors_fall_back_to_the_last_python_error(self) -> None:
        error = classify("smoke", [("x.log", "Traceback\nKeyError: 'a'\nOSError: disk full\n")])
        self.assertEqual((error["type"], error["evidence"]), ("python-error", "OSError: disk full"))
        self.assertEqual(classify("smoke", [("x.log", "all fine")])["type"], "unknown")


class StageTests(unittest.TestCase):
    def test_stage_seconds_skip_stages_without_an_end(self) -> None:
        stages = {
            "job_started_at": "2026-12-01T10:00:00Z",
            "server_ready_at": "2026-12-01T10:20:00Z",
            "benchmark_started_at": "2026-12-01T10:22:00+00:00",
            "warmup_completed_at": None,
        }
        self.assertEqual(stage_seconds(stages), {"startup": 1200.0, "smoke_and_cache": 120.0})

    def test_job_event_records_a_failed_job(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logdir = root / "run-7"
            logdir.mkdir()
            (logdir / "serve-decode-node0.log").write_text("torch.OutOfMemoryError: CUDA out of memory.\n")
            env = {**os.environ, "SLURM_JOB_ID": "7", "JOB_STARTED_AT": "2026-12-01T10:00:00Z"}
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/job-event.py"), "--logdir", str(logdir),
                 "--log-root", str(root), "--stage", "readiness", "--exit-code", "1"],
                check=True, env=env,
            )
            event = json.loads((logdir / "job-event.json").read_text())
            self.assertEqual(event["stage"], "readiness")
            self.assertEqual(event["stages"]["job_started_at"], "2026-12-01T10:00:00Z")
            self.assertEqual(event["error"]["type"], "gpu-out-of-memory")


if __name__ == "__main__":
    unittest.main()
