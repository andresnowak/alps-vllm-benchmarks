from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from load_script import load_script

submit_serve = load_script("submit-serve.py")


class SubmissionCommandTests(unittest.TestCase):
    def test_submission_ignores_active_uenv(self) -> None:
        args = submit_serve.parse_args(
            [
                "--account",
                "test-account",
                "--partition",
                "test-partition",
                "--time",
                "01:00:00",
            ]
        )

        command = submit_serve.build_command(args, 4)

        self.assertEqual(
            command,
            [
                "sbatch",
                "--nodes=4",
                "--export=ALL",
                "--uenv-passthrough=ignore",
                "--account=test-account",
                "--partition=test-partition",
                "--time=01:00:00",
                "sbatch/serve.sbatch",
            ],
        )

    def test_uenv_runtime_is_exported_with_default_view(self) -> None:
        args = submit_serve.parse_args(["--uenv", "vllm/0.31:rc1@daint%gh200"])

        environment = submit_serve.build_environment(args, 4)

        self.assertEqual(environment["RUNTIME_BACKEND"], "uenv")
        self.assertEqual(
            environment["STACK_UENV_REF"], "vllm/0.31:rc1@daint%gh200"
        )
        self.assertEqual(environment["STACK_UENV_VIEW"], "vllm")

    def test_view_requires_uenv(self) -> None:
        with self.assertRaises(SystemExit):
            submit_serve.parse_args(["--view", "vllm"])


if __name__ == "__main__":
    unittest.main()
