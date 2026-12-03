from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ENV = {"AGENT_SLURM_TAG": "agent-loop-e0001", "AGENT_SLURM_JOB_NODES": "2", "AGENT_SLURM_JOB_HOURS": "2",
       "AGENT_SLURM_NODES": "4", "AGENT_SLURM_USER_NODES": "64", "AGENT_SLURM_WORK": "/work",
       "AGENT_SLURM_ACCOUNT": "csstaff", "AGENT_SLURM_PARTITION": "normal"}


def load():
    spec = importlib.util.spec_from_file_location("agent_slurm", ROOT / "scripts/agent-slurm/agent_slurm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AgentSlurmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock.patch.dict(os.environ, ENV))
        self.slurm = load()
        self.jobs: list[list[str]] = []  # squeue rows: name, nodes, state
        self.enterContext(mock.patch.object(self.slurm, "squeue", lambda *fields: self.jobs))

    def test_slurm_times_in_hours(self) -> None:
        for text, value in (("30", 0.5), ("90:00", 1.5), ("2:30:00", 2.5), ("1-0", 24), ("1-2:30", 26.5), ("0-01:00:00", 1)):
            self.assertAlmostEqual(self.slurm.hours(text), value, msg=text)
        self.assertEqual(self.slurm.nodes("1-3"), 3)

    def test_a_job_gets_the_tag_and_the_defaults_it_lacks(self) -> None:
        args = self.slurm.allocate("salloc", ["-J", "mine", "--gres=gpu:4"])
        self.assertEqual(args[:5], ["--job-name=agent-loop-e0001", "--nodes=1", "--time=120", "--account=csstaff",
                                    "--partition=normal"])
        self.assertNotIn("mine", args)
        self.assertIn("--gres=gpu:4", args)

    def test_sbatch_reads_the_script_and_defaults_to_the_work_folder(self) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as script:
            script.write("#!/bin/bash\n#SBATCH --nodes=2\n#SBATCH -t 30\n#SBATCH --account=other\nhostname\n")
        args = self.slurm.allocate("sbatch", [script.name])
        self.assertNotIn("--nodes=1", args)
        self.assertFalse([a for a in args if a.startswith(("--time=", "--account="))])
        self.assertIn("--output=/work/slurm-%j.out", args)
        with open(script.name, "w") as stream:
            stream.write("#!/bin/bash\n#SBATCH --nodes=3\nhostname\n")
        with self.assertRaises(SystemExit) as refused:
            self.slurm.allocate("sbatch", [script.name])
        self.assertIn("3 nodes > 2", str(refused.exception))
        os.unlink(script.name)

    def test_limits_per_job_over_the_agents_jobs_and_for_the_user(self) -> None:
        with self.assertRaisesRegex(SystemExit, "3 h > 2 h"):
            self.slurm.allocate("srun", ["-t", "3:00:00", "hostname"])
        self.jobs = [["agent-loop-e0001", "2", "RUNNING"], ["agent-other-e0002", "1", "PENDING"]]
        with self.assertRaisesRegex(SystemExit, "would hold 5 nodes > 4"):
            self.slurm.allocate("salloc", ["-N", "2"])
        self.jobs = [["mc-run", "63", "RUNNING"]]
        with self.assertRaisesRegex(SystemExit, "65 nodes > 64"):
            self.slurm.allocate("salloc", ["-N", "2"])

    def test_scancel_and_srun_steps_only_touch_its_own_jobs(self) -> None:
        names = {"11": "agent-loop-e0001", "22": "mc-baseline"}
        with mock.patch.object(self.slurm, "job_name", lambda job: names.get(job)), \
                mock.patch.object(self.slurm.os, "execv") as execv, mock.patch.object(self.slurm, "real", lambda c: f"/usr/bin/{c}"):
            for argv, error in ((["scancel", "22"], "not this analysis's own"), (["scancel", "-u", "me"], "only job ids"),
                                (["srun", "--jobid=22", "hostname"], "not this analysis's own allocation")):
                with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, error):
                    self.slurm.main()
            execv.assert_not_called()
            with mock.patch.object(sys, "argv", ["scancel", "11"]):
                self.slurm.main()
            execv.assert_called_once_with("/usr/bin/scancel", ["scancel", "11"])


if __name__ == "__main__":
    unittest.main()
