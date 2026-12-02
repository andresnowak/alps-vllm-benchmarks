from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import harness
import harness_agent as ha

PROPOSAL = {"target": "general", "model_profile": "chonk-fp8", "scenario": "min-nodes-1+moe-triton+eplb",
            "suite": "benchmarks/standard-mixed.tsv", "nodes": None, "hypothesis": "EPLB balances real text",
            "kind": "benchmark"}
ANSWER = {"notes": "Looked at: x.", "verdict": "within noise", "bottleneck": "H. Expert imbalance",
          "proposals": [PROPOSAL], "stop": False}


class AnswerTests(unittest.TestCase):
    def test_claude_runs_read_only_on_opus_at_medium_effort(self) -> None:
        command = ha.command("opus-5.5", "hi")
        self.assertEqual(command[command.index("--model") + 1], "claude-opus-5-5")
        self.assertEqual(command[command.index("--effort") + 1], "medium")
        tools = command[command.index("--allowedTools") + 1:]
        self.assertFalse([t for t in tools if t.startswith(("Write", "Edit")) or t == "Bash"])

    def test_pi_loads_both_skills_with_read_only_tools(self) -> None:
        command = ha.command("sol-6.2", "hi", effort="high")
        self.assertEqual(command[command.index("--thinking") + 1], "high")
        self.assertEqual(command[command.index("--tools") + 1], "read,grep,find,ls")
        self.assertEqual(command.count("--skill"), 2)

    def test_answers_come_from_claude_structured_output_or_pi_text(self) -> None:
        envelope = json.dumps({"structured_output": ANSWER, "session_id": "s", "is_error": False})
        self.assertEqual(ha.answer("opus-5.5", envelope)["_meta"]["session_id"], "s")
        self.assertEqual(ha.answer("sol-6.2", f"thinking {{about}} it...\n{json.dumps(ANSWER)}\n")["verdict"], "within noise")

    def test_invalid_answers_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            ha.validate({"notes": ""})
        with self.assertRaisesRegex(ValueError, "kind"):
            ha.validate({**ANSWER, "proposals": [{**PROPOSAL, "kind": "rewrite"}]})
        with self.assertRaisesRegex(ValueError, "layer whose id"):
            ha.validate({**ANSWER, "proposals": [{**PROPOSAL, "kind": "layer", "layer": {"id": "decode-x"}}]})
        with self.assertRaisesRegex(ValueError, "at most 2"):
            ha.validate({**ANSWER, "proposals": [PROPOSAL] * 3})


class AnalyzeRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        temp = Path(self.directory.name)
        run = temp / "results" / "r1"
        run.mkdir(parents=True)
        manifest = {"run_id": "r1", "slurm": {"job_id": "5"}, "scenario": {"model_profile": "chonk-fp8"}, "notes": {"root_env": "NOTES_ROOT", "default_root": "notes", "path": "r1"}}
        (run / "manifest.json").write_text(json.dumps(manifest))
        for name, value in {"LEDGER": temp / "ledger.jsonl", "RESULTS": temp / "results"}.items():
            patcher = mock.patch.object(harness, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for target, value in {"frontier.position": lambda run_id, target=None: {"verdict": "first"},
                              "harness_agent.prompt": lambda *a: "prompt"}.items():
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(os.environ, {"NOTES_ROOT": str(temp / "notes")})
        patcher.start()
        self.addCleanup(patcher.stop)
        harness.append("e0001", "done", run_id="r1", model_profile="chonk-fp8", scenario="s", suite="x", target="general")
        self.notes = temp / "notes" / "r1" / "NOTES.md"

    def test_notes_are_written_and_proposals_added_with_the_run_as_parent(self) -> None:
        with mock.patch("harness_agent.analyze", lambda *a: dict(ANSWER)), mock.patch("builtins.print"):
            harness.analyze_run("e0001", "opus-5.5")
        state = harness.experiments()
        self.assertEqual(state["e0001"]["state"], "analyzed")
        self.assertEqual(state["e0002"]["parent"], "r1")
        self.assertEqual(state["e0002"]["by"], "opus-5.5")
        self.assertIn("Looked at: x.", self.notes.read_text())

    def test_a_proposal_may_start_from_another_run_of_the_results(self) -> None:
        (harness.RESULTS / "r0").mkdir()
        answer = {**ANSWER, "proposals": [{**PROPOSAL, "parent": "r0"}, {**PROPOSAL, "parent": "no-such-run"}]}
        with mock.patch("harness_agent.analyze", lambda *a: answer), mock.patch("builtins.print"):
            harness.analyze_run("e0001", "opus-5.5")
        state = harness.experiments()
        self.assertEqual((state["e0002"]["parent"], state["e0003"]["parent"]), ("r0", "r1"))

    def test_a_failed_call_is_recorded_and_can_run_again(self) -> None:
        with mock.patch("harness_agent.analyze", side_effect=RuntimeError("boom")), mock.patch("builtins.print"):
            harness.analyze_run("e0001", "opus-5.5")
        self.assertEqual(harness.experiments()["e0001"]["state"], "analysis-failed")
        self.assertFalse(self.notes.exists())
        with mock.patch("builtins.print") as printed:
            harness.status(None)
        self.assertIn("boom", " ".join(str(c.args[0]) for c in printed.call_args_list))
        with mock.patch("harness_agent.analyze", lambda *a: dict(ANSWER)), mock.patch("builtins.print"):
            harness.analyze_run("e0001", "opus-5.5")
        self.assertEqual(harness.experiments()["e0001"]["state"], "analyzed")


if __name__ == "__main__":
    unittest.main()
