from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import harness_agent as ha
from test_harness import Base

import harness

PROPOSAL = {"target": "general", "model_profile": "chonk-fp8", "scenario": "min-nodes-1+moe-triton+eplb",
            "suite": "benchmarks/standard-mixed.tsv", "nodes": None, "hypothesis": "EPLB balances real text",
            "kind": "benchmark"}
ANSWER = {"notes": "Looked at: x.", "verdict": "within noise", "bottleneck": "H. Expert imbalance",
          "proposals": [PROPOSAL], "stop": False}


class AnswerTests(unittest.TestCase):
    def test_both_clis_get_every_tool_but_not_the_users_extensions(self) -> None:
        claude = ha.command("opus-5.5", "hi", "medium")
        self.assertIn("Bash", claude[claude.index("--allowedTools") + 1:])
        self.assertIn("--strict-mcp-config", claude)
        pi = ha.command("sol-6.2", "hi", "high")
        self.assertEqual((pi[pi.index("--tools") + 1], pi.count("--skill")), ("read,bash,edit,write,grep,find,ls", 2))
        self.assertTrue({"--no-extensions", "--no-skills", "--no-mcp"} <= set(pi))
        agy = ha.command("gemini-4-neon", "hi", "high", ["/logs"])
        self.assertEqual(agy[:3], ["agy", "-p", "hi"])
        self.assertTrue({"--dangerously-skip-permissions", "--disable-slash-commands"} <= set(agy))
        self.assertEqual(json.loads(agy[agy.index("--json-schema") + 1])["required"][0], "notes")
        self.assertEqual(agy[agy.index("--add-dir") + 1], "/logs")

    def test_the_sandbox_writes_only_its_folders_and_hides_slurm_and_instructions(self) -> None:
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        work, scratch, munge, token, state = temp / "work", temp / "scratch", temp / "munge", temp / "token", temp / "agent"
        for folder in (work, scratch, munge, state / "extensions"):
            folder.mkdir(parents=True)
        token.write_text("secret")
        rules = temp / "CLAUDE.md"  # the user's global instructions
        rules.write_text("run memo")
        with mock.patch.object(ha, "HIDDEN", (munge, token)), mock.patch.object(ha, "GLOBAL_INSTRUCTIONS", (rules,)), mock.patch.dict(ha.CLI_STATE, {"pi": ((state,), ("extensions",), ())}):
            prefix = ha.sandbox("pi", [work], scratch)
            with mock.patch("shutil.which", lambda name: None), self.assertRaisesRegex(RuntimeError, "bwrap"):
                ha.sandbox("pi", [work], scratch)
        pairs = list(pairwise(prefix))
        self.assertEqual(prefix[:4], ["bwrap", "--ro-bind", "/", "/"])
        for pair in (("--bind", str(work)), ("--bind", str(state)), ("--ro-bind", str(state / "extensions")),
                     ("--tmpfs", str(munge)), (str(scratch / "hidden-empty"), str(token)), (str(scratch / "hidden-empty"), str(rules))):
            self.assertIn(pair, pairs)
        self.assertTrue(any(b.endswith("instructions.md") for a, b in pairs if a == str(scratch / "hidden-empty")))
        self.assertIn("--unshare-pid", prefix)
        self.assertTrue(prefix[prefix.index("PATH") + 1].startswith(str(ha.SLURM_WRAPPERS)))  # Slurm through the wrappers
        self.assertNotIn("/run/munge", prefix)
        for name in ("UV_TOOL_DIR", "RUFF_CACHE_DIR"):  # uvx and ruff write to scratch, not $HOME or the repo
            self.assertTrue(prefix[prefix.index(name) + 1].startswith(str(scratch)))

    def test_answers_come_from_claude_structured_output_or_pi_text(self) -> None:
        envelope = json.dumps({"structured_output": ANSWER, "session_id": "s", "is_error": False})
        self.assertEqual(ha.answer("opus-5.5", envelope)["_meta"]["session_id"], "s")
        self.assertEqual(ha.answer("sol-6.2", f"thinking {{about}} it...\n{json.dumps(ANSWER)}\n")["verdict"], "within noise")
        agy = json.dumps({"status": "SUCCESS", "structured_output": ANSWER, "conversation_id": "c", "num_turns": 3})
        self.assertEqual(ha.answer("gemini-4-neon", agy)["_meta"]["conversation_id"], "c")
        with self.assertRaisesRegex(RuntimeError, "agent error"):
            ha.answer("gemini-4-neon", json.dumps({"status": "ERROR", "response": "quota"}))

    def test_invalid_answers_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            ha.validate({"notes": ""})
        with self.assertRaisesRegex(ValueError, "kind"):
            ha.validate({**ANSWER, "proposals": [{**PROPOSAL, "kind": "rewrite"}]})
        with self.assertRaisesRegex(ValueError, "at most 2"):
            ha.validate({**ANSWER, "proposals": [PROPOSAL] * 3})


class AnalyzeRunTests(Base):
    def setUp(self) -> None:
        super().setUp()
        run = harness.RESULTS / "r1"
        run.mkdir(parents=True)
        (run / "manifest.json").write_text(json.dumps({"run_id": "r1", "slurm": {"job_id": "5"},
                                                       "scenario": {"model_profile": "chonk-fp8"}}))
        for target, value in {"frontier.position": lambda run_id, target=None: {"verdict": "first"},
                              "harness_agent.prompt": lambda *a: "prompt"}.items():
            self.enterContext(mock.patch(target, value))
        self.enterContext(mock.patch.dict(os.environ, {"NOTES_ROOT": str(self.temp / "notes")}))
        harness.append("e0001", "done", run_id="r1", model_profile="chonk-fp8", scenario="s", suite="x", target="general")
        self.notes = self.temp / "notes" / "r1" / "NOTES.md"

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
