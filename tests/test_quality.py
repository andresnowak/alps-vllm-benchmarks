from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import frontier
import loop_config
import quality
import scenario
from test_frontier import BASE, run

LOGPROBS = [-0.5, -1.0, -2.0, -0.1]
CONFIG = {"quality_max_logprob_diff": 0.02, "quality_min_top1_agreement": 0.99, "quality_max_accuracy_drop": 0.03}


def check(shift: float = 0.0, gsm8k_wrong: int = 0, top: str = "a") -> dict:
    return {"drift": {"t": {"tokens": "h", "logprobs": [v + shift for v in LOGPROBS], "top": [top] * 4}},
            "gsm8k": {f"q{i}": i >= gsm8k_wrong for i in range(100)}, "humaneval": {"h0": True}}


class QualityTests(unittest.TestCase):
    def test_the_same_outputs_pass_and_drift_or_lost_answers_fail(self) -> None:
        same = quality.compare(check(), check())
        self.assertEqual((same["mean_abs_logprob_diff"], same["top1_agreement"], same["drift_tokens"]), (0.0, 1.0, 4))
        self.assertEqual(quality.judge(same, CONFIG), ("passed", []))
        drifted = quality.compare(check(shift=0.1, top="b"), check())
        status, reasons = quality.judge(drifted, CONFIG)
        self.assertEqual((status, len(reasons)), ("failed", 2))
        worse = quality.compare(check(gsm8k_wrong=10), check())
        self.assertEqual((worse["gsm8k"]["change"], worse["gsm8k"]["lost"]), (-0.1, 10))
        self.assertEqual(quality.judge(worse, CONFIG)[0], "failed")

    def test_texts_tokenized_differently_are_left_out(self) -> None:
        other = check()
        other["drift"]["t"]["tokens"] = "other"
        self.assertEqual(quality.compare(other, check())["retokenized"], ["t"])
        self.assertEqual(quality.judge(quality.compare(other, check()), CONFIG),
                         ("unchecked", ["no drift token in common with the reference"]))

    def test_answers_are_scored_as_the_harness_scores_them(self) -> None:
        self.assertTrue(quality.gsm8k_correct(" 9 * 2 = 18\n#### 18\n\n", "18"))
        self.assertTrue(quality.gsm8k_correct("so the answer is 1,000.", "1000"))
        self.assertFalse(quality.gsm8k_correct("#### 17", "18"))
        line = {"prompt": "def add(a, b):\n", "test": "def check(f):\n    assert f(1, 2) == 3\n", "entry_point": "add"}
        self.assertTrue(quality.humaneval_passed(line, "    return a + b\n"))
        self.assertFalse(quality.humaneval_passed(line, "    return a - b\n"))
        with unittest.mock.patch.object(quality, "TEST_SECONDS", 1):
            self.assertFalse(quality.humaneval_passed(line, "    while True:\n        pass\n"))
        self.assertFalse(quality.humaneval_passed(line, "    return len(bytearray(8 << 30))\n"))  # memory limit
        self.assertFalse(quality.humaneval_passed(line, "    return input()\n"))  # no stdin

    def test_a_drift_record_keeps_the_log_probabilities_after_the_first_token(self) -> None:
        # The last token is the one generated: it differs between setups and is not part of the text.
        record = quality.drift_record({"tokens": ["a", "b", "c", "gen"], "token_logprobs": [None, -0.123456, -2.0, -0.7],
                                       "top_logprobs": [None, {"b": -0.1, "x": -3.0}, {"z": -0.5, "c": -2.0}, {"gen": -0.7}]})
        self.assertEqual((record["logprobs"], record["top"]), ([-0.12346, -2.0], ["b", "z"]))
        other = quality.drift_record({"tokens": ["a", "b", "c", "else"], "token_logprobs": [None, -0.1, -2.0, -0.2],
                                      "top_logprobs": [None, {"b": -0.1}, {"c": -2.0}, {"else": -0.2}]})
        self.assertEqual(record["tokens"], other["tokens"])
        # A PD decode server has no prompt log-probabilities: kept as None, skipped by the comparison.
        pd = quality.drift_record({"tokens": ["a", "b", "c", "gen"], "token_logprobs": [None, None, None, -0.7],
                                   "top_logprobs": [None, None, None, {"gen": -0.7}]})
        self.assertEqual(pd["logprobs"], [None, None])
        self.assertEqual(quality.compare({**check(), "drift": {"t": pd}}, {**check(), "drift": {"t": pd}})["drift_tokens"], 0)


class FrontierQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.results = Path(folder.name)
        patcher = unittest.mock.patch.object(frontier, "RESULTS", self.results)
        patcher.start()
        self.addCleanup(patcher.stop)
        config = self.results / "config.json"
        config.write_text(json.dumps({"quality_reference": {"chonk": "ref"}}))
        patcher = unittest.mock.patch.object(loop_config, "PATH", config)
        patcher.start()
        self.addCleanup(patcher.stop)
        frontier.compared.cache_clear()
        quality.load.cache_clear()

    def checked_run(self, run_id: str, points: dict, scenario: str, result: dict | None) -> dict:
        manifest = run(run_id, points)
        manifest["scenario"]["id"] = scenario
        if result is not None:
            manifest["quality"] = {"file": quality.FILE}
            (self.results / run_id).mkdir()
            with gzip.open(self.results / run_id / quality.FILE, "wt") as stream:
                json.dump(result, stream)
        return manifest

    def test_a_faster_setup_with_other_outputs_cannot_move_the_frontier_or_block_others(self) -> None:
        ref = self.checked_run("ref", {"c16": (20.0, 1600.0)}, "base", check())
        kv = self.checked_run("kv", {"c16": (20.0, 2400.0)}, "kv-fp8", check(shift=0.1))
        result = frontier.position("kv", [ref, kv])
        self.assertTrue(result["verdict"].startswith("output check failed"), result["verdict"])
        self.assertEqual(result["quality"]["from"], "kv")
        # A later run of a passing setup is judged against the reference, not the failed one.
        seqs = self.checked_run("seqs", {"c16": (20.0, 2000.0)}, "seqs", check(shift=0.001))
        self.assertEqual(frontier.position("seqs", [ref, kv, seqs])["verdict"], "moved the frontier")

    def test_a_check_that_could_not_run_or_was_cut_off_is_unchecked_not_failed(self) -> None:
        ref = self.checked_run("ref", {"c16": (20.0, 1600.0)}, "base", check())
        down = self.checked_run("down", {"c16": (20.0, 2400.0)}, "crashed", {**check(), "errors": 3, "first_error": "x"})
        result = frontier.position("down", [ref, down])
        self.assertEqual(result["quality"]["status"], "unchecked")
        self.assertTrue(result["verdict"].startswith("moved the frontier (output check: down check had 3 failed"))
        cut = self.checked_run("cut", {"c16": (20.0, 2400.0)}, "cut", check())
        (self.results / "cut" / quality.FILE).write_bytes(b"\x1f\x8b truncated")
        self.assertEqual(frontier.quality_of(cut, [ref], loop_config.settings())["status"], "unchecked")

    def test_a_run_without_a_check_takes_its_scenarios_check_or_says_it_has_none(self) -> None:
        ref = self.checked_run("ref", {"c16": (20.0, 1600.0)}, "base", check())
        old = self.checked_run("a-old", {"c16": (20.0, 2400.0)}, "kv-fp8", None)
        later = self.checked_run("b-check", {"c1": (10.0, 10.0)}, "kv-fp8", check(shift=0.1))
        self.assertEqual(frontier.quality_of(old, [ref, later], loop_config.settings())["from"], "b-check")
        bare = self.checked_run("bare", {"c16": (20.0, 2400.0)}, "other", None)
        self.assertIn("(output check: no output check of this scenario)", frontier.position("bare", [ref, bare])["verdict"])


class Fp8KvBlockTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = unittest.mock.patch.object(loop_config, "PATH", Path("/nonexistent/config.json"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_an_fp8_kv_cache_is_blocked_unless_the_model_is_known_to_support_it(self) -> None:
        resolved = scenario.resolve_scenario("min-nodes-1+moe-triton+steps-16384+prefix-caching+server-kv-cache-fp8",
                                             "cuda", "chonk-fp8")
        self.assertEqual(scenario.unsupported_fp8_kv(resolved, "chonk-fp8"), ["server"])
        pd = {"server": {}, "deployments": {"prefill": {"server": {}}, "decode": {"server": {"kv-cache-dtype": "fp8_e4m3"}}}}
        self.assertEqual(scenario.unsupported_fp8_kv(pd, "chonk-fp8"), ["decode"])
        self.assertEqual(scenario.unsupported_fp8_kv({"server": {"kv-cache-dtype": "auto"}}, "chonk-fp8"), [])
        supported = ({"constraints": {"fp8_kv_cache": True}}, None)
        with unittest.mock.patch.object(scenario, "load_model_layer", return_value=supported):
            self.assertEqual(scenario.unsupported_fp8_kv(resolved, "chonk-fp8"), [])

    def test_a_blocked_setup_neither_moves_the_frontier_nor_is_a_rival(self) -> None:
        fast = run("fp8kv", {"c16": (20.0, 2400.0)})
        fast["scenario"]["server"] = {"kv-cache-dtype": "fp8"}
        self.assertTrue(frontier.position("fp8kv", [BASE, fast])["verdict"].startswith("blocked: FP8 KV cache"))
        better = run("better", {"c16": (20.0, 2000.0)})
        self.assertEqual(frontier.position("better", [BASE, fast, better])["verdict"], "moved the frontier")


if __name__ == "__main__":
    unittest.main()
