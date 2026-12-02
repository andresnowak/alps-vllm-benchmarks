from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_replay
from benchmark import chat_only_points, load_suite, make_warmup_point

LINES = [
    {"stream": "english-5shot", "task": "mmlu_x", "kind": "score", "context": "Q?", "continuations": [" A", " B"]},
    {"stream": "english-0shot", "task": "winogrande", "kind": "score", "pairs": [["The cat", " sat"], ["The dog", " sat"]]},
    {"stream": "uncheatable", "task": "u", "kind": "rolling", "context": "a document"},
    {"stream": "code", "task": "humaneval", "kind": "generate", "context": "def f():", "stop": ["\nclass"],
     "temperature": 0.8, "top_p": 0.95, "output_tokens": [10, 20]},
]


class EvalReplayTests(unittest.TestCase):
    def test_the_suite_loads_as_eval_points_with_a_warmup_share(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "eval.tsv")
        self.assertTrue(all(p["driver"] == eval_replay.DRIVER and p["share"] == 0.1 for p in points))
        self.assertTrue(make_warmup_point(points[0])["warmup"])
        # They send raw completions, so a base model without a chat template runs them.
        self.assertEqual(chat_only_points(points, ROOT / "datasets"), [])

    def test_requests_are_sent_as_the_harness_sends_them(self) -> None:
        sent = [request for line in LINES for request in eval_replay.payloads(line, "m")]
        self.assertEqual([r[0] for r in sent], ["score"] * 5 + ["generate"] * 2)
        self.assertEqual(sent[0][1]["prompt"], "Q? A")
        self.assertEqual(sent[2][1]["prompt"], "The cat sat")
        self.assertTrue(all(r[1]["echo"] and r[1]["max_tokens"] == 1 for r in sent[:5]))
        self.assertFalse(sent[4][1]["add_special_tokens"])  # a rolling window brings its own context
        # A generation runs exactly its reference length: no stop strings, each sample its own seed.
        generation = sent[6][1]
        self.assertEqual((generation["max_tokens"], generation["ignore_eos"], generation["seed"], sent[6][2]),
                         (20, True, eval_replay.SEED + 1, 20))
        self.assertNotIn("stop", generation)

    def test_a_pass_and_its_warmup_take_different_questions_and_the_same_ones_every_time(self) -> None:
        lines = [{"stream": "s", "task": "t", "kind": "rolling", "context": str(i)} for i in range(2000)]
        passing = eval_replay.chosen(lines, 0.1, warmup=False)
        warmup = eval_replay.chosen(lines, 0.05, warmup=True)
        self.assertEqual(passing, eval_replay.chosen(lines, 0.1, warmup=False))
        self.assertFalse({line["context"] for line in passing} & {line["context"] for line in warmup})
        self.assertAlmostEqual(len(passing) / len(lines), 0.1, delta=0.03)

    def test_the_result_has_the_summary_measures_and_a_failed_request_fails_the_pass(self) -> None:
        records = [{"stream": "a", "kind": "score", "start": 0.0, "end": 0.5, "prompt_tokens": 100, "completion_tokens": 1},
                   {"stream": "b", "kind": "generate", "start": 0.0, "end": 2.0, "prompt_tokens": 50, "completion_tokens": 100}]
        result = eval_replay.summarize(records, [], 2)
        self.assertEqual((result["duration"], result["total_input_tokens"], result["mean_ttft_ms"], result["mean_tpot_ms"]),
                         (2.0, 150, 500.0, 20.0))
        self.assertEqual(result["streams"]["b"]["elapsed_s"], 2.0)
        with self.assertRaisesRegex(RuntimeError, "completed=1/2, failed=1"):
            path = ROOT / "tests" / "_eval_result.json"
            try:
                path.write_text('{"completed": 1, "failed": 1, "planned": 2, "first_error": "x"}')
                eval_replay.load_result(path, {"name": "eval-c8"})
            finally:
                path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
