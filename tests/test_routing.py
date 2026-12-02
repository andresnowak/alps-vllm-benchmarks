from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import routing
import routing_analysis as ra
from benchmark import chat_only_points, load_suite
from scenario import resolve_scenario, validate_server


def response(routes: np.ndarray, prompt: int, completion: int) -> dict:
    buffer = io.BytesIO()
    np.save(buffer, routes)
    return {"choices": [{"routed_experts": base64.b64encode(buffer.getvalue()).decode()}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}


class SuiteTests(unittest.TestCase):
    def test_the_routing_suite_has_every_source_for_prefill_and_decode(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "routing.tsv")
        self.assertTrue(all(p["driver"] == routing.DRIVER and p["passes"] == 1 for p in points))
        prefill = {p["dataset"] for p in points if p["output_len"] == 1}
        decode = {p["dataset"] for p in points if p["output_len"] > 1}
        self.assertEqual(prefill, decode)
        self.assertTrue({"random", "mixed", "web_en", "web_zh", "code", "math", "chat"} <= prefill)

    def test_routing_points_do_not_mix_with_timed_points(self) -> None:
        rows = ["name\tscenario\tdriver\tdataset\tinput_len\toutput_len\tprompts\twarmup_prompts\tconcurrency",
                "a\trouting\trouting\trandom\t1024\t1\t256\t\t64",
                "b\tconcurrency\t\trandom\t1024\t128\t128\t16\t16"]
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory) / "suite.tsv"
            suite.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, "cannot share a suite"):
                load_suite(suite)

    def test_routing_points_run_on_a_model_without_a_chat_template(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "routing.tsv")
        self.assertEqual(chat_only_points(points, ROOT / "datasets"), [])


class CaptureTests(unittest.TestCase):
    def test_prompt_and_output_rows_split_at_the_prompt_length(self) -> None:
        routes = np.arange(9 * 3 * 2, dtype=np.uint8).reshape(9, 3, 2)
        prefill, decode = routing.split_routing(response(routes, prompt=6, completion=4))
        self.assertEqual(prefill.shape, (6, 3, 2))
        self.assertEqual(decode.shape, (3, 3, 2))

    def test_a_wrong_row_count_is_an_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "expected 9"):
            routing.split_routing(response(np.ones((8, 3, 2), np.uint8), prompt=6, completion=4))

    def test_dense_layers_are_the_all_zero_ones(self) -> None:
        routes = np.ones((5, 4, 2), np.uint8)
        routes[:, 0] = 0
        np.testing.assert_array_equal(routing.moe_layers(routes), [1, 2, 3])

    def test_the_expert_count_comes_from_the_model_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text(json.dumps({"n_routed_experts": 256}))
            self.assertEqual(routing.expert_count(Path(directory)), 256)
            (Path(directory) / "config.json").write_text(json.dumps({"hidden_size": 8}))
            with self.assertRaisesRegex(ValueError, "not an MoE model"):
                routing.expert_count(Path(directory))

    def test_capture_refuses_pipeline_parallelism(self) -> None:
        resolved = resolve_scenario("tp1-pp4+min-nodes-1+routing-capture", "cuda", "chonk")
        with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
            validate_server(resolved, resolved["environment"])
        resolved = resolve_scenario("min-nodes-1+routing-capture", "cuda", "chonk")
        validate_server(resolved, resolved["environment"])
        self.assertIs(resolved["server"]["enable-prefix-caching"], True)


class AnalysisTests(unittest.TestCase):
    def test_counts_per_layer_and_expert(self) -> None:
        routes = np.array([[[0, 1], [2, 3]], [[0, 2], [2, 1]]], np.uint8)  # 2 tokens, 2 layers, top 2
        np.testing.assert_array_equal(ra.expert_counts(routes, 4), [[2, 1, 1, 0], [0, 1, 2, 1]])

    def test_the_multiplier_is_the_busiest_rank_against_the_mean(self) -> None:
        counts = np.array([[3, 1, 0, 0], [1, 1, 1, 1]])
        # EP2: layer 0 loads (4, 0), layer 1 (2, 2): busiest sum 6, mean sum 4.
        self.assertEqual(ra.imbalance(counts, 2), {"multiplier": 1.5, "worst_layer": 0, "worst_layer_ratio": 2.0})

    def test_fan_out_counts_the_ranks_a_token_reaches(self) -> None:
        routes = np.array([[[0, 1]], [[0, 2]]], np.uint8)
        self.assertEqual(ra.fan_out(routes, 4, 2), 1.5)
        self.assertEqual(ra.fan_out(routes, 4, 4), 2.0)

    def test_steps_need_enough_tokens_and_repeat_with_a_seed(self) -> None:
        routes = np.random.default_rng(1).integers(0, 16, (500, 3, 2), dtype=np.uint8)
        self.assertIsNone(ra.step_multipliers(routes, 16, 1000, True, np.random.default_rng(0)))
        first = ra.step_multipliers(routes, 16, 64, False, np.random.default_rng(0))
        self.assertEqual(first, ra.step_multipliers(routes, 16, 64, False, np.random.default_rng(0)))
        self.assertGreater(first[8]["p50"], first[2]["p50"])

    def test_divergence_is_zero_for_the_same_routing_and_one_for_disjoint(self) -> None:
        a, b = np.array([[1, 1, 0, 0]]), np.array([[0, 0, 1, 1]])
        self.assertEqual(ra.js_divergence(a, a), 0.0)
        self.assertAlmostEqual(ra.js_divergence(a, b), 1.0)

    def test_a_summary_covers_every_ep_size(self) -> None:
        routes = np.random.default_rng(2).integers(0, 16, (3000, 3, 2), dtype=np.uint8)
        summary = ra.summarize(routes, ra.expert_counts(routes, 16), np.array([3000]), np.array([3, 4, 5]), "prefill")
        self.assertEqual(sorted(summary["imbalance"]), [2, 4, 8, 16])
        self.assertEqual(sorted(summary["hot_experts"]["top_by_layer"]), [3, 4, 5])
        self.assertIsNone(summary["steps"][8192])
        empty = routes[:0]
        self.assertEqual(ra.summarize(empty, ra.expert_counts(empty, 16), np.array([]), np.array([3]), "decode"),
                         {"tokens": 0})


if __name__ == "__main__":
    unittest.main()
