from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import agentx
from benchmark import load_suite


def stats(**values: float) -> dict[str, float]:
    return {"unit": "ms", **values}


class AgentXSuiteTests(unittest.TestCase):
    def test_suite_points_have_only_the_agentx_columns(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "agentx.tsv")

        for point in points:
            self.assertEqual(point["driver"], agentx.DRIVER)
            self.assertTrue(point["dataset"].endswith("_256k"))
            self.assertNotIn("input_len", point)
            self.assertLessEqual(point["warmup_duration"], point["duration"])
            self.assertGreaterEqual(point["warmup_duration"], agentx.MIN_DURATION)
            self.assertEqual(point["passes"], 1)

    def test_rejects_a_row_without_duration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite.tsv"
            suite.write_text(
                "name\tscenario\tdriver\tdataset\tconcurrency\tduration\twarmup_duration\n"
                "a\tagentx\tagentx\tsome_dataset\t4\t\t60\n"
            )

            with self.assertRaisesRegex(ValueError, "agentx points need duration"):
                load_suite(suite)

    def test_rejects_a_replay_shorter_than_the_harness_minimum(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite.tsv"
            suite.write_text(
                "name\tscenario\tdriver\tdataset\tconcurrency\tduration\twarmup_duration\n"
                f"a\tagentx\tagentx\tsome_dataset\t4\t1800\t{agentx.MIN_DURATION - 1}\n"
            )

            with self.assertRaisesRegex(ValueError, "warmup_duration must be at least"):
                load_suite(suite)

    def test_serve_rows_still_need_their_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite.tsv"
            suite.write_text("name\tscenario\tconcurrency\nx\ttest\t4\n")

            with self.assertRaisesRegex(ValueError, "suite is missing columns: input_len"):
                load_suite(suite)


class AgentXRunTests(unittest.TestCase):
    def test_download_is_the_only_step_with_hub_access(self) -> None:
        points = [
            {"driver": agentx.DRIVER, "dataset": "traces_256k"},
            {"driver": agentx.DRIVER, "dataset": "traces_256k"},
            {"name": "decode-c1"},
        ]

        command, env = agentx.download(Path("/tmp/env/bin/agentx"), points, Path("/cache/agentx"))

        self.assertEqual(command[0], "/tmp/env/bin/python")
        self.assertEqual(command[3:], ["traces_256k"])
        self.assertEqual((env["HF_HUB_OFFLINE"], env["HF_DATASETS_OFFLINE"]), ("0", "0"))
        self.assertNotIn("HF_HUB_OFFLINE", agentx.environment(Path("/cache/agentx")))

    def test_result_maps_aiperf_metrics(self) -> None:
        export = {
            "request_count": {"avg": 420},
            "input_sequence_length": {"sum": 840000},
            "request_throughput": {"unit": "requests/sec", "avg": 1.5},
            "output_token_throughput": {"unit": "tokens/sec", "avg": 600.0},
            "total_token_throughput": {"unit": "tokens/sec", "avg": 90000.0},
            "time_to_first_token": stats(avg=900.0, p50=700.0, p90=1500.0, p99=4000.0),
            "inter_token_latency": stats(avg=25.0, p50=24.0, p90=30.0, p99=45.0),
        }
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / agentx.RESULT_FILE).write_text(json.dumps(export))

            result, input_tokens = agentx.load_result(output_dir, {"name": "agentx-c4"})

        self.assertEqual(result["mean_ttft_ms"], 900.0)
        self.assertEqual(result["p99_tpot_ms"], 45.0)
        self.assertEqual(result["output_throughput"], 600.0)
        self.assertEqual((result["completed"], input_tokens), (420, 840000))

    def test_result_names_a_missing_metric(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / agentx.RESULT_FILE).write_text("{}")

            with self.assertRaisesRegex(RuntimeError, "no request_throughput.avg"):
                agentx.load_result(output_dir, {"name": "agentx-c4"})

    def test_the_pass_record_keeps_the_speed_each_session_sees(self) -> None:
        export = {"output_token_throughput_per_user": stats(avg=40.0, p50=42.0, p90=30.0, p99=12.0),
                  "submission_valid": True}
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            (output_dir / agentx.RESULT_FILE).write_text(json.dumps(export))
            record = agentx.per_user(output_dir)
        self.assertEqual(record, {"output_tok_s_per_user": {"avg": 40.0, "p50": 42.0, "p90": 30.0, "p99": 12.0},
                                  "submission_valid": True})


if __name__ == "__main__":
    unittest.main()
