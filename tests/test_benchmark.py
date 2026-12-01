from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark import (
    BENCHER_MEASURES,
    MIN_PERCENTILE_SAMPLES,
    aggregate_measurements,
    archive_reproduction_bundle,
    build_benchmark_command,
    chat_only_points,
    kv_cache_tokens,
    load_benchmark_result,
    load_suite,
    make_warmup_point,
    measured_passes,
    publish_jit_cache_after_warmup,
    resolve_datasets,
    run_bench_client,
    run_with_heartbeat,
    verify_token_alignment,
)
from provenance import artifact_inventory
from script_utils import canonical_sha256, file_sha256


class BenchmarkStatisticsTests(unittest.TestCase):
    def test_standard_suite_has_enough_requests_for_p99(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "standard.tsv")

        self.assertTrue(points)
        self.assertTrue(
            all(point["prompts"] >= MIN_PERCENTILE_SAMPLES for point in points)
        )

    def test_standard_suite_uses_two_wave_warmup_counts(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "standard.tsv")

        for point in points:
            expected = min(
                point["prompts"],
                max(16, 2 * point["concurrency"]),
            )
            self.assertEqual(point["warmup_prompts"], expected)
            warmup = make_warmup_point(point)
            self.assertEqual(warmup["prompts"], expected)
            self.assertEqual(warmup["measurement_prompts"], point["prompts"])

    def test_standard_suite_repeats_only_the_decode_points(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "standard.tsv")

        for point in points:
            expected = 3 if point["name"].startswith("decode-") else 1
            self.assertEqual(measured_passes(point, 3), expected, point["name"])

    def test_long_context_suite_targets_production_capacity(self) -> None:
        points = load_suite(ROOT / "benchmarks" / "long-context.tsv")

        self.assertEqual(
            [point["input_len"] for point in points],
            [32768, 131072, 262144],
        )
        self.assertTrue(
            all(
                point["input_len"] + point["output_len"] < 524288
                for point in points
            )
        )

    def test_warmup_must_reach_requested_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "suite.tsv"
            suite.write_text(
                "name\tscenario\tinput_len\toutput_len\tprompts\t"
                "warmup_prompts\tconcurrency\n"
                "invalid\ttest\t32\t8\t100\t3\t4\n"
            )

            with self.assertRaisesRegex(
                ValueError,
                "warmup_prompts must reach concurrency",
            ):
                load_suite(suite)

    def test_one_pass_has_no_spread(self) -> None:
        summary, bencher = aggregate_measurements(
            "point", [{field: 10.0 for field in BENCHER_MEASURES}]
        )

        for field, measure in BENCHER_MEASURES.items():
            self.assertEqual(summary[field], 10.0)
            self.assertIsNone(summary[f"{field}_sample_stddev"])
            self.assertEqual(bencher[measure], {"value": 10.0})

    def test_random_token_points_default_to_one_pass(self) -> None:
        self.assertEqual(measured_passes({"dataset": "random"}, 3), 1)
        self.assertEqual(measured_passes({"dataset": "mixed"}, 3), 3)
        self.assertEqual(measured_passes({"dataset": "chat", "driver": "multi-turn"}, 3), 3)
        self.assertEqual(measured_passes({"driver": "agentx"}, 3), 3)
        self.assertEqual(measured_passes({"dataset": "random", "passes": 2}, 3), 2)

    def test_suite_passes_column(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory) / "suite.tsv"
            header = "name\tscenario\tinput_len\toutput_len\tprompts\twarmup_prompts\tconcurrency\tpasses\n"
            suite.write_text(header + "a\tdecode\t256\t128\t128\t16\t8\t2\nb\tdecode\t256\t128\t128\t16\t8\t\n")
            points = load_suite(suite)
            self.assertEqual(points[0]["passes"], 2)
            self.assertNotIn("passes", points[1])

            suite.write_text(header + "a\tdecode\t256\t128\t128\t16\t8\t0\n")
            with self.assertRaisesRegex(ValueError, "passes must be at least 1"):
                load_suite(suite)

    def test_repetitions_emit_mean_and_sample_standard_deviation(self) -> None:
        results = [
            {field: 10.0 for field in BENCHER_MEASURES},
            {field: 14.0 for field in BENCHER_MEASURES},
        ]

        summary, bencher = aggregate_measurements("point", results)

        for field, measure in BENCHER_MEASURES.items():
            self.assertEqual(summary[field], 12.0)
            self.assertAlmostEqual(
                summary[f"{field}_sample_stddev"],
                8.0**0.5,
            )
            self.assertEqual(bencher[measure]["value"], 12.0)
            self.assertAlmostEqual(
                bencher[measure]["lower_value"],
                12.0 - 8.0**0.5,
            )
            self.assertAlmostEqual(
                bencher[measure]["upper_value"],
                12.0 + 8.0**0.5,
            )



class InputRangeRatioTests(unittest.TestCase):
    def write_suite(self, ratio: str, dataset: str = "") -> Path:
        directory = Path(tempfile.mkdtemp())
        suite = directory / "suite.tsv"
        suite.write_text(
            "name\tscenario\tdataset\tinput_len\toutput_len\tprompts\twarmup_prompts\tconcurrency\tinput_range_ratio\n"
            f"p\tprefill\t{dataset}\t8192\t1\t128\t16\t4\t{ratio}\n"
        )
        return suite

    def test_the_ratio_reaches_vllm_bench_for_inputs_only(self) -> None:
        from benchmark import build_benchmark_command

        point = load_suite(self.write_suite("0.5"))[0]
        args = mock.Mock(base_url="http://x", served_model_name="m", model="m")
        command = build_benchmark_command(args, point, Path("r.json"), label="p", warmups=0)

        flag = command.index("--random-range-ratio")
        self.assertEqual(json.loads(command[flag + 1]), {"input": 0.5, "output": 0.0})

    def test_output_range_ratio_spreads_the_answers(self) -> None:
        from benchmark import build_benchmark_command

        directory = Path(tempfile.mkdtemp())
        suite = directory / "suite.tsv"
        suite.write_text(
            "name\tscenario\tinput_len\toutput_len\tprompts\twarmup_prompts\tconcurrency\tinput_range_ratio\toutput_range_ratio\n"
            "both\tdecode\t1024\t512\t160\t32\t16\t0.2\t0.2\n"
            "out\tdecode\t1024\t512\t160\t32\t16\t\t0.2\n"
            "fixed\tdecode\t1024\t512\t160\t32\t16\t\t\n"
        )
        args = mock.Mock(base_url="http://x", served_model_name="m", model="m")
        ratios = []
        for point in load_suite(suite):
            command = build_benchmark_command(args, point, Path("r.json"), label="p", warmups=0)
            flag = "--random-range-ratio"
            ratios.append(json.loads(command[command.index(flag) + 1]) if flag in command else None)
        self.assertEqual(ratios, [{"input": 0.2, "output": 0.2}, {"input": 0.0, "output": 0.2}, None])

    def test_bad_ratios_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            load_suite(self.write_suite("1.5"))
        with self.assertRaisesRegex(ValueError, "needs random prompts"):
            load_suite(self.write_suite("0.5", dataset="mixed"))

    def test_request_rate_sends_poisson_arrivals_and_only_caps_concurrency(self) -> None:
        directory = Path(tempfile.mkdtemp())
        suite = directory / "suite.tsv"
        suite.write_text(
            "name\tscenario\tinput_len\toutput_len\tprompts\twarmup_prompts\tconcurrency\trequest_rate\n"
            "poisson\tconcurrency\t8192\t256\t120\t16\t256\t2.5\n"
            "fixed\tdecode\t1024\t512\t100\t16\t16\t\n"
        )
        poisson, fixed = load_suite(suite)
        self.assertEqual(poisson["request_rate"], 2.5)
        self.assertNotIn("request_rate", fixed)
        args = mock.Mock(base_url="http://x", served_model_name="m", model="m", dataset_dir=directory)
        command = build_benchmark_command(args, poisson, directory / "r.json", label="l", warmups=1)
        self.assertEqual(command[command.index("--request-rate") + 1], "2.5")
        command = build_benchmark_command(args, fixed, directory / "r.json", label="l", warmups=1)
        self.assertNotIn("--request-rate", command)

    def test_random_prefix_len_puts_one_shared_random_prefix_before_every_prompt(self) -> None:
        directory = Path(tempfile.mkdtemp())
        suite = directory / "suite.tsv"
        suite.write_text(
            "name\tscenario\tinput_len\toutput_len\tprompts\twarmup_prompts\tconcurrency\trandom_prefix_len\n"
            "agentic\tprefill\t10000\t1\t100\t8\t8\t100000\n"
            "plain\tprefill\t8192\t1\t100\t16\t16\t\n"
        )
        agentic, plain = load_suite(suite)
        self.assertEqual(agentic["random_prefix_len"], 100000)
        self.assertNotIn("random_prefix_len", plain)
        args = mock.Mock(base_url="http://x", served_model_name="m", model="m", dataset_dir=directory)
        command = build_benchmark_command(args, agentic, directory / "r.json", label="l", warmups=1)
        self.assertEqual(command[command.index("--random-prefix-len") + 1], "100000")
        command = build_benchmark_command(args, plain, directory / "r.json", label="l", warmups=1)
        self.assertNotIn("--random-prefix-len", command)

    def check_total(self, observed: int, ratio: float | None) -> None:
        result = Path(tempfile.mkdtemp()) / "result.json"
        result.write_text(json.dumps({"completed": 16, "failed": 0, "total_input_tokens": observed}))
        point = {"name": "p", "prompts": 16}
        if ratio is not None:
            point["input_range_ratio"] = ratio
        load_benchmark_result(result, point, 8192)

    def test_spread_lengths_pass_the_length_check_within_the_ratio(self) -> None:
        # 16 prompts of 8192 +- 75%: the total drifts by design, but not beyond the range.
        self.check_total(16 * 8192 + 863, 0.75)
        with self.assertRaisesRegex(RuntimeError, "input length mismatch"):
            self.check_total(16 * 8192 * 2, 0.75)
        with self.assertRaisesRegex(RuntimeError, "input length mismatch"):
            self.check_total(16 * 8192 + 863, None)


class KvCacheTokensTests(unittest.TestCase):
    def test_engines_with_and_without_a_dp_index_are_both_read(self) -> None:
        logdir = Path(tempfile.mkdtemp())
        (logdir / "serve-server-node0.log").write_text(
            "(EngineCore_DP0 pid=1) INFO GPU KV cache size: 1,234 tokens\n"
            "(EngineCore_DP1 pid=2) INFO GPU KV cache size: 5,678 tokens\n"
        )
        # One engine (DP1, e.g. TP4 x PP4) has no DP index in its log prefix.
        (logdir / "serve-decode-node0.log").write_text(
            "(EngineCore pid=3) INFO GPU KV cache size: 91,011 tokens\n"
        )
        self.assertEqual(
            kv_cache_tokens(logdir),
            {"server": {"0": 1234, "1": 5678}, "decode": {"0": 91011}},
        )


class RealTextPromptTests(unittest.TestCase):
    def suite(self, directory: Path, dataset: str) -> list[dict]:
        path = directory / "suite.tsv"
        path.write_text(
            "name\tscenario\tdataset\tinput_len\toutput_len\tprompts\twarmup_prompts\tconcurrency\n"
            f"p\tprefill\t{dataset}\t1024\t32\t100\t16\t8\n"
        )
        return load_suite(path)

    def prompts(self, directory: Path, name: str, rows: int) -> Path:
        path = directory / name
        path.write_text("".join(json.dumps({"prompt": f"text {i}"}) + "\n" for i in range(rows)))
        return path

    def test_an_empty_dataset_column_means_random_prompts(self) -> None:
        directory = Path(tempfile.mkdtemp())
        [point] = self.suite(directory, "")
        self.assertEqual(point["dataset"], "random")
        self.assertEqual(resolve_datasets([point], directory), {})
        args = mock.Mock(base_url="http://x", served_model_name="m", model="m", dataset_dir=directory)
        command = build_benchmark_command(args, point, directory / "r.json", label="p", warmups=1)
        self.assertEqual(command[command.index("--dataset-name") + 1], "random")
        self.assertIn("--input-len", command)

    def test_a_named_dataset_reads_its_prompt_file_without_a_second_template(self) -> None:
        directory = Path(tempfile.mkdtemp())
        [point] = self.suite(directory, "web_en")
        path = self.prompts(directory, "web_en-in1024.jsonl", 100)
        self.assertEqual(resolve_datasets([point], directory), {"p": {"file": path.name, "sha256": file_sha256(path)}})
        args = mock.Mock(base_url="http://x", served_model_name="m", model="m", dataset_dir=directory)
        command = build_benchmark_command(args, point, directory / "r.json", label="p", warmups=1)
        self.assertEqual(command[command.index("--dataset-name") + 1], "custom")
        self.assertEqual(command[command.index("--dataset-path") + 1], str(path))
        self.assertIn("--skip-chat-template", command)
        self.assertNotIn("--input-len", command)

    def test_a_missing_or_short_prompt_file_stops_the_run(self) -> None:
        directory = Path(tempfile.mkdtemp())
        [point] = self.suite(directory, "code")
        with self.assertRaisesRegex(ValueError, "missing; build it with make-dataset.py"):
            resolve_datasets([point], directory)
        self.prompts(directory, "code-in1024.jsonl", 99)
        with self.assertRaisesRegex(ValueError, "has 99 of 100 prompts"):
            resolve_datasets([point], directory)

    def test_the_real_text_suites_name_only_files_make_dataset_writes(self) -> None:
        sources = {"mixed", "web_en", "web_de", "web_fr", "web_zh", "code", "math", "chat"}
        for suite in ("standard-mixed.tsv", "real-text-sources.tsv"):
            points = load_suite(ROOT / "benchmarks" / suite)
            self.assertTrue(points)
            self.assertLessEqual({p["dataset"] for p in points}, sources, suite)


class ReproductionBundleTests(unittest.TestCase):
    def test_archives_exact_configs_and_allowlisted_environment(self) -> None:

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scenario_dir = root / "scenario"
            scenario_dir.mkdir()
            output_dir = root / "result"
            output_dir.mkdir()
            config_path = scenario_dir / "vllm-single-node0.yaml"
            config_path.write_text(
                "model: /models/GLM-5.3\n"
                "data-parallel-address: 10.0.0.1\n"
                "host: 0.0.0.0\n"
            )
            identity_sha256 = canonical_sha256(
                {
                    "model": "/models/GLM-5.3",
                    "data-parallel-address": "<runtime-address>",
                    "host": "0.0.0.0",
                }
            )
            scenario_path = scenario_dir / "scenario.json"
            scenario_path.write_text(
                json.dumps(
                    {
                        "id": "baseline",
                        "mode": "single",
                        "vllm_configs": {
                            "single": {
                                "0": {
                                    "path": config_path.name,
                                    "sha256": file_sha256(config_path),
                                    "identity_sha256": identity_sha256,
                                }
                            }
                        },
                    }
                )
            )
            runtime_records = [
                {
                    "deployment_role": "single",
                    "node_rank": 0,
                    "environment": {
                        "IMAGE_REF": "example/image@sha256:test",
                        "JIT_CACHE_ROOT": "/machine-specific/cache",
                    },
                }
            ]

            reproduction = archive_reproduction_bundle(
                scenario_path,
                output_dir,
                runtime_records,
            )

            archived = output_dir / "reproduction" / "vllm" / config_path.name
            self.assertEqual(archived.read_bytes(), config_path.read_bytes())
            self.assertEqual(reproduction["vllm_config_count"], 1)
            self.assertEqual(
                reproduction["sha256"],
                file_sha256(output_dir / reproduction["path"]),
            )
            environment = json.loads(
                (output_dir / "reproduction" / "environment.json").read_text()
            )
            self.assertEqual(environment["records"], runtime_records)
            bundle = json.loads(
                (output_dir / "reproduction" / "bundle.json").read_text()
            )
            self.assertEqual(bundle["identity_sha256"], reproduction["identity_sha256"])
            self.assertEqual(
                bundle["vllm_configs"][0]["identity_sha256"],
                identity_sha256,
            )


            artifact_paths = {
                artifact["path"] for artifact in artifact_inventory(output_dir)
            }
            self.assertEqual(
                artifact_paths,
                {
                    "reproduction/bundle.json",
                    "reproduction/environment.json",
                    "reproduction/vllm/vllm-single-node0.yaml",
                },
            )

            second_output = root / "second-result"
            second_output.mkdir()
            second_runtime = json.loads(json.dumps(runtime_records))
            second_runtime[0]["environment"]["JIT_CACHE_ROOT"] = "/another/cache"
            second_reproduction = archive_reproduction_bundle(
                scenario_path,
                second_output,
                second_runtime,
            )
            self.assertEqual(
                second_reproduction["identity_sha256"],
                reproduction["identity_sha256"],
            )
            self.assertNotEqual(second_reproduction["sha256"], reproduction["sha256"])

    def test_rejects_changed_source_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scenario_dir = root / "scenario"
            scenario_dir.mkdir()
            output_dir = root / "result"
            output_dir.mkdir()
            config_path = scenario_dir / "vllm-single-node0.yaml"
            config_path.write_text("model: /models/GLM-5.3\n")
            scenario_path = scenario_dir / "scenario.json"
            scenario_path.write_text(
                json.dumps(
                    {
                        "id": "baseline",
                        "vllm_configs": {
                            "single": {
                                "0": {
                                    "path": config_path.name,
                                    "sha256": "0" * 64,
                                    "identity_sha256": "1" * 64,
                                }
                            }
                        },
                    }
                )
            )

            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                archive_reproduction_bundle(scenario_path, output_dir, [])


class BenchmarkHeartbeatTests(unittest.TestCase):
    def test_long_command_reports_periodic_and_completion_status(self) -> None:
        process = mock.Mock()
        process.wait.side_effect = [
            subprocess.TimeoutExpired(cmd=["fake"], timeout=60),
            0,
        ]

        with (
            mock.patch("benchmark.subprocess.Popen", return_value=process) as popen,
            mock.patch("benchmark.log_status") as status,
            mock.patch("benchmark.time.monotonic", side_effect=[0.0, 61.0, 62.0]),
        ):
            run_with_heartbeat(["fake"], "benchmark point")

        popen.assert_called_once_with(["fake"])
        self.assertEqual(
            status.call_args_list,
            [
                mock.call("benchmark point: still running; elapsed=1m01s"),
                mock.call("benchmark point: complete; elapsed=1m02s"),
            ],
        )


class BenchClientCrashTests(unittest.TestCase):
    """A client that dies by a signal after writing a complete result keeps that result."""

    def client(self, directory: Path, result: dict | None, signal: int | None) -> list[str]:
        script = directory / "client.py"
        lines = ["import json, os, signal, sys"]
        if result is not None:
            lines.append(f"open({str(directory / 'result.json')!r}, 'w').write(json.dumps({result!r}))")
        lines.append("assert os.environ.get('PYTHONFAULTHANDLER') == '1'")
        if signal is not None:
            lines.append(f"os.kill(os.getpid(), {signal})")
        script.write_text("\n".join(lines) + "\n")
        return [sys.executable, str(script)]

    def run_client(self, result: dict | None, signal: int | None) -> dict:
        directory = Path(tempfile.mkdtemp())
        command = self.client(directory, result, signal)
        with mock.patch("benchmark.log_status"):
            return run_bench_client(command, "point", directory / "result.json", prompts=4)

    def test_a_signal_after_a_complete_result_keeps_it_and_records_the_signal(self) -> None:
        self.assertEqual(self.run_client({"completed": 4, "failed": 0}, 11), {"client_exit_signal": 11})

    def test_a_clean_exit_records_nothing(self) -> None:
        self.assertEqual(self.run_client({"completed": 4, "failed": 0}, None), {})

    def test_a_signal_without_a_complete_result_still_fails(self) -> None:
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_client(None, 11)
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_client({"completed": 3, "failed": 1}, 11)


class JitCachePublicationTests(unittest.TestCase):
    def test_readwrite_publication_triggers_agents_and_is_strict(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            logdir = directory / "logs"
            staging = directory / "staging"
            trigger = directory / "publish.trigger"
            logdir.mkdir()
            staging.mkdir()

            def publish(command: list[str], label: str) -> None:
                self.assertEqual(label, "JIT cache publication")
                self.assertTrue(trigger.is_file())
                output = Path(command[command.index("--output") + 1])
                output.write_text(
                    json.dumps({"status": "published", "generation": "test"})
                )

            environment = {
                "JIT_CACHE_MODE": "readwrite",
                "JIT_CACHE_TRIGGER": str(trigger),
                "JIT_CACHE_STAGING": str(staging),
                "SLURM_JOB_NUM_NODES": "4",
            }
            with (
                mock.patch.dict(os.environ, environment, clear=False),
                mock.patch("benchmark.run_with_heartbeat", side_effect=publish) as run,
            ):
                publication, command = publish_jit_cache_after_warmup(logdir)

            run.assert_called_once()
            self.assertEqual(publication["status"], "published")
            self.assertEqual(publication["phase"], "after-full-suite-warmup")
            self.assertIsNotNone(command)
            assert command is not None
            self.assertIn("--strict", command)
            self.assertEqual(
                command[command.index("--expected-bundles") + 1],
                "4",
            )

    def test_concurrent_cache_conflict_does_not_abort_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            logdir = directory / "logs"
            staging = directory / "staging"
            trigger = directory / "publish.trigger"
            logdir.mkdir()
            staging.mkdir()

            def publish(command: list[str], label: str) -> None:
                output = Path(command[command.index("--output") + 1])
                output.write_text(
                    json.dumps(
                        {
                            "status": "conflict",
                            "generation": "concurrent",
                            "conflicts": ["vllm/kernel.cubin"],
                        }
                    )
                )

            environment = {
                "JIT_CACHE_MODE": "readwrite",
                "JIT_CACHE_TRIGGER": str(trigger),
                "JIT_CACHE_STAGING": str(staging),
                "SLURM_JOB_NUM_NODES": "4",
            }
            with (
                mock.patch.dict(os.environ, environment, clear=False),
                mock.patch("benchmark.run_with_heartbeat", side_effect=publish),
            ):
                publication, command = publish_jit_cache_after_warmup(logdir)

            self.assertEqual(publication["status"], "conflict")
            self.assertEqual(publication["generation"], "concurrent")
            self.assertIsNotNone(command)

    def test_read_mode_does_not_trigger_or_publish(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            logdir = Path(temporary)
            with (
                mock.patch.dict(os.environ, {"JIT_CACHE_MODE": "read"}, clear=False),
                mock.patch("benchmark.run_with_heartbeat") as run,
            ):
                publication, command = publish_jit_cache_after_warmup(logdir)

            run.assert_not_called()
            self.assertIsNone(command)
            self.assertEqual(
                publication,
                {
                    "status": "not-published",
                    "mode": "read",
                    "phase": "after-full-suite-warmup",
                },
            )


if __name__ == "__main__":
    unittest.main()


class CompletionsApiTests(unittest.TestCase):
    def test_completions_models_use_the_raw_completions_endpoint(self) -> None:
        point = {
            "name": "p", "dataset": "random", "input_len": 1024, "output_len": 128,
            "prompts": 128, "concurrency": 8,
        }
        def command(api: str) -> list[str]:
            args = mock.Mock(base_url="http://x", served_model_name="m", model="m", api=api)
            return build_benchmark_command(args, point, Path("r.json"), label="p", warmups=0)

        chat, raw = command("chat"), command("completions")

        self.assertEqual(chat[chat.index("--endpoint") + 1], "/v1/chat/completions")
        self.assertEqual(chat[chat.index("--backend") + 1], "openai-chat")
        self.assertEqual(raw[raw.index("--endpoint") + 1], "/v1/completions")
        self.assertEqual(raw[raw.index("--backend") + 1], "openai")

    def test_completions_models_run_only_raw_text_prompt_files(self) -> None:
        points = [
            {"name": "rand", "dataset": "random"},
            {"name": "raw", "dataset": "mixed"},
            {"name": "templated", "dataset": "code"},
            {"name": "unbuilt", "dataset": "math"},
            {"name": "chat", "dataset": "mixed", "driver": "multi_turn"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "mixed.build.json").write_text(json.dumps({"chat_template": False}))
            # GLM-5.3 files: built under a chat template, older records have no key.
            Path(tmp, "code.build.json").write_text(json.dumps({"chat_template_overhead": 12}))

            self.assertEqual(chat_only_points(points, Path(tmp)), ["templated", "unbuilt", "chat"])

    def test_completions_alignment_sends_no_chat_request(self) -> None:
        sent = []

        def urlopen(request, timeout):
            sent.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"tokens": [1, 2, 3, 4]}).encode())

        with mock.patch("benchmark.urlopen", urlopen):
            result = verify_token_alignment("http://x", "chonk", "completions")

        # One raw-token request, and no chat-template request.
        self.assertEqual(
            [sorted(payload) for payload in sent], [["add_special_tokens", "model", "prompt"]]
        )
        self.assertEqual(result["chat_template_token_overhead"], 0)
        self.assertEqual(result["api"], "completions")

