from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import server_metrics


def exposition(queue_sum: float, queue_count: int, buckets: dict[str, int], hits: float) -> bytes:
    lines = ["# HELP vllm:request_queue_time_seconds Time spent waiting."]
    for engine in ("0", "1"):
        for le, count in buckets.items():
            lines.append(f'vllm:request_queue_time_seconds_bucket{{engine="{engine}",le="{le}"}} {count}')
        lines.append(f'vllm:request_queue_time_seconds_sum{{engine="{engine}"}} {queue_sum}')
        lines.append(f'vllm:request_queue_time_seconds_count{{engine="{engine}"}} {queue_count}')
        lines.append(f'vllm:prefix_cache_queries_total{{engine="{engine}"}} 1000.0')
        lines.append(f'vllm:prefix_cache_hits_total{{engine="{engine}"}} {hits}')
    return ("\n".join(lines) + "\n").encode()


class ServerMetricsTests(unittest.TestCase):
    def test_scrape_sums_every_engine(self) -> None:
        body = exposition(2.0, 4, {"0.5": 2, "1.0": 4, "+Inf": 4}, 300.0)
        with mock.patch.object(server_metrics, "urlopen", return_value=io.BytesIO(body)):
            data = server_metrics.scrape("http://server:8000")

        queue = data["histograms"]["queue"]
        self.assertEqual((queue["sum"], queue["count"]), (4.0, 8.0))
        self.assertEqual(queue["buckets"][0.5], 4.0)
        self.assertEqual(data["counters"], {"prefix_cache_queries": 2000.0, "prefix_cache_hits": 600.0, "preemptions": 0.0})

    def test_difference_keeps_only_this_invocation(self) -> None:
        empty = {"0.5": 0, "1.0": 0, "+Inf": 0}
        before_body = exposition(0.0, 0, empty, 0.0)
        after_body = exposition(2.0, 4, {"0.5": 2, "1.0": 4, "+Inf": 4}, 500.0)
        with mock.patch.object(server_metrics, "urlopen", side_effect=[io.BytesIO(before_body), io.BytesIO(after_body)]):
            before = server_metrics.scrape("http://server:8000")
            after = server_metrics.scrape("http://server:8000")

        result = server_metrics.difference(before, after)

        self.assertEqual(result["queue"]["requests"], 8.0)
        self.assertAlmostEqual(result["queue"]["mean_ms"], 500.0)
        # Half the requests are below 0.5 s, so the median sits at the bucket edge.
        self.assertAlmostEqual(result["queue"]["p50_ms"], 500.0)
        self.assertAlmostEqual(result["queue"]["p99_ms"], 990.0)
        self.assertEqual(result["counters"]["prefix_cache_hits"], 1000.0)

    def test_gauges_sum_engines_and_keep_the_fullest_kv_cache(self) -> None:
        body = b"""vllm:num_requests_running{engine="0"} 16.0
vllm:num_requests_running{engine="1"} 12.0
vllm:num_requests_waiting{engine="0"} 3.0
vllm:kv_cache_usage_perc{engine="0"} 0.4
vllm:kv_cache_usage_perc{engine="1"} 0.9
vllm:num_requests_waiting_by_reason{engine="0",reason="capacity"} 2.0
vllm:num_requests_waiting_by_reason{engine="1",reason="capacity"} 1.0
"""
        with mock.patch.object(server_metrics, "urlopen", return_value=io.BytesIO(body)):
            values = server_metrics.gauges("http://server:8000")
        self.assertEqual(values, {"running": 28.0, "waiting": 3.0, "kv_usage": 0.9, "waiting_by_reason": {"capacity": 3.0},
                                  "engines": {"0": {"running": 16.0, "waiting": 3.0, "kv_usage": 0.4},
                                              "1": {"running": 12.0, "kv_usage": 0.9}}})

    def test_dp_imbalance_is_the_busiest_engine_over_the_mean(self) -> None:
        engines = {"0": {"running": {"mean": 30.0, "max": 32.0}}, "1": {"running": {"mean": 10.0, "max": 12.0}}}
        self.assertEqual(server_metrics.dp_imbalance(engines), 1.5)
        self.assertIsNone(server_metrics.dp_imbalance({"0": engines["0"]}))

    def test_the_sampler_ignores_samples_before_the_load(self) -> None:
        idle = {"running": 0.0, "waiting": 0.0, "kv_usage": 0.0, "waiting_by_reason": {}}
        busy = [{"running": r, "waiting": w, "kv_usage": k, "waiting_by_reason": {}} for r, w, k in ((8, 0, 0.2), (16, 4, 0.5))]
        with mock.patch.object(server_metrics, "gauges", return_value=None):
            sampler = server_metrics.Sampler({"server": "http://server:8000"})
            sampler.samples["server"] = [idle, idle, *busy]
            result = sampler.stop()["server"]
        self.assertEqual(result["running"], {"mean": 12.0, "max": 16.0})
        self.assertEqual(result["kv_usage"]["max"], 0.5)
        self.assertEqual(result["samples"], 2)

    def test_the_sampler_keeps_every_sample_with_its_time(self) -> None:
        sample = {"running": 4.0, "waiting": 0.0, "kv_usage": 0.1, "waiting_by_reason": {}, "engines": {}}
        with mock.patch.object(server_metrics, "gauges", return_value=sample), \
                mock.patch.object(server_metrics, "SAMPLE_SECONDS", 0.01):
            sampler = server_metrics.Sampler({"prefill": "http://p:8000", "decode": "http://d:8000"})
            time.sleep(0.05)
            sampler.stop()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw" / "gauges-repetition-1.jsonl"
            sampler.write(path)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual({row["role"] for row in rows}, {"prefill", "decode"})
        self.assertEqual([row["t"] for row in rows], sorted(row["t"] for row in rows))
        self.assertEqual(rows[0]["running"], 4.0)

    def test_step_tokens_and_preemptions_are_per_invocation(self) -> None:
        def body(steps: int, tokens: float, preempted: float) -> bytes:
            return "\n".join([f'vllm:iteration_tokens_total_bucket{{le="2048"}} {steps}',
                              f'vllm:iteration_tokens_total_bucket{{le="+Inf"}} {steps}',
                              f"vllm:iteration_tokens_total_sum {tokens}", f"vllm:iteration_tokens_total_count {steps}",
                              f"vllm:num_preemptions_total {preempted}", ""]).encode()
        with mock.patch.object(server_metrics, "urlopen", side_effect=[io.BytesIO(body(10, 5000, 1)), io.BytesIO(body(30, 45000, 4))]):
            result = server_metrics.difference(server_metrics.scrape("u"), server_metrics.scrape("u"))
        self.assertEqual((result["step_tokens"]["steps"], result["step_tokens"]["mean"]), (20, 2000.0))
        self.assertEqual(result["counters"]["preemptions"], 3.0)

    def test_unreachable_endpoint_gives_none(self) -> None:
        with mock.patch.object(server_metrics, "urlopen", side_effect=OSError("no route")):
            self.assertIsNone(server_metrics.scrape("http://proxy:8000"))
        self.assertIsNone(server_metrics.difference(None, None))

    def test_pd_reads_both_engines_not_the_proxy(self) -> None:
        env = {"SERVING_MODE": "disaggregated", "PREFILL_HEAD_IP": "10.0.0.1", "PREFILL_API_PORT": "8100",
               "DECODE_HEAD_IP": "10.0.0.5", "DECODE_API_PORT": "8200"}
        with mock.patch.dict("os.environ", env, clear=False):
            urls = server_metrics.endpoints("http://10.0.0.1:8000")

        self.assertEqual(urls, {"prefill": "http://10.0.0.1:8100", "decode": "http://10.0.0.5:8200"})

    def test_single_mode_reads_the_server(self) -> None:
        with mock.patch.dict("os.environ", {"SERVING_MODE": "single"}, clear=False):
            self.assertEqual(server_metrics.endpoints("http://h:8000"), {"server": "http://h:8000"})


class ServerSummaryTests(unittest.TestCase):
    @staticmethod
    def role(queue: float, prefill: float, decode: float | None) -> dict:
        histogram = lambda mean: {"mean_ms": mean, "p50_ms": None, "p90_ms": None, "p99_ms": mean}
        row = {"queue": histogram(queue), "prefill": histogram(prefill)}
        if decode is not None:
            row["decode"] = histogram(decode)
        return row

    def test_pd_takes_prompt_times_from_prefill_and_decode_time_from_decode(self) -> None:
        from benchmark import server_summary

        records = [
            {"prefill": self.role(10, 100, None), "decode": self.role(0, 1, 2000)},
            {"prefill": self.role(30, 300, None), "decode": self.role(0, 1, 4000)},
        ]

        summary = server_summary(records, "prefill", "decode")

        self.assertEqual(summary["server_mean_queue_ms"], 20)
        self.assertEqual(summary["server_mean_prefill_ms"], 200)
        self.assertEqual(summary["server_mean_decode_ms"], 3000)

    def test_runs_without_the_decode_histogram_leave_it_blank(self) -> None:
        from benchmark import server_summary

        summary = server_summary([{"server": self.role(5, 50, None)}, None], "server", "server")

        self.assertEqual(summary["server_mean_queue_ms"], 5)
        self.assertIsNone(summary["server_mean_decode_ms"])

    def test_the_prefix_cache_hit_rate_is_hits_over_queries_of_all_passes_on_the_prompt_role(self) -> None:
        from benchmark import server_summary

        counters = lambda queries, hits: {"counters": {"prefix_cache_queries": queries, "prefix_cache_hits": hits}}
        records = [{"prefill": counters(1000, 600), "decode": counters(50, 0)}, {"prefill": counters(3000, 1400)}]
        self.assertEqual(server_summary(records, "prefill", "decode")["server_prefix_cache_hit_rate"], 0.5)
        self.assertIsNone(server_summary([{"server": counters(0, 0)}], "server", "server")["server_prefix_cache_hit_rate"])

if __name__ == "__main__":
    unittest.main()
