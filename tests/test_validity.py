from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from validity import point_validity, run_validity

ROLES = {"server": {"counters": {"prefix_cache_hits": 0.0, "prefix_cache_queries": 0.0}}}


def result(total: float = 1000.0, duration: float = 45.0, rate: float = 5.0, failed: int = 0) -> dict:
    return {"total_token_throughput": total, "duration": duration, "request_throughput": rate, "failed": failed}


class PointValidityTests(unittest.TestCase):
    def ids(self, point: dict, results: list[dict], metrics: list | None = None) -> list[str]:
        record = point_validity(point, results, metrics or [ROLES] * len(results), "server")
        return [item["id"] for item in record["flags"]]

    def test_a_clean_point_is_ok(self) -> None:
        record = point_validity({"name": "p"}, [result()], [ROLES], "server")
        self.assertEqual(record, {"status": "ok", "flags": []})

    def test_failed_requests_make_a_point_invalid(self) -> None:
        record = point_validity({"name": "p"}, [result(failed=2)], [ROLES], "server")
        self.assertEqual(record["status"], "invalid")

    def test_a_missing_scrape_is_flagged(self) -> None:
        self.assertEqual(self.ids({}, [result()], [{"prefill": ROLES["server"], "decode": None}]), ["server_metrics_missing"])

    def test_an_overloaded_poisson_point_is_flagged(self) -> None:
        self.assertEqual(self.ids({"request_rate": 100.0}, [result(rate=52.0)]), ["overloaded"])
        self.assertEqual(self.ids({"request_rate": 10.0}, [result(rate=9.8)]), [])

    def test_a_stalled_pass_is_flagged(self) -> None:
        # GLM-5.3 PD, conc-c16-mixed: one pass took 508 s instead of 45 s.
        self.assertEqual(self.ids({}, [result(duration=508.0), result(duration=44.7)]), ["slow_pass"])

    def test_passes_that_keep_getting_faster_are_flagged(self) -> None:
        self.assertEqual(self.ids({}, [result(10927), result(12227), result(13842)]), ["rising_passes"])
        self.assertEqual(self.ids({}, [result(1000), result(1010), result(1020)]), [])

    def test_prefix_cache_hits_far_below_the_shared_prefix_are_flagged(self) -> None:
        point = {"random_prefix_len": 100000, "input_len": 10000}
        low = [{"server": {"counters": {"prefix_cache_hits": 40.0, "prefix_cache_queries": 100.0}}}]
        high = [{"server": {"counters": {"prefix_cache_hits": 85.0, "prefix_cache_queries": 100.0}}}]
        self.assertEqual(self.ids(point, [result()], low), ["kv_hit_gap"])
        self.assertEqual(self.ids(point, [result()], high), [])

    def test_the_run_takes_its_worst_point(self) -> None:
        run = run_validity({
            "a": {"status": "ok", "flags": []},
            "b": {"status": "warn", "flags": [{"id": "overloaded"}]},
        })
        self.assertEqual(run, {"status": "warn", "flagged_points": {"b": ["overloaded"]}})


if __name__ == "__main__":
    unittest.main()
