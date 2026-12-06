from __future__ import annotations

import gzip
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("tracelens_report", ROOT / "scripts/tracelens_report.py")
tracelens_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracelens_report)


def capture_trace(folder: Path, time_ns: int, tokens: int, mode: str) -> Path:
    path = folder / f"graph_capture_rank_0.{time_ns}.pt.trace.json.gz"
    body = f'{{"traceEvents": [{{"name": "warmup_{tokens}_{mode}"}}, {{"name": "capture_{tokens}_{mode}"}}]}}'
    path.write_bytes(gzip.compress(body.encode()))
    return path


class CapturePassTests(unittest.TestCase):
    def test_the_last_capture_pass_starts_where_the_first_shape_comes_round_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # A memory-estimate pass (two shapes), then the real pass (three shapes).
            shapes = [(256, "PIECEWISE"), (128, "PIECEWISE"), (256, "PIECEWISE"), (128, "PIECEWISE"), (8, "FULL")]
            files = [capture_trace(folder, 1000 + i, t, m) for i, (t, m) in enumerate(shapes)]
            labels = {p: tracelens_report.capture_label(p) for p in files}
            self.assertEqual(labels[files[4]], ("8", "FULL"))
            chosen = tracelens_report.last_capture_pass(list(reversed(files)), labels)
            self.assertEqual(chosen, files[2:])

    def test_a_single_pass_is_kept_whole(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = [capture_trace(folder, 10 + i, t, "FULL") for i, t in enumerate((32, 16, 8))]
            labels = {p: tracelens_report.capture_label(p) for p in files}
            self.assertEqual(tracelens_report.last_capture_pass(files, labels), files)


class WindowTests(unittest.TestCase):
    def test_traces_written_close_together_are_one_window(self) -> None:
        second = 1_000_000_000
        names = [f"dp{rank}_pp0_tp0_dcp0_ep{rank}_rank0.{start + rank * second}.pt.trace.json"
                 for start in (100 * second, 400 * second) for rank in range(4)]
        traces = [Path(name) for name in reversed(names)]
        groups = tracelens_report.group_windows(traces)
        self.assertEqual([[p.name for p in g] for g in groups], [names[:4], names[4:]])

    def test_a_rank_that_finishes_minutes_late_stays_in_its_window(self) -> None:
        second = 1_000_000_000
        late = {2: 436 * second}  # an idle DP rank recorded on long after the others
        names = [f"dp{rank}_pp0_tp0_dcp0_ep{rank}_rank0.{start + late.get(rank, 0) * (start > 100 * second)}.pt.trace.json"
                 for start in (100 * second, 300 * second) for rank in range(4)]
        groups = tracelens_report.group_windows([Path(name) for name in names])
        self.assertEqual([sorted(p.name for p in g) for g in groups], [sorted(names[:4]), sorted(names[4:])])


if __name__ == "__main__":
    unittest.main()
