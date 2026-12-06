#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""TraceLens reports for every profile window of a run: per op, per collective, CUDA graphs resolved.

For each window trace (every rank of every node) TraceLens (third_party/tracelens) writes the GPU
timeline (compute, exposed communication and memcpy, idle), time per op and per input shape, and for
GEMMs, attention and other modelled ops the TFLOP/s and TB/s against the GPU's roofline
(config/tracelens/<gpu>.json, when there is one). For each window it also writes the multi-rank
collective report: every collective across the ranks, with transfer time, wait for the slowest rank
and effective bandwidth.

A window replays CUDA graphs: its trace shows each kernel, but not the op and shapes that launched
it. With TORCH_PROFILE_CAPTURE=1 (serve.sbatch's default) vLLM also records every graph's capture and
the eager warm-up before it (runtime patches vllm/0006 and vllm/0007, in <node>/torch/capture_traces/),
and TraceLens merges them into the window, so graph time splits per op as well. vLLM captures twice at
startup (a memory estimate, then the real pass) and only on its world-group local rank 0, so the last
pass is used, for the traces of the first pipeline stage (pp0) of that node, whose graphs it matches.
Other traces get the same report without the graph detail.

    scripts/tracelens_report.py $PROFILE_ROOT/run-<job>

writes <run>/tracelens/<node>/<trace>/{report.xlsx,csv/} and <run>/tracelens/collectives/window-<n>/;
serve.sbatch runs it after the suite. TraceLens is built from the submodule with
patches/tracelens/*.patch applied (on CUDA, capture launches carry no kernel names; the patch takes
them from the warm-up), once per submodule commit and patch set, in the cache.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from script_utils import ROOT

SUBMODULE = ROOT / "third_party/tracelens"
PATCHES = ROOT / "patches/tracelens"
ARCH_DIR = ROOT / "config/tracelens"
CAPTURE_TRACES = "capture_traces"
CAPTURE_LABEL = re.compile(rb'"name": ?"capture_(\d+)_([A-Za-z0-9_]*?)"')
TRACE_SUFFIXES = (".pt.trace.json", ".pt.trace.json.gz")
# Graph capture traces match the windows of the pipeline stage that recorded them: the first.
CAPTURED_STAGE = re.compile(r"(^|_)pp0_")
MERGE_FAILED = "Graph capture merge failed"


def trace_time(path: Path) -> int:
    # torch's tensorboard handler names traces <worker>.<time_ns>.pt.trace.json[.gz]
    return int(path.name.split(".")[1])


def worker(path: Path) -> str:
    return f"{path.parent}/{path.name.split('.')[0]}"


def capture_label(path: Path) -> tuple[str, str] | None:
    """The first capture_<tokens>_<mode> annotation of a capture trace."""
    data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    found = CAPTURE_LABEL.search(data)
    return (found[1].decode(), found[2].decode()) if found else None


def last_capture_pass(files: list[Path], labels: dict[Path, tuple[str, str] | None]) -> list[Path]:
    """The traces of the last capture pass: from the last time the first shape comes round again."""
    files = sorted(files, key=trace_time)
    if not files:
        return []
    first = labels[files[0]]
    starts = [i for i, f in enumerate(files) if labels[f] == first]
    return files[starts[-1]:]


def group_windows(traces: list[Path]) -> list[list[Path]]:
    """Split window traces of all ranks into windows: each rank writes one trace per window, so a
    new window starts when a rank comes round again (a rank can finish minutes after the others)."""
    groups: list[list[Path]] = []
    for trace in sorted(traces, key=trace_time):
        if groups and worker(trace) not in {worker(p) for p in groups[-1]}:
            groups[-1].append(trace)
        else:
            groups.append([trace])
    return groups


def traces_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.name.endswith(TRACE_SUFFIXES))


def patched_tracelens(cache: Path) -> Path:
    """A venv with the submodule's TraceLens and our patches, built once per commit and patch set.

    Returns the venv's bin folder (the venv sits next to the patched source, not in it). The reports call its commands directly: a `uv run` per report
    starts a thread pool each, and several at once hit the login node's per-user thread limit.
    """
    commit = subprocess.run(["git", "-C", str(SUBMODULE), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    patches = sorted(PATCHES.glob("*.patch"))
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in patches)).hexdigest()[:12]
    source = cache / f"tracelens-{commit[:12]}-{digest}"
    venv = source.with_name(f"{source.name}-venv")
    done = venv / "complete"
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / f"{source.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one build at a time, across jobs
        if done.is_file():
            return venv / "bin"
        for folder in (source, venv):  # a build that stopped part way
            shutil.rmtree(folder, ignore_errors=True)
        source.mkdir()
        archive = subprocess.run(["git", "-C", str(SUBMODULE), "archive", commit], check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(source)], input=archive, check=True)
        for patch in patches:
            # Outside a repository git apply patches files like patch(1); the ceiling keeps it there.
            subprocess.run(["git", "apply", "-p1", str(patch)], cwd=source, check=True,
                           env={**os.environ, "GIT_CEILING_DIRECTORIES": str(cache)})
        subprocess.run(["uv", "venv", "--quiet", "--python", "3.12", str(venv)], check=True)
        subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(venv / "bin/python"), str(source)],
                       check=True)
        done.touch()
        return venv / "bin"


# One thread per numeric library per report: by default each starts one per core (72 on a GH200
# node), and the reports run in parallel.
ONE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


def run_logged(command: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as out:
        return subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=False,
                              env={**os.environ, **ONE_THREAD}).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="$PROFILE_ROOT/run-<job>")
    parser.add_argument("--output", type=Path, help="default: <run_dir>/tracelens")
    parser.add_argument("--gpu", help="roofline from config/tracelens/<gpu>.json (none: no roofline)")
    parser.add_argument("--jobs", type=int, default=max(1, min(16, (os.cpu_count() or 4) // 8)),
                        help="reports at a time (each takes about 4 GB for a 600 MB trace)")
    parser.add_argument("--cache", type=Path,
                        default=Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "alps-vllm-benchmarks")
    args = parser.parse_args()
    output = args.output or args.run_dir / "tracelens"

    if not (SUBMODULE / ".git").exists():
        sys.exit(f"{SUBMODULE} is not checked out: git submodule update --init third_party/tracelens")
    nodes = sorted(p.parent for p in args.run_dir.glob("*/torch") if traces_in(p))
    if not nodes:
        sys.exit(f"no window traces under {args.run_dir}/*/torch")
    bin_dir = patched_tracelens(args.cache)
    arch = ARCH_DIR / f"{args.gpu}.json"
    if args.gpu and not arch.is_file():
        sys.exit(f"no roofline for --gpu {args.gpu}: {arch} is missing")
    arch_args = ["--gpu_arch_json_path", str(arch)] if args.gpu else []

    jobs: list[tuple[Path, list[str], bool]] = []  # (log, command, graphs resolved)
    for node in nodes:
        captures = traces_in(node / "torch" / CAPTURE_TRACES)
        capture_dir = output / node.name / CAPTURE_TRACES
        if captures:
            chosen = last_capture_pass(captures, {p: capture_label(p) for p in captures})
            shutil.rmtree(capture_dir, ignore_errors=True)
            capture_dir.mkdir(parents=True)
            for path in chosen:
                (capture_dir / path.name).symlink_to(path.resolve())
            print(f"{node.name}: {len(chosen)} of {len(captures)} capture traces (last capture pass)")
        for window in traces_in(node / "torch"):
            out = output / node.name / f"{window.name.split('.')[0]}.{trace_time(window)}"
            resolved = bool(captures) and bool(CAPTURED_STAGE.search(window.name))
            command = [str(bin_dir / "TraceLens_generate_perf_report_pytorch_inference"), "--profile_json_path", str(window),
                       *arch_args, "--output_xlsx_path", str(out / "report.xlsx"), "--output_csvs_dir", str(out / "csv")]
            if resolved:
                command += ["--capture_folder", str(capture_dir)]
            jobs.append((out / "tracelens.log", command, resolved))
    windows = group_windows([w for node in nodes for w in traces_in(node / "torch")])
    listings: list[Path] = []  # symlinks for the collective reports, removed after them
    for n, group in enumerate(windows, 1):
        out = output / "collectives" / f"window-{n}"
        listing = out / "traces"
        shutil.rmtree(listing, ignore_errors=True)
        listing.mkdir(parents=True)
        listings.append(listing)
        for rank, trace in enumerate(group):  # TraceLens maps files to ranks by the name rank<n>
            (listing / f"rank{rank}.{trace.name.split('.', 1)[1]}").symlink_to(trace.resolve())
        jobs.append((out / "tracelens.log",
                     [str(bin_dir / "TraceLens_generate_multi_rank_collective_report_pytorch"), "--trace_glob",
                      str(listing / "*"), "--world_size", str(len(group)),
                      "--output_xlsx_path", str(out / "report.xlsx"), "--output_csvs_dir", str(out / "csv")], False))

    def run(job: tuple[Path, list[str], bool]) -> tuple[Path, int, int]:
        log, command, resolved = job
        code = run_logged(command, log)
        failed = log.read_text(errors="replace").count(MERGE_FAILED) if resolved else 0
        return log.parent, code, failed

    errors = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        for folder, code, merge_failures in pool.map(run, jobs):
            note = f", {merge_failures} graph merges failed" if merge_failures else ""
            print(f"{folder.relative_to(output)}: exit {code}{note}")
            errors += code != 0
    # The job then gzips the traces, which would leave these symlinks pointing at nothing.
    for listing in listings:
        shutil.rmtree(listing, ignore_errors=True)
    print(f"{len(jobs) - errors} of {len(jobs)} reports in {output}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
