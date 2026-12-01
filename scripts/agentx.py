"""AgentX points for scripts/benchmark.py.

A suite row with `driver` set to `agentx` replays recorded Claude Code sessions with the AgentX
harness (agentx-harness, a fork of NVIDIA AIPerf) instead of sending synthetic requests. The
harness is not in the vLLM image: scripts/client-env.sh installs PACKAGES with uv into container
/tmp (RAM) when the job starts. Columns:

  dataset          AgentX public dataset, e.g. semianalysis_cc_traces_weka_062126_256k
  concurrency      session trees replayed at once (a session with all its subagents)
  duration         seconds of measured replay per invocation
  warmup_duration  seconds of replay in the full-suite warmup pass

The server needs a context window that fits the dataset (256K for the _256k datasets) and prefix
caching; the sessions resend their history every turn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DRIVER = "agentx"
# The harness supports Python 3.11 to 3.13; uv fetches this version if the image has another.
PYTHON = "3.12"
PACKAGES = ("agentx-harness==1.0.14",)
FIELDS = ("dataset", "concurrency", "duration", "warmup_duration")
RESULT_FILE = "profile_export_aiperf.json"
# The harness refuses shorter replays (steady state and KV offload need this long).
MIN_DURATION = 900


# Read and check one agentx suite row into a point.
def parse_row(row: dict[str, str], point: dict[str, Any], line: int) -> None:
    point["driver"] = DRIVER
    for field in FIELDS:
        value = (row.get(field) or "").strip()
        if not value:
            raise ValueError(f"line {line}: agentx points need {field}")
        point[field] = value if field == "dataset" else int(value)
        if field.endswith("duration") and point[field] < MIN_DURATION:
            raise ValueError(f"line {line}: {field} must be at least {MIN_DURATION} s (AgentX minimum)")
        if field != "dataset" and point[field] <= 0:
            raise ValueError(f"line {line}: {field} must be positive")


# One replay. The harness keeps `concurrency` session trees in flight, replays each turn after
# its recorded idle gap, and stops issuing requests after `duration` seconds.
def command(
    point: dict[str, Any],
    *,
    agentx: Path,
    base_url: str,
    served_model_name: str,
    tokenizer: str,
    duration: int,
    output_dir: Path,
) -> list[str]:
    return [
        str(agentx),
        "profile",
        "--url",
        base_url,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        served_model_name,
        "--tokenizer",
        tokenizer,
        "--public-dataset",
        point["dataset"],
        "--concurrency",
        str(point["concurrency"]),
        "--benchmark-duration",
        str(duration),
        # Greedy decoding, as in the other suites; AgentX already fixes output lengths.
        "--extra-inputs",
        '{"temperature": 0.0}',
        "--ui-type",
        "none",
        "--output-artifact-dir",
        str(output_dir),
    ]


# AIPerf downloads the traces through Hugging Face and caches the rebuilt corpus under its
# working directory and the mmap cache; all of it goes to the persistent client cache.
# AIPERF_DATASET_WEKA_PARALLEL_WORKERS=1 rebuilds the sessions in one process. With worker
# processes (agentx-harness 1.0.14), the rebuild finishes but the pool shutdown hangs for ever:
# the join times out and the Pool.terminate() fallback has no timeout (job 5457290).
def environment(cache: Path) -> dict[str, str]:
    return {
        "HF_HOME": str(cache / "huggingface"),
        "AIPERF_MMAP_CACHE_DIR": str(cache / "aiperf-mmap"),
        "AIPERF_DATASET_WEKA_PARALLEL_WORKERS": "1",
    }


# Loads each public dataset the way the harness does (its own name -> Hub repo table), so the
# replays find it in HF_HOME. argv: the dataset names.
_DOWNLOAD = """
import sys
from importlib.resources import files

import yaml
from datasets import load_dataset

loaders = yaml.safe_load(files("aiperf.plugin").joinpath("plugins.yaml").read_text())
for name in sys.argv[1:]:
    meta = loaders["public_dataset_loader"][name]["metadata"]
    revision = {"revision": meta["hf_revision"]} if meta.get("hf_revision") else {}
    load_dataset(meta["hf_dataset_name"], name=meta.get("hf_subset"), split=meta["hf_split"], **revision)
    print(f"downloaded {name} ({meta['hf_dataset_name']})", flush=True)
"""


# The one Hub access of a job: the benchmark process (node 0) downloads every AgentX dataset of
# the suite before the first point. The job keeps HF_HUB_OFFLINE=1, so the replays read only
# the cache and no other step goes to the Hub.
def download(agentx: Path, points: list[dict[str, Any]], cache: Path) -> tuple[list[str], dict[str, str]]:
    names = sorted({point["dataset"] for point in points if point.get("driver") == DRIVER})
    command = [str(agentx.parent / "python"), "-c", _DOWNLOAD, *names]
    return command, {**environment(cache), "HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"}


def _metric(data: dict[str, Any], tag: str, stat: str) -> float:
    # Per-run exports keep each metric at the top level; aggregate exports nest them.
    entry = data.get(tag, data.get("metrics", {}).get(tag))
    if not isinstance(entry, dict) or entry.get(stat) is None:
        raise RuntimeError(f"AgentX result has no {tag}.{stat}")
    return float(entry[stat])


# AIPerf's per-run export as the metrics that vllm bench serve reports.
def load_result(output_dir: Path, point: dict[str, Any]) -> tuple[dict[str, Any], int]:
    path = output_dir / RESULT_FILE
    if not path.is_file():
        raise RuntimeError(f"{point['name']}: AgentX wrote no {RESULT_FILE}")
    data = json.loads(path.read_text())
    metadata = data.get("metadata", {})
    result: dict[str, Any] = {
        "request_throughput": _metric(data, "request_throughput", "avg"),
        "output_throughput": _metric(data, "output_token_throughput", "avg"),
        "total_token_throughput": _metric(data, "total_token_throughput", "avg"),
        # Interactivity: output tokens per second one session sees.
        "mean_output_throughput_per_user": _metric(data, "output_token_throughput_per_user", "avg"),
        "p90_output_throughput_per_user": _metric(data, "output_token_throughput_per_user", "p90"),
        "context_overflow_count": data.get("context_overflow_count"),
        "submission_valid": metadata.get("submission_valid"),
    }
    for metric, tag in (("ttft", "time_to_first_token"), ("tpot", "inter_token_latency"),
                        ("e2el", "request_latency")):
        result[f"mean_{metric}_ms"] = _metric(data, tag, "avg")
        for percentile in (50, 90, 99):
            result[f"p{percentile}_{metric}_ms"] = _metric(data, tag, f"p{percentile}")
    count = data.get("request_count")
    completed = int(count["avg"] if isinstance(count, dict) else count or 0)
    result["completed"] = completed
    input_tokens = data.get("total_input_tokens") or data.get("input_sequence_length", {}).get("sum")
    return result, int(input_tokens or 0)
