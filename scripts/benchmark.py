#!/usr/bin/env python3
"""Run a declarative vLLM serving suite and emit fingerprinted archival results."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import socket
import subprocess
import statistics
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from provenance import (
    artifact_inventory,
    load_runtime_records,
    model_identity,
    repository_identity,
    stable_runtime_identity,
)
from script_utils import (
    DEFAULT_MODEL_PROFILE,
    MODEL_APIS,
    atomic_json,
    canonical_sha256,
    file_sha256,
    NOTES,
    UNIFORM_ROUTING,
    root_dir,
    tokenize,
)
import agentic_rollout
import agentx
import multi_turn
import profiling
import quality
import routing
import routing_analysis
import eval_replay
import rollout
import server_metrics
import steps
from failures import classify
from validity import point_validity, run_validity

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_TEMPERATURE = 0.0
MIN_PERCENTILE_SAMPLES = 100
STATUS_INTERVAL_SECONDS = 60
RANDOM_DATASET = "random"
# Suite columns that spread random prompt and answer lengths, and the side of vllm bench's
# --random-range-ratio each one sets.
RANGE_RATIOS = {"input_range_ratio": "input", "output_range_ratio": "output"}
SUMMARY_FIELDS = (
    "name",
    "scenario",
    "dataset",
    "input_len",
    "effective_input_len",
    "output_len",
    "prompts",
    "warmup_prompts",
    "concurrency",
    "repetitions",
    "total_prompts",
    "request_throughput",
    "request_throughput_sample_stddev",
    "output_throughput",
    "output_throughput_sample_stddev",
    "total_token_throughput",
    "total_token_throughput_sample_stddev",
    "mean_ttft_ms",
    "mean_ttft_ms_sample_stddev",
    "p99_ttft_ms",
    "p99_ttft_ms_sample_stddev",
    "mean_tpot_ms",
    "mean_tpot_ms_sample_stddev",
    "p99_tpot_ms",
    "p99_tpot_ms_sample_stddev",
    # From the server's /metrics: how long requests waited before they started running, and
    # how long their prefill took (the prefill role in PD). Means over the repetitions.
    "server_mean_queue_ms",
    "server_p99_queue_ms",
    "server_mean_prefill_ms",
    "server_mean_decode_ms",
    # From the gauges sampled during the passes and the step and preemption counters (server_metrics.py).
    "server_mean_running",
    "server_max_waiting",
    "server_max_kv_usage",
    "server_mean_step_tokens",
    "server_preemptions",
    # Prefix cache hits / queries (tokens) where prompts are scheduled, over all passes.
    "server_prefix_cache_hit_rate",
    # Busiest DP engine's mean running requests / the engines' mean (1.0 even) where requests decode.
    "server_dp_imbalance",
    # Validity status and flag ids of the point (validity.py), e.g. "warn: overloaded".
    "validity",
)
# Files of the serving path whose versions change results: the batch script, workers, proxy and
# scenario resolver. Their hashes go in the run record and the setup fingerprint, so a run shows
# which proxy it used even from an uncommitted tree.
HARNESS_FILES = (
    "sbatch/serve.sbatch",
    "scripts/serve-worker.sh",
    "scripts/proxy-worker.sh",
    "scripts/pd-proxy.py",
    "tools/vllm-proxy/mooncake_connector_proxy.py",
    "scripts/scenario.py",
)
BENCHER_MEASURES = {
    "request_throughput": "request-throughput-req-per-sec",
    "output_throughput": "output-throughput-tok-per-sec",
    "total_token_throughput": "total-throughput-tok-per-sec",
    "mean_ttft_ms": "mean-ttft-ms",
    "p99_ttft_ms": "p99-ttft-ms",
    "mean_tpot_ms": "mean-tpot-ms",
    "p99_tpot_ms": "p99-tpot-ms",
}


# Load and validate every point in a tab-separated benchmark suite.
# The suite columns are described in README.md, "Run the standard benchmark". Optional columns set a key
# only on the points that use them, so other points keep their identity.
def load_suite(path: Path) -> list[dict[str, Any]]:
    required = {"name", "scenario"}
    # AgentX rows replay recorded sessions and have no request-shape columns.
    shape = ("input_len", "output_len", "prompts", "warmup_prompts", "concurrency")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        columns = set(reader.fieldnames or ())
        missing = required.difference(columns)
        if missing:
            raise ValueError(f"suite is missing columns: {', '.join(sorted(missing))}")
        points: list[dict[str, Any]] = []
        names: set[str] = set()
        for line, row in enumerate(reader, start=2):
            name = row["name"].strip()
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
                raise ValueError(f"line {line}: invalid benchmark name {name!r}")
            if name in names:
                raise ValueError(f"line {line}: duplicate benchmark name {name!r}")
            names.add(name)
            point: dict[str, Any] = {"name": name, "scenario": row["scenario"].strip()}
            driver = (row.get("driver") or "").strip()
            passes = (row.get("passes") or "").strip()
            if passes:
                point["passes"] = int(passes)
                if point["passes"] < 1:
                    raise ValueError(f"line {line}: passes must be at least 1")
            if driver == agentx.DRIVER:
                agentx.parse_row(row, point, line)
                points.append(point)
                continue
            point["dataset"] = (row.get("dataset") or "").strip() or RANDOM_DATASET
            if driver == routing.DRIVER:
                routing.parse_row(row, point, line)
                points.append(point)
                continue
            if driver in (rollout.DRIVER, eval_replay.DRIVER, agentic_rollout.DRIVER):
                {rollout.DRIVER: rollout, eval_replay.DRIVER: eval_replay,
                 agentic_rollout.DRIVER: agentic_rollout}[driver].parse_row(row, point, line)
                points.append(point)
                continue
            if driver == multi_turn.DRIVER:
                multi_turn.parse_row(row, point, line)
            elif driver:
                raise ValueError(f"line {line}: unknown driver {driver!r}")
            missing = set(shape) - columns
            if missing:
                raise ValueError(f"suite is missing columns: {', '.join(sorted(missing))}")
            for field in shape:
                point[field] = int(row[field])
                if point[field] <= 0:
                    raise ValueError(f"line {line}: {field} must be positive")
            if point["prompts"] < MIN_PERCENTILE_SAMPLES:
                raise ValueError(
                    f"line {line}: prompts must be at least {MIN_PERCENTILE_SAMPLES} "
                    "for p99 metrics"
                )
            if point["warmup_prompts"] > point["prompts"]:
                raise ValueError(
                    f"line {line}: warmup_prompts cannot exceed prompts"
                )
            # request_rate: Poisson arrivals (vllm bench --request-rate); concurrency is then a cap.
            rate = (row.get("request_rate") or "").strip()
            if rate:
                point["request_rate"] = float(rate)
                if not point["request_rate"] > 0:
                    raise ValueError(f"line {line}: request_rate must be positive")
            elif point["warmup_prompts"] < point["concurrency"]:
                raise ValueError(
                    f"line {line}: warmup_prompts must reach concurrency"
                )
            # Range ratios spread lengths over len x [1 - r, 1 + r]; fixed answers make a closed loop
            # run in waves (Chonk c512 and c1024).
            for column in RANGE_RATIOS:
                ratio = (row.get(column) or "").strip()
                if ratio:
                    point[column] = float(ratio)
                    if not 0 < point[column] < 1:
                        raise ValueError(f"line {line}: {column} must be between 0 and 1")
                    if point["dataset"] != RANDOM_DATASET:
                        raise ValueError(f"line {line}: {column} needs random prompts")
            # random_prefix_len: the same random prefix before every prompt; input_len is the new part.
            prefix = (row.get("random_prefix_len") or "").strip()
            if prefix:
                point["random_prefix_len"] = int(prefix)
                if point["random_prefix_len"] <= 0:
                    raise ValueError(f"line {line}: random_prefix_len must be positive")
                if point["dataset"] != RANDOM_DATASET:
                    raise ValueError(f"line {line}: random_prefix_len needs random prompts")
            if point.get("driver") == multi_turn.DRIVER:
                multi_turn.check_point(point, line)
            points.append(point)
    if not points:
        raise ValueError("suite contains no benchmark points")
    # A routing suite collects data and times nothing, so it does not mix with timed points.
    if len({point.get("driver") == routing.DRIVER for point in points}) > 1:
        raise ValueError("routing points cannot share a suite with timed points")
    return points


# Measured passes of a point: its passes column, else one pass for random-token points, else
# `default` (--repetitions). Random-token points barely change between passes: total tok/s varied
# by a median 0.6% (P90 4.7%) over 1,081 points of 78 runs from 2026-11-20 to 2026-11-30.
def measured_passes(point: dict[str, Any], default: int) -> int:
    if "passes" in point:
        return point["passes"]
    if not point.get("driver") and point.get("dataset") == RANDOM_DATASET:
        return 1
    return default


# Real-text points read <dataset_dir>/<dataset>-in<input_len>.jsonl from scripts/make-dataset.py.
def dataset_file(dataset_dir: Path, point: dict[str, Any]) -> Path:
    return dataset_dir / f"{point['dataset']}-in{point['input_len']}.jsonl"


# The points a model without a chat template (api=completions) cannot run. The multi-turn and
# AgentX clients send chat requests. Real-text prompt files are cut to length under a chat
# template, unless make-dataset.py built them with --no-chat-template (chat_template false in
# <dataset>.build.json): then they are cut to raw token counts, as /v1/completions sends them.
def chat_only_points(points: list[dict[str, Any]], dataset_dir: Path) -> list[str]:
    def raw_text(dataset: str) -> bool:
        build = dataset_dir / f"{dataset}.build.json"
        return build.is_file() and json.loads(build.read_text()).get("chat_template") is False

    return [
        point["name"]
        for point in points
        # Routing, eval and agentic-rollout points send raw /v1/completions requests, whatever the prompt file.
        if point.get("driver") not in (routing.DRIVER, eval_replay.DRIVER, agentic_rollout.DRIVER)
        and ((point.get("driver") and point.get("driver") != rollout.DRIVER)
             or (point.get("dataset", RANDOM_DATASET) != RANDOM_DATASET and not raw_text(point["dataset"])))
    ]


# Record the prompt file of every real-text point; a short file would make vLLM reuse prompts.
def resolve_datasets(points: list[dict[str, Any]], dataset_dir: Path) -> dict[str, Any]:
    records = {}
    for point in points:
        if point.get("driver") == agentx.DRIVER:
            # AgentX downloads its public dataset itself; the name pins the version.
            records[point["name"]] = {"public_dataset": point["dataset"]}
            continue
        if point.get("driver") == eval_replay.DRIVER:
            path = eval_replay.requests_file(dataset_dir, point)
            if not path.is_file():
                raise ValueError(f"{point['name']}: {path} is missing")
            records[point["name"]] = {"file": path.name, "sha256": file_sha256(path), "build": eval_replay.build_info(dataset_dir, point)}
            continue
        if point.get("driver") == agentic_rollout.DRIVER:
            path = agentic_rollout.episode_file(dataset_dir, point)
            if not path.is_file():
                raise ValueError(f"{point['name']}: {path} is missing")
            build = agentic_rollout.build_info(dataset_dir, point)
            agentic_rollout.check(point, build)
            # The build's system prompt is in the file's build.json; the record keeps the statistics.
            records[point["name"]] = {"file": path.name, "sha256": file_sha256(path),
                                      "build": {k: v for k, v in build.items() if k != "system"}}
            continue
        if point.get("driver") == rollout.DRIVER:
            path = rollout.rollout_file(dataset_dir, point)
            if not path.is_file():
                raise ValueError(f"{point['name']}: {path} is missing")
            build = rollout.build_info(dataset_dir, point)
            rollout.check(point, build)
            records[point["name"]] = {"file": path.name, "sha256": file_sha256(path), "build": build}
            continue
        if point.get("driver") == multi_turn.DRIVER:
            path = multi_turn.data_file(dataset_dir, point)
            if not path.is_file():
                raise ValueError(f"{point['name']}: {path} is missing")
            build = path.with_suffix(".build.json")
            records[point["name"]] = {"file": path.name, "sha256": file_sha256(path),
                                      **({"build": json.loads(build.read_text())} if point.get("source") and build.is_file() else {})}
            continue
        if point["dataset"] == RANDOM_DATASET:
            continue
        path = dataset_file(dataset_dir, point)
        if not path.is_file():
            raise ValueError(f"{point['name']}: {path} is missing; build it with make-dataset.py")
        with path.open() as stream:
            rows = sum(1 for line in stream if line.strip())
        if rows < point["prompts"]:
            raise ValueError(f"{point['name']}: {path} has {rows} of {point['prompts']} prompts")
        records[point["name"]] = {"file": path.name, "sha256": file_sha256(path)}
    return records


# KV cache capacity of every engine, from the vLLM start-up lines of each node's server log.
def kv_cache_tokens(logdir: Path) -> dict[str, dict[str, int]]:
    # A single engine (DP1, e.g. TP4 x PP4) logs as plain "EngineCore", without a DP index.
    pattern = re.compile(r"\(EngineCore(?:_DP(\d+))? [^)]*\).*GPU KV cache size: ([\d,]+) tokens")
    capacity: dict[str, dict[str, int]] = {}
    for log in sorted(logdir.glob("serve-*-node*.log")):
        role = log.name.removeprefix("serve-").rsplit("-node", 1)[0]
        for match in pattern.finditer(log.read_text(errors="replace")):
            capacity.setdefault(role, {})[match[1] or "0"] = int(match[2].replace(",", ""))
    return capacity


# Replace the statistical measurement volume with the point's explicit warmup volume.
def make_warmup_point(point: dict[str, Any]) -> dict[str, Any]:
    if point.get("driver") == eval_replay.DRIVER:
        return {**point, "warmup": True}  # its own share, from the other end of the questions
    return {
        **point,
        "measurement_prompts": point["prompts"],
        "prompts": point["warmup_prompts"],
    }


# Convert an arbitrary label into a stable identifier component.
def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


# Emit one UTC timestamped line that remains readable in redirected Slurm logs.
def log_status(message: str) -> None:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[status {timestamp}] {message}", flush=True)


# Format monotonic elapsed time without wall-clock assumptions.
def format_elapsed(seconds: float) -> str:
    return str(timedelta(seconds=max(0, int(seconds))))


# Run a long command with periodic liveness messages while preserving its output.
def run_with_heartbeat(
    command: list[str],
    label: str,
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> None:
    started = time.monotonic()
    options: dict[str, Any] = {}
    if env is not None:
        options["env"] = {**os.environ, **env}
    if cwd is not None:
        options["cwd"] = cwd
    process = subprocess.Popen(command, **options)
    try:
        while True:
            try:
                return_code = process.wait(timeout=STATUS_INTERVAL_SECONDS)
                break
            except subprocess.TimeoutExpired:
                log_status(
                    f"{label}: still running; "
                    f"elapsed={format_elapsed(time.monotonic() - started)}"
                )
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    log_status(
        f"{label}: complete; elapsed={format_elapsed(time.monotonic() - started)}"
    )


# Run one vllm bench serve invocation. The client sometimes dies from a signal (SIGSEGV) while it
# exits, after it has written a complete result file; that result is kept, and the signal is
# returned for the manifest. A crash before a complete result, or any other failure, still raises.
# PYTHONFAULTHANDLER makes such a crash print every thread's stack into the job log.
def run_bench_client(command: list[str], label: str, result_file: Path, prompts: int) -> dict[str, Any]:
    started = time.time()
    try:
        run_with_heartbeat(command, label, env={"PYTHONFAULTHANDLER": "1"})
        return {}
    except subprocess.CalledProcessError as error:
        if error.returncode >= 0 or not result_file.is_file() or result_file.stat().st_mtime < started:
            raise
        try:
            result = json.loads(result_file.read_text())
        except (OSError, json.JSONDecodeError):
            raise error from None
        if result.get("completed") != prompts or result.get("failed", 0) != 0:
            raise
        log_status(
            f"{label}: client exited by signal {-error.returncode} after writing a complete "
            f"result ({prompts} requests); keeping it"
        )
        return {"client_exit_signal": -error.returncode}


# Verify both raw-token and chat-template tokenization through the serving endpoint. A model
# served over raw completions (a base model without a chat template) checks raw tokens only.
def verify_token_alignment(base_url: str, model: str, api: str = "chat") -> dict[str, Any]:
    endpoint = f"{base_url.rstrip('/')}/tokenize"
    probe = "benchmark token alignment probe"

    def token_count(payload: dict[str, Any]) -> int:
        return tokenize(base_url, {"model": model, **payload}, timeout=30)

    raw_tokens = token_count({"prompt": probe, "add_special_tokens": False})
    if api == "completions":
        return {
            "endpoint": endpoint,
            "model": model,
            "api": api,
            "raw_probe_tokens": raw_tokens,
            "chat_template_token_overhead": 0,
        }
    post_template_tokens = token_count(
        {
            "messages": [{"role": "user", "content": probe}],
            "add_generation_prompt": True,
            "add_special_tokens": False,
        }
    )
    overhead = post_template_tokens - raw_tokens
    if overhead < 0:
        raise RuntimeError(
            "chat template removed tokens from the alignment probe: "
            f"raw={raw_tokens}, post_template={post_template_tokens}"
        )
    return {
        "endpoint": endpoint,
        "model": model,
        "raw_probe_tokens": raw_tokens,
        "post_template_probe_tokens": post_template_tokens,
        "chat_template_token_overhead": overhead,
    }


# Build one reproducible vLLM benchmark invocation.
def build_benchmark_command(
    args: argparse.Namespace,
    point: dict[str, Any],
    result_file: Path,
    *,
    label: str,
    warmups: int,
    requests_file: Path | None = None,
) -> list[str]:
    if requests_file is not None:
        # Rollouts: each request's own output length (--output-len -1), in file order, so the
        # groups arrive together, sampled as training samples.
        dataset_args = ["--dataset-name", "custom", "--dataset-path", str(requests_file),
                        "--skip-chat-template", "--disable-shuffle"]
    elif point["dataset"] == RANDOM_DATASET:
        dataset_args = [
            "--dataset-name",
            RANDOM_DATASET,
            "--input-len",
            str(point["input_len"]),
        ]
        ratios = {side: point.get(column, 0.0) for column, side in RANGE_RATIOS.items()}
        if any(ratios.values()):
            dataset_args += ["--random-range-ratio", json.dumps(ratios)]
        if "random_prefix_len" in point:
            dataset_args += ["--random-prefix-len", str(point["random_prefix_len"])]
    else:
        # The prompt files hold raw text. The server applies the chat template once, as
        # it does for random prompts, so the client must not apply it as well.
        dataset_args = [
            "--dataset-name",
            "custom",
            "--dataset-path",
            str(dataset_file(args.dataset_dir, point)),
            "--skip-chat-template",
        ]
    completions = args.api == "completions"
    return [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai" if completions else "openai-chat",
        "--endpoint",
        "/v1/completions" if completions else "/v1/chat/completions",
        "--base-url",
        args.base_url,
        "--model",
        args.served_model_name,
        "--served-model-name",
        args.served_model_name,
        "--tokenizer",
        args.model,
        "--ignore-eos",
        "--temperature",
        str(rollout.TEMPERATURE if requests_file is not None else BENCHMARK_TEMPERATURE),
        *dataset_args,
        "--output-len",
        str(-1 if requests_file is not None else point["output_len"]),
        "--num-prompts",
        str(point["prompts"]),
        "--max-concurrency",
        str(point["concurrency"]),
        *(["--request-rate", str(point["request_rate"])] if "request_rate" in point else []),
        "--num-warmups",
        str(warmups),
        "--seed",
        "0",
        "--disable-tqdm",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "50,90,95,99",
        "--save-result",
        "--result-dir",
        str(result_file.parent),
        "--result-filename",
        result_file.name,
        "--label",
        label,
    ]


# Run one rollout invocation on the next unused rows of its file; return its metrics and what
# reproduces it.
def run_rollout(
    args: argparse.Namespace, point: dict[str, Any], result_file: Path, *, label: str, overhead: int
) -> tuple[dict[str, Any], int, list[str], dict[str, Any]]:
    path = rollout.rollout_file(args.dataset_dir, point)
    rows, start = rollout.take(path, point["prompts"])
    with tempfile.TemporaryDirectory() as directory:
        requests_file = Path(directory) / "requests.jsonl"
        rollout.write_requests(rows, requests_file)
        command = build_benchmark_command(args, point, result_file, label=label, warmups=0, requests_file=requests_file)
        extra = run_bench_client(command, label, result_file, point["prompts"])
    result, total_input_tokens = rollout.load_result(result_file, point, rows, overhead)
    return result, total_input_tokens, command, {**extra, "rollout_rows": [start, start + len(rows)],
                                                 "output_tokens_planned": sum(r["output_tokens"] for r in rows)}


# Run one multi-turn invocation; return its metrics and what reproduces it.
def run_multi_turn(
    args: argparse.Namespace,
    point: dict[str, Any],
    result_file: Path,
    *,
    seed: int,
    label: str,
) -> tuple[dict[str, Any], int, list[str], dict[str, Any]]:
    config_file = result_file.with_name(f"{result_file.stem}.conversations.json")
    with tempfile.TemporaryDirectory() as directory:
        if point.get("source"):
            # Replay: the next unused conversations of the file, kept in a temporary file (the
            # record keeps their indices); the generator's config otherwise.
            conversations, first = multi_turn.take_conversations(multi_turn.data_file(args.dataset_dir, point), point)
            config_file = Path(directory) / "conversations.json"
            config_file.write_text(json.dumps(conversations, ensure_ascii=False))
            record = {"seed": seed, "conversation_rows": [first, first + len(conversations)]}
        else:
            text, offset = multi_turn.rotated_text(multi_turn.data_file(args.dataset_dir, point), seed, Path(directory))
            config_file.write_text(json.dumps(multi_turn.conversations_config(point, text), indent=2) + "\n")
            record = {"seed": seed, "text_offset": offset, "conversations_config": config_file.name}
        command = multi_turn.command(
            point,
            python=sys.executable,
            model=args.model,
            served_model_name=args.served_model_name,
            base_url=args.base_url,
            config_file=config_file,
            result_file=result_file,
            seed=seed,
            request_timeout=args.multi_turn_request_timeout,
        )
        run_with_heartbeat(command, label)
    result, total_input_tokens = multi_turn.load_result(result_file, point)
    return result, total_input_tokens, command, record


# Where AgentX keeps the traces and its corpus cache, under CLIENT_CACHE.
def agentx_cache(args: argparse.Namespace) -> Path:
    cache = args.client_cache / "agentx"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


# Install the AgentX harness into container /tmp (RAM) with uv and download the suite's traces;
# return its executable.
def prepare_agentx(args: argparse.Namespace, points: list[dict[str, Any]]) -> Path:
    if args.client_cache is None:
        raise ValueError("agentx points need --client-cache (CLIENT_CACHE) for uv and the traces")
    environment = Path(tempfile.mkdtemp(prefix="agentx-", dir=args.client_env_root))
    run_with_heartbeat(
        ["bash", str(ROOT / "scripts/client-env.sh"), str(environment), agentx.PYTHON,
         *agentx.PACKAGES],
        "AgentX client install",
        env={"CLIENT_CACHE": str(args.client_cache)},
    )
    executable = environment / "bin/agentx"
    cache = agentx_cache(args)
    command, env = agentx.download(executable, points, cache)
    run_with_heartbeat(command, "AgentX trace download", env=env, cwd=cache)
    return executable


# Run one AgentX replay; return its metrics and the command.
def run_agentx(
    args: argparse.Namespace,
    point: dict[str, Any],
    output_dir: Path,
    *,
    duration: int,
    label: str,
) -> tuple[dict[str, Any], int, list[str]]:
    command = agentx.command(
        point,
        agentx=args.agentx,
        base_url=args.base_url,
        served_model_name=args.served_model_name,
        tokenizer=args.model,
        duration=duration,
        output_dir=output_dir,
    )
    cache = agentx_cache(args)
    run_with_heartbeat(command, label, env=agentx.environment(cache), cwd=cache)
    result, total_input_tokens = agentx.load_result(output_dir, point)
    return result, total_input_tokens, command


# Load one completed invocation and enforce request and post-template token counts.
def load_benchmark_result(
    result_file: Path,
    point: dict[str, Any],
    effective_input_len: int,
) -> tuple[dict[str, Any], int]:
    result_file.with_suffix(".pytorch.json").unlink(missing_ok=True)
    result = json.loads(result_file.read_text())
    completed = int(result.get("completed", 0))
    failed = int(result.get("failed", 0))
    if completed != point["prompts"] or failed:
        raise RuntimeError(
            f"{point['name']}: completed={completed}/{point['prompts']}, failed={failed}"
        )
    total_input_tokens = result.get("total_input_tokens")
    if not isinstance(total_input_tokens, int):
        raise RuntimeError(
            f"{point['name']}: vLLM result is missing integer total_input_tokens"
        )
    expected_input_tokens = effective_input_len * completed
    # Tokenizers are not symmetric: decoding token IDs to text and encoding that text again can
    # merge or split neighbouring tokens. vLLM's random dataset builds prompts that way, so a
    # long prompt can come out one token longer or shorter. Allow up to one token per request;
    # a wrong chat template or truncated prompts differ by far more. The observed total is kept
    # in the run record next to the expected per-request length.
    drift = total_input_tokens - expected_input_tokens
    # With input_range_ratio r, each prompt length is drawn from [len*(1-r), len*(1+r)], so only
    # the bound of that range is a real check; the per-request length is then a mean.
    allowed = completed + round(point.get("input_range_ratio", 0.0) * expected_input_tokens)
    if abs(drift) > allowed:
        raise RuntimeError(
            f"{point['name']}: post-template input length mismatch: "
            f"observed={total_input_tokens}, expected={expected_input_tokens} "
            f"({effective_input_len} per request)"
        )
    if drift:
        log_status(
            f"{point['name']}: input tokens differ by {drift:+d} over {completed} requests "
            f"(observed={total_input_tokens}, expected={expected_input_tokens})"
        )
    return result, total_input_tokens


# Mean over the repetitions of the server-side queue, prefill and decode times; blank if no
# repetition had metrics. Queue and prefill come from the role that schedules the prompts, decode
# from the role that decodes (the same server in single mode).
def server_summary(
    records: list[dict[str, Any] | None], prompt_role: str, decode_role: str
) -> dict[str, float | None]:
    def mean(histogram: str, field: str) -> float | None:
        role = decode_role if histogram == "decode" else prompt_role
        rows = [(record or {}).get(role) or {} for record in records]
        values = [
            row[histogram][field]
            for row in rows
            if histogram in row and row[histogram][field] is not None
        ]
        return statistics.fmean(values) if values else None

    # Gauges and counters of a role over the passes: running requests and KV use where requests
    # decode, waiting requests and step sizes where prompts are scheduled.
    def over(role: str, pick: Any, combine: Any = statistics.fmean) -> float | None:
        values = [v for v in (pick((record or {}).get(role) or {}) for record in records) if v is not None]
        return combine(values) if values else None

    def gauge(name: str, stat: str) -> Any:
        return lambda row: ((row.get("gauges") or {}).get(name) or {}).get(stat)

    return {
        "server_mean_queue_ms": mean("queue", "mean_ms"),
        "server_p99_queue_ms": mean("queue", "p99_ms"),
        "server_mean_prefill_ms": mean("prefill", "mean_ms"),
        "server_mean_decode_ms": mean("decode", "mean_ms"),
        "server_mean_running": over(decode_role, gauge("running", "mean")),
        "server_max_waiting": over(prompt_role, gauge("waiting", "max"), max),
        "server_max_kv_usage": over(decode_role, gauge("kv_usage", "max"), max),
        "server_mean_step_tokens": over(prompt_role, lambda row: (row.get("step_tokens") or {}).get("mean")),
        "server_preemptions": over(decode_role, lambda row: (row.get("counters") or {}).get("preemptions"), sum),
        "server_dp_imbalance": over(decode_role, lambda row: (row.get("gauges") or {}).get("dp_imbalance"), max),
        "server_prefix_cache_hit_rate": server_metrics.hit_rate(
            [((record or {}).get(prompt_role) or {}).get("counters") or {} for record in records]),
    }


# Aggregate independent suite passes and expose their run-to-run variation.
def aggregate_measurements(
    name: str,
    results: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    if not results:
        raise ValueError(f"{name}: no measured passes")
    summary: dict[str, float] = {}
    bencher: dict[str, dict[str, float]] = {}
    for field, measure in BENCHER_MEASURES.items():
        try:
            values = [float(result[field]) for result in results]
        except KeyError as error:
            raise RuntimeError(f"{name}: vLLM result is missing {field}") from error
        mean = statistics.fmean(values)
        # One pass has no spread: leave it blank rather than report zero.
        sample_stddev = statistics.stdev(values) if len(values) > 1 else None
        summary[field] = mean
        summary[f"{field}_sample_stddev"] = sample_stddev
        bencher[measure] = {"value": mean}
        if sample_stddev is not None:
            bencher[measure].update(
                lower_value=mean - sample_stddev, upper_value=mean + sample_stddev
            )
    return summary, bencher


# Publish all node-local JIT artifacts after the full warmup and before measurement.
def publish_jit_cache_after_warmup(
    logdir: Path,
) -> tuple[dict[str, Any], list[str] | None]:
    mode = os.getenv("JIT_CACHE_MODE", "off")
    phase = "after-full-suite-warmup"
    if mode != "readwrite":
        return {"status": "not-published", "mode": mode, "phase": phase}, None

    required = ("JIT_CACHE_TRIGGER", "JIT_CACHE_STAGING")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            "JIT cache publication is missing environment variables: "
            + ", ".join(missing)
        )
    trigger = Path(os.environ["JIT_CACHE_TRIGGER"])
    output = logdir / "jit-cache-publication.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/jit-cache.py"),
        "publish",
        "--staging",
        os.environ["JIT_CACHE_STAGING"],
        "--output",
        str(output),
        "--expected-bundles",
        os.getenv("SLURM_JOB_NUM_NODES", "1"),
        "--strict",
    ]
    trigger.touch()
    run_with_heartbeat(command, "JIT cache publication")
    publication = json.loads(output.read_text())
    # A stale job (its cache base was pruned) skips publication; the run carries on.
    if publication.get("status") not in {"published", "unchanged", "conflict", "stale"}:
        raise RuntimeError(f"JIT cache publication did not complete: {publication}")
    return {**publication, "mode": mode, "phase": phase}, command


# Archive the exact vLLM configs and allowlisted process environments used by the run.
def archive_reproduction_bundle(
    scenario_path: Path,
    output_dir: Path,
    runtime_records: list[dict[str, Any]],
) -> dict[str, Any]:
    scenario = json.loads(scenario_path.read_text())
    configured = scenario.get("vllm_configs")
    if not isinstance(configured, dict) or not configured:
        raise ValueError("resolved scenario has no vLLM configuration records")

    reproduction_dir = output_dir / "reproduction"
    vllm_dir = reproduction_dir / "vllm"
    vllm_dir.mkdir(parents=True)
    archived_configs: list[dict[str, Any]] = []
    identity_configs: list[dict[str, Any]] = []
    for role in sorted(configured):
        records = configured[role]
        for node_rank in sorted(records, key=int):
            record = records[node_rank]
            relative = Path(record["path"])
            source = scenario_path.parent / relative
            if not source.is_file():
                raise FileNotFoundError(f"vLLM configuration is missing: {source}")
            source_sha256 = file_sha256(source)
            if source_sha256 != record.get("sha256"):
                raise ValueError(f"vLLM configuration checksum mismatch: {source}")
            destination = vllm_dir / relative.name
            shutil.copyfile(source, destination)
            archived_configs.append(
                {
                    "role": role,
                    "node_rank": int(node_rank),
                    "path": destination.relative_to(reproduction_dir).as_posix(),
                    "sha256": source_sha256,
                    "identity_sha256": record["identity_sha256"],
                }
            )
            identity_configs.append(
                {
                    "role": role,
                    "node_rank": int(node_rank),
                    "sha256": record["identity_sha256"],
                }
            )

    environments = [
        {
            "deployment_role": record["deployment_role"],
            "node_rank": record["node_rank"],
            "environment": record["environment"],
        }
        for record in sorted(
            runtime_records,
            key=lambda item: (item["deployment_role"], item["node_rank"]),
        )
    ]
    environment_path = reproduction_dir / "environment.json"
    atomic_json(
        environment_path,
        {
            "schema_version": 1,
            "records": environments,
        },
    )

    # Runtime-local paths are archived exactly but excluded from experiment identity.
    identity_environments = []
    for record in environments:
        environment = dict(record["environment"])
        for name in ("JIT_CACHE_ROOT", "MOONCAKE_CONFIG_PATH"):
            if name in environment:
                environment[name] = f"<{name.lower()}>"
        identity_environments.append(
            {
                "deployment_role": record["deployment_role"],
                "node_rank": record["node_rank"],
                "environment": environment,
            }
        )
    identity_sha256 = canonical_sha256(
        {
            "schema_version": 1,
            "vllm_configs": identity_configs,
            "environment": identity_environments,
        }
    )
    bundle_path = reproduction_dir / "bundle.json"
    atomic_json(
        bundle_path,
        {
            "schema_version": 1,
            "scenario_id": scenario["id"],
            "mode": scenario.get("mode", "single"),
            "identity_sha256": identity_sha256,
            "vllm_configs": archived_configs,
            "environment": {
                "path": environment_path.relative_to(reproduction_dir).as_posix(),
                "sha256": file_sha256(environment_path),
            },
        },
    )
    return {
        "schema_version": 1,
        "path": bundle_path.relative_to(output_dir).as_posix(),
        "sha256": file_sha256(bundle_path),
        "identity_sha256": identity_sha256,
        "vllm_config_count": len(archived_configs),
    }


# Record a failed run in its manifest: the error and its failure class.
def record_failure(manifest: dict[str, Any], output_dir: Path, stage: str, error: BaseException) -> None:
    log_status(f"benchmark run {manifest['run_id']}: failed; error={error!r}")
    if manifest["warmup"]["status"] == "running":
        manifest["warmup"]["status"] = "failed"
    manifest["status"] = "failed"
    manifest["error"] = repr(error)
    manifest["error_class"] = classify(stage, [("benchmark.py", repr(error))])
    manifest["artifacts"] = artifact_inventory(output_dir)
    atomic_json(output_dir / "manifest.json", manifest)


# A routing suite (routing.py): capture the experts of every token of every point instead of
# timing requests. The raw routes go to $ROUTING_RAW_ROOT (they are large); the record keeps the
# expert counts (routing/counts.npz) and the analysis of each point and phase.
def collect_routing(args: argparse.Namespace, points: list[dict[str, Any]], manifest: dict[str, Any],
                    output_dir: Path) -> None:
    import numpy as np

    run_id = manifest["run_id"]
    raw_dir = root_dir(routing.RAW | {"path": run_id})
    raw_dir.mkdir(parents=True, exist_ok=True)
    experts = routing.expert_count(Path(args.model))
    tables = {}
    manifest["warmup"]["status"] = "not-run"
    manifest["stages"]["measurement_started_at"] = utc_now()
    for index, point in enumerate(points, start=1):
        label = f"routing {index}/{len(points)} {point['name']}"
        log_status(f"{label}: starting; dataset={point['dataset']} in={point['input_len']} "
                   f"out={point['output_len']} prompts={point['prompts']}")
        if point["dataset"] == RANDOM_DATASET:
            prompts = routing.random_prompts(args.model, point["prompts"], point["input_len"])
        else:
            prompts = routing.text_prompts(dataset_file(args.dataset_dir, point), point["prompts"])
        record = routing.capture(args.base_url, args.served_model_name, prompts, point, run_id)
        raw_file = raw_dir / f"{point['name']}.npz"
        np.savez_compressed(raw_file, **record)
        summary = {}
        for phase in routing.PHASES:
            routes = record[phase]
            counts = routing_analysis.expert_counts(routes, experts)
            summary[phase] = routing_analysis.summarize(
                routes, counts, record[f"{phase}_lengths"], record["moe_layers"], phase)
            if routes.shape[0]:
                tables[f"{point['name']}.{phase}"] = counts
        manifest["points"].append({
            **point, "moe_layers": record["moe_layers"].tolist(),
            "raw": routing.RAW | {"path": f"{run_id}/{raw_file.name}", "sha256": file_sha256(raw_file)},
            "routing": summary,
        })
        atomic_json(output_dir / "manifest.json", manifest)
        log_status(f"{label}: complete; prefill tokens={summary['prefill']['tokens']} "
                   f"decode tokens={summary['decode']['tokens']}")
    manifest["stages"]["measurement_completed_at"] = utc_now()
    (output_dir / "routing").mkdir()
    np.savez_compressed(output_dir / "routing/counts.npz", **tables)
    manifest["routing"] = {
        "experts": experts, "placement": "linear",
        # How far apart the datasets route, prefill and decode apart.
        "distances": {phase: routing_analysis.distances(
            {name.removesuffix(f".{phase}"): table for name, table in tables.items() if name.endswith(f".{phase}")})
            for phase in routing.PHASES},
    }
    manifest["jit_cache_publication"], manifest["jit_cache_publication_command"] = (
        publish_jit_cache_after_warmup(args.logdir.resolve()))


# The step log of the span from `start` to now (scripts/steps.py): its lines go to `path`, and the
# record gets the file and the summary. Nothing when the step log is off or has no line in the span.
# Waits up to STEP_LOG_WAIT_S for the servers to write the span; after that, the record says so.
STEP_LOG_WAIT_S = 300.0


def record_steps(path: Path, start: float, record: dict[str, Any], output_dir: Path) -> None:
    folder, end = steps.directory(), time.time()
    if not folder or not folder.is_dir():
        return
    if not steps.wait_written(folder, start, end, STEP_LOG_WAIT_S):
        record["steps_incomplete"] = f"a server had not written its steps up to the end after {STEP_LOG_WAIT_S:.0f} s"
    rows = steps.read(folder, start, end)
    if rows:
        steps.write(path, rows)
        record["steps_series"] = str(path.relative_to(output_dir))
        record["step_summary"] = steps.summary(rows)


# Replay the chosen points with their profile windows (profiling.Windows: peak, and drain for a
# point whose load ends), after the measured passes. A failed replay or window is recorded and the
# run carries on.
def profile_run(args: argparse.Namespace, points: list[dict[str, Any]], manifest: dict[str, Any],
                output_dir: Path, raw_dir: Path, urls: dict[str, str]) -> None:
    profiler = profiling.kind(manifest["scenario"])
    chosen = profiling.chosen_points(points, profiler)
    if not chosen:
        return
    record: dict[str, Any] = {
        "profiler": profiler, "steps": os.getenv("TORCH_PROFILE_STEPS") if profiler == "torch" else None,
        "dir": profiling.PROFILES | {"path": f"run-{os.getenv('SLURM_JOB_ID', 'local')}"}, "windows": [],
    }
    manifest["profiles"] = record
    manifest["stages"]["profile_started_at"] = utc_now()
    for point in chosen:
        label = f"profile {point['name']}"
        entry: dict[str, Any] = {"point": point["name"]}
        record["windows"].append(entry)
        windows = profiling.Windows(
            urls, profiler, entry, cap=profiling.engine_cap(manifest["scenario"]),
            drain=point.get("driver", "") in profiling.DRAINING, traces=root_dir(record["dir"]),
            min_load=profiling.MIN_LOAD_SECONDS.get(point.get("driver", ""), profiling.DEFAULT_MIN_LOAD_SECONDS))
        try:
            replay = profiling.replay_point(point)
            result_file = raw_dir / point["name"] / "profile-replay.json"
            started = time.time()
            windows.start()
            if point.get("driver"):
                # Its own driver, as the measured passes run it, with new prompts or conversations.
                log_status(f"{label}: starting; replay with driver {point['driver']} profiler={profiler}")
                run_point(args, replay, result_file, label, f"{point['name']}-profile", seed=900,
                          warmups=0, duration=point.get("warmup_duration"), effective=None)
            else:
                command = build_benchmark_command(args, replay, result_file, label=f"{point['name']}-profile", warmups=0)
                log_status(f"{label}: starting; replay prompts={replay['prompts']} profiler={profiler}")
                run_bench_client(command, label, result_file, replay["prompts"])
        except Exception as error:  # noqa: BLE001 - a failed window is recorded; the run carries on
            entry["error"] = repr(error)
        finally:
            windows.finish(raw_dir / point["name"] / "profile-gauges.jsonl")
            record_steps(raw_dir / point["name"] / "profile-steps.jsonl.gz", started, entry, output_dir)
        log_status(f"{label}: {'failed; ' + entry['error'] if 'error' in entry else 'complete'}")
        atomic_json(output_dir / "manifest.json", manifest)
    manifest["stages"]["profile_completed_at"] = utc_now()


# The output check (quality.py) after the measured passes and profiles, so it never touches their
# timings; frontier.py compares it with the model's reference run. A failed check is recorded and
# the run carries on. A routing-collect server (return-routed-experts) is not checked, and neither
# is simulated uniform routing (routing-uniform): its outputs are not the model's.
def check_quality(args: argparse.Namespace, points: list[dict[str, Any]], manifest: dict[str, Any], output_dir: Path) -> None:
    path = quality.requests_file(args.dataset_dir)
    if any(point.get("driver") == routing.DRIVER for point in points):
        return
    if UNIFORM_ROUTING in manifest["scenario"].get("components", []):
        manifest["quality"] = {"skipped": "simulated uniform MoE routing"}
        return
    if not path.is_file():
        manifest["quality"] = {"skipped": f"no {path.name} in {args.dataset_dir}"}
        return
    record: dict[str, Any] = {"file": quality.FILE, "requests": {"file": path.name, "sha256": file_sha256(path)}}
    manifest["quality"] = record
    manifest["stages"]["quality_started_at"] = utc_now()
    log_status("output check: starting")
    try:
        run_with_heartbeat(quality.command(python=sys.executable, path=path, base_url=args.base_url,
                                           model=args.served_model_name, result_file=output_dir / quality.FILE), "output check")
        record.update(quality.summary(quality.load(output_dir / quality.FILE)))
    except Exception as error:  # noqa: BLE001 - recorded; the run carries on
        record["error"] = repr(error)
    manifest["stages"]["quality_completed_at"] = utc_now()
    log_status(f"output check: {'failed; ' + record['error'] if 'error' in record else 'complete'}; "
               f"gsm8k={record.get('gsm8k')} humaneval={record.get('humaneval')} drift_tokens={record.get('drift_tokens')}")
    atomic_json(output_dir / "manifest.json", manifest)


# Prompt tokens per request as the server counts them: prompt, shared prefix and chat template.
def effective_input_len(point: dict[str, Any], token_alignment: dict[str, Any]) -> int | None:
    if "input_len" not in point:
        return None
    return point["input_len"] + point.get("random_prefix_len", 0) + token_alignment["chat_template_token_overhead"]


# Run one point with its client. Returns the result, the input tokens, the command, extra record
# fields and the result file (AgentX writes a folder: raw_file without its suffix).
def run_point(args: argparse.Namespace, point: dict[str, Any], raw_file: Path, label: str, bench_label: str,
              seed: int, warmups: int, duration: int | None, effective: int | None) -> tuple[Any, ...]:
    if point.get("driver") == agentx.DRIVER:
        log_status(f"{label}: starting; dataset={point['dataset']} concurrency={point['concurrency']} duration={duration}s")
        out = raw_file.with_suffix("")
        result, tokens, command = run_agentx(args, point, out, duration=duration, label=label)
        return result, tokens, command, agentx.per_user(out), out / agentx.RESULT_FILE
    if point.get("driver") == eval_replay.DRIVER:
        warmup = bool(point.get("warmup"))
        log_status(f"{label}: starting; eval share={point['warmup_share' if warmup else 'share']} "
                   f"concurrency={point['concurrency']} per stream dataset={point['dataset']}")
        command = eval_replay.command(point, python=sys.executable, path=eval_replay.requests_file(args.dataset_dir, point),
                                      base_url=args.base_url, model=args.served_model_name, result_file=raw_file,
                                      warmup=warmup, timeout=args.multi_turn_request_timeout)
        run_with_heartbeat(command, label)
        result, tokens = eval_replay.load_result(raw_file, point)
        return result, tokens, command, {"streams": result["streams"]}, raw_file
    if point.get("driver") == agentic_rollout.DRIVER:
        log_status(f"{label}: starting; episodes={point['prompts']} in flight={point['concurrency']} dataset={point['dataset']}")
        path = agentic_rollout.episode_file(args.dataset_dir, point)
        first = agentic_rollout.take(path, point["prompts"])
        command = agentic_rollout.command(point, python=sys.executable, path=path, base_url=args.base_url,
                                          model=args.served_model_name, result_file=raw_file, first=first,
                                          timeout=args.multi_turn_request_timeout)
        run_with_heartbeat(command, label)
        result, tokens = agentic_rollout.load_result(raw_file, point)
        return result, tokens, command, {"episodes": result["episodes"], "episode_range": [first, first + point["prompts"]]}, raw_file
    if point.get("driver") == rollout.DRIVER:
        log_status(f"{label}: starting; rollouts={point['prompts']} concurrency={point['concurrency']} dataset={point['dataset']}")
        result, tokens, command, extra = run_rollout(args, point, raw_file, label=bench_label,
                                                     overhead=args.prompt_overhead)
        return result, tokens, command, extra, raw_file
    log_status(f"{label}: starting; in={point['input_len']} effective_in={effective} out={point['output_len']} "
               f"prompts={point['prompts']} concurrency={point['concurrency']}")
    if point.get("driver") == multi_turn.DRIVER:
        result, tokens, command, extra = run_multi_turn(args, point, raw_file, seed=seed, label=label)
        return result, tokens, command, extra, raw_file
    command = build_benchmark_command(args, point, raw_file, label=bench_label, warmups=warmups)
    extra = run_bench_client(command, label, raw_file, point["prompts"])
    result, tokens = load_benchmark_result(raw_file, point, effective)
    return result, tokens, command, extra, raw_file


# Parse benchmark execution and provenance options.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "datasets",
        help="directory with the <dataset>-in<input_len>.jsonl prompt files",
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model-name", default="glm-5.3")
    parser.add_argument("--model-profile", default=DEFAULT_MODEL_PROFILE)
    parser.add_argument(
        "--api",
        choices=MODEL_APIS,
        default="chat",
        help="chat: /v1/chat/completions with the chat template; completions: raw /v1/completions",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id")
    parser.add_argument("--platform", required=True, choices=("cuda", "rocm"))
    parser.add_argument(
        "--runtime-backend",
        required=True,
        choices=("container", "uenv"),
    )
    parser.add_argument("--image-ref", required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--scenario-config", type=Path, required=True)
    parser.add_argument("--edf", type=Path, required=True)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--batch-script", type=Path, required=True)
    parser.add_argument("--bencher-project", required=True)
    parser.add_argument("--bencher-testbed", required=True)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="measured passes of points that are not random tokens and set no passes column",
    )
    parser.add_argument(
        "--client-cache",
        type=Path,
        default=Path(os.environ["CLIENT_CACHE"]) if os.environ.get("CLIENT_CACHE") else None,
        help="persistent cache for benchmark clients: uv packages and AgentX traces",
    )
    parser.add_argument(
        "--client-env-root",
        type=Path,
        default=Path(tempfile.gettempdir()),
        help="where client environments are installed for this run (RAM-backed /tmp)",
    )
    parser.add_argument(
        "--multi-turn-request-timeout",
        type=int,
        default=1800,
        help="seconds one multi-turn or eval request may take before the client gives up",
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Seconds between recorded stage timestamps; a stage with a missing end is left out.
def stage_seconds(stages: dict[str, str | None]) -> dict[str, float]:
    spans = {
        "startup": ("job_started_at", "server_ready_at"),
        "smoke_and_cache": ("server_ready_at", "benchmark_started_at"),
        "warmup": ("benchmark_started_at", "warmup_completed_at"),
        "measurement": ("measurement_started_at", "measurement_completed_at"),
        "profile": ("profile_started_at", "profile_completed_at"),
        "quality": ("quality_started_at", "quality_completed_at"),
        "total": ("job_started_at", "completed_at"),
    }
    return {
        name: round((datetime.fromisoformat(stages[end]) - datetime.fromisoformat(stages[start])).total_seconds(), 1)
        for name, (start, end) in spans.items()
        if stages.get(start) and stages.get(end)
    }


# Execute the benchmark suite and persist its complete run record.
def main() -> int:
    args = parse_args()
    suite_path = args.suite.resolve()
    scenario_path = args.scenario_config.resolve()
    edf_path = args.edf.resolve()
    logdir = args.logdir.resolve()
    batch_script_path = args.batch_script.resolve()
    points = load_suite(suite_path)
    for point in points:
        point["passes"] = measured_passes(point, args.repetitions)
    passes = max(point["passes"] for point in points)
    args.dataset_dir = args.dataset_dir.resolve()
    scenario = json.loads(scenario_path.read_text())
    # A base model has no chat template of its own; a scenario layer can set one (chat-template-plain).
    if args.api == "completions" and not scenario["server"].get("chat-template"):
        chat_only = chat_only_points(points, args.dataset_dir)
        if chat_only:
            raise SystemExit(
                f"model profile {args.model_profile} has no chat template (api=completions); "
                f"these points need one, or prompt files built with make-dataset.py "
                f"--no-chat-template in {args.dataset_dir}: {', '.join(chat_only)}"
            )
    datasets = resolve_datasets(points, args.dataset_dir)
    clients = {}
    if any(point.get("driver") == agentx.DRIVER for point in points):
        args.agentx = prepare_agentx(args, points)
        clients[agentx.DRIVER] = {"python": agentx.PYTHON, "packages": list(agentx.PACKAGES)}
    scenario_id = str(scenario["id"])
    timestamp = datetime.now(timezone.utc)
    run_scenario = slug(scenario_id)
    # The model in run names. GLM-5.3 keeps its earlier names; other models also prefix their
    # result folders, so they are told apart from GLM-5.3 runs of the same scenario.
    default_model = args.model_profile == DEFAULT_MODEL_PROFILE
    model_tag = "glm53" if default_model else slug(args.model_profile)
    if not default_model:
        run_scenario = f"{model_tag}-{run_scenario}"
    run_id = args.run_id or f"{timestamp:%Y%m%dT%H%M%SZ}-{os.getenv('SLURM_JOB_ID', 'local')}-{args.platform}-{run_scenario}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError(f"invalid run id: {run_id!r}")

    output_dir = args.output_root.resolve() / run_id
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=False)
    warmup_dir = output_dir / "warmup"
    warmup_dir.mkdir()
    archived_batch_script = output_dir / "submitted-batch-script.sbatch"
    archived_batch_script.write_bytes(batch_script_path.read_bytes())
    batch_script_identity = {
        "path": archived_batch_script.relative_to(output_dir).as_posix(),
        "sha256": file_sha256(archived_batch_script),
    }

    nodes = int(os.getenv("SLURM_JOB_NUM_NODES", "1"))
    gpus_per_node = int(os.getenv("GPUS_PER_NODE", "4"))
    tp_size = int(scenario["topology"]["tensor_parallel_size"])
    pp_size = int(scenario["topology"].get("pipeline_parallel_size", 1))
    dp_size = nodes * gpus_per_node // (tp_size * pp_size)
    topology = {
        "nodes": nodes,
        "node_list": list(filter(None, os.getenv("SLURM_NODELIST_EXPANDED", "").split(","))),
        "gpus_per_node": gpus_per_node,
        "tensor_parallel_size": tp_size,
        "data_parallel_size": dp_size,
        "expert_parallel_size": dp_size * tp_size,
        "rank_distribution": "block:cyclic",
        "cpu_bind": "none",
    }
    # Only pipeline-parallel runs record PP, so earlier experiment identities stay unchanged.
    if pp_size > 1:
        topology["pipeline_parallel_size"] = pp_size
    repository = repository_identity(ROOT)
    model = model_identity(Path(args.model), os.getenv("MODEL_REPO", "zai-org/GLM-5.3"))
    runtime_records, server_commands = load_runtime_records(logdir)
    reproduction = archive_reproduction_bundle(
        scenario_path,
        output_dir,
        runtime_records,
    )
    cache_mode = os.getenv("JIT_CACHE_MODE", "off")
    cache_publication = {
        "status": "pending" if cache_mode == "readwrite" else "not-published",
        "mode": cache_mode,
        "phase": "after-full-suite-warmup",
    }
    token_alignment = verify_token_alignment(args.base_url, args.served_model_name, args.api)
    # Prompt tokens the server adds to each request; rollout points check their varied prompts with it.
    args.prompt_overhead = token_alignment["chat_template_token_overhead"]
    # Queue and prefill times come from the engines that schedule the prompts: the server, or
    # the prefill role in PD (the proxy has no metrics).
    metric_urls = server_metrics.endpoints(args.base_url)
    queue_role = "prefill" if "prefill" in metric_urls else "server"
    decode_role = "decode" if "decode" in metric_urls else "server"
    suite_identity = {
        "path": str(
            suite_path.relative_to(ROOT) if suite_path.is_relative_to(ROOT) else suite_path
        ),
        "sha256": file_sha256(suite_path),
        "points": points,
        # Each point records its own measured passes; this is the default for the others.
        "measurement_repetitions": args.repetitions,
        "measurement_warmups_per_repetition": args.warmups,
        "pre_measurement_warmup": {
            "full_suite_passes": 1,
            "prompts": "warmup_prompts",
            "point_order": [point["name"] for point in points],
        },
        "seed": 0,
        "datasets": datasets,
        "ignore_eos": True,
        "temperature": BENCHMARK_TEMPERATURE,
        "token_alignment": token_alignment,
    }
    # Only suites with client-installed drivers record them, so others keep their identity.
    if clients:
        suite_identity["clients"] = clients
    model_for_fingerprint = {key: value for key, value in model.items() if key != "path"}
    experiment_identity = {
        "schema_version": 1,
        "source": {
            "revision": repository["revision"],
            "source_tree_sha256": repository["source_tree_sha256"],
            "slurm_batch_script_sha256": batch_script_identity["sha256"],
        },
        "model": model_for_fingerprint,
        "runtime_backend": args.runtime_backend,
        "image_ref": args.image_ref,
        "image_digest": args.image_digest,
        "platform": args.platform,
        "edf_sha256": file_sha256(edf_path),
        "scenario": scenario,
        "topology": {key: value for key, value in topology.items() if key != "node_list"},
        "runtime": stable_runtime_identity(runtime_records),
        "reproduction": {
            "schema_version": reproduction["schema_version"],
            "identity_sha256": reproduction["identity_sha256"],
        },
        "suite": suite_identity,
    }
    experiment_fingerprint = canonical_sha256(experiment_identity)
    harness = {
        "files": {path: file_sha256(ROOT / path) for path in HARNESS_FILES},
        # Unset means the pd-proxy.py default.
        "pd_proxy_workers": os.getenv("PD_PROXY_WORKERS"),
    }
    # One setup (one curve): what is served and how, without the suite or the harness revision,
    # so runs of the same setup with different suites or later commits share it. SemiAnalysis
    # InferenceX keys its curves the same way (recipe without concurrency).
    setup_fingerprint = canonical_sha256(
        {
            **{
                key: experiment_identity[key]
                for key in ("model", "runtime_backend", "image_ref", "image_digest", "platform",
                            "edf_sha256", "scenario", "topology", "runtime")
            },
            "harness": harness,
        }
    )
    spec = slug(
        f"{model_tag}-{args.platform}-{nodes}n-{gpus_per_node}g-tp{tp_size}-"
        + (f"pp{pp_size}-" if pp_size > 1 else "")
        + f"dp{dp_size}-ep{dp_size * tp_size}-{scenario_id}"
    )
    publishable = bool(
        repository["clean"]
        and re.fullmatch(r"[0-9a-f]{40}", repository["revision"] or "")
    )
    publication = {
        "project": args.bencher_project,
        "branch": repository["branch"],
        "testbed": args.bencher_testbed,
        "spec": spec,
        "hash": repository["revision"] if publishable else None,
        "publishable": publishable,
        "reason": None if publishable else "Bencher publication requires a clean Git worktree",
    }
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "status": "running",
        "run_id": run_id,
        "created_at": timestamp.isoformat(),
        "experiment_fingerprint": experiment_fingerprint,
        "experiment_identity": experiment_identity,
        "setup_fingerprint": setup_fingerprint,
        "harness": harness,
        # Where agents write their notes on this run: $NOTES_ROOT/<path>, or <repository>/notes/<path>
        # when NOTES_ROOT is unset (notes/README.md). Relative, so the notes can move.
        "notes": NOTES | {"path": run_id},
        # Exported by serve.sbatch; absent when benchmark.py runs on its own.
        "stages": {
            "job_started_at": os.getenv("JOB_STARTED_AT"),
            "server_ready_at": os.getenv("SERVER_READY_AT"),
            "benchmark_started_at": timestamp.isoformat(),
        },
        "repository": repository,
        "hostname": socket.gethostname(),
        "model": model,
        "served_model_name": args.served_model_name,
        "platform": args.platform,
        "runtime_backend": args.runtime_backend,
        "image_ref": args.image_ref,
        "image_digest": args.image_digest,
        "image_source": (
            "uenv image repository"
            if args.runtime_backend == "uenv"
            else "https://github.com/eth-cscs/alps-extended-images/pull/63"
        ),
        "edf": {"path": str(edf_path), "sha256": file_sha256(edf_path)},
        "scenario": scenario,
        "suite": suite_identity,
        "token_alignment": token_alignment,
        "slurm": {
            "job_id": os.getenv("SLURM_JOB_ID"),
            "account": os.getenv("SLURM_JOB_ACCOUNT"),
            "partition": os.getenv("SLURM_JOB_PARTITION"),
            "batch_script": batch_script_identity,
        },
        "topology": topology,
        "kv_cache_tokens": kv_cache_tokens(logdir),
        "runtime": runtime_records,
        "server_commands": server_commands,
        "reproduction": reproduction,
        "publication": publication,
        "jit_cache_publication": cache_publication,
        "jit_cache_publication_command": None,
        "points": [],
        "warmup": {
            "status": "pending",
            "full_suite_passes": 1,
            "points": [],
        },
    }
    atomic_json(output_dir / "manifest.json", manifest)
    log_status(
        f"benchmark run {run_id}: starting; points={len(points)} "
        f"warmup_passes=1 measurement_passes={passes}"
    )

    if points[0].get("driver") == routing.DRIVER:
        try:
            collect_routing(args, points, manifest, output_dir)
        except BaseException as error:
            record_failure(manifest, output_dir, "collect", error)
            raise
        complete(manifest, output_dir, experiment_fingerprint)
        return 0

    summary: list[dict[str, Any]] = []
    bencher: dict[str, dict[str, dict[str, float]]] = {}
    stage = "warmup"
    try:
        manifest["warmup"]["status"] = "running"
        atomic_json(output_dir / "manifest.json", manifest)
        log_status(f"full-suite warmup: starting; points={len(points)}")
        for index, point in enumerate(points, start=1):
            label = f"warmup {index}/{len(points)} {point['name']}"
            warmup = point if point.get("driver") == agentx.DRIVER else make_warmup_point(point)
            effective = effective_input_len(point, token_alignment)
            metrics_before = server_metrics.scrape_all(metric_urls)
            # Every invocation gets its own seed, so no two share conversation text.
            _, total_input_tokens, command, extra, raw_file = run_point(
                args, warmup, warmup_dir / f"{point['name']}.json", label, f"warmup-{point['name']}",
                seed=index, warmups=0, duration=point.get("warmup_duration"), effective=effective)
            manifest["warmup"]["points"].append({
                **warmup, "effective_input_len": effective, "total_input_tokens": total_input_tokens,
                "raw_result": str(raw_file.relative_to(output_dir)), "raw_sha256": file_sha256(raw_file),
                "command": command, **extra,
                "server_metrics": server_metrics.difference_all(metrics_before, server_metrics.scrape_all(metric_urls)),
            })
            atomic_json(output_dir / "manifest.json", manifest)
        manifest["warmup"]["status"] = "complete"
        manifest["warmup"]["completed_at"] = manifest["stages"]["warmup_completed_at"] = utc_now()
        atomic_json(output_dir / "manifest.json", manifest)
        log_status("full-suite warmup: complete")
        log_status(f"JIT cache publication phase: starting; mode={cache_mode}")
        cache_publication, cache_command = publish_jit_cache_after_warmup(logdir)
        manifest["jit_cache_publication"] = cache_publication
        manifest["jit_cache_publication_command"] = cache_command
        atomic_json(output_dir / "manifest.json", manifest)
        log_status(
            "JIT cache publication phase: "
            f"complete; status={cache_publication['status']}"
        )

        measurements: dict[str, list[dict[str, Any]]] = {}
        server_measures: dict[str, list[dict[str, Any] | None]] = {
            point["name"]: [] for point in points
        }
        point_records: dict[str, dict[str, Any]] = {}
        for point in points:
            (raw_dir / point["name"]).mkdir()
            measurements[point["name"]] = []
            point_record = {
                **point,
                "effective_input_len": effective_input_len(point, token_alignment),
                "repetitions": [],
                "aggregate": None,
            }
            point_records[point["name"]] = point_record
            manifest["points"].append(point_record)
        atomic_json(output_dir / "manifest.json", manifest)
        log_status(
            f"measurements: starting; passes={passes} "
            f"invocations={sum(point['passes'] for point in points)}"
        )

        stage = "measurement"
        manifest["stages"]["measurement_started_at"] = utc_now()
        for repetition in range(1, passes + 1):
            for index, point in enumerate(points, start=1):
                if repetition > point["passes"]:
                    continue
                label = f"measure pass {repetition}/{point['passes']} point {index}/{len(points)} {point['name']}"
                metrics_before = server_metrics.scrape_all(metric_urls)
                sampler = server_metrics.Sampler(metric_urls)
                started = time.time()
                result, total_input_tokens, command, extra, raw_file = run_point(
                    args, point, raw_dir / point["name"] / f"repetition-{repetition}.json", label,
                    f"{point['name']}-repetition-{repetition}", seed=1000 * repetition + index,
                    warmups=args.warmups, duration=point.get("duration"),
                    effective=point_records[point["name"]]["effective_input_len"])
                sampled = sampler.stop()
                gauges_file = raw_dir / point["name"] / f"gauges-repetition-{repetition}.jsonl"
                sampler.write(gauges_file)
                point_metrics = server_metrics.difference_all(
                    metrics_before, server_metrics.scrape_all(metric_urls)
                )
                for role, record in point_metrics.items():
                    if record is not None:
                        record["gauges"] = sampled.get(role)
                server_measures[point["name"]].append(point_metrics)
                missing_metrics = BENCHER_MEASURES.keys() - result.keys()
                if missing_metrics:
                    raise RuntimeError(
                        f"{point['name']}: vLLM result is missing "
                        + ", ".join(sorted(missing_metrics))
                    )
                measurements[point["name"]].append(result)
                point_records[point["name"]]["repetitions"].append(
                    {
                        "repetition": repetition,
                        "total_input_tokens": total_input_tokens,
                        "raw_result": str(raw_file.relative_to(output_dir)),
                        "raw_sha256": file_sha256(raw_file),
                        "command": command,
                        **extra,
                        "server_metrics": point_metrics,
                        "gauges_series": str(gauges_file.relative_to(output_dir)),
                    }
                )
                record_steps(raw_dir / point["name"] / f"steps-repetition-{repetition}.jsonl.gz", started,
                             point_records[point["name"]]["repetitions"][-1], output_dir)
                atomic_json(output_dir / "manifest.json", manifest)

        stage = "aggregation"
        manifest["stages"]["measurement_completed_at"] = utc_now()
        log_status("measurements: complete; aggregating metrics")
        for point in points:
            aggregate, bencher_measures = aggregate_measurements(
                point["name"], measurements[point["name"]]
            )
            summary.append(
                {
                    **point,
                    "effective_input_len": point_records[point["name"]][
                        "effective_input_len"
                    ],
                    "repetitions": point["passes"],
                    "total_prompts": (
                        point["prompts"] * point["passes"]
                        if "prompts" in point
                        else sum(int(m.get("completed", 0)) for m in measurements[point["name"]])
                    ),
                    **aggregate,
                    **server_summary(server_measures[point["name"]], queue_role, decode_role),
                }
            )
            bencher[point["name"]] = bencher_measures
            point_records[point["name"]]["aggregate"] = {
                field: {
                    "mean": aggregate[field],
                    "sample_stddev": aggregate[f"{field}_sample_stddev"],
                }
                for field in BENCHER_MEASURES
            }
            validity = point_validity(
                point, measurements[point["name"]], server_measures[point["name"]], queue_role
            )
            point_records[point["name"]]["validity"] = validity
            point_records[point["name"]]["prefix_cache_hit_rate"] = summary[-1]["server_prefix_cache_hit_rate"]
            flag_ids = ", ".join(item["id"] for item in validity["flags"])
            summary[-1]["validity"] = f"{validity['status']}: {flag_ids}" if flag_ids else validity["status"]
        manifest["validity"] = run_validity(
            {name: record["validity"] for name, record in point_records.items()}
        )
        atomic_json(output_dir / "manifest.json", manifest)
        log_status("metric aggregation: complete")
    except BaseException as error:
        record_failure(manifest, output_dir, stage, error)
        raise

    profile_run(args, points, manifest, output_dir, raw_dir, metric_urls)
    check_quality(args, points, manifest, output_dir)
    with (output_dir / "summary.tsv").open("w", newline="") as stream:
        # Multi-turn rows carry columns that the summary does not list.
        writer = csv.DictWriter(
            stream, fieldnames=SUMMARY_FIELDS, delimiter="\t", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(summary)
    atomic_json(output_dir / "bencher.json", bencher)
    complete(manifest, output_dir, experiment_fingerprint)
    log_status(f"validity: {manifest['validity']['status']}")
    return 0


# Mark the run complete: artifact inventory, record fingerprint, completion time, stage seconds.
def complete(manifest: dict[str, Any], output_dir: Path, experiment_fingerprint: str) -> None:
    manifest["artifacts"] = artifact_inventory(output_dir)
    manifest["record_fingerprint"] = canonical_sha256(
        {
            "experiment_fingerprint": experiment_fingerprint,
            "artifacts": manifest["artifacts"],
        }
    )
    manifest["status"] = "complete"
    manifest["completed_at"] = manifest["stages"]["completed_at"] = utc_now()
    manifest["stage_seconds"] = stage_seconds(manifest["stages"])
    atomic_json(output_dir / "manifest.json", manifest)
    log_status(f"benchmark run {manifest['run_id']}: complete; results={output_dir}")
    log_status(f"experiment fingerprint: {experiment_fingerprint}")
    log_status(f"setup fingerprint: {manifest['setup_fingerprint']}")
    log_status(f"record fingerprint: {manifest['record_fingerprint']}")


if __name__ == "__main__":
    sys.exit(main())
