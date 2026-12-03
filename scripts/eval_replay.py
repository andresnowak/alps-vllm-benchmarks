#!/usr/bin/env python3
"""Pretraining-eval points for scripts/benchmark.py, and the client that replays them.

A suite row with `driver` set to `eval` replays a share of a real lm-evaluation-harness pass
(scripts/make-eval-requests.py) the way the harness sends it: /v1/completions without streaming, one
request per answer choice (echo with prompt log-probabilities, one generated token), per generation
and per Uncheatable document; one stream per harness process (English 0/5/10-shot, multilingual,
GSM8K, MATH, code, Uncheatable), each with `concurrency` requests in flight, longest prompts first.
A generation produces exactly the tokens it produced in the reference pass (ignore_eos, no stop
strings), so every serving setup does the same work. The pass takes the same questions every run:
those whose stable hash falls in the first `share` of the range; the warmup takes others, from
the end of the range, so it leaves nothing in the prefix cache that the pass then reuses.

Columns: dataset (the request file's stem), share (of each task's questions, 0-1),
warmup_share (default 0.005), concurrency (requests in flight per stream).

The result maps onto the usual summary measures: request, output and total token throughput over
the pass (first request to last answer); TTFT is the latency of the scoring requests (their whole
answer is the first token) and TPOT the latency per output token of the generations.
Every completed request is also saved, with its stream, kind, start and end (Unix time, s) and
tokens, to <result>.requests.jsonl.gz (requests_file_for), so the analysis can see when each stream
ran and which requests made the tail of the pass.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

DRIVER = "eval"
SEED = 1234  # the harness's seed; HumanEval sample j gets SEED + j
RANGE = 10_000
ATTEMPTS = 3  # per request, for connection errors only (keep-alive races); the work is deterministic


def parse_row(row: dict[str, str], point: dict[str, Any], line: int) -> None:
    point["driver"] = DRIVER
    if point["dataset"] == "random":
        raise ValueError(f"line {line}: eval points need a dataset (a request file)")
    point["share"] = float(row.get("share") or 0)
    point["warmup_share"] = float((row.get("warmup_share") or "").strip() or 0.005)
    point["concurrency"] = int(row.get("concurrency") or 0)
    if not 0 < point["share"] <= 1 or not 0 < point["warmup_share"] or point["share"] + point["warmup_share"] > 1:
        raise ValueError(f"line {line}: share and warmup_share must be positive and add up to at most 1")
    if point["concurrency"] <= 0:
        raise ValueError(f"line {line}: eval points need concurrency (requests in flight per stream)")


def requests_file(dataset_dir: Path, point: dict[str, Any]) -> Path:
    return dataset_dir / f"{point['dataset']}.jsonl"


def build_info(dataset_dir: Path, point: dict[str, Any]) -> dict[str, Any]:
    return json.loads((dataset_dir / f"{point['dataset']}.build.json").read_text())


def command(point: dict[str, Any], *, python: str, path: Path, base_url: str, model: str, result_file: Path,
            warmup: bool, timeout: int) -> list[str]:
    return [python, __file__, "--requests", str(path), "--base-url", base_url, "--model", model,
            "--share", str(point["warmup_share"] if warmup else point["share"]), *(["--warmup"] if warmup else []),
            "--concurrency", str(point["concurrency"]), "--timeout", str(timeout), "--result", str(result_file)]


# The per-request records of a result file.
def requests_file_for(result_file: Path) -> Path:
    return result_file.with_name(f"{result_file.stem}.requests.jsonl.gz")


def load_result(result_file: Path, point: dict[str, Any]) -> tuple[dict[str, Any], int]:
    result = json.loads(result_file.read_text())
    if result["failed"] or not result["completed"]:
        raise RuntimeError(f"{point['name']}: completed={result['completed']}/{result['planned']}, failed={result['failed']} "
                           f"(first error: {result.get('first_error')})")
    return result, result["total_input_tokens"]


# The questions of one share: a stable hash of stream, task and position picks them, from the
# start of the range for a pass and from its end for the warmup.
def chosen(lines: list[dict[str, Any]], share: float, warmup: bool) -> list[dict[str, Any]]:
    seen: dict[tuple[str, str], int] = {}
    picked = []
    for line in lines:
        key = (line["stream"], line["task"])
        index = seen[key] = seen.get(key, -1) + 1
        bucket = int(hashlib.sha1(f"{key[0]}/{key[1]}/{index}".encode()).hexdigest()[:8], 16) % RANGE
        if (bucket >= RANGE * (1 - share)) if warmup else (bucket < RANGE * share):
            picked.append(line)
    return picked


# One POST with retries on connection errors: (status, body, retries).
async def post(session: Any, url: str, body: dict[str, Any]) -> tuple[int, Any, int]:
    import aiohttp

    for attempt in range(ATTEMPTS):
        try:
            async with session.post(url, json=body) as response:
                return response.status, await response.json(content_type=None), attempt
        except aiohttp.ClientConnectionError:
            if attempt == ATTEMPTS - 1:
                raise
    raise AssertionError("unreachable")


# The HTTP requests of a question, as the harness sends them.
def payloads(line: dict[str, Any], model: str) -> list[tuple[str, dict[str, Any], int | None]]:
    base = {"model": model, "temperature": 0.0, "seed": SEED}
    if line["kind"] == "score":
        pairs = line.get("pairs") or [(line["context"], c) for c in line["continuations"]]
        return [("score", {**base, "prompt": context + c, "max_tokens": 1, "echo": True, "logprobs": 1}, None)
                for context, c in pairs]
    if line["kind"] == "rolling":
        return [("score", {**base, "prompt": line["context"], "max_tokens": 1, "echo": True, "logprobs": 1,
                           "add_special_tokens": False}, None)]
    return [("generate", {**base, "prompt": line["context"], "max_tokens": n, "ignore_eos": True,
                          "temperature": line["temperature"], "seed": SEED + j,
                          **({"top_p": line["top_p"]} if line.get("top_p") is not None else {})}, n)
            for j, n in enumerate(line["output_tokens"])]


# The summary of the pass, and its completed requests.
async def replay(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import aiohttp  # in the serving image; imported here so the driver side needs no client packages

    # Split at newlines only: splitlines() also splits at U+2028 and friends inside the prompts.
    lines = chosen([json.loads(raw) for raw in Path(args.requests).read_text().split("\n") if raw], args.share, args.warmup)
    streams: dict[str, list[tuple[str, dict[str, Any], int | None]]] = {}
    for line in lines:
        streams.setdefault(line["stream"], []).extend(payloads(line, args.model))
    for queue in streams.values():
        queue.sort(key=lambda item: len(item[1]["prompt"]), reverse=True)  # longest first, as the harness
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    retries = 0
    url = f"{args.base_url.rstrip('/')}/v1/completions"

    async def send(session: aiohttp.ClientSession, stream: str, kind: str, body: dict[str, Any], planned: int | None) -> None:
        nonlocal retries
        start = time.monotonic()
        try:
            status, data, tries = await post(session, url, body)
            retries += tries
            if status != 200:
                raise RuntimeError(f"HTTP {status}: {str(data)[:300]}")
            usage = data["usage"]
            if planned is not None and usage["completion_tokens"] != planned:
                raise RuntimeError(f"generated {usage['completion_tokens']} tokens, planned {planned}")
            if kind == "score" and len(data["choices"][0]["logprobs"]["token_logprobs"]) < usage["prompt_tokens"]:
                raise RuntimeError("echo returned fewer log-probabilities than prompt tokens")
            records.append({"stream": stream, "kind": kind, "start": start, "end": time.monotonic(),
                            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]})
        except Exception as error:  # noqa: BLE001 - counted and reported; the pass fails as a whole
            errors.append(f"{stream}: {error!r}"[:400])

    async def run_stream(session: aiohttp.ClientSession, stream: str, queue: list) -> None:
        slots = asyncio.Semaphore(args.concurrency)

        async def one(item: tuple) -> None:
            async with slots:
                await send(session, stream, *item)

        await asyncio.gather(*(one(item) for item in queue))

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    connector = aiohttp.TCPConnector(limit=args.concurrency * len(streams))
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        await asyncio.gather(*(run_stream(session, s, q) for s, q in streams.items()))
    return {**summarize(records, errors, sum(len(q) for q in streams.values())), "retries": retries}, records


def summarize(records: list[dict[str, Any]], errors: list[str], planned: int) -> dict[str, Any]:
    if not records:
        return {"completed": 0, "failed": len(errors) or planned, "planned": planned, "first_error": errors[0] if errors else None}
    duration = max(r["end"] for r in records) - min(r["start"] for r in records)
    inputs, outputs = sum(r["prompt_tokens"] for r in records), sum(r["completion_tokens"] for r in records)
    latency = lambda r: (r["end"] - r["start"]) * 1000
    scores = [latency(r) for r in records if r["kind"] == "score"] or [0.0]
    per_token = [latency(r) / r["completion_tokens"] for r in records if r["kind"] == "generate"] or [0.0]
    p99 = lambda values: statistics.quantiles(values, n=100, method="inclusive")[98] if len(values) > 1 else values[0]
    streams = {}
    for stream in sorted({r["stream"] for r in records}):
        mine = [r for r in records if r["stream"] == stream]
        streams[stream] = {"requests": len(mine), "elapsed_s": round(max(r["end"] for r in mine) - min(r["start"] for r in mine), 1),
                           "prompt_tokens": sum(r["prompt_tokens"] for r in mine),
                           "completion_tokens": sum(r["completion_tokens"] for r in mine)}
    return {"completed": len(records), "failed": len(errors), "first_error": errors[0] if errors else None,
            "planned": planned, "duration": duration, "total_input_tokens": inputs, "total_output_tokens": outputs,
            "request_throughput": len(records) / duration, "output_throughput": outputs / duration,
            "total_token_throughput": (inputs + outputs) / duration,
            "mean_ttft_ms": statistics.fmean(scores), "p99_ttft_ms": p99(scores),
            "mean_tpot_ms": statistics.fmean(per_token), "p99_tpot_ms": p99(per_token), "streams": streams}


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay a share of a pretraining-eval pass against a vLLM server.")
    parser.add_argument("--requests", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--share", type=float, required=True)
    parser.add_argument("--warmup", action="store_true", help="take the share from the end of the range")
    parser.add_argument("--concurrency", type=int, required=True, help="requests in flight per stream")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    result, records = asyncio.run(replay(args))
    Path(args.result).write_text(json.dumps(result, indent=1) + "\n")
    wall = time.time() - time.monotonic()  # records carry monotonic times; the file carries Unix times
    with gzip.open(requests_file_for(Path(args.result)), "wt") as stream:
        stream.writelines(json.dumps({**r, "start": round(r["start"] + wall, 3), "end": round(r["end"] + wall, 3)},
                                     separators=(",", ":")) + "\n" for r in sorted(records, key=lambda r: r["start"]))
    print(json.dumps({k: v for k, v in result.items() if k != "streams"}), flush=True)
    return 0  # load_result judges the pass, so a failed request is classified (and retried) as one


if __name__ == "__main__":
    sys.exit(main())
