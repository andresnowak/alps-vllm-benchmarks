#!/usr/bin/env python3
"""RL agentic points for scripts/benchmark.py, and the client that runs them.

A suite row with `driver` set to `agentic-rollout` runs the generation of one GRPO step of a coding
agent from an episode file (scripts/make-agentic-rollouts.py): `prompts` episodes, groups of G
episodes sharing a task, all started at once (unless `concurrency` caps the episodes in flight, as
an RL framework caps its sandboxes). Each episode sends its turns in order to /v1/completions (raw
text, so base models need no chat template): the history (system prompt with tools, task, the
turns so far), generating exactly the turn's tokens at temperature 1 (ignore_eos, streamed); then
the tool runs for its tool time and its output joins the history. The generated text stays in the
history, so the prefix cache sees what it would see in training. The step lasts from the first
request to the end of the slowest episode.

Every invocation of a run takes the next unused episodes of the file, so warmups and passes never
share a task. Columns: dataset, prompts (episodes in the step), warmup_prompts; concurrency (episodes
in flight, default prompts). The result maps onto the usual summary measures: throughput over the
step, TTFT and TPOT per request (the slowest rollouts' speed is 1000 / P99 TPOT, as for rollout
points), plus per-episode times.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

DRIVER = "agentic-rollout"
TEMPERATURE = 1.0  # RL training samples at temperature 1
SEED = 1234
ATTEMPTS = 3  # per request, for a connection lost before the first token
_used: dict[Path, int] = {}


def parse_row(row: dict[str, str], point: dict[str, Any], line: int) -> None:
    point["driver"] = DRIVER
    if point["dataset"] == "random":
        raise ValueError(f"line {line}: agentic-rollout points need a dataset (an episode file)")
    for field in ("prompts", "warmup_prompts", "concurrency"):
        value = (row.get(field) or "").strip()
        if value:
            point[field] = int(value)
            if point[field] <= 0:
                raise ValueError(f"line {line}: {field} must be positive")
        elif field != "concurrency":
            raise ValueError(f"line {line}: agentic-rollout points need {field}")
    point.setdefault("concurrency", point["prompts"])


def episode_file(dataset_dir: Path, point: dict[str, Any]) -> Path:
    return dataset_dir / f"{point['dataset']}.jsonl"


def build_info(dataset_dir: Path, point: dict[str, Any]) -> dict[str, Any]:
    return json.loads((dataset_dir / f"{point['dataset']}.build.json").read_text())


# The suite's episode counts must keep the file's groups whole.
def check(point: dict[str, Any], build: dict[str, Any]) -> None:
    for field in ("prompts", "warmup_prompts"):
        if point[field] % build["group_size"]:
            raise ValueError(f"{point['name']}: {field} {point[field]} is not a multiple of the group size {build['group_size']}")


# The first of the next `count` unused episodes of the file.
def take(path: Path, count: int) -> int:
    total = sum(1 for line in path.read_text().split("\n") if line)
    start = _used.get(path, 0)
    if start + count > total:
        raise ValueError(f"{path.name} has {total - start} unused episodes left, not {count}; build it with more --groups")
    _used[path] = start + count
    return start


def command(point: dict[str, Any], *, python: str, path: Path, base_url: str, model: str, result_file: Path,
            first: int, timeout: int) -> list[str]:
    return [python, __file__, "--episodes", str(path), "--first", str(first), "--count", str(point["prompts"]),
            "--concurrency", str(point["concurrency"]), "--base-url", base_url, "--model", model,
            "--timeout", str(timeout), "--result", str(result_file)]


def load_result(result_file: Path, point: dict[str, Any]) -> tuple[dict[str, Any], int]:
    result = json.loads(result_file.read_text())
    if result["failed"] or not result["completed"]:
        raise RuntimeError(f"{point['name']}: completed={result['completed']}/{result['planned']}, failed={result['failed']} "
                           f"(first error: {result.get('first_error')})")
    return result, result["total_input_tokens"]


# ---- The client (runs on the client side of the job) --------------------------------------------

# One streamed completion: its text, usage, and times (start, first token, end).
async def complete(session: Any, url: str, body: dict[str, Any]) -> dict[str, Any]:
    import aiohttp

    for attempt in range(ATTEMPTS):
        start, first, parts, usage = time.monotonic(), None, [], None
        try:
            async with session.post(url, json=body) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
                async for raw in response.content:
                    line = raw.decode().strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[5:])
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices") or []:
                        if choice.get("text"):
                            first = first or time.monotonic()
                            parts.append(choice["text"])
            return {"text": "".join(parts), "usage": usage, "start": start, "first": first or time.monotonic(),
                    "end": time.monotonic()}
        except aiohttp.ClientConnectionError:
            if parts or attempt == ATTEMPTS - 1:
                raise
    raise AssertionError("unreachable")


async def run(args: argparse.Namespace) -> dict[str, Any]:
    import aiohttp

    path = Path(args.episodes)
    system = json.loads(path.with_suffix(".build.json").read_text())["system"]
    lines = [line for line in path.read_text().split("\n") if line]
    episodes = [json.loads(line) for line in lines[args.first:args.first + args.count]]
    url = f"{args.base_url.rstrip('/')}/v1/completions"
    slots = asyncio.Semaphore(args.concurrency)
    records: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    errors: list[str] = []

    async def episode(session: aiohttp.ClientSession, index: int, item: dict[str, Any]) -> None:
        async with slots:
            history, began = f"{system}\n\n{item['task']}\n\n", time.monotonic()
            try:
                for turn, step in enumerate(item["turns"]):
                    body = {"model": args.model, "prompt": history, "max_tokens": step["output_tokens"],
                            "min_tokens": step["output_tokens"], "ignore_eos": True, "temperature": TEMPERATURE,
                            "seed": SEED + (args.first + index) * 100 + turn, "stream": True,
                            "stream_options": {"include_usage": True}}
                    done = await complete(session, url, body)
                    usage = done["usage"] or {}
                    if usage.get("completion_tokens") != step["output_tokens"]:
                        raise RuntimeError(f"turn {turn}: generated {usage.get('completion_tokens')} tokens, "
                                           f"planned {step['output_tokens']}")
                    records.append({"episode": index, "turn": turn, "start": done["start"], "first": done["first"],
                                    "end": done["end"], "prompt_tokens": usage["prompt_tokens"],
                                    "completion_tokens": usage["completion_tokens"]})
                    history += done["text"]
                    if "tool" in step:
                        await asyncio.sleep(step["tool_s"])
                        history += f"\n{step['tool']}\n"
                spans.append({"episode": index, "group": item["group"], "elapsed_s": time.monotonic() - began,
                              "turns": len(item["turns"]), "tool_s": sum(s.get("tool_s", 0) for s in item["turns"])})
            except Exception as error:  # noqa: BLE001 - counted and reported; the step fails as a whole
                errors.append(f"episode {args.first + index}: {error!r}"[:400])

    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=args.concurrency)) as session:
        await asyncio.gather(*(episode(session, i, item) for i, item in enumerate(episodes)))
    return summarize(records, spans, errors, len(episodes), sum(len(e["turns"]) for e in episodes))


def summarize(records: list[dict[str, Any]], spans: list[dict[str, Any]], errors: list[str], planned: int,
              requests: int) -> dict[str, Any]:
    if not records:
        return {"completed": 0, "failed": len(errors) or planned, "planned": planned, "first_error": errors[0] if errors else None}
    duration = max(r["end"] for r in records) - min(r["start"] for r in records)
    inputs, outputs = sum(r["prompt_tokens"] for r in records), sum(r["completion_tokens"] for r in records)
    ttft = [(r["first"] - r["start"]) * 1000 for r in records]
    tpot = [(r["end"] - r["first"]) * 1000 / (r["completion_tokens"] - 1) for r in records if r["completion_tokens"] > 1] or [0.0]
    p99 = lambda values: statistics.quantiles(values, n=100, method="inclusive")[98] if len(values) > 1 else values[0]
    elapsed = sorted(s["elapsed_s"] for s in spans) or [0.0]
    return {"completed": len(spans), "failed": len(errors), "planned": planned, "first_error": errors[0] if errors else None,
            "requests": len(records), "requests_planned": requests, "duration": duration,
            "total_input_tokens": inputs, "total_output_tokens": outputs,
            "request_throughput": len(records) / duration, "output_throughput": outputs / duration,
            "total_token_throughput": (inputs + outputs) / duration,
            "mean_ttft_ms": statistics.fmean(ttft), "p99_ttft_ms": p99(ttft),
            "mean_tpot_ms": statistics.fmean(tpot), "p99_tpot_ms": p99(tpot),
            "episodes": {"elapsed_p50_s": round(statistics.median(elapsed), 1), "elapsed_p99_s": round(p99(elapsed), 1),
                         "elapsed_max_s": round(elapsed[-1], 1),
                         "tool_s_mean": round(statistics.fmean(s["tool_s"] for s in spans), 1) if spans else 0.0,
                         "max_prompt_tokens": max(r["prompt_tokens"] for r in records)}}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RL agentic episodes against a vLLM server.")
    parser.add_argument("--episodes", required=True, help="episode file (make-agentic-rollouts.py)")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True, help="episodes in flight")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per request")
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    result = asyncio.run(run(args))
    Path(args.result).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result), flush=True)
    return 0  # load_result judges the step, so a failed episode is classified (and retried) as one


if __name__ == "__main__":
    sys.exit(main())
