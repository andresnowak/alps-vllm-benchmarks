"""RL rollout points for scripts/benchmark.py.

A suite row with `driver` set to `rollout` replays the generation of one GRPO-style training step.
The rollout file <dataset>.jsonl (scripts/make-rollouts.py) holds each prompt G times in a row, with
the number of tokens each request generates. A point sends `prompts` of these requests at once
(the step in flight together, unless `concurrency` caps it) through vllm bench serve, which
generates exactly each request's length (ignore_eos) and reports the step's duration, from the
first request to the last answer. Every invocation of a run takes the next unused rows of the file,
so warmups and passes never share a prompt (no prefix-cache hits from an earlier invocation), and
the groups stay whole when `prompts` is a multiple of G.

Columns: dataset, prompts (requests in the step), warmup_prompts; concurrency (default: prompts).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DRIVER = "rollout"
TEMPERATURE = 1.0  # RL training samples at temperature 1
# The server's prompt count may differ from the file's (special tokens, another tokenizer of the
# same family); a wrong file or truncated prompts differ by far more.
INPUT_TOLERANCE = 0.05
_used: dict[Path, int] = {}


def parse_row(row: dict[str, str], point: dict[str, Any], line: int) -> None:
    point["driver"] = DRIVER
    if point["dataset"] == "random":
        raise ValueError(f"line {line}: rollout points need a dataset (a rollout file)")
    for field in ("prompts", "warmup_prompts", "concurrency"):
        value = (row.get(field) or "").strip()
        if value:
            point[field] = int(value)
            if point[field] <= 0:
                raise ValueError(f"line {line}: {field} must be positive")
        elif field != "concurrency":
            raise ValueError(f"line {line}: rollout points need {field}")
    point.setdefault("concurrency", point["prompts"])


def rollout_file(dataset_dir: Path, point: dict[str, Any]) -> Path:
    return dataset_dir / f"{point['dataset']}.jsonl"


def build_info(dataset_dir: Path, point: dict[str, Any]) -> dict[str, Any]:
    return json.loads((dataset_dir / f"{point['dataset']}.build.json").read_text())


# The suite's request counts must keep the file's groups whole.
def check(point: dict[str, Any], build: dict[str, Any]) -> None:
    group = build["group_size"]
    for field in ("prompts", "warmup_prompts"):
        if point[field] % group:
            raise ValueError(f"{point['name']}: {field} {point[field]} is not a multiple of the group size {group}")


# The next `count` unused rows of the file, and the index of the first.
def take(path: Path, count: int) -> tuple[list[dict[str, Any]], int]:
    # Split at newlines only: splitlines() also splits at U+2028 and friends inside the prompts.
    rows = [json.loads(line) for line in path.read_text().split("\n") if line]
    start = _used.get(path, 0)
    if start + count > len(rows):
        raise ValueError(f"{path.name} has {len(rows) - start} unused rows left, not {count}; build it with more --groups")
    _used[path] = start + count
    return rows[start:start + count], start


# The rows vllm bench serve reads (its custom dataset: prompt and output_tokens).
def write_requests(rows: list[dict[str, Any]], path: Path) -> None:
    path.write_text("".join(json.dumps({"prompt": r["prompt"], "output_tokens": r["output_tokens"]},
                                       ensure_ascii=False) + "\n" for r in rows))


# Check that every request ran and generated its own length; overhead is the prompt tokens the
# server adds to each request (chat template, special tokens).
def load_result(result_file: Path, point: dict[str, Any], rows: list[dict[str, Any]],
                overhead: int = 0) -> tuple[dict[str, Any], int]:
    result_file.with_suffix(".pytorch.json").unlink(missing_ok=True)
    result = json.loads(result_file.read_text())
    completed, failed = int(result.get("completed", 0)), int(result.get("failed", 0))
    if completed != len(rows) or failed:
        raise RuntimeError(f"{point['name']}: completed={completed}/{len(rows)}, failed={failed}")
    expected_output = sum(r["output_tokens"] for r in rows)
    if result.get("total_output_tokens") != expected_output:
        raise RuntimeError(f"{point['name']}: generated {result.get('total_output_tokens')} tokens, "
                           f"the rows ask for {expected_output}")
    expected_input = sum(r["prompt_tokens"] + overhead for r in rows)
    observed = int(result["total_input_tokens"])
    if abs(observed - expected_input) > INPUT_TOLERANCE * expected_input + len(rows):
        raise RuntimeError(f"{point['name']}: prompt tokens {observed}, the rows have {expected_input}")
    return result, observed
