"""Multi-turn chat points for scripts/benchmark.py.

A suite row with `driver` set to `multi-turn` runs vLLM's multi-turn chat benchmark
(tools/vllm-multi-turn) instead of `vllm bench serve`. Besides the usual columns it needs:

  dataset            plain-text file <dataset>.txt in the dataset dir; conversations are cut from it
  turns              messages per conversation, user and assistant (even)
  prefix_len         tokens of context unique to each conversation, in its first message
  common_prefix_len  tokens shared by every conversation, like a system prompt (0 for none)
  conversations      conversations generated per invocation
  active             conversations open at once over all clients

input_len and output_len are the tokens of each user and assistant message, concurrency is the
number of clients (each has one request in flight), and prompts is the number of requests
measured. Optional columns:

  lengths   a file benchmarks/conversations/<lengths>.json with the tool's length distributions
            (prompt_input, prompt_output; e.g. lognormal turns with a cap); they replace the fixed
            lengths above, which then only name the shape
  source    conversations: replay real conversations from <dataset>.json (scripts/make-chat.py)
            instead of cutting text. Every answer generates its own output_tokens and the history
            keeps the file's answer (--keep-dataset-answers); turns and the prefix columns do not apply
  think_s   mean seconds a client waits before each request (Poisson), like a user reading

Each request must generate exactly the tokens it asked for.
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path
from typing import Any

DRIVER = "multi-turn"
TOOL = Path(__file__).resolve().parents[1] / "tools/vllm-multi-turn/benchmark_serving_multi_turn.py"
FIELDS = ("turns", "prefix_len", "common_prefix_len", "conversations", "active")
REPLAY_FIELDS = ("conversations", "active")
LENGTHS_DIR = Path(__file__).resolve().parents[1] / "benchmarks/conversations"
_used: dict[Path, int] = {}


# Read and check the multi-turn columns of one suite row into its point.
def parse_row(row: dict[str, str], point: dict[str, Any], line: int) -> None:
    if not (row.get("dataset") or "").strip():
        raise ValueError(f"line {line}: multi-turn points need a dataset (a text file)")
    point["driver"] = DRIVER
    source = (row.get("source") or "").strip()
    if source:
        if source != "conversations":
            raise ValueError(f"line {line}: source must be conversations (or empty: text)")
        point["source"] = source
    lengths = (row.get("lengths") or "").strip()
    if lengths:
        if not (LENGTHS_DIR / f"{lengths}.json").is_file():
            raise ValueError(f"line {line}: {LENGTHS_DIR / lengths}.json is missing")
        point["lengths"] = lengths
    think = (row.get("think_s") or "").strip()
    if think:
        point["think_s"] = float(think)
        if point["think_s"] <= 0:
            raise ValueError(f"line {line}: think_s must be positive")
    for field in REPLAY_FIELDS if source else FIELDS:
        value = (row.get(field) or "").strip()
        if not value:
            raise ValueError(f"line {line}: multi-turn points need {field}")
        point[field] = int(value)
        if point[field] < (0 if field == "common_prefix_len" else 1):
            raise ValueError(f"line {line}: {field} is out of range")


# Checks that need the point's shared columns as well.
def check_point(point: dict[str, Any], line: int) -> None:
    if point["active"] < point["concurrency"]:
        raise ValueError(f"line {line}: active conversations must reach concurrency")
    if point.get("source"):
        return
    if point["turns"] % 2:
        raise ValueError(f"line {line}: turns must be even (user and assistant messages)")
    # Twice the measured requests, so no client runs out of conversations before the end.
    if point["conversations"] * point["turns"] // 2 < 2 * point["prompts"]:
        raise ValueError(f"line {line}: conversations x turns / 2 must be at least twice prompts")


# The text conversations are cut from, or the conversation file a replay point reads.
def data_file(dataset_dir: Path, point: dict[str, Any]) -> Path:
    return dataset_dir / f"{point['dataset']}.{'json' if point.get('source') else 'txt'}"


# The next `conversations` unused conversations of a replay file, so no two invocations of a run
# share one (an earlier one would leave its prefixes in the cache); and the index of the first.
def take_conversations(path: Path, point: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    conversations = json.loads(path.read_text())
    start, count = _used.get(path, 0), point["conversations"]
    if start + count > len(conversations):
        raise ValueError(f"{path.name} has {len(conversations) - start} unused conversations left, not {count}")
    _used[path] = start + count
    return conversations[start:start + count], start


# The tool's conversation config: the suite point's fixed lengths, or its lengths file.
def conversations_config(point: dict[str, Any], text: Path) -> dict[str, Any]:
    def constant(value: int) -> dict[str, Any]:
        return {"distribution": "constant", "value": value}

    return {
        "filetype": "generate_conversations",
        "num_conversations": point["conversations"],
        "text_files": [str(text)],
        "print_stats": False,
        "prompt_input": {
            "num_turns": constant(point["turns"]),
            "common_prefix_num_tokens": constant(point["common_prefix_len"]),
            "prefix_num_tokens": constant(point["prefix_len"]),
            "num_tokens": constant(point["input_len"]),
        },
        "prompt_output": {"num_tokens": constant(point["output_len"])},
    } | ({key: json.loads((LENGTHS_DIR / f"{point['lengths']}.json").read_text())[key]
          for key in ("prompt_input", "prompt_output")} if "lengths" in point else {})


# The tool cuts the same text for the same lengths whatever its seed, so a later invocation
# would find every prefix already in the prefix cache. Each invocation reads the text rotated
# to an offset drawn from its seed instead, so no two invocations share conversation text.
def rotated_text(source: Path, seed: int, directory: Path) -> tuple[Path, int]:
    text = source.read_text()
    start = random.Random(seed).randrange(len(text))
    offset = text.find(" ", start) + 1 or 0
    path = directory / f"{source.stem}-{seed}.txt"
    path.write_text(text[offset:] + "\n" + text[:offset])
    return path, offset


# One invocation: clients send the turns of their open conversations, and the run stops after
# exactly the point's request count.
def command(
    point: dict[str, Any],
    *,
    python: str,
    model: str,
    served_model_name: str,
    base_url: str,
    config_file: Path,
    result_file: Path,
    seed: int,
    request_timeout: int,
) -> list[str]:
    return [
        python,
        str(TOOL),
        "--input-file",
        str(config_file),
        "--model",
        model,
        "--served-model-name",
        served_model_name,
        "--url",
        base_url,
        "--num-clients",
        str(point["concurrency"]),
        "--max-active-conversations",
        str(point["active"]),
        "--max-num-requests",
        str(point["prompts"]),
        "--no-early-stop",
        "--seed",
        str(seed),
        "--request-timeout-sec",
        str(request_timeout),
        "--stats-json-output",
        str(result_file),
        *(["--keep-dataset-answers"] if point.get("source") else []),
        *(["--request-rate", str(1 / point["think_s"])] if "think_s" in point else []),
    ]


# The tool's per-request stats as the metrics that vllm bench serve reports.
def load_result(result_file: Path, point: dict[str, Any]) -> tuple[dict[str, Any], int]:
    stats = json.loads(result_file.read_text())
    if len(stats) != point["prompts"]:
        raise RuntimeError(f"{point['name']}: completed={len(stats)}/{point['prompts']}")
    # Every answer must have exactly the tokens it asked for (ignore_eos): output_len, or its own
    # draw. The tool takes the count from the server's usage, so reasoning tokens are included; a
    # smaller count means the client missed part of the output and its TTFT and TPOT are wrong.
    wrong = [(r["output_num_tokens"], r.get("requested_output_tokens") or point["output_len"]) for r in stats
             if r["output_num_tokens"] != (r.get("requested_output_tokens") or point["output_len"])]
    if wrong:
        raise RuntimeError(
            f"{point['name']}: {len(wrong)} of {len(stats)} requests returned other than the output tokens "
            f"they asked for (first: {wrong[0][0]} of {wrong[0][1]})"
        )
    start = min(request["start_time_ms"] for request in stats)
    end = max(request["start_time_ms"] + request["latency_ms"] for request in stats)
    duration = (end - start) / 1000
    total_input = sum(request["input_num_tokens"] for request in stats)
    total_output = sum(request["output_num_tokens"] for request in stats)
    # Only what the run record keeps: the summary measures (benchmark.BENCHER_MEASURES) and the
    # validity inputs. The raw file holds the rest.
    result: dict[str, Any] = {
        "completed": len(stats), "failed": 0, "duration": duration,
        "request_throughput": len(stats) / duration, "output_throughput": total_output / duration,
        "total_token_throughput": (total_input + total_output) / duration,
    }
    for metric, field in (("ttft", "ttft_ms"), ("tpot", "tpot_ms")):
        values = [float(request[field]) for request in stats]
        result[f"mean_{metric}_ms"] = statistics.fmean(values)
        result[f"p99_{metric}_ms"] = statistics.quantiles(values, n=100, method="inclusive")[98]
    return result, total_input
