#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers>=5.15", "numpy"]
# ///
"""Build the episode file of RL agentic points (scripts/agentic_rollout.py, driver agentic-rollout).

One GRPO step of a coding agent: each task is sampled --group-size times (the episodes of a group
share the task), and each episode is a chain of turns. A turn generates a tool call (or the final
answer), the tool runs for its tool time, and its output joins the history the next turn sends.
The shape follows Swiss AI's and NVIDIA's agentic coding RL and measured agent traces:

- turns per episode: lognormal, median --turns-median, cut to 2..--max-turns (swiss-ai/rl-infra
  Harbor max_turns 30; SkyRL-Agent measured 18-25 on average);
- tokens generated per turn: lognormal, median --output-median, cap --output-cap (NeMo Gym SWE RL,
  nvidia/Nemotron-RL-Super-Training-Blends swe1: p50 300, p90 800; rl-infra max_new_tokens 6,144);
- tool output tokens per turn: lognormal, median --tool-median, cap --tool-cap (same source: p50 250,
  p90 about 1.1K), cut from real code (the local code prompt file). Claude Code (AgentX) reads far
  more per turn (p50 555, p90 5.8K): with those sizes a 32K context ends most episodes by turn 12;
- tool time per turn: the measured distribution of the gaps between a response and the next request
  in the AgentX traces (semianalysisai/cc-traces-weka-062126-256k, gaps under 60 s: median 2.0 s,
  p90 9.4 s), plus a test run on --test-share of the turns (lognormal, median --test-median-s, cap
  --test-cap-s; RL sandboxes run tests far slower than a laptop's tools, and no source measures it);
- the context: a shared system prompt with the tools (--system-tokens, cut from --system-text),
  the task (an rl-coding problem statement), then the turns, until the next turn would pass
  --max-context (an episode then ends, as rl-infra trials end on ContextLengthExceeded).

OUT_DIR/<name>.jsonl: one episode per line ({group, sample, task, turns: [{output_tokens, tool,
tool_tokens, tool_s}]}, the last turn without a tool), groups whole and in order; OUT_DIR/<name>.build.json:
the system prompt, the draws and their statistics. Run on a login node:
  scripts/make-agentic-rollouts.py --tokenizer <checkpoint> --out-dir datasets
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from script_utils import atomic_text, file_sha256
from transformers import AutoTokenizer

# AgentX gaps under 60 s (24,595 requests of 393 sessions and their subagents), percentiles 0..100 by 5.
TOOL_SECONDS = [0.0, 0.0, 0.8, 1.06, 1.24, 1.41, 1.56, 1.71, 1.84, 2.0, 2.17, 2.32, 2.51, 2.72, 2.99, 3.43,
                4.29, 5.87, 9.37, 20.5, 59.87]
# The server's count of a cut text may differ from ours by a few tokens per piece; keep this margin.
CONTEXT_MARGIN = 0.02


def lognormal(rng: np.random.Generator, median: float, sigma: float, low: int, high: int) -> int:
    return int(np.clip(round(median * np.exp(sigma * rng.standard_normal())), low, high))


def percentiles(values: list[float]) -> dict[str, float]:
    return {f"p{p}": round(float(np.percentile(values, p)), 2) for p in (10, 50, 90, 99)} | {"mean": round(float(np.mean(values)), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokenizer", required=True, help="model directory or HF id")
    parser.add_argument("--name", default="rl-agentic-32k")
    parser.add_argument("--groups", type=int, default=400)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--tasks", type=Path, default=Path("datasets/rl-coding-16k.jsonl"), help="rollout file: its prompts are the tasks")
    parser.add_argument("--tool-text", type=Path, default=Path("datasets/code-in4096.jsonl"), help="prompt file whose text tool outputs are cut from")
    parser.add_argument("--system-text", type=Path, default=Path("datasets/monte-cristo-hf.txt"))
    parser.add_argument("--system-tokens", type=int, default=5000)
    parser.add_argument("--turns-median", type=float, default=20)
    parser.add_argument("--turns-sigma", type=float, default=0.5)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--output-median", type=float, default=300)
    parser.add_argument("--output-sigma", type=float, default=0.77)
    parser.add_argument("--output-cap", type=int, default=6144)
    parser.add_argument("--tool-median", type=float, default=250)
    parser.add_argument("--tool-sigma", type=float, default=1.16)
    parser.add_argument("--tool-cap", type=int, default=8192)
    parser.add_argument("--test-share", type=float, default=0.1)
    parser.add_argument("--test-median-s", type=float, default=15)
    parser.add_argument("--test-sigma", type=float, default=0.8)
    parser.add_argument("--test-cap-s", type=float, default=120)
    parser.add_argument("--max-context", type=int, default=32768, help="the server's max-model-len")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]

    system_ids = encode(args.system_text.read_text())[:args.system_tokens]
    system = tokenizer.decode(system_ids)
    # Every group-size-th prompt of the rollout file is a new task (its groups repeat a prompt).
    rows = [json.loads(line) for line in args.tasks.read_text().split("\n") if line]
    tasks = list(dict.fromkeys(row["prompt"] for row in rows))
    if len(tasks) < args.groups:
        raise SystemExit(f"{args.tasks} has {len(tasks)} tasks, not {args.groups}")
    corpus = [i for line in args.tool_text.read_text().split("\n") if line for i in encode(json.loads(line)["prompt"])]
    budget = int(args.max_context * (1 - CONTEXT_MARGIN))

    episodes, stats = [], {"turns": [], "output": [], "tool_tokens": [], "tool_s": [], "peak": [], "cut_by_context": 0}
    for group in range(args.groups):
        task = tasks[group]
        task_tokens = len(encode(task))
        for sample in range(args.group_size):
            planned = int(np.clip(round(args.turns_median * np.exp(args.turns_sigma * rng.standard_normal())), 2, args.max_turns))
            context, turns = len(system_ids) + task_tokens, []
            for turn in range(planned):
                output = lognormal(rng, args.output_median, args.output_sigma, 1, args.output_cap)
                if context + output > budget:
                    # The episode ends at the context limit: its last tool output is never sent.
                    stats["cut_by_context"] += 1
                    if turns:
                        context -= turns[-1]["tool_tokens"]
                        turns[-1] = {"output_tokens": turns[-1]["output_tokens"]}
                    break
                context += output
                if turn == planned - 1:
                    turns.append({"output_tokens": output})
                    break
                tool_tokens = lognormal(rng, args.tool_median, args.tool_sigma, 1, args.tool_cap)
                start = int(rng.integers(0, len(corpus) - tool_tokens))
                if rng.random() < args.test_share:
                    tool_s = min(args.test_cap_s, args.test_median_s * float(np.exp(args.test_sigma * rng.standard_normal())))
                else:
                    tool_s = float(np.interp(rng.random() * 100, range(0, 101, 5), TOOL_SECONDS))
                turns.append({"output_tokens": output, "tool": tokenizer.decode(corpus[start:start + tool_tokens]),
                              "tool_tokens": tool_tokens, "tool_s": round(tool_s, 2)})
                context += tool_tokens
            if not turns:  # the groups must stay whole
                raise SystemExit(f"group {group}: the first turn does not fit --max-context")
            episodes.append({"group": group, "sample": sample, "task": task, "turns": turns})
            stats["turns"].append(len(turns))
            stats["output"] += [t["output_tokens"] for t in turns]
            stats["tool_tokens"] += [t["tool_tokens"] for t in turns if "tool" in t]
            stats["tool_s"] += [t["tool_s"] for t in turns if "tool" in t]
            stats["peak"].append(context)

    out = args.out_dir / f"{args.name}.jsonl"
    atomic_text(out, "".join(json.dumps(episode, ensure_ascii=False) + "\n" for episode in episodes))
    build = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tokenizer": args.tokenizer,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in ("tokenizer", "out_dir")},
        "group_size": args.group_size,
        "episodes": len(episodes),
        "system": system,
        "system_tokens": len(system_ids),
        "turns": percentiles(stats["turns"]),
        "output_tokens_per_turn": percentiles(stats["output"]),
        "tool_tokens_per_turn": percentiles(stats["tool_tokens"]),
        "tool_seconds_per_turn": percentiles(stats["tool_s"]),
        "peak_context": percentiles(stats["peak"]),
        "episodes_cut_by_context": stats["cut_by_context"],
        "file": out.name,
        "sha256": file_sha256(out),
    }
    atomic_text(args.out_dir / f"{args.name}.build.json", json.dumps(build, indent=2) + "\n")
    print(json.dumps({k: v for k, v in build.items() if k != "system"}, indent=2))


if __name__ == "__main__":
    main()
