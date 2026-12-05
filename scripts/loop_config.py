"""Settings of the optimization loop: defaults here, your values in harness/config.json.

Every number the loop decides with (budgets, the frontier's noise level, when a line stops, the
loop runner's limits) is a setting. Change one with `harness.py config KEY VALUE`, or when you
start a loop with `harness.py loop --set KEY=VALUE`; `harness.py config` lists them all. The file
holds what you set (a value you set stays, even at its default), and the driver reads it at every
step, so a change applies to the next tick. The loop records the settings it starts with in the ledger.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PATH = Path(os.getenv("HARNESS_CONFIG") or Path(os.getenv("HARNESS_DIR") or ROOT / "harness") / "config.json")

# key: (default, what it does)
DEFAULTS: dict[str, tuple[Any, str]] = {
    "target_suites": ({"general": ["benchmarks/pareto-decode-c1024.tsv", "benchmarks/poisson-decode.tsv"],
                       "chat": ["benchmarks/chat.tsv"],
                       "agentic": ["benchmarks/agentx.tsv", "benchmarks/agentic.tsv"],
                       "rl": ["benchmarks/rl-coding.tsv", "benchmarks/rl-reasoning.tsv"],
                      "rl-agentic": ["benchmarks/rl-agentic.tsv"],
                       "eval": ["benchmarks/eval.tsv"]},
                      "suites whose request shapes judge each target; other shapes are diagnostics"),
    "ttft_target_ms": (1000.0, "a point counts on the frontier only with mean TTFT below this"),
    "tpot_target_ms": (50.0, "... and mean TPOT and P99 ITL below this"),
    "min_gain": (0.05, "the smallest gain that moves the frontier (about the pass-to-pass spread)"),
    "score_range": ([20.0, 100.0], "tok/s per user the frontier score covers (from 1000 / tpot_target_ms up)"),
    "band": (20.0, "width of the frontier bands, in tok/s per user"),
    "quality_reference": ({}, "per model profile: the run whose output check (quality.py) every run is compared with"),
    "quality_max_logprob_diff": (0.02, "a check fails above this mean |Δ logprob| per token (set it from two reference runs)"),
    "quality_min_top1_agreement": (0.99, "... or below this share of tokens with the same most likely token"),
    "quality_max_accuracy_drop": (0.03, "... or when GSM8K or HumanEval accuracy falls by more than this"),
    "line_stop": (2, "a line ends after this many runs in a row that did not move the frontier"),
    "max_loop_nodes": (24, "nodes the loop's jobs may hold without your approval"),
    "max_user_nodes": (64, "your running nodes, all jobs; the loop never goes past it"),
    "retries": (1, "times a retriable failure is submitted again"),
    "max_proposals": (2, "proposals per analysis"),
    "max_sweep": (4, "values in one sweep proposal (each value is one run)"),
    "kernel_min_gap": (1.5, "an agent's kernel proposal needs a part at least this far above its floor"),
    "agent": ("opus-5.5", "the analysis agent (harness_agent.AGENTS)"),
    "agent_job_nodes": (8, "nodes per Slurm job the analysis agent starts itself (tests, probes, kernels, multi-node tuning)"),
    "agent_job_hours": (2.0, "hours per Slurm job the analysis agent starts itself"),
    "agent_nodes": (8, "nodes all of the agent's own jobs may hold together; extra to max_loop_nodes"),
    "effort": ("medium", "the agent's thinking effort"),
    "max_analyses": (16, "harness.py loop submits nothing after this many new analyses, and stops once its own runs are analysed"),
    "max_hours": (24.0, "... or after this many hours"),
    "interval_s": (600, "seconds between the loop's ticks"),
}


def valid(key: str, value: Any) -> Any:
    if key not in DEFAULTS:
        raise ValueError(f"unknown setting {key!r}; settings: {', '.join(DEFAULTS)}")
    default = DEFAULTS[key][0]
    if isinstance(default, float):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        ok = type(value) is type(default)
    if not ok:
        raise ValueError(f"setting {key} must be like {json.dumps(default)}, not {json.dumps(value)}")
    return float(value) if isinstance(default, float) else value


def changed() -> dict[str, Any]:
    if not PATH.is_file():
        return {}
    values = json.loads(PATH.read_text())
    return {key: valid(key, value) for key, value in values.items()}


def settings() -> dict[str, Any]:
    return {key: default for key, (default, _) in DEFAULTS.items()} | changed()


# Save settings: every value set in the file or here stays, even one equal to its default, so the
# file shows what you chose.
def save(values: dict[str, Any]) -> None:
    merged = changed() | {key: valid(key, value) for key, value in values.items()}
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(merged, indent=2) + "\n")


# KEY=VALUE, VALUE as JSON (a bare word is a string).
def parse(item: str) -> tuple[str, Any]:
    key, sep, text = item.partition("=")
    if not sep:
        raise ValueError(f"expected KEY=VALUE, not {item!r}")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = text
    return key.strip(), valid(key.strip(), value)
