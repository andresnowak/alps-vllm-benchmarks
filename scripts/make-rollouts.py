#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers>=5.15", "pandas", "pyarrow", "numpy"]
# ///
"""Build the RL rollout files for suite rows with driver=rollout (scripts/rollout.py).

GRPO-style training sends every prompt G times (the group) as separate requests and samples each
answer to its own length, with a cap. A rollout file holds that traffic: each prompt G times in a
row, and per row the number of tokens to generate, drawn from a lognormal around --median with
spread --sigma and cut at --cap (the share at the cap is the truncation the training sees).

Prompts are real training prompts, as the model would get them (the user message):
  coding  competitive programming problems of rl-infra's main coding task
          (nvidia/nemotron-RL-coding-competitive_coding, opencodereasoning_filtered_25k_train)
  math    DAPO-Math-17k (BytedTsinghua-SIA/DAPO-Math-17k)

OUT_DIR/<name>.jsonl gets one row per request: prompt, output_tokens, prompt_tokens (raw text under
--tokenizer), group. OUT_DIR/<name>.build.json records the sources, the draw and the length
statistics. Run on a login node (the coding prompts stream from Hugging Face):
  scripts/make-rollouts.py --source coding --tokenizer <checkpoint> --median 8192 --sigma 0.6 \
      --cap 16384 --name rl-coding-16k --out-dir datasets
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import statistics
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from script_utils import atomic_text, file_sha256
from transformers import AutoTokenizer

CODING_URL = ("https://huggingface.co/datasets/nvidia/nemotron-RL-coding-competitive_coding/resolve/main/"
              "opencodereasoning_filtered_25k_train.jsonl")
MATH_GLOB = "datasets--BytedTsinghua-SIA--DAPO-Math-17k/snapshots/*/data/dapo-math-17k.parquet"


# The user message of each coding problem, streamed in file order (the file is 8 GB of unit tests).
def coding_prompts() -> Iterator[str]:
    with urlopen(CODING_URL, timeout=60) as stream:
        for line in stream:
            params = json.loads(line)["responses_create_params"]
            params = params if isinstance(params, dict) else ast.literal_eval(params)
            yield next(m["content"] for m in params["input"] if m["role"] == "user")


# DAPO-Math-17k repeats each problem many times; each one once, in file order.
def math_prompts() -> Iterator[str]:
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub")
    paths = sorted(glob.glob(str(hub / MATH_GLOB)))
    if not paths:
        raise SystemExit(f"DAPO-Math-17k is not in {hub}; download it with huggingface-cli first")
    seen: set[str] = set()
    for messages in pd.read_parquet(paths[-1], columns=["prompt"])["prompt"]:
        text = messages[0]["content"]
        if text not in seen:
            seen.add(text)
            yield text


SOURCES = {"coding": (coding_prompts, CODING_URL), "math": (math_prompts, "BytedTsinghua-SIA/DAPO-Math-17k")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", choices=sorted(SOURCES), required=True)
    parser.add_argument("--tokenizer", required=True, help="model directory or HF id")
    parser.add_argument("--name", required=True, help="file stem; the suite's dataset column")
    parser.add_argument("--groups", type=int, default=1500, help="prompts in the file")
    parser.add_argument("--group-size", type=int, default=16, help="requests per prompt (G)")
    parser.add_argument("--median", type=int, required=True, help="median output tokens before the cap")
    parser.add_argument("--sigma", type=float, required=True, help="lognormal spread of the output length")
    parser.add_argument("--cap", type=int, required=True, help="most output tokens; longer draws stop here")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    prompts_of, origin = SOURCES[args.source]
    rng = np.random.default_rng(args.seed)
    rows, prompt_lengths = [], []
    for group, prompt in zip(range(args.groups), prompts_of()):
        tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        prompt_lengths.append(tokens)
        drawn = np.minimum(np.rint(rng.lognormal(np.log(args.median), args.sigma, args.group_size)), args.cap)
        rows += [{"prompt": prompt, "output_tokens": int(max(16, n)), "prompt_tokens": tokens, "group": group}
                 for n in drawn]
    if len(prompt_lengths) < args.groups:
        raise SystemExit(f"{args.source} has only {len(prompt_lengths)} prompts, not {args.groups}")

    out = args.out_dir / f"{args.name}.jsonl"
    atomic_text(out, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    outputs = [row["output_tokens"] for row in rows]
    quantiles = lambda values: dict(zip(("p50", "p90", "p99"), np.percentile(values, [50, 90, 99]).round().astype(int).tolist()))
    build = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"), "source": args.source, "origin": origin,
        "tokenizer": str(args.tokenizer), "chat_template": False, "groups": args.groups, "group_size": args.group_size,
        "output": {"distribution": "lognormal", "median": args.median, "sigma": args.sigma, "cap": args.cap,
                   "seed": args.seed, "mean": round(statistics.fmean(outputs)), **quantiles(outputs),
                   "share_at_cap": round(sum(n == args.cap for n in outputs) / len(outputs), 3)},
        "prompt_tokens": {"mean": round(statistics.fmean(prompt_lengths)), **quantiles(prompt_lengths),
                          "max": max(prompt_lengths)},
        "file": out.name, "sha256": file_sha256(out), "rows": len(rows),
    }
    atomic_text(args.out_dir / f"{args.name}.build.json", json.dumps(build, indent=2) + "\n")
    print(json.dumps(build, indent=2))


if __name__ == "__main__":
    main()
