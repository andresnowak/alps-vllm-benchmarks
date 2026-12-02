#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["transformers>=5.15"]
# ///
"""Build the pretraining-eval request file for suite rows with driver=eval (scripts/eval_replay.py).

The pretraining evals reach vLLM as lm-evaluation-harness `local-completions` requests on
/v1/completions: log-likelihood scoring (context plus one answer choice, echo with prompt
log-probabilities, one generated token), generation (GSM8K, MATH, HumanEval, MBPP) and rolling
log-likelihood (Uncheatable bits per byte). This script reads the per-request sample files that one
real eval pass saved (lm-eval --log_samples) and writes the requests it sent, one line per
question:

  {"stream", "task", "kind": "score",    "context", "continuations": [...]}  one request per choice
  {"stream", "task", "kind": "score",    "pairs": [[context, continuation], ...]}  choices with their own
                                                                             context (Winogrande)
  {"stream", "task", "kind": "generate", "context", "stop", "temperature", "top_p", "output_tokens": [...]}
  {"stream", "task", "kind": "rolling",  "context"}                          one request per document

A stream is one harness process of the pass (English 0/5/10-shot, multilingual, GSM8K, MATH, code,
Uncheatable), which the replay keeps. output_tokens are the tokens each generation produced in the
reference pass (under --tokenizer); the replay generates exactly that many, so every serving setup
does the same work. HumanEval keeps its 20 samples per problem. The reference is fixed:
Megachonk 114200 EMA-10 alpha 0.01 (eval jobs 5478574 and 5476631, 2026-11-28).

usage: scripts/make-eval-requests.py --out-dir datasets
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from script_utils import atomic_text, file_sha256
from transformers import AutoTokenizer

API = "/capstor/store/cscs/swissai/infra01/megachonk_evals_andres/api"
REFERENCE = {
    "name": "megachonk-114200-ema10-alpha0p01",
    "outcome": "/iopsstor/scratch/cscs/anowak/tmp/publish-megachonk-ema10-alpha0p01-114200/full-suite/outcome.json",
    "uncheatable": f"{API}/megachonk-iter_0114200-merge-VLLM_API_KEY-update-iter_0114200-merge-VLLM_API_KEY-update-c7616c06-uncheatable-default",
    "tokenizer": "/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/megachonk/pretraining/merged/"
                 "ema10-stride100-alpha0p01-update/iter_0114200",
}
# Eval folder suffix -> stream name.
STREAMS = {"english-10shot": "english-10shot", "english-5shot": "english-5shot", "english-0shot": "english-0shot",
           "multilingual-0shot": "multilingual", "math-5shot": "gsm8k", "math-hendrycks": "math",
           "coding-default": "code", "uncheatable-default": "uncheatable"}


def stream_of(folder: str) -> str:
    return next(name for suffix, name in STREAMS.items() if f"-{suffix}" in folder)


def task_of(path: str) -> str:
    stem = Path(path).stem.removeprefix("samples_")
    return stem.rsplit("_", 1)[0]  # drop the timestamp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(REFERENCE["tokenizer"], trust_remote_code=True)
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    results = json.loads(Path(REFERENCE["outcome"]).read_text())["scores"]
    folders = [os.path.dirname(r) for r in results] + glob.glob(REFERENCE["uncheatable"] + "/*/")
    lines, requests, chars = [], Counter(), Counter()
    outputs: dict[str, list[int]] = defaultdict(list)
    for folder in folders:
        stream = stream_of(folder)
        for path in sorted(glob.glob(os.path.join(folder, "samples_*.jsonl"))):
            task = task_of(path)
            done: set[int] = set()
            for raw in filter(None, Path(path).read_text().split("\n")):  # not splitlines(): U+2028 in texts
                sample = json.loads(raw)
                # The harness writes one line per answer filter (GSM8K: three); the requests are the same.
                if sample["doc_id"] in done:
                    continue
                done.add(sample["doc_id"])
                calls = [sample["arguments"][key] for key in sorted(sample["arguments"], key=lambda k: int(k.rsplit("_", 1)[1]))]
                context = calls[0]["arg_0"]
                if "arg_1" not in calls[0]:
                    line = {"stream": stream, "task": task, "kind": "rolling", "context": context}
                    n = 1
                elif isinstance(calls[0]["arg_1"], str):
                    # Choices share their context, stored once, except where the choice is in it.
                    if all(c["arg_0"] == context for c in calls):
                        line = {"stream": stream, "task": task, "kind": "score", "context": context,
                                "continuations": [c["arg_1"] for c in calls]}
                    else:
                        line = {"stream": stream, "task": task, "kind": "score",
                                "pairs": [[c["arg_0"], c["arg_1"]] for c in calls]}
                    n = len(calls)
                else:
                    settings = calls[0]["arg_1"]
                    texts = [t for resp in sample["resps"] for t in (resp if isinstance(resp, list) else [resp])]
                    tokens = [min(max(1, count(t)), int(settings.get("max_gen_toks", 256))) for t in texts]
                    line = {"stream": stream, "task": task, "kind": "generate", "context": context,
                            "stop": settings.get("until") or [], "temperature": float(settings.get("temperature", 0.0)),
                            "top_p": settings.get("top_p"), "output_tokens": tokens}
                    outputs[stream] += tokens
                    n = len(tokens)
                lines.append(line)
                requests[stream] += n
                chars[stream] += (sum(len(a) + len(b) for a, b in line["pairs"]) if "pairs" in line
                                  else n * len(context) + sum(len(c) for c in line.get("continuations", [])))

    out = args.out_dir / f"eval-{REFERENCE['name']}.jsonl"
    atomic_text(out, "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    pct = lambda values, q: sorted(values)[int(q * (len(values) - 1))]
    build = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"), "reference": REFERENCE,
        "questions": len(lines), "requests": sum(requests.values()), "requests_per_stream": dict(requests),
        "prompt_chars_per_stream": dict(chars),
        "output_tokens_per_stream": {s: {"requests": len(v), "total": sum(v), "mean": round(statistics.fmean(v)),
                                         "p50": pct(v, 0.5), "p95": pct(v, 0.95), "max": max(v)} for s, v in outputs.items()},
        "file": out.name, "sha256": file_sha256(out),
    }
    atomic_text(args.out_dir / f"eval-{REFERENCE['name']}.build.json", json.dumps(build, indent=2) + "\n")
    print(json.dumps(build, indent=2))


if __name__ == "__main__":
    main()
