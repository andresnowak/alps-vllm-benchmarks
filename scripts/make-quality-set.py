#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["datasets>=3", "transformers>=5.15"]
# ///
"""Build the request file of the output check (scripts/quality.py) that every benchmark run ends with.

Two parts, one JSON object per line:
- kind `drift`: fixed texts for a log-probability comparison. The check sends each text with echo and
  reads every token's log-probability back; comparing them with the reference setup's shows whether a
  serving change (KV cache dtype, quantization, kernels) changes the model's outputs. The texts are
  long, as RL rollouts are: coding problems with a long reasoning answer (nvidia/OpenCodeReasoning,
  DeepSeek-R1 traces, spread over --bins tokens) and multi-turn conversations from the local WildChat
  file (scripts/make-chat.py).
- kind `gsm8k` and `humaneval`: a small greedy accuracy check. GSM8K test questions (openai/gsm8k,
  the first --gsm8k, 5-shot from the first train questions, lm-evaluation-harness format) and all
  HumanEval problems (openai/openai_humaneval, completed and run against their tests).

The texts are counted with --tokenizer and cut nowhere: a text outside its bin is skipped. Run on a
login node (the sources stream from the Hub):
  scripts/make-quality-set.py --tokenizer <checkpoint> --out-dir datasets
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import UTC, datetime
from pathlib import Path

from script_utils import atomic_text, file_sha256
from transformers import AutoTokenizer

from datasets import load_dataset

CODE_SOURCE = ("nvidia/OpenCodeReasoning", "split_0")
GSM8K_SOURCE = ("openai/gsm8k", "main")
HUMANEVAL_SOURCE = "openai/openai_humaneval"
FEWSHOT = 5


def gsm8k_prompt(shots: list[dict[str, str]], question: str) -> str:
    return "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots) + f"Question: {question}\nAnswer:"


def conversation_text(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)


# The first texts of `texts` whose token count falls in each bin, `per_bin` per bin.
def fill_bins(texts, count, bins: list[int], per_bin: int) -> list[tuple[str, int]]:
    edges = list(itertools.pairwise(bins))
    chosen: dict[int, list[tuple[str, int]]] = {i: [] for i in range(len(edges))}
    for text in texts:
        tokens = count(text)
        for i, (low, high) in enumerate(edges):
            if low <= tokens < high and len(chosen[i]) < per_bin:
                chosen[i].append((text, tokens))
        if all(len(v) == per_bin for v in chosen.values()):
            break
    return [item for i in range(len(edges)) for item in chosen[i]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokenizer", required=True, help="model directory or HF id")
    parser.add_argument("--name", default="quality")
    parser.add_argument("--bins", default="2048,4096,8192,12288,16384", help="token edges of the drift texts")
    parser.add_argument("--code-per-bin", type=int, default=6)
    parser.add_argument("--chat-per-bin", type=int, default=2)
    parser.add_argument("--chat-file", type=Path, default=Path("datasets/chat-wildchat.json"))
    parser.add_argument("--gsm8k", type=int, default=500)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    count = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])
    bins = [int(edge) for edge in args.bins.split(",")]

    code = fill_bins((f"{row['input']}\n\n{row['output']}" for row in load_dataset(*CODE_SOURCE, split=CODE_SOURCE[1], streaming=True)),
                     count, bins, args.code_per_bin)
    chat = fill_bins((conversation_text(c["messages"]) for c in json.loads(args.chat_file.read_text())),
                     count, bins, args.chat_per_bin)
    lines = [{"kind": "drift", "id": f"{source}-{i}", "tokens": tokens, "text": text}
             for source, items in (("code", code), ("chat", chat)) for i, (text, tokens) in enumerate(items)]

    train = load_dataset(*GSM8K_SOURCE, split="train")
    shots = [train[i] for i in range(FEWSHOT)]
    test = load_dataset(*GSM8K_SOURCE, split="test")
    for i in range(min(args.gsm8k, len(test))):
        row = test[i]
        lines.append({"kind": "gsm8k", "id": f"gsm8k-{i}", "prompt": gsm8k_prompt(shots, row["question"]),
                      "answer": row["answer"].split("####")[-1].strip().replace(",", "")})
    for row in load_dataset(HUMANEVAL_SOURCE, split="test"):
        lines.append({"kind": "humaneval", "id": row["task_id"], "prompt": row["prompt"], "test": row["test"],
                      "entry_point": row["entry_point"]})

    out = args.out_dir / f"{args.name}.jsonl"
    atomic_text(out, "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    drift = [line["tokens"] for line in lines if line["kind"] == "drift"]
    build = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tokenizer": args.tokenizer,
        "sources": {"code": "/".join(CODE_SOURCE), "chat": str(args.chat_file), "gsm8k": "/".join(GSM8K_SOURCE),
                    "humaneval": HUMANEVAL_SOURCE},
        "bins": bins,
        "drift": {"texts": len(drift), "code": len(code), "chat": len(chat), "tokens": sum(drift),
                  "min": min(drift), "max": max(drift)},
        "gsm8k": sum(line["kind"] == "gsm8k" for line in lines),
        "humaneval": sum(line["kind"] == "humaneval" for line in lines),
        "file": out.name,
        "sha256": file_sha256(out),
    }
    atomic_text(args.out_dir / f"{args.name}.build.json", json.dumps(build, indent=2) + "\n")
    print(json.dumps(build, indent=2))


if __name__ == "__main__":
    main()
