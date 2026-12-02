#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["datasets>=3", "transformers>=5.15", "numpy"]
# ///
"""Build the reasoning-chat conversation file for suite rows with driver=multi-turn and `replay`.

Real multi-turn conversations from WildChat-1M (allenai/WildChat-1M; non-toxic, at least
--min-turns exchanges), served as a reasoning model would serve them: every answer generates
`output_tokens` tokens, drawn from a lognormal around --median with spread --sigma and cut at
--cap (the thinking plus the answer), while the history keeps WildChat's answer text, the visible
answer a chat client sends back. A shared system prompt of --system-tokens tokens opens every
first message (deployments put one before every conversation; prefix caching reuses it). The
benchmark replays the file with --keep-dataset-answers (tools/vllm-multi-turn).

Each conversation is cut to whole exchanges that fit --max-context tokens with one more answer at
the cap, so no request outgrows the server's max-model-len.

OUT_DIR/<name>.json: the conversation list the tool reads ({id, messages}); OUT_DIR/<name>.build.json:
the source, the draw and the length statistics. Run on a login node (WildChat streams from the Hub):
  scripts/make-chat.py --tokenizer <checkpoint> --name chat-wildchat --out-dir datasets
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from script_utils import atomic_text, file_sha256
from transformers import AutoTokenizer

from datasets import load_dataset

SOURCE = "allenai/WildChat-1M"
SHUFFLE_BUFFER = 10_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokenizer", required=True, help="model directory or HF id")
    parser.add_argument("--name", default="chat-wildchat")
    parser.add_argument("--conversations", type=int, default=4000)
    parser.add_argument("--min-turns", type=int, default=2, help="exchanges (user + answer) a conversation keeps at least")
    parser.add_argument("--system-tokens", type=int, default=2000)
    parser.add_argument("--system-text", type=Path, default=Path("datasets/monte-cristo-hf.txt"),
                        help="text the shared system prompt is cut from")
    parser.add_argument("--median", type=int, default=2500, help="median generated tokens per answer")
    parser.add_argument("--sigma", type=float, default=0.8)
    parser.add_argument("--cap", type=int, default=8192)
    parser.add_argument("--max-context", type=int, default=32768, help="the server's max-model-len")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False))
    system = tokenizer.decode(tokenizer.encode(args.system_text.read_text()[:200_000], add_special_tokens=False)[:args.system_tokens])
    rng = np.random.default_rng(args.seed)
    # Room for the history: the context, less one answer at the cap and a margin for role markers.
    room = int(0.95 * (args.max_context - args.cap))

    conversations, exchanges, users, answers, contexts = [], [], [], [], []
    stream = load_dataset(SOURCE, split="train", streaming=True).shuffle(seed=args.seed, buffer_size=SHUFFLE_BUFFER)
    for record in stream:
        if record.get("toxic") or record.get("turn", 0) < args.min_turns:
            continue
        turns = record["conversation"]
        messages, used = [], count(system)
        for user, answer in zip(turns[0::2], turns[1::2]):
            if user["role"] != "user" or answer["role"] != "assistant" or not user["content"].strip():
                break
            u, a = count(user["content"]), count(answer["content"])
            if used + u + a > room:
                break
            content = f"{system}\n\n{user['content']}" if not messages else user["content"]
            drawn = int(min(args.cap, max(16, round(rng.lognormal(np.log(args.median), args.sigma)))))
            messages += [{"role": "user", "content": content},
                         {"role": "assistant", "content": answer["content"], "output_tokens": drawn}]
            used += u + a
            users.append(u)
            answers.append(drawn)
        if len(messages) < 2 * args.min_turns:
            continue
        conversations.append({"id": f"wildchat-{record['conversation_hash']}", "messages": messages})
        exchanges.append(len(messages) // 2)
        contexts.append(used)
        if len(conversations) == args.conversations:
            break

    out = args.out_dir / f"{args.name}.json"
    atomic_text(out, json.dumps(conversations, ensure_ascii=False))
    quantiles = lambda values: dict(zip(("p50", "p90", "p99"), np.percentile(values, [50, 90, 99]).round().astype(int).tolist()))
    build = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"), "source": SOURCE, "seed": args.seed,
        "tokenizer": str(args.tokenizer), "conversations": len(conversations), "min_turns": args.min_turns,
        "system_prompt": {"tokens": args.system_tokens, "text_from": str(args.system_text)},
        "exchanges": {"mean": round(statistics.fmean(exchanges), 2), **quantiles(exchanges), "max": max(exchanges)},
        "user_message_tokens": {"mean": round(statistics.fmean(users)), **quantiles(users)},
        "output_tokens": {"distribution": "lognormal", "median": args.median, "sigma": args.sigma, "cap": args.cap,
                          "mean": round(statistics.fmean(answers)), **quantiles(answers),
                          "share_at_cap": round(sum(n == args.cap for n in answers) / len(answers), 3)},
        "history_tokens_at_last_turn": {"mean": round(statistics.fmean(contexts)), **quantiles(contexts), "max": max(contexts)},
        "max_context": args.max_context, "file": out.name, "sha256": file_sha256(out),
    }
    atomic_text(args.out_dir / f"{args.name}.build.json", json.dumps(build, indent=2) + "\n")
    print(json.dumps(build, indent=2))


if __name__ == "__main__":
    main()
