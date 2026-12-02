#!/usr/bin/env python3
"""The output check that ends every benchmark run, and the comparison that judges it.

A serving change can make the server faster and the model worse: an FP8 KV cache, a quantized layer,
another kernel. Token-by-token equality is no test, since vLLM's results depend on the batch (the same
server gives other tokens for the same prompt in another batch), so the check measures two things on
a fixed request file (scripts/make-quality-set.py) and compares them with the reference run of the
model (loop setting quality_reference):

- drift: each fixed text is sent with echo and its prompt log-probabilities read back (as
  lm-evaluation-harness scores, and as an RL trainer recomputes a rollout's). Per token: the
  difference of the log-probability of the text's token, and whether the most likely token is the
  same. For RL this is the trainer/inference mismatch the importance ratio sees.
- accuracy: GSM8K (greedy, 5-shot) and HumanEval (greedy, run against its tests), counted per question
  so the comparison also gives the questions that flipped.

The run writes quality.json.gz in its result folder; frontier.py compares it with the reference's and
a run that fails can't move the frontier. The check result belongs to a serving setup (model and
scenario): a run without one takes the newest check of the same scenario.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gzip
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

from eval_replay import post

FILE = "quality.json.gz"
REQUESTS = "quality"  # the request file's stem in the dataset folder
CONCURRENCY = 32
GSM8K_STOP = ["Question:", "</s>", "<|im_end|>"]
GSM8K_TOKENS = 256
# lm-evaluation-harness's stops without "\nprint": vLLM's OpenAI server takes at most 4 (job 5516209).
HUMANEVAL_STOP = ["\nclass", "\ndef", "\n#", "\nif"]
HUMANEVAL_TOKENS = 512
TEST_SECONDS = 10
TEST_MEMORY = 4 << 30  # bytes of address space per HumanEval program
REQUEST_SECONDS = 600
DEADLINE_SECONDS = 1800  # the whole check; a wedged server must not cost the run its measurements
# Runs a HumanEval program with CPU-time, memory and file-size limits.
LIMITED = ("import resource, runpy, sys; resource.setrlimit(resource.RLIMIT_CPU, ({0}, {0})); "
           "resource.setrlimit(resource.RLIMIT_AS, ({1}, {1})); resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20)); "
           "runpy.run_path(sys.argv[1], run_name='__main__')")
NUMBER = re.compile(r"-?[\d,]*\.?\d+")
TOO_LONG = re.compile(r"maximum context length|max_model_len|too long", re.IGNORECASE)


def requests_file(dataset_dir: Path) -> Path:
    return dataset_dir / f"{REQUESTS}.jsonl"


def command(*, python: str, path: Path, base_url: str, model: str, result_file: Path) -> list[str]:
    return [python, __file__, "--requests", str(path), "--base-url", base_url, "--model", model, "--result", str(result_file)]


# ---- The check (runs on the client side of the job) ---------------------------------------------

# The first number after "####" (the format of the few-shot answers), else the last number.
def gsm8k_correct(text: str, answer: str) -> bool:
    marked = "####" in text
    numbers = NUMBER.findall(text.split("####", 1)[1] if marked else text)
    if not numbers:
        return False
    try:
        return float(numbers[0 if marked else -1].replace(",", "")) == float(answer)
    except ValueError:
        return False


# A HumanEval completion against its tests, in a throwaway folder, with limits, no stdin and its own
# process group (killed whole on timeout).
def humaneval_passed(line: dict[str, Any], completion: str) -> bool:
    program = f"{line['prompt']}{completion}\n\n{line['test']}\n\ncheck({line['entry_point']})\n"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "program.py"
        path.write_text(program)
        child = subprocess.Popen([sys.executable, "-I", "-c", LIMITED.format(TEST_SECONDS, TEST_MEMORY), str(path)], cwd=folder,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            return child.wait(timeout=TEST_SECONDS * 2) == 0
        except subprocess.TimeoutExpired:
            return False
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def body(line: dict[str, Any], model: str) -> dict[str, Any]:
    base = {"model": model, "temperature": 0.0}
    if line["kind"] == "drift":
        return {**base, "prompt": line["text"], "max_tokens": 1, "echo": True, "logprobs": 1}
    if line["kind"] == "gsm8k":
        return {**base, "prompt": line["prompt"], "max_tokens": GSM8K_TOKENS, "stop": GSM8K_STOP}
    return {**base, "prompt": line["prompt"], "max_tokens": HUMANEVAL_TOKENS, "stop": HUMANEVAL_STOP}


# The drift record of one text: a hash of its tokens (the comparison needs the same tokens), the
# log-probability of each token after the first, and the most likely token at each position. Echo
# returns the text's tokens and then the one generated token, which is left out. A decode server in
# PD has no prompt log-probabilities (None): they are kept as None and the comparison skips them.
def drift_record(logprobs: dict[str, Any]) -> dict[str, Any]:
    tokens = logprobs["tokens"][:-1]
    top = [max(t, key=t.get) if t else None for t in logprobs["top_logprobs"][1:-1]]
    return {"tokens": hashlib.sha256("\x00".join(tokens).encode()).hexdigest()[:16],
            "logprobs": [None if v is None else round(v, 5) for v in logprobs["token_logprobs"][1:-1]], "top": top}


async def check(args: argparse.Namespace) -> dict[str, Any]:
    import aiohttp

    lines = [json.loads(raw) for raw in Path(args.requests).read_text().split("\n") if raw]
    url = f"{args.base_url.rstrip('/')}/v1/completions"
    slots = asyncio.Semaphore(CONCURRENCY)
    drift: dict[str, Any] = {}
    answers: dict[str, str] = {}
    skipped: list[str] = []
    errors: list[str] = []

    async def one(session: aiohttp.ClientSession, line: dict[str, Any]) -> None:
        async with slots:
            try:
                status, data, _ = await post(session, url, body(line, args.model))
                if status != 200:
                    if line["kind"] == "drift" and TOO_LONG.search(str(data)):
                        skipped.append(line["id"])  # longer than this server's max-model-len
                        return
                    raise RuntimeError(f"HTTP {status}: {str(data)[:300]}")
                choice = data["choices"][0]
                if line["kind"] == "drift":
                    drift[line["id"]] = drift_record(choice["logprobs"])
                else:
                    answers[line["id"]] = choice["text"]
            except Exception as error:  # noqa: BLE001 - counted and reported
                errors.append(f"{line['id']}: {error!r}"[:400])

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=args.timeout),
                                     connector=aiohttp.TCPConnector(limit=CONCURRENCY)) as session:
        try:
            await asyncio.wait_for(asyncio.gather(*(one(session, line) for line in lines)), args.deadline)
        except TimeoutError:
            missing = len(lines) - len(drift) - len(answers) - len(skipped) - len(errors)
            errors.extend([f"deadline of {args.deadline} s passed with {missing} requests unanswered"] * missing)
    by_id = {line["id"]: line for line in lines}
    gsm8k = {i: gsm8k_correct(text, by_id[i]["answer"]) for i, text in answers.items() if by_id[i]["kind"] == "gsm8k"}
    tests = [(i, text) for i, text in answers.items() if by_id[i]["kind"] == "humaneval"]
    with ThreadPoolExecutor(16) as pool:
        humaneval = dict(zip([i for i, _ in tests], pool.map(lambda item: humaneval_passed(by_id[item[0]], item[1]), tests)))
    return {"requests": len(lines), "errors": len(errors), "first_error": errors[0] if errors else None,
            "skipped": sorted(skipped), "drift": drift, "gsm8k": gsm8k, "humaneval": humaneval, "answers": answers}


def summary(result: dict[str, Any]) -> dict[str, Any]:
    accuracy = lambda part: round(sum(part.values()) / len(part), 4) if part else None
    return {"errors": result["errors"], "first_error": result["first_error"], "skipped": result["skipped"],
            "drift_texts": len(result["drift"]), "drift_tokens": sum(len(r["logprobs"]) for r in result["drift"].values()),
            "gsm8k": accuracy(result["gsm8k"]), "humaneval": accuracy(result["humaneval"])}


# ---- The comparison (frontier.py) -----------------------------------------------------------------

@lru_cache(maxsize=64)
def load(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


# The run's check against the reference's: drift over the texts both have with the same tokens,
# accuracy change and flipped questions per task.
def compare(run: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    diffs: list[float] = []
    agree = 0
    retokenized = []
    for text, mine in run["drift"].items():
        theirs = reference["drift"].get(text)
        if theirs is None:
            continue
        if theirs["tokens"] != mine["tokens"]:
            retokenized.append(text)
            continue
        diffs.extend(abs(a - b) for a, b in zip(mine["logprobs"], theirs["logprobs"]) if a is not None and b is not None)
        agree += sum(a == b for a, b in zip(mine["top"], theirs["top"]))
    diffs.sort()
    out: dict[str, Any] = {
        "drift_tokens": len(diffs), "retokenized": retokenized,
        "mean_abs_logprob_diff": round(sum(diffs) / len(diffs), 5) if diffs else None,
        "p99_abs_logprob_diff": round(diffs[min(len(diffs) - 1, math.ceil(0.99 * len(diffs)) - 1)], 5) if diffs else None,
        "top1_agreement": round(agree / len(diffs), 5) if diffs else None,
    }
    for task in ("gsm8k", "humaneval"):
        both = run[task].keys() & reference[task].keys()
        if not both:
            out[task] = None
            continue
        mine, theirs = sum(run[task][q] for q in both) / len(both), sum(reference[task][q] for q in both) / len(both)
        out[task] = {"questions": len(both), "accuracy": round(mine, 4), "reference": round(theirs, 4),
                     "change": round(mine - theirs, 4),
                     "lost": sum(reference[task][q] and not run[task][q] for q in both),
                     "gained": sum(run[task][q] and not reference[task][q] for q in both)}
    return out


# Why a check can't be compared (None when it can): failed requests, as when the server went down.
def incomplete(result: dict[str, Any], whose: str) -> str | None:
    if result.get("errors"):
        return f"{whose} check had {result['errors']} failed requests (first: {result.get('first_error')})"
    return None


# Passed or failed against the loop's thresholds, with the reasons; unchecked when the two share no
# comparable token (a PD decode server, texts beyond max-model-len).
def judge(comparison: dict[str, Any], config: dict[str, Any]) -> tuple[str, list[str]]:
    reasons = []
    if comparison["mean_abs_logprob_diff"] is None:
        return "unchecked", ["no drift token in common with the reference"]
    if comparison["mean_abs_logprob_diff"] > config["quality_max_logprob_diff"]:
        reasons.append(f"mean |Δ logprob| {comparison['mean_abs_logprob_diff']} > {config['quality_max_logprob_diff']}")
    if comparison["top1_agreement"] < config["quality_min_top1_agreement"]:
        reasons.append(f"top-1 agreement {comparison['top1_agreement']} < {config['quality_min_top1_agreement']}")
    for task in ("gsm8k", "humaneval"):
        part = comparison[task]
        if part and -part["change"] > config["quality_max_accuracy_drop"]:
            reasons.append(f"{task} {part['accuracy']} vs {part['reference']} (drop > {config['quality_max_accuracy_drop']})")
    return ("failed" if reasons else "passed"), reasons


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the output check against a vLLM server.")
    parser.add_argument("--requests", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--timeout", type=int, default=REQUEST_SECONDS, help="seconds per request")
    parser.add_argument("--deadline", type=int, default=DEADLINE_SECONDS, help="seconds for the whole check")
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    result = asyncio.run(check(args))
    partial = Path(f"{args.result}.partial")
    with gzip.open(partial, "wt") as stream:
        json.dump(result, stream)
    partial.replace(args.result)  # a check cut off mid-write leaves no file that looks whole
    print(json.dumps(summary(result)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
