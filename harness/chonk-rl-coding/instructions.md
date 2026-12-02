<!--
Instructions for this loop's analysis agent (loop folder harness/chonk-rl-coding). Each analysis
reads this file again; text inside these comment marks is not sent.
-->

Goal: serve the generation of coding RL for Apertus2 Chonk FP8 as efficiently as possible: the
`rl` target on benchmarks/rl-coding.tsv only. Each point is one GRPO step: competitive-coding
prompts (~550 tokens, max ~2K), 16 samples per prompt, outputs up to 16K tokens (median 8K, 12% at
the cap), all sent at once, temperature 1. Steps of 128 to 1,024 rollouts. No TTFT target.

- Model: the `chonk-fp8` profile.
- Primary: output tok/s per GPU over the whole step, tail included (the step ends when its slowest
  rollout ends).
- Second: the speed of the slowest rollouts (1000 / P99 TPOT, the frontier's speed axis): it sets
  the step's tail and, in asynchronous RL, how stale the samples get.
- KV memory decides how many rollouts run at once: watch preemptions, waiting requests and KV use.
  The baseline (TP1 x DP4 EP4 on one node) collapses at 1,024 rollouts (TPOT 93 ms, P99 246 ms,
  output 6.7K against 10.0K tok/s at 512).
- The 16 samples of a prompt share it, but the baseline's prefix cache hit rate is only 0.4-0.5:
  find out why before relying on it.
- Engine limits before layouts: sweep max-num-seqs and max-num-batched-tokens on each layout.
- Say for each proposal which points and metric it should improve, and by how much the floors allow.

**FP8 KV cache: blocked.** The driver refuses an FP8 KV cache (`kv-cache-dtype` fp8, any role)
unless the model profile is known to support it (constraint `fp8_kv_cache`): only GLM-5.3 is.
Earlier FP8 KV runs are not rivals on the frontier. Gain KV room in other ways (sequence caps,
step budget, GPU memory share, layouts).

**Output check.** Every run ends with an output check (`scripts/quality.py`): log-probability
drift on fixed long texts and greedy GSM8K and HumanEval accuracy, compared with the model's
reference run. The frontier position shows it under `quality`. A run that fails it can't move the
frontier, whatever its speed. A change that can alter the numerics (KV cache dtype, quantization,
other kernels or backends) counts only when it passes: say in its proposal what drift you expect.
To check an older setup without a check, propose its scenario on `benchmarks/quality.tsv`.

Use at most 8 nodes per job, and at most 16 nodes for all of this loop's jobs together.
