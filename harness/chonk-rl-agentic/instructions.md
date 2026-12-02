<!--
Instructions for this loop's analysis agent (loop folder harness/chonk-rl-agentic). Each analysis
reads this file again; text inside these comment marks is not sent.
-->

Goal: serve the generation of agentic coding RL for Apertus2 Chonk FP8 as efficiently as possible:
the `rl-agentic` target on benchmarks/rl-agentic.tsv only. Each point is one GRPO step of a coding
agent (scripts/agentic_rollout.py, episodes from scripts/make-agentic-rollouts.py): coding tasks
sampled 8 times, every episode a chain of turns (median 20, cap 30) of a generated tool call (median
300 tokens) and a tool output (median 250 tokens) after a tool time (median 2.3 s, p90 17 s, test
runs included), from a shared 5K system prompt up to a 32K context. Steps of 128 to 512 episodes,
all at once, and 512 with at most 200 in flight (as an RL framework caps its sandboxes). No TTFT
target.

- Model: the `chonk-fp8` profile. Start from the best rl-coding setup (one node, Triton MoE, prefix
  caching, max-num-seqs 128, max-num-batched-tokens 4,096; the chonk-rl-coding ledger has it).
- Primary: output tok/s per GPU over the whole step, tail included (the step ends when its slowest
  episode ends).
- Second: the speed of the slowest rollouts (1000 / P99 TPOT, the frontier's speed axis).
- What differs from rl-coding: every turn sends a new prefill (the tool output) into a batch that is
  decoding, and an episode waits for each turn's TTFT; the GPUs sit idle while many episodes wait on
  tools. Watch:
  - the prefix cache hit rate: the history should stay cached through the tool wait (eviction
    means recomputing up to 32K tokens a turn);
  - how many episodes are in flight and their KV use (up to 32K tokens each);
  - per-episode time (the record's `episodes`: p50, p99, max) and TTFT per turn.
- Engine limits before layouts: sweep max-num-seqs and max-num-batched-tokens on each layout.
  Prefill/decode interference is real here, so a PD layout is worth one test once the engine
  limits are set.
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
