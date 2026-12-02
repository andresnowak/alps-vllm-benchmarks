<!--
Instructions for the analysis agent, for the whole loop. Each analysis reads this file again, so
you can change it at any time; the next analysis follows the new text. Text inside these comment
marks is not sent. Write what you want in plain words, for example:

- Optimize Chonk FP8 for general serving; the 20-40 tok/s per user band matters most.
- Do not use more than 4 nodes per job, and prefer one-node layouts.
- Try settings before layouts; leave MTP alone for now.

For one line of experiments only: harness.py propose ... --instructions "...".

The metric choices below follow the IETF draft "Benchmarking Workload Profiles for LLM Serving"
(draft-mondal-llm-serving-workload-profiles-00, April 2026; profiles CHAT, REAS, AGNT, batch
mode), adapted to these suites.
-->

Goal: find the best serving setup for Apertus2 Chonk FP8 on real traffic. The earlier suites
(1,024-token prompts, 512-token outputs) do not represent it: use them only as diagnostics.
Optimize each target on its own suites; a setup may win one target and lose another, and that is
a result worth reporting.

**rl** (`rl-coding`, `rl-reasoning`): one GRPO training step's generation, 16 samples per prompt,
sent at once, outputs up to 16K tokens with a long tail. This is offline batch work (the draft's
batch mode and decode-heavy REAS profile): no TTFT target.
- Primary: output tok/s per GPU over the whole step, tail included (the step ends when its
  slowest rollout ends).
- Second: the speed of the slowest rollouts (1000 / P99 TPOT, the frontier's speed axis). It
  sets how long the step's tail runs and, in asynchronous RL, how stale the samples get.
- Watch KV memory: with up to ~18K tokens per sequence, KV capacity decides how many rollouts run
  at once (preemptions, waiting requests, `server_max_kv_usage`). Check that ITL stays steady over
  the whole generation, not only the first tokens.

**chat** (`chat`): multi-turn reasoning chat replayed from WildChat (the draft's CHAT with REAS
outputs: answers of 1K-8K tokens). Interactive.
- Primary: TTFT (mean and P99) and ITL (P50 and P99) at each load, within the targets
  (TTFT < 2 s, P99 ITL < 50 ms), then output tok/s per GPU.
- The history repeats every turn: report the prefix cache hit rate
  (`server_prefix_cache_hit_rate`) and use it in the analysis.

**agentic** (`agentic` on Chonk; `agentx` only fits a 256K-context model): coding-agent sessions,
10-35 turns, each a short generated tool call and a tool output fed back (the draft's AGNT,
chained steps).
- Primary: the time of each step, TTFT plus the ~300-token decode, since a session waits for each
  step before the next (TTFT within 2 s, P99 ITL within 50 ms); then output tok/s per GPU.
- Prefix caching is essential (a shared 5K system prompt and a growing history): report the hit
  rate.

**eval** (`eval`): a share of a real pretraining-eval pass (lm-evaluation-harness on
/v1/completions): 97% log-likelihood scoring (prefill with prompt log-probabilities), plus GSM8K,
MATH and code generations. Batch work (the draft's LOGPR and batch mode): no TTFT target.
- Primary: the time of the pass, as tokens per GPU-second over it (mostly prompt tokens), so throughput here is what matters.
- Second: which stream finishes last (MATH's long generations, or the scoring streams).
- The answer choices of a question share their context and a task shares its few-shot block:
  watch the prefix cache hit rate and the step budget (`max-num-batched-tokens`).

For every target:
- The engine limits come first: sweep `max-num-seqs` and `max-num-batched-tokens` (per role in
  PD) on each new layout or workload before you judge the layout. A layout tested at one value
  is not a fair comparison.
- Say for each proposal which target, which points and which metric it should improve, and by how
  much the floors allow.
- Settings before layouts; layouts before kernel work.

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

Use at most 8 nodes per job, and at most 16 nodes for all of the loop's jobs together.
