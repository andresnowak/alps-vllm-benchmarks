<!--
Instructions for this loop's analysis agent (loop folder harness/megachonk-eval). Each analysis
reads this file again; text inside these comment marks is not sent.
-->

Goal: make the pretraining evals of Apertus2 Megachonk finish as fast as possible: the `eval`
target (benchmarks/eval.tsv, a 10% share of a real eval pass, lm-evaluation-harness on
/v1/completions). It is batch work, mostly prompt tokens: 97% of requests are log-likelihood
scoring (echo with prompt log-probabilities, one generated token); GSM8K, MATH and code
generations make the tail. No TTFT or ITL target.

- Model: the `megachonk` profile only (BF16 weights). No FP8 profile, no quantization layer: the
  evals score the BF16 model.
- Primary: the time of the pass, as total tokens per GPU-second over it. Second: which stream
  finishes last (each stream's time is in the run record).
- The reference is the eval server in use today: TP4 x PP4 on 4 nodes, 256 sequences,
  max-num-batched-tokens 2048, prefix caching on (vLLM's default). The first run measures it.
- With 92% of the tokens in prompts, the step budget (max-num-batched-tokens) and prefix caching
  come first: the answer choices of a question share their context and a task shares its few-shot
  block. Then the layout (TP x PP, more DP replicas, EP), within the node limits.
- Engine limits before layouts: sweep max-num-batched-tokens and max-num-seqs on each new layout.
- Say for each proposal which metric it should improve, and by how much the floors allow.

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
