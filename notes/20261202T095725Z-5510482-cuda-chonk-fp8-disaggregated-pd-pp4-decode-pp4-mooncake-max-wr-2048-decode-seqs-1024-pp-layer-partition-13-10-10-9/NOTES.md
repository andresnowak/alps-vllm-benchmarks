
[2026-12-02T10:41] **Analysis by the loop (opus-5.5, medium effort; experiment e0014)**

## e0014: PP layer split 13,10,10,9 on PP4 decode (and PP4 prefill), poisson-decode, against e0008

### Looked at
- `results/20261202T095725Z-5510482-.../summary.tsv` and the summary of the parent e0008 (`results/20261202T043215Z-5508847-.../summary.tsv`)
- `config/scenarios/pp-layer-partition-13-10-10-9.json`, `config/scenarios/disaggregated-pd-pp4-decode-ep4.json`, `config/scenarios/decode-cudagraph-1024.json`
- Model `config.json` (`/iopsstor/.../chonk-fp8-all-mlps`): 42 layers, `first_k_dense_replace` 3, layer types: full attention at layers 3, 7, 11, …, 39, 41 (11 full and 31 KDA layers), 256 experts top-8 + 1 shared, latent 1792, `moe_intermediate_size` 1920, untied lm_head 200064 x 3584
- `/ritom/.../logs/run-5510482/serve-decode-node0.log` (KV pool 3.75M tokens, block 544, mamba page padded)
- Trace summary of the torch windows (r5, r100) under `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5510482/{decode,prefill}-node0`
- e0013 notes (`notes/20261202T092920Z-5510141-.../NOTES.md`) for the EP4 decode line that now holds the frontier

### Analysis
**Floors and assumptions.** FP8 routed experts are about 10.3 MB each (3 x 1792 x 1920 B), so about 2.64 GB per MoE layer when all 256 are touched (above about 100 running on random tokens). KDA state is fp32: 28 x 128 x 128 x 4 B = 1.84 MB per layer per sequence. It is read and written every step, so 3.7 MB per KDA layer per sequence. The lm_head is 1.43 GB BF16, about 0.36 ms per read at 4 TB/s. The split assigns layers like this:
- Default 10,11,11,10: stage KDA/full/MoE counts are 8/2/7, 8/3/11, 8/3/11 and 7/3/10 (+lm_head).
- 13,10,10,9: the counts are 10/3/10 (+embed), 8/2/10, 7/3/10 and 6/3/9 (+lm_head).

So the heaviest stage's saturated expert bytes fall from 29 GB to 26.4 GB (7.3 → 6.6 ms, -9%). But rank 0's per-sequence KDA state rises by 25% (8 → 10 layers, 29 → 37 MB per sequence per step). The serial sum of all bytes does not change. Assumptions: uniform random routing; the same graph sizes (capture ≤ 512) as e0008.

**Validity (Q).** 0 failed requests at r5–r40. As in e0008, the `overloaded` flag at r5–r20 is the drain artifact. One pass on random tokens, so the spread is about 5%.

**Result: worse at every load in the targets, and the loss grows with load.**

| Point | TPOT e0008 → e0014 | P99 TPOT | running | KV usage | tok/s/GPU |
|---|---|---|---|---|---|
| r5 | 16.1 → 17.3 ms (+8%) | 16.6 → 18.4 | 35 → 37 | 0.034 → 0.049 | 288 → 286 |
| r10 | 18.2 → 21.4 (+17%) | 18.9 → 22.4 | 77 → 90 | 0.067 → 0.106 | 565 → 559 |
| r15 | 20.7 → 25.2 (+22%) | 21.6 → 26.7 | 131 → 155 | 0.107 → 0.176 | 833 → 813 |
| r20 | 24.7 → 32.0 (+29%) | 26.4 → 35.1 | 206 → 254 | 0.174 → 0.303 | 1090 → 1054 |
| r30 | 35.2 → 47.8 | 48.0 → 64.4 | 399 → 520 | 0.34 → 0.58 | out of targets |
| r60 | 73 → 75 | | 850 → 875 | 0.75 → 1.0, **10 preemptions** | |

- The fixed cost barely moves: the fit is TPOT ≈ 14.8 + 0.068 × running, against 14.4 + 0.050 × running. The per-sequence slope is **+35%**. That matches the per-sequence term of the stage with the most KDA layers (rank 0: 10 instead of 8, +25%) plus fewer KV blocks. Under async PP with overlapping micro-batches, the slowest stage's per-sequence cost sets the slope, not the serial sum.
- KV usage per running sequence is about 40% higher (0.00119 against 0.00085 at r20), so the effective pool is about 29% smaller. The rank with 13 layers sets the per-layer-group pool. At r60 the PP4 decode role now hits KV = 1.0 and preempts (class C), which it did not do before.
- TTFT does not change (r20 508 vs 503 ms; prefill 183 vs 191 ms), because the PP4 prefill role is about balanced either way.

**Profile (r5 window, decode).** The kernel counts give about 20 micro-steps per window, so the batch queue does overlap micro-batches. Compute without NCCL per window: rank 0 about 35 ms, ranks 1–2 about 28–30 ms, rank 3 about 50 ms. Rank 3 is still the critical stage, even with only 9 layers. Its extra time is the lm_head GEMM (`nvjet_sm90_tst_512x8`, 10.6%, about 7 ms per window, which is about 0.35 ms × about 20 micro-batches, at its bytes floor), plus about 2 ms more in sampler and elementwise work. Because it reads the lm_head once per micro-batch, moving MoE layers off rank 3 removes less than the head adds back. Rank 0 is 98% busy, but 54% of that is the sampled-token broadcast spin. Ranks 1–3 spend 15–31% in SendRecv waits. At r100 rank 3 spends 33% in MoE and 31% in SendRecv.

**Frontier.** The run is dominated on `/random/1024/512/poisson`: gains of -51% to -75% against e0013 (EP4 decode, Triton MoE). Score 1008.4 → 1008.4. Even against its own parent e0008 it is 1–3% lower per GPU at a lower per-user speed.

**Bottleneck.** L, PP bubbles in a serial pipeline. The stage times cannot be balanced with layers alone: rank 3's per-micro-batch lm_head and sampler, and rank 0's per-sequence KDA state, move the imbalance instead of removing it. The PP4 decode layout is 35–66% behind EP4+Triton decode at every rate (e0011, e0013), so more PP4 tuning cannot reach the frontier.

### Verdict
Hypothesis rejected. The 13,10,10,9 split raised PP4 decode TPOT by 8–29% at r5–r20 (slope +35% per running sequence), cut the effective KV pool by about 29% (r60 now preempts), and left rank 3 critical. The run is dominated, and the frontier does not change. For class L, `tried` now includes the uneven layer split (this run), graph capture to 1024 (e0011) and, pending, async off (e0015).

### Next
- Do not continue PP4 decode tuning after e0015. The frontier belongs to EP4+Triton decode (e0013).
- The weakest end is the high-concurrency one. In e0013, r60 fails only because the one-node EP4 decode role reaches its capacity (1024 running, about 43 req/s, P99 ITL 60 ms), while the PP4 prefill node still has room (queue 12 ms at r60). Proposal: EP8 decode (2 nodes) with Triton MoE on poisson-decode. This is the judged-shape partner of e0017, which runs the same change on closed loop.
- The kernel brief from e0016 (fixed per-step cost outside the MoE) and the Triton MoE tuning (e0018) remain the person-side work for the EP4 line.
