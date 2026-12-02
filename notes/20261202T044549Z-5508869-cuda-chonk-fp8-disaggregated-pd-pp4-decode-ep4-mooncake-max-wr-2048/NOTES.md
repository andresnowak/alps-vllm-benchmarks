
[2026-12-02T09:17] **Analysis by the loop (opus-5.5, medium effort; experiment e0009)**

## e0009: Chonk FP8 PD, PP4 prefill (1 node) + TP1 x DP4 (EP4, DeepGEMM) decode (1 node), poisson-decode (1024 in / 512 out, 5–100 req/s), profiled at r5 and r100

**Question.** Does the EP4 decode role stay inside the targets under Poisson arrivals at r30 and above, now that closed-loop waves are gone? In e0006, c512 missed only mean TTFT (1.2 s). Or is the PD transfer/admission path (class O) a real limit? Target: general. Shape: /random/1024/512/poisson (judged). Parent: e0006 (20261202T032811Z-5508717). The only change is the suite. It is the EP4 match for e0008 (PP4 decode, same suite).

### Looked at
- `results/20261202T044549Z-5508869-.../summary.tsv`, `manifest.json` (server args: decode 256 seqs and 256-token budget per DP engine; prefill PP4, 8192 budget) and `raw/poisson-decode-r*/repetition-1.json` (duration, completed, failed, median and P99 ITL, median and P99 TTFT)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5508869/serve-{decode,prefill}-node0.log`: decode KV is 1,254,400 tokens per DP engine; prefill KV is 4,943,360 tokens. This decode log has no periodic engine stats.
- Trace summary of the torch windows (r5, r100) under `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5508869/{decode,prefill}-node0`
- Model `config.json` (apertus2, 42 layers, `num_nextn_predict_layers: null`, so there is **no MTP head** and speculative MTP is not an option for Chonk)
- Notes of e0008, e0006 and e0004. Layers `disaggregated-pd-pp4-decode-ep4`, `-ep8`, `speculative-mtp`, `decode-mtp-tokens`, `disaggregated-pd-decode-tp4(-pp2)`.

### Analysis

**Validity (Q).** 0 failed requests at every point. Every point has the `overloaded` flag. As in e0008, the flag is a harness artifact at r5–r40, because `duration` includes the drain of the last requests (512 × TPOT, 9–17 s) after the 60 s arrival window. Durations: r20 70.7 s, r30 72.3 s, r40 74.8 s, all within 60 s + drain. Real overload starts at r60 (101.9 s), and r80/r100 take 142/172 s. The same artifact makes the request and output throughput about 15–20% low at every Poisson point of every run, so comparisons between Poisson runs stay fair. Prompts are random tokens with fixed lengths, `ignore_eos`, prefix cache off, one pass (spread assumed about 5%).

**Floors (decode role, per GPU per step).** I took the byte counts from config.json and the safetensors-derived numbers in e0005–e0008. I did not read the headers again. Assumptions:
- 11 full-attention layers give 39.4 KB of BF16 KV per token.
- 31 KDA layers hold an fp32 state of about 57 MB per sequence, read each step. Writes would double this term. e0006 used about half, so the KDA term is a range.
- MoE: 39 layers × 256 experts × 10.3 MB FP8 (latent 1792, intermediate 1920), 25.7 GB per GPU at EP4.
- About 8 GB of BF16 weights are always read and replicated on each DP rank.
- The all-gather sends every token to every rank, so each rank's MoE sees the whole batch.
- Touched experts lie between the random-token routing profile (fewer) and uniform routing.

| Point | Mean running (per rank) | Floor terms (dense + experts + KDA + KV) | Floor | TPOT / median ITL | Ratio |
|---|---|---|---|---|---|
| r5 | 38 (10) | 2.0 + 4.4 (177/256 touched) + 0.15–0.3 + 0.1 | ~6.7–6.8 ms | 18.5 / 18.7 ms | 2.7x |
| r20 | 186 (46) | 2.0 + 4.5–6.4 + 0.7–1.3 + 0.6 | ~7.8–10.3 ms | 22.8 / 23.0 ms | 2.2–2.9x |
| r40 | 523 (131) | 2.0 + 4.5–6.4 + 1.9–3.7 + 1.7 | ~10–14 ms | 33.7 / 34.3 ms | 2.4–3.4x |

Measured step fit: TPOT ≈ 16.8 + 0.032 × running ms (r20 → r40), the same as the e0006 fit (16.5 + 0.030). The intercept of about 17 ms is about 2.5x the low-batch floor. With ITL < 50 ms, the fit caps the stable in-target load at about 1,030 running, which is about 40 req/s. So r40 is close to this layout's ceiling. r60 is unstable: running 759 mean, KV max 1.0 on some DP rank (256-seq cap with uneven DP ranks), and 2–18 preemptions at r60–r100.

**Profile, r5 window (decode ranks 93–96% busy, no idle gaps, so not M).** The trace classifier puts the expert GEMMs under `gemm`, not `moe`. The DeepGEMM `sm90_fp8_gemm_1d2d` kernels with N=3840/K=1792 and N=1792/K=1920 are the w13/w2 expert GEMMs. Per 18.5 ms step:
- Expert GEMMs: about 31% (5.7 ms) against a 4.4 ms bytes floor, so about 1.3x.
- BF16 dense GEMMs (cutlass wmma 16x16, nvjet 64x8 and 512x8): about 12% (2.2 ms) against about 2 ms.
- `_sssglu_and_mul`: 6% (1.15 ms). `per_token_group_quant_8bit`: 6% (1.1 ms). Both run over rows padded to the DeepGEMM contiguous layout: at 38 tokens × 8 routes there are about 1.2 tokens per expert, against blocks of 64–128 rows.
- Other elementwise: 17.5% (3.2 ms). Remaining topk/gather: about 6% (1.2 ms).
- All-gather/reduce-scatter: 8% (1.5 ms, which includes waiting).
- KDA + attention: about 2.6%.

So about 8 ms of the step is bytes-bound GEMM near its floor, and about 10 ms is small per-step and padding kernels. The r100 window (overloaded, about 860 running) shows the same pattern: expert GEMMs about 31–33%, KDA decode 7.5% (about 3.5 ms against about 2 ms), communication 5–9%. The prefill windows are 89–95% busy: Triton `fused_moe_kernel` about 33–37%, and on ranks 1–3 a `SendRecv` of 13–18% (the serial PP4 pipeline).

**Results (targets: mean TTFT < 1 s; mean and P99 ITL < 50 ms).**

| Point | user tok/s | tok/s/GPU (8) | median / P99 ITL | mean / P99 TTFT | queue | prefill | remainder after prefill | in decode steps |
|---|---|---|---|---|---|---|---|---|
| r5 | 54.0 | 281 | 18.7 / 20.4 | 277 / 389 ms | 0 | 105 ms | 172 ms | 9.3 |
| r10 | 50.7 | 554 | 19.9 / 22.6 | 345 / 589 | 0 | 120 | 225 | 11.4 |
| r15 | 47.2 | 820 | 21.3 / 24.2 | 417 / 752 | 0 | 142 | 275 | 13.0 |
| r20 | 43.9 | 1087 | 23.0 / 27.0 | 540 / 944 | 0 | 191 | 349 | 15.3 |
| r30 | 37.4 | 1593 | 27.0 / 33.4 | 772 / 1045 | 3 | 288 | 481 | 18.0 |
| r40 | 29.7 | 2052 | 34.3 / 46.5 | 865 / 1100 | 10 | 325 | 530 | 15.7 |
| r60 (out) | 22.4 | 2262 | 43.8 / 93.0 | 7214 / 25382 | 13 | 366 | ~6.8 s | – |

**Against the hypothesis.**
- r30 inside the targets: confirmed. Mean TTFT 772 ms, P99 ITL 33.4 ms (< 45 ms).
- Remainder < 400 ms at r30: missed (481 ms), but this is not a class-O limit. From r20 to r30 the remainder rose 1.38x for 1.5x more load, less than the load. From r5 to r40 it rose 3.1x for 8x more load. Measured in decode steps it stays at 9–18 steps (e0008 PP4: 7–13).
- Throughput at r30 was lower than predicted: 1.59k at 37.4 user tok/s, not 1.9k at 33. Mean running was 312, not 460, because TPOT was 26.7 ms, not 30 ms. The drain-diluted throughput also counts.
- r40, which the hypothesis put at the edge, is inside the targets: 2.05k tok/s/GPU at 29.7 user tok/s. Both limits are close: P99 ITL 46.5 ms, mean TTFT 865 ms.
- The closed-loop c512 TTFT miss in e0006 (1.2 s) was mostly waves. At a similar load (r40, about 520 running), mean TTFT is 0.87 s.

**EP4 against PP4 decode at matched rates (e0008).** TPOT r5 18.5 vs 16.1 ms; r10 19.7 vs 18.3; r15 21.2 vs 21.0; r20 22.8 vs 24.7; r30 26.7 (in the targets) vs 39.4 ms with a P99 of 95 ms (PP4 hits the eager CUDA-graph cliff above 512 running). EP4 crosses PP4 at about 130 running (r15). It wins at higher load because its step grows by 0.032 ms per sequence, against 0.051 for PP4, and because each DP engine stays at ≤ 256 running, inside its graphs. PP4 wins at low load, because EP4 has a fixed cost of about 17 ms.

**Frontier (serve/random/1024/512/poisson).**
- r40 is a new point in the 20–40 band: 2.05k tok/s/GPU at 29.7 user tok/s, +29% over the earlier best of that band (EP4 run 5492526 r30, 1.60k at 37.4).
- r30 repeats run 5492526 r30 within 0.2%.
- r20 (1.09k at 43.9) ties PP4's r20 throughput at 3.5 more user tok/s.
- r5–r15 are below the PP4 points.
- The score moves only from 608.1 to 609.6 (+0.25%). The score averages over 20–100 user tok/s, and the gain is all at the slow end. The 60–80 band (288) and the 80–100 band (unmeasured) are now the weakest part. Reaching them needs a lower fixed step at small batch: EP4 at r5 is 2.7x its floor, and with a 7 ms floor it could exceed 80 user tok/s.

### Verdict
Moved the poisson-decode frontier in the 20–40 user tok/s band. r40 is inside the targets at 2.05k tok/s/GPU and 29.7 user tok/s (+29% over the earlier best there), and r30 repeats the older EP4 result (1.59k at 37.4). Against parent e0006, the c512-like load that failed mean TTFT under closed loop (1.2 s) passes under Poisson (0.87 s), so that miss came mostly from waves. The TTFT remainder grows less than the load (class O is not binding up to r40). The judged score rose only 0.25%, because the gain is at the slow end. Above r40 the decode step (16.8 + 0.032 × running ms) pushes ITL past 50 ms, and the run collapses at r60.

### Next
1. **Loop (2 nodes): `decode-moe-triton` on poisson-decode, parent this run.** This is the judged-suite match for e0012, which runs on pareto-decode-c1024. At r5–r20 the step is 2.2–2.9x its floor. About 2.2 ms of each step is activation and quantization over rows padded for DeepGEMM, plus the fixed per-step kernels. Expect r5–r20 TPOT 1.5–3 ms lower, so about 60–65 user tok/s at r5 and about 48 at r20 at the same throughput. That raises the 40–60 and 60–80 bands, where the score is weakest. Risk: at r30–r40 (16 tokens per expert) Triton may be slower than DeepGEMM. If so, the 20–40 band is held by this run.
2. **Wait for e0012** (same backend change on the closed loop) before any kernel work. If neither backend gets near the floor at low batch, the brief for a person is the EP4 decode fixed cost: about 10 ms per step of elementwise, quant and padding kernels, with a profile in this run (r5 window).
3. **Harness (person), repeated from e0008:** compute the achieved rate and throughput over the arrival window. Today the drain cuts Poisson throughput by about 15–20% and sets `overloaded` at every rate. Add the PD TTFT split, because the 9–18 decode steps of remainder are still not attributed.
4. **Not useful here:** MTP (Chonk has no MTP head). EP8 decode (the fixed cost stays, and the older EP8 Poisson run was 2–3.5x worse per GPU). TTFT work alone (at r40 ITL binds as well).
