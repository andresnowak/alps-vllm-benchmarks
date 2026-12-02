
[2026-12-02T10:15] **Analysis by the loop (opus-5.5, medium effort; experiment e0013)**

## e0013: Chonk FP8 PD, PP4 prefill (1 node) + TP1 x DP4 (EP4) decode with Triton MoE (1 node), poisson-decode (1024 in / 512 out, 5–100 req/s), profiled at r5 and r100

**Question.** Does Triton MoE in the decode role (in place of DeepGEMM) lower the EP4 decode step at r5–r20? The parent e0009 used DeepGEMM, which pads rows per expert. Target: general. Shape: /random/1024/512/poisson (judged). Parent: e0009 (run 5508869). The only change is `decode-moe-triton`.

### Looked at
- `results/20261202T092920Z-5510141-.../summary.tsv`, `manifest.json` (per-role server metrics for r40 and r60: queue, prefill, TTFT, running, waiting by reason) and `raw/poisson-decode-r*/repetition-1.json` (duration, failed, median and P99 ITL)
- Parent `results/20261202T044549Z-5508869-.../summary.tsv` and its NOTES.md (floors, DeepGEMM profile)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5510141/serve-{decode,prefill}-node0.log`: decode KV is 1,228,800 tokens per DP engine. **Both roles log `Using default MoE config. Performance might be sub-optimal!`** (decode `E=64,N=1920,...fp8_w8a8,block_shape=[128,128]`, prefill `E=256,N=1920`). vLLM ships no tuned file for N=1920.
- Trace summary of the torch windows (r5, r100) under `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5510141/{decode,prefill}-node0`
- Model `config.json` (42 layers: 31 KDA + 11 full attention, 28 heads, 7 KV heads, hidden 3584, MoE latent 1792, 256 experts top-8 with intermediate 1920, 1 shared expert, first 3 layers dense, vocab 200,064, untied lm_head)
- vLLM `vllm/model_executor/layers/mamba/mamba_utils.py:131-137`: `kda_state_dtype` hardcodes the KDA recurrent state to `torch.float32`, so `mamba-ssm-cache-dtype` cannot change it.
- Layers `decode-moe-triton`, `disaggregated-pd-pp4-decode-ep4`, `disaggregated-pd-decode-tp4`. Single-node EP4 Triton run 5507053 (`summary.tsv`).

### Analysis

**Validity (Q).** 0 failed requests at every point. The `overloaded` flag at r15–r40 is the same drain artifact as in e0008/e0009: durations are 65.5–71.0 s for a 60 s arrival window plus 512 × TPOT of drain. The overload is real from r60 (84 s), and r80/r100 take 125/157 s. Prompts are random tokens with fixed lengths, `ignore_eos`, no prefix cache, one pass (spread about 5%).

**Floors (decode role, per GPU per step).** Assumptions:
- Always-read weights, counted from config.json: KDA projections about 2.0 B, attention about 0.5 B, MoE latent projections about 0.5 B, lm_head 0.72 B (BF16), plus about 0.4 GB FP8 (dense layers 0–2 and shared experts). That is about 7.8 GB, or **about 2.0 ms**, replicated on each DP rank.
- Experts: 10.3 MB FP8 each, 64 local experts × 39 layers = 25.7 GB, **6.4 ms when all are touched**. The all-gather gives each rank the whole batch.
- Random-token routing touches far fewer experts than uniform routing. At r5, Triton `fused_moe_kernel` takes about 1.9 ms per step, below the uniform-routing floor (3.8 ms for 151 of 256 touched). So about 75 of 256 experts are touched, and the MoE runs near its floor at low load.
- KDA state is fp32: 31 × 28 × 128 × 128 × 4 B = 57 MB per sequence, read and written each step (114 MB). KV is 39.4 KB per token (BF16, 11 layers), about 50 MB per sequence at about 1.3k tokens. Per-sequence floor: about 164 MB / 4 TB/s on its own rank, which is **0.010 ms per running sequence** over the 4 ranks.
- I did not read the safetensors headers again. Sizes come from config.json and agree with the e0005–e0009 notes.

| Point | running | floor (dense + experts + per-seq) | step (TPOT) | ratio |
|---|---|---|---|---|
| r5 | 28 | 2.0 + ~1.9–3.8 + 0.3 ≈ 4.2–6.1 ms | 12.7 ms | 2.1–3.0x |
| r20 | 142 | 2.0 + ~4–6.4 + 1.4 ≈ 7.4–9.8 ms | 16.8 ms | 1.7–2.3x |
| r40 | 408 | 2.0 + 6.4 + 4.1 ≈ 12.5 ms | 25.3 ms | 2.0x |
| r60 | 769 | 2.0 + 6.4 + 7.7 ≈ 16 ms | 37.3 ms | 2.3x |

**Step fit.** TPOT ≈ **11.8 + 0.033 × running** ms. It fits all four points within 0.3 ms. e0009 (DeepGEMM) fit 16.8 + 0.032 × running. So Triton removed about 5 ms of fixed cost per step, and the per-sequence slope did not change. The slope is about 3.3x its per-sequence floor.

**Profiles (decode ranks 90–97% busy, no idle gaps: not M).**
- **r5 window**, about 18.7 steps of 11.7 ms:
  - `fused_moe_kernel` about 1.9 ms (near its floor, see above).
  - GEMM class 4.2 ms, against a 2.0 ms dense floor (2.1x). It includes a `cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align2` kernel at 10.2–10.7% of busy time, about 1.1 ms per step. That is an sm80 WMMA fallback for a 2-element-aligned BF16 shape. The rest is nvjet 64x8, 512x8 and splitK kernels, plus the DeepGEMM FP8 dense/shared-expert GEMMs.
  - All-gather/reduce-scatter: 1.2 ms on ranks 1–3, 1.8 ms on rank 0. Rank 0 spins about 0.5 ms per step longer. Per-rank MoE time is within 0.1 ms, so neither H nor J matters here.
  - "Other" elementwise: 1.8 ms. Quant + topk: 0.85 ms. KDA + attention: 0.4 ms.
  - So about 6 ms of the 11.7 ms step is fixed small-kernel and communication cost, not bytes.
- **r100 window.** It starts at step 200, so it caught about 280 running at about 21 ms per step, not the steady state of about 880:
  - MoE 6.5 ms, about at the 5–6.4 ms bytes floor.
  - KDA decode 2.2 ms, against a 2.0 ms fp32 read+write floor (at its floor).
  - GEMM 5.0, communication 2.3, other + quant 3.6 ms.
  - Above about 300 running, the slope comes from per-sequence work. The KDA fp32 state is about 25% of it, and it is already at its floor.
- **Prefill PP4.** 89–95% busy. Triton `fused_moe_kernel` takes 32–35% of the time, with the untuned default config. Ranks 1–3 spend 15–17% in SendRecv. Prefill is not binding: at r60 the prefill-side TTFT is 434 ms, with mean queue 12 ms and at most 6 waiting.

**Results (targets: mean TTFT < 2 s, the loop target; P99 ITL < 50 ms).**

| Point | user tok/s | tok/s/GPU (8) | median / P99 ITL | mean / P99 TTFT | prefill | remainder | e0009 TPOT → now |
|---|---|---|---|---|---|---|---|
| r5 | 78.5 | 293 | 13.2 / 15.5 | 249 / 376 ms | 106 | 143 | 18.5 → 12.7 |
| r10 | 69.7 | 579 | 14.5 / 17.4 | 321 / 567 | 120 | 201 | 19.7 → 14.3 |
| r15 | 64.4 | 853 | 15.5 / 19.2 | 392 / 728 | 141 | 250 | 21.2 → 15.5 |
| r20 | 59.6 | 1135 | 16.9 / 20.1 | 496 / 921 | 184 | 312 | 22.8 → 16.8 |
| r30 | 50.5 | 1670 | 20.0 / 24.9 | 758 / 1023 | 295 | 460 | 26.7 → 19.8 |
| r40 | 39.6 | 2164 | 25.6 / 35.7 | 802 / 1068 | 314 | 481 | 33.7 → 25.3 |
| r60 (out) | 26.8 | 2733 | 37.9 / 59.6 | 3417 / 9657 | 352 | ~3 s (decode queue 2.85 s) | 44.7 → 37.3 |

**Against the hypothesis.** It held, and the gain was larger than predicted:
- r5–r20 TPOT is 5.8–6.0 ms lower, not the predicted 1.5–3 ms. r5 is at 78.5 user tok/s (predicted 60–65), and r20 at 59.6 (predicted 48).
- The risk did not happen: Triton is also faster at r30–r60 (−25% at r40).
- So one decode backend (Triton) is best at every load on this shape.
- TTFT went down at every point, because shorter decode steps admit transferred requests sooner. The remainder after prefill at r20 fell from 349 to 312 ms.

**Where the run hits its limit (r60).**
- At r60 the decode role is at capacity. Running reaches 1024 (4 × 256 cap; class B signal), up to 241 requests wait for capacity, the decode queue averages 2.85 s, and P99 ITL is 59.6 ms. The prefill role still has room.
- With the fit, the decode node stays inside P99 ITL < 50 ms only up to about 1000 running, at about 45 ms. That is about 22k tok/s, or **about 43 req/s**.
- A higher seq cap does not help, because ITL would pass 50 ms first.
- For r60 to pass, the slope must fall to ≤ 0.024 ms per sequence, or the role needs more decode GPUs.

**Frontier (serve/random/1024/512/poisson).**
- Every point of this run is on the frontier. The score went from 610.7 to 1008.4 (+65%).
- Bands: 20–40 is 2164 (r40), 40–60 is 1670 (r30), 60–80 is 853 (r15). 80–100 is still unmeasured.
- Three points sit just below a band edge:
  - r5 at 78.5 user tok/s would need TPOT ≤ 12.5 ms (−0.24 ms) to reach 80–100.
  - r20 at 59.6 would need ≤ 16.67 ms (−0.11 ms) to reach 60–80.
  - r40 at 39.6 would need ≤ 25.0 ms (−0.25 ms) to reach 40–60.
- The band score is therefore sensitive to 1–2% changes, which is inside the run-to-run spread. Do not count a band crossing below about 5% TPOT change as a real gain.

### Verdict
Moved the poisson-decode frontier (score 611 → 1008, +65%). Triton MoE in the EP4 decode role cut the per-step fixed cost by about 5 ms (TPOT 11.8 + 0.033 × running vs 16.8 + 0.032 × running). TPOT is 25–31% lower than e0009 at every rate, and r5–r40 stay inside the targets (P99 ITL ≤ 36 ms, mean TTFT ≤ 0.8 s). r60 fails because the decode node reaches its capacity of about 43 req/s (1024 running, P99 ITL 60 ms, TTFT 3.4 s).

### Next
1. **Kernel brief (person): the EP4 decode fixed cost outside the MoE.** At r5 the step is 11.7 ms against a floor of about 4–6 ms.
   - BF16 GEMMs take 4.2 ms against a 2.0 ms bytes floor. A sm80 WMMA fallback alone (align2 shape) takes 1.1 ms per step.
   - Elementwise kernels take 1.8 ms, quant/topk 0.85 ms, and all-gather/reduce-scatter 1.2 ms.
   - In the same session, tune the Triton fused_moe configs (the logs show default configs for E=64/N=1920 decode and E=256/N=1920 prefill). Ship them through `VLLM_TUNED_CONFIG_FOLDER` as a layer.
   - Gain the floors allow: 2–3 ms per step at every load. Then r5 ≈ 10 ms (≈ 100 user tok/s, fills the 80–100 band), r20 ≈ 14 ms (60–80 band +33%), r40 ≈ 22.5 ms (40–60 band +30%), and decode capacity +8–10%.
2. **Kernel brief (person, high load): KDA state dtype.** `kda_state_dtype` hardcodes the fp32 recurrent state. The KDA kernel is at its fp32 floor, and the state is about 70% of the per-sequence bytes, so a bf16 option would cut the slope by about 0.004 ms per sequence. It also halves the 57 MB per request that Mooncake moves. Accuracy must be checked first. This is only a note: the gate needs an FP8-KV trial first, and that saves only about 3%.
3. **Wait for e0012** (same change on closed-loop pareto-decode-c1024). Expect a matching gain at c1–c512. c1024 will likely miss P99 ITL (TPOT ≈ 45 ms at 1024 running).
4. **Harness (person):**
   - Start the overloaded points' profile windows later than step 200. The r100 window caught about 280 running, not about 880, so no profile shows the high-load step.
   - Compute throughput over the arrival window (the drain artifact, repeated from e0008/e0009).
5. **Not a layer, needs a person: a 1P : 2D layout** (two separate EP4 decode replicas, 3 nodes). The prefill node keeps up at r60 while decode saturates. With two decode nodes, r60 would run at about r30-like decode load (≈ 20 ms, ≈ 50 user tok/s) at ≈ 2.5k tok/s/GPU over 12 GPUs, about +50% in the 40–60 band. It needs a new deployment shape.
6. **Ruled out:**
   - Raising the decode seq cap: ITL binds before the cap at r60.
   - `mamba-ssm-cache-dtype`: no effect on the KDA state.
   - EPLB: per-rank MoE time is equal.
   - DeepEP LL/UCCL: hidden 1792 is not supported.
   - Single-node EP4: in run 5507053, prefill interference gave TPOT 22 ms at about 5 req/s.
