
[2026-12-02T10:29] **Analysis by the loop (opus-5.5, medium effort; experiment e0012)**

## e0012: Chonk FP8 PD, PP4 prefill (1 node) + TP1 x DP4 (EP4) decode with Triton MoE (1 node), pareto-decode-c1024 (1024 in / 512 out, c1–c1024), profiled at c1 and c1024

**Question.** Does Triton MoE in the decode role, in place of DeepGEMM, lower the EP4 decode step on the closed-loop curve? Parent: e0006 (run 5508717), same suite. Target: general. Shape: serve/random/1024/512/closed (judged). The only change is `decode-moe-triton`. e0013 made the same change on poisson-decode.

### Looked at
- `results/20261202T092637Z-5510125-.../summary.tsv`, `manifest.json` (per-role server metrics for c512: queue, prefill, TTFT, waiting by reason), `raw/decode-c*/repetition-1.json` (failed, median and P99 ITL)
- Parent `results/20261202T032811Z-5508717-.../summary.tsv`
- e0013 NOTES.md (`notes/20261202T092920Z-5510141-.../NOTES.md`): floors and the r5/r100 profile of the same decode config
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5510125/serve-{decode,prefill}-node0.log`: decode KV 1,228,288 tokens per DP engine. Prefill KV 4.94M tokens. Both roles log `Using default MoE config` (decode `E=64,N=1920,fp8_w8a8,block_shape=[128,128]`, prefill `E=256,N=1920`). vLLM ships no GH200 file for N=1920.
- Trace summary of the c1 and c1024 torch windows (`/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5510125/{decode,prefill}-node0`)
- Model `config.json`. Layers `decode-moe-triton`, `disaggregated-pd-pp4-decode-ep8`, `dual-batch-overlap`.

### Analysis

**Validity (Q).** 0 failed requests at every point. Prompts are random tokens with ±20% length spread, `ignore_eos`, no prefix cache, one pass (spread about 5%). Prompts are 5–10x the concurrency. c512 and c1024 still run in closed-loop waves: P99 TTFT is 7.4 s and 13.8 s, and the prefill queue P99 is 4.4 s at c512.

**Floors (decode role, per GPU per step).** Assumptions. They match e0013. I did not read the safetensors headers again:
- Replicated always-read weights: KDA, attention, MoE latent projections, BF16 lm_head, and FP8 dense layers and shared experts. That is about 7.8 GB, or **2.0 ms**.
- Experts: 10.3 MB FP8 each, 64 local × 39 MoE layers = 25.7 GB, **6.4 ms when all are touched**. The all-gather gives each rank the whole batch. At ≥ 256 running, all local experts are touched (≥ 8 tokens per expert).
- Per sequence: fp32 KDA state 57 MB, read and written (114 MB), plus about 50 MB of KV at about 1.3k tokens. That is about 164 MB on its own rank, or **0.010 ms per running sequence** across the 4 ranks.
- MoE compute at c1024: about 1,800 token-expert pairs per layer per rank → 1.45 TFLOP per step, or 0.7 ms at FP8 peak. So the MoE is memory-bound.

| Point | running | floor | TPOT | ratio |
|---|---|---|---|---|
| c1 | 1 | 2.0 + ~0.2 ≈ 2.3 ms | 8.8 ms | 3.8x |
| c64 | 55 | 2.0 + ~3 + 0.6 ≈ 5.6 ms | 13.6 ms | 2.4x |
| c256 | 214 | 2.0 + ~6 + 2.1 ≈ 10 ms | 18.5 ms | 1.8x |
| c512 | 437 | 2.0 + 6.4 + 4.4 ≈ 12.8 ms | 24.8 ms | 1.9x |
| c1024 | 904 | 2.0 + 6.4 + 9.0 ≈ 17.4 ms | 39.4 ms | 2.3x |

**Step fit.** TPOT ≈ 9–12 + 0.031–0.033 × running ms. This agrees with e0013's Poisson fit (11.8 + 0.033 × running). The slope is about 3.3x its per-sequence floor.

**Against e0006 (DeepGEMM).** TPOT is lower at every point: c1 11.8 → 8.8 (−25%), c64 19.1 → 13.6 (−28%), c256 23.4 → 18.5 (−21%), c512 29.7 → 24.8 (−16%), c1024 44.4 → 39.4 (−11%). The risk (DeepGEMM wins once its 128-row blocks fill) did not happen up to 1024 in flight. The gain shrinks with load because the fixed part (about 5 ms) does not grow and the slope did not change. Against PP4 decode (e0005): EP4 + Triton now wins from c4 up, but still loses at c1 (8.8 vs 7.8 ms).

**Results (targets: mean TTFT < 2 s, P99 ITL < 50 ms).**

| Point | user tok/s | tok/s/GPU (8) | median / P99 ITL | mean TTFT |
|---|---|---|---|---|
| c1 | 113 | 13.7 | 8.8 / 8.9 | 167 ms |
| c16 | 93 | 171 | 10.9 / 12.1 | 265 ms |
| c32 | 80 | 294 | 13.2 / 14.6 | 317 ms |
| c64 | 73 | 531 | 13.2 / 16.5 | 432 ms |
| c128 | 65 | 922 | 15.4 / 18.1 | 615 ms |
| c256 | 54 | 1,518 | 18.5 / 22.9 | 861 ms |
| c512 | 40.3 | 2,269 | 24.9 / 32.8 | 1,218 ms |
| c1024 (out) | 25.4 | 2,913 | 39.7 / **58.4** | 1,673 ms |

- c1024 misses only on P99 ITL (58 ms, 1.47x the median). Its mean TTFT (1.67 s) is inside the 2 s loop target. To keep P99 < 50 ms at this tail ratio, TPOT must be ≤ 34 ms, which is about 750 running with the current fit.
- TTFT at c512 is 1.22 s. That is about the same as e0006 (1.20 s): prefill queue 231 + prefill 340 ms, then the decode-side wait for KV ("deferred", mean 307 ms), plus the proxy. TTFT is not binding under the 2 s target.

**Profiles.**
- c1024 decode window (about 8.6 steps of about 37 ms, ranks 94–97% busy, no idle gaps, so not M):
  - `fused_moe_kernel` takes 30–31% of busy time, about **11.3 ms per step against the 6.4 ms expert bytes floor (1.8x)**. It runs with the default (untuned) Triton config.
  - `fused_recurrent_kda_packed_decode_kernel` takes 7.4%, about 2.7 ms. Its fp32 state floor at about 226 sequences per rank is about 6.4 GB, or 1.6 ms.
  - `cutlass_80_tensorop_bf16_s16816gemm_bf16_256x64_64x3_tn_align2` takes 6.4%, about 2.3 ms per step. It is an sm80 fallback for a BF16 shape that is only 2-element aligned. This is the same issue as the WMMA kernel at r5 in e0013.
  - All-gather/reduce-scatter take 8–12%. Rank 0 is higher (11.6%) because it waits for the others.
  - Per-rank MoE time is within 1.5%, so H and J do not matter.
  - From r5 to c1024 the MoE grows from 1.9 to 11.3 ms per step, about 0.011 ms per running sequence. That is about a third of the slope, and above the floor once every expert is touched.
- c1 decode window: GPU only 23–70% busy over a long span, because a closed loop at c1 leaves gaps between requests. The kernel mix is gemv/nvjet BF16 GEMMs, plus all-gather (12.5% on rank 0) and elementwise kernels. This is the fixed cost already described in e0013.
- Prefill PP4 (c1024 window): 73–97% busy. `fused_moe_kernel` takes 24–38% (default config, E=256). Ranks 0 and 3 spend 19–24% in SendRecv, waiting for the stage before them.

**Frontier (serve/random/1024/512/closed).** Verdict "moved the frontier": the score went from 650.6 to 1,077.2 (+66%). Every point from c4 to c512 is on the frontier. Bands:
- 20–40: 2,269 (borrowed from c512 at 40.3 user tok/s)
- 40–60: 2,269 (c512)
- 60–80: 922 (c128)
- 80–100: 294 (c32)

c1 (−12% vs PP4 c1) is the only point that is not on the frontier. No point below 40 user tok/s is inside the targets: c1024 has the throughput (2.9k tok/s/GPU at 25 user tok/s) but misses P99 ITL by 17%.

**Bottleneck.** The decode step is far above its floor with the GPU busy (diagnosis step 7, kernel path):
- At low load the cost is fixed: 8.8 ms at c1 against about 2.3 ms. It comes from BF16 GEMM fallbacks, elementwise and quant kernels, and the collectives (see e0013).
- At high load the cost is per sequence: the slope is 3.3x its floor. The untuned Triton MoE takes 11.3 ms against 6.4 ms, and the KDA kernel and the sm80 BF16 fallback add to it. These keep c1024 just outside P99 ITL < 50 ms.
- Ruled out: M (graphs cover 226 sequences per rank, no idle gaps), H/J (equal per-rank MoE time), B (c1024 runs about 226 sequences per engine against a cap of 256; ITL binds first), O (TTFT is inside the target).

### Verdict
Moved the frontier (+66% score, 650.6 → 1,077.2). Triton MoE makes EP4 decode faster than e0006's DeepGEMM at every load: TPOT is 11–28% lower, and the gain is largest at c1–c128. c4–c512 are all on the frontier, up to 2.27k tok/s/GPU at 40 user tok/s. c1024 misses only on P99 ITL (58 ms). PP4 decode keeps only the c1 point.

### Next
1. **Brief for a person: tune the Triton fused_moe configs.** Tune decode `E=64,N=1920` and prefill `E=256,N=1920`, `fp8_w8a8`, block [128,128] on GH200. Use `benchmark_moe.py --tune` over batch sizes 1–4096, and ship the files as a layer `moe-tuned-gh200` (`VLLM_TUNED_CONFIG_FOLDER`).
   - Need: at c1024 the MoE is 11.3 ms per step against a 6.4 ms bytes floor (1.8x), with the default config. In prefill, fused_moe is 24–38% of GPU time.
   - Expected gain: 2–4 ms per step at ≥ 512 in flight. c512 TPOT 24.8 → about 22–23 ms, which is +7–12% in the 40–60 band (about 2.45–2.5k tok/s/GPU at about 44 user tok/s). c1024 39.4 → about 35–37 ms; P99 ITL is still borderline (about 52–55 ms).
2. **EP8 decode over two nodes (3 nodes in all), with Triton MoE.** This tests whether halving the sequences and experts per decode GPU keeps c1024 inside the ITL target, even though the all-gather then crosses Slingshot. See the proposal for the numbers.
3. Still open from e0013: the kernel brief for the fixed cost outside the MoE (sm80 align2 BF16 GEMM fallbacks, about 1.1 ms at r5 and about 2.3 ms at c1024; elementwise/quant fusion; all-gather), and a 1P:2D layout (needs a new deployment, not a layer).
4. Ruled out: DBO on this decode role (vLLM micro-batching needs DeepEP all2all, and DeepEP does not support hidden 1792), raising the decode seq cap (ITL binds first), EPLB (balanced MoE time).
