
[2026-12-02T03:10] **Analysis by the loop (opus-5.5, medium effort; experiment e0004)**

## e0004: Chonk FP8 PD, PP4 prefill (1 node) + TP1 x DP4 / EP4 decode (1 node, DeepGEMM, all-gather/reduce-scatter), standard suite, profiled

**Question.** In e0002 the PP4 decode role runs at its serial floor (class L). Does a decode role where all 4 GPUs work on every step (DP4 x EP4) reduce c32/c64 TPOT from 16.7 ms to about 10–13 ms and move the /random/1024/128 frontier? Target: general (benchmarks/standard.tsv). Parent: 20261202T010505Z-5507790 (e0002).

### Looked at
- `results/20261202T021308Z-5507969-.../summary.tsv`, and the parent `results/20261202T010505Z-5507790-.../summary.tsv`
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5507969/scenario/vllm-decode-node0.yaml` (DP4, EP, `all2all-backend: allgather_reducescatter`, `moe-backend: deep_gemm`, 256 seqs and 256-token steps per engine, async scheduling, no DBO/EPLB)
- `.../logs/run-5507969/serve-decode-node0.log`: DEEPGEMM FP8 MoE backend; model 32.89 GiB per GPU (8 GB of replicated dense weights plus 64 of the 256 experts); KV cache 1,254,400 tokens per engine; PIECEWISE and FULL CUDA graphs captured (35 sizes)
- Trace summary of the torch windows (conc-c1, conc-c64) in `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5507969/decode-node0` and `prefill-node0`
- `config/scenarios/disaggregated-pd-pp4-decode-ep4.json`, `moe-triton.json`, `scripts/scenario.py` (the server block of a deployment overrides top-level layers, so `+moe-triton` does not change the decode role. Only `role_server` layers can change it, and no such layer sets the MoE backend)
- Single-node EP4 + Triton MoE + EPLB run `results/20261201T230947Z-5507053-.../summary.tsv`, and e0005 (PP4 decode role on pareto-decode) `results/20261202T022023Z-5507970-.../summary.tsv`
- Parent notes `notes/20261202T010505Z-5507790-.../NOTES.md`, and the floors from `config.json` of the checkpoint

### Analysis

**Validity (Q).** All points are `ok`, with 0 preemptions and KV usage ≤ 4.1%. Prompts are 2–10x the concurrency, with lengths ±20%. The prefix cache is off. Random tokens with `ignore_eos`, so expert routing is more concentrated than on real text. The conc points ran one pass; the decode points ran 3 passes (stddev ≤ 1%).

**Floors (decode role, per GPU).** Assumptions are from config.json and are the same as in e0001/e0002. 42 layers (31 KDA + 11 full attention, 7 KV heads, head dim 128 → 39 KB/token BF16 KV). 39 MoE layers with 256 latent experts (latent 1792, intermediate 1920, 3 x 1792 x 1920 ≈ 10.3 MB FP8 each), top-8, 1 shared expert. About 8 GB of always-read BF16 weights (KDA/attention projections, latent projections, router, 1.4 GB lm_head). The FP8 dense MLPs of the first 3 layers are counted in the 8 GB. KDA state is about 28 MB per sequence. HBM is 4 TB/s. **Important for DP:** every DP rank reads all 8 GB of dense weights on every step, so DP4 gives the same dense bytes per step as serial PP4. EP4 divides only the expert bytes by 4.

| Point | Running | Bytes per GPU per step | Floor | Measured TPOT | Ratio | e0002 PP4 TPOT |
|---|---|---|---|---|---|---|
| conc-c1 | 1 | 8 + ≤3.2 GB experts | 2.2–2.8 ms | 11.8 ms | 4.2–5.4x | 7.8 ms |
| decode-128 (8 in flight) | 7 | 8 + ~5 GB (51 of 256 experts touched) | ~3.3 ms | 15.9 ms | ~4.8x | 11.4 ms |
| conc-c64 | 45 | 8 + 10–19.5 GB experts (random concentrated … uniform 194/256) + 0.8 GB KDA/KV | 4.7–7.1 ms | 18.7 ms | 2.6–4x | 16.7 ms |

So EP4 does have the lower floor (about 2.5–3x below the serial PP4 floor at c64), as the hypothesis said. But the implementation is 2.6–5x above it, while PP4 runs at its floor. The hypothesis assumed EP4 would run at ~1.5–2x its floor. The large per-step fixed cost (11.8 ms at c1 for a ~2.5 ms floor) made that wrong.

**Profile (decode role, conc-c64 window: 373 ms, ~20 steps, 94% busy, no idle gaps, ≈17.6 ms of GPU time per step).**
- MoE path ≈ 8.3 ms/step against a bytes floor of 2.5–4.9 ms (1.7–3.3x). The DeepGEMM contiguous grouped GEMMs (`sm90_fp8_gemm_1d2d_impl`, 64 groups, BLOCK_M 128: 3840x1792 gate/up and 1792x1920 down) take 36% (≈6.3 ms). At c64 each rank holds about 2 tokens per touched expert, and the contiguous layout pads each expert to 128 rows. The activation (`_sssglu_and_mul_kernel`, 5.9%) and `per_token_group_quant_8bit` (5.3%) also run over the padded rows (≈2 ms together).
- BF16 dense GEMMs ≈ 4.4 ms against a 2 ms floor (2.2x). This includes `cutlass_80_wmma_tensorop_bf16_s161616gemm_..._align2` at 6.7% (≈1.2 ms). This is an SM80 WMMA fallback for an odd-aligned BF16 GEMM. I could not tell from the summary which layer it is: candidates are the router or a gate projection.
- AllGather + ReduceScatter (NCCL LL ring) at 6.6% ≈ 1.2 ms. That is 78 latency-bound collectives per step (about 15 µs each). The payload is only ~0.3 MB.
- KDA + attention at 3.7% (≈0.65 ms).
- About 48.5k kernels per window, so about 2,400 kernels per step (~58 per layer, mean 7 µs). Every GPU runs all of them on every step, as in serial PP4, where they run one stage after another. EP4 does not remove this fixed cost; it adds the collectives and the padded expert work.
- conc-c1 window: the expert GEMMs still take ≈2.3 ms per step for ≤8 routed tokens (bytes floor ≤0.8 ms). NCCL takes ≈1.4 ms and the BF16 `gemv2T` ≈1.2 ms.
- Cross-check: the single-node EP4 run with **Triton** MoE (5507053, with EPLB and some prefill interference) has decode-1024 TPOT 12.7 ms and conc-c1 10.3 ms. Here they are 15.7 and 11.8 ms. On the same EP4 layout, the DeepGEMM contiguous path costs about 1.5–3 ms per step more at low batch.

**Prefill role.** No change from e0002: server prefill time is 101.5 vs 103.4 ms at c1, and 268 vs 287 ms at c64. At c64 it is 38–69% busy (window), mostly `fused_moe_kernel` and the PP `SendRecv` waits.

**TTFT split.** At c1 mean TTFT is 192 ms vs 138 ms in e0002, with the same prefill time. So about +55 ms is added on the decode-side admission (4 DP engines and 4 API servers, and a first decode step of 11.8 ms instead of 7.8 ms). At c64 the difference is only +14 ms (688 vs 675 ms). The growth of TTFT minus prefill with load (class O candidate from e0002) stays: 90 → 420 ms at c1 → c64.

**Frontier.** Dominated at every point. conc-c64 gives 319 tok/s/GPU at 53.4 user tok/s, against e0002 at 354 tok/s/GPU at 60.0 (−10% on both axes). conc-c1..c32 are 48–80% below the e0002 points. decode-* points have TPOT 15.7–15.9 ms vs 11.3–11.5 ms. P99 ITL stays inside the targets (P99 TPOT ≤ 19 ms), so the loss is the mean step time, not the tail.

**Bottleneck.** Class L is not the limit here. The decode step is 2.6–5x its bytes floor with the GPU 94% busy and no idle time (diagnosis step 7, "far above floor, busy"). The loss is in the MoE kernel path: DeepGEMM contiguous grouped GEMM, plus activation and quantization over rows padded to 128 per expert, at about 2 tokens per expert per rank. On top of that is a fixed per-step kernel cost (~2,400 kernels per step) that DP does not divide. EP all-gather (class I) costs only ~1.2 ms of 18.7 ms.

### Verdict
The hypothesis is rejected. With DeepGEMM and all-gather/reduce-scatter, the TP1 x DP4 (EP4) decode role is slower than the serial PP4 decode role at every point: c64 TPOT is 18.7 vs 16.7 ms (319 vs 354 tok/s/GPU), c1 is 11.8 vs 7.8 ms, and decode-* is 15.8 vs 11.4 ms. The run is dominated, and e0002 still holds the /random/1024/128 frontier. EP4 has the lower floor, but its MoE path (padded contiguous DeepGEMM) and the per-step fixed cost waste it.

### Next
1. **EP4 decode at high load (in the loop):** the same scenario on `benchmarks/pareto-decode-c1024.tsv` (2 nodes). Only the suite changes. The EP4 step grows slowly with batch (about 0.06 ms per running sequence from c32 to c64). EP4 holds 1024 sequences, while PP4 holds 256. The expert bytes per GPU saturate at 64 local experts (25.7 GB → 6.4 ms). At 512–1024 in flight the 128-row expert blocks fill up (about 16–32 tokens per expert), so the padding overhead per token shrinks. This tests whether EP4 crosses PP4 above 256 in flight (e0005, PP4: 24.8 ms at c256) and reaches a region of /random/1024/512 that PP4 cannot reach. It also checks the earlier Poisson result (EP4 about 56k vs PP4 about 38k total tok/s).
2. **For a person (config only, not code):** add a `role_server` layer, for example `decode-moe-triton`, that sets `moe-backend: triton` on the decode role. The all-gather path does not need DeepGEMM; only DeepEP HT/LL do. Then rerun `disaggregated-pd-pp4-decode-ep4+mooncake-max-wr-2048+decode-moe-triton` on standard.tsv. Triton's small M blocks read only the touched experts without 128-row padding. Expect c64 TPOT 18.7 → about 14–15.5 ms and c1 11.8 → about 10 ms (5507053 shows ~1.5–3 ms per step at low batch). That could beat PP4's 16.7 ms at c64 by more than the 5% spread. This is the cheapest test of the MoE-path diagnosis.
3. A matched control for item 1: `disaggregated-pd-pp4-decode-pp4+mooncake-max-wr-2048+decode-seqs-1024` on pareto-decode-c1024. This belongs to the e0005 line, against which it changes one thing.
4. Later, for a person: identify the `cutlass_80_wmma ... align2` BF16 GEMM (1.2 ms per step, SM80 fallback) and the source of the ~2,400 kernels per step. Fusion is the only way to lower the fixed per-step cost that both layouts pay. Kernel work needs the triton-layer test first.
