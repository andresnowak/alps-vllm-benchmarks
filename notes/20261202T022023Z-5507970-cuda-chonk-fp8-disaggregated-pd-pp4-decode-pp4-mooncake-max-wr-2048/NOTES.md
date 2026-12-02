
[2026-12-02T03:14] **Analysis by the loop (opus-5.5, medium effort; experiment e0005)**

## e0005: Chonk FP8 PD, PP4 prefill (1 node) + PP4 decode (1 node), pareto-decode suite (1024 in / 512 out, 1–256 in flight), profiled

**Question.** e0002 measured this layout only up to 64 in flight. How far does the prefill-free serial PP4 decode role go on /random/1024/512 before ITL reaches 50 ms or mean TTFT reaches 1 s? Does it move the frontier past e0003 (single-node PP4, same suite)? Target: general. Parent: 20261202T010505Z-5507790 (e0002). Only the suite changed.

### Looked at
- `results/20261202T022023Z-5507970-.../summary.tsv` and `raw/decode-c*/repetition-1.json` (median/P99 ITL, median/P99 TTFT, failed counts)
- `results/.../manifest.json` (max-num-seqs 256 on both roles, decode step budget 256)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5507970/serve-decode-node0.log` (KV cache 5,095,424 tokens; running/waiting snapshots at c256: 208–256 running, 0–17 waiting) and `serve-prefill-node0.log` (a snapshot with 110 waiting)
- Trace summary of the torch windows (decode-c1, decode-c256) in `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5507970/{decode,prefill}-node0`
- Checkpoint `config.json` (`/iopsstor/.../chonk-fp8-all-mlps/config.json`)
- Parent notes e0002 (`notes/20261202T010505Z-5507790-.../NOTES.md`) and e0004 notes (`notes/20261202T021308Z-5507969-.../NOTES.md`)
- Scenario layers `disaggregated-pd-pp4-decode-pp4.json`, `decode-seqs-1024.json`; suites `pareto-decode-c1024.tsv`, `poisson-decode.tsv`

### Analysis

**Validity (Q).** All 8 points are `ok`, with 0 failed requests and 0 preemptions. KV usage is ≤ 15.4%. Prompts are 10x the concurrency at c16 to c256 (128 prompts at c1–c8), and lengths vary by ±20%. The prefix cache is off. Prompts are random tokens with `ignore_eos`, so expert routing is more concentrated than on English text. Each point ran one pass, so I assume a spread of about 5%.

**Floors (decode role).** Assumptions come from config.json and match e0001/e0002. The model has 42 layers: 31 KDA and 11 full attention (7 KV heads, head dim 128, so 39 KB of BF16 KV per token). It has 39 MoE layers (first 3 dense), each with 256 latent experts (latent 1792, intermediate 1920, about 10.3 MB FP8 per expert), top-8, and 1 shared expert. About 8 GB of BF16 weights are read on every pass, including a 1.43 GB lm_head (vocab 200,064, untied). KDA state is about 28 MB per sequence and is read and written each step (about 57 MB of traffic). Mean context is about 1.3k tokens, so about 50 MB of KV per sequence. HBM is 4 TB/s. With one batch through 4 serial stages, the floor is total bytes / 4 TB/s. The expert bytes range from the random-token routing profile (116 of 256 experts at 256 tokens) up to uniform routing.

| Point | Running | Bytes per step | Serial floor | TPOT (median ITL) | Ratio |
|---|---|---|---|---|---|
| c1 | 1 | 8 + 3.2 GB | 2.8 ms | 7.8 (7.8) ms | 2.8x |
| c8 | 7.4 | 8 + 18–21 GB | 6.5–7.3 ms | 12.0 (10.9) ms | 1.6–1.8x |
| c64 | 56.6 | 8 + 40–86 GB experts + 6 GB KDA/KV | 13.5–25 ms | 17.0 (17.0) ms | 0.7–1.26x |
| c128 | 112.7 | 8 + 45–99 + 12 GB | 16–30 ms | 19.3 (19.4) ms | 0.65–1.2x |
| c256 | 226 | 8 + 47–103 + 24 GB | 20–34 ms | 24.8 (25.1) ms | 0.73–1.25x |

From c64 upward, the decode role runs **at its serial-PP bytes floor**, about 1.2x the random-routing value. Expert bytes saturate above about 100 running sequences. After that, each added sequence costs only its KDA state and KV: 0.027 ms per sequence at the floor, against 0.049 ms measured from c128 to c256. The floor with all 4 GPUs busy is lower. If each stage reads its share of bytes once per step, it is about 4x lower (5–8.5 ms at c256). With 4 real micro-batches that each re-read their touched experts, it is about 11 ms at c64 (uniform routing, 1.5x below measured) and about 3.6 ms at c8 (3.3x below). At c256 with uniform or English routing, micro-batching would gain little, because every micro-batch touches almost all experts.

**Frontier.** The run moved /random/1024/512. Before, only e0003's c1 and c4 were inside the targets (P99 ITL ≈ 100 ms from prefill-chunk steps at c ≥ 8). Now c1, c4 and c16–c256 are on the frontier. c8 is dominated by e0003 c4.

| Point | user tok/s | tok/s/GPU (8 GPUs) | median / P99 ITL | mean / P99 TTFT |
|---|---|---|---|---|
| c1 | 128.5 | 15.6 | 7.8 / 7.9 ms | 141 / 148 ms |
| c4 | 101.2 | 48.9 | 10.6 / 10.9 ms | 163 / 304 ms |
| c16 | 72.9 | 136.9 | 13.6 / 15.7 ms | 232 / 613 ms |
| c32 | 65.5 | 244.2 | 15.3 / 16.7 ms | 290 / 975 ms |
| c64 | 58.7 | 433.9 | 17.0 / 18.5 ms | 377 / 1326 ms |
| c128 | 51.7 | 753.3 | 19.4 / 21.9 ms | 554 / 2294 ms |
| c256 | 40.3 | 1167.6 | 25.1 / 32.3 ms | 807 / 4026 ms |

Against the hypothesis: TPOT at c128 was 19.3 ms (predicted 18–24 ms), and at c256 it was 24.8 ms (predicted 25–35 ms). P99 ITL stayed below 33 ms. Throughput was 0.75k / 1.17k tok/s/GPU at c128 / c256, above the predicted 0.6–0.9k. Mean TTFT stayed below 1 s up to c256 (807 ms), so the hypothesis is confirmed, and the run did better than predicted on throughput. At c256 e0003 had TPOT 51 ms. PD halves it. The decode node alone makes 2.34k tok/s per GPU at c256, but the frontier counts the prefill node too.

**TTFT split** (TTFT − server queue − server prefill = transfer + decode admission + proxy):

| | c1 | c8 | c16 | c32 | c64 | c128 | c256 |
|---|---|---|---|---|---|---|---|
| queue ms | 0 | 0 | 0 | 2 | 7 | 39 | 103 (P99 2.1 s) |
| prefill ms | 103 | 108 | 127 | 130 | 153 | 194 | 255 |
| remainder ms | 37 | 79 | 105 | 158 | 217 | 321 | 449 |

Mean TTFT is 807 ms at c256, so this is the next limit. Three parts grow with load:
1. A remainder that grows with load: 37 → 449 ms (the class O candidate from e0002). The KV payload is only about 70 MB per request, about 1.3 GB/s at 18 req/s, so NIC bandwidth does not explain it.
2. Prefill queueing under closed-loop bursts: P99 queue is 2.1 s, and the logs show 110–166 waiting on the prefill role. On average the prefill node works at only about 25% of its throughput (18.8k of about 75k prompt tok/s). But its serial PP4 steps take about 255 ms per 8192-token step, so a burst of about 100 prompts takes seconds to drain (P99 TTFT 4.0 s).
3. At c256 the decode role sits at max-num-seqs 256 (snapshots 245–256 running, 0–17 waiting): class B by construction, since concurrency = cap.

**Profile.**
- decode-c1: ranks 0–2 spend 74–79% of kernel time in NCCL (sampled-token `Broadcast_RING_LL` plus PP `SendRecv`), and rank 3 spends 59% in `SendRecv`. This is a purely serial pipeline (class L). At batch 1, the step (7.8 ms) is 2.8x its bytes floor. The other part is a fixed cost per step: about 2,300–2,900 kernels per rank per step, with BF16 `gemv2T` and small GEMMs (see the e0004 notes).
- decode-c256: ranks 0–2 spend 56–58% in NCCL (broadcast 45–56%). Rank 3 (last 10 layers, lm_head, sampling, top-k) has the most real work: `fused_moe_kernel` 39%, GEMM 21.5% (lm_head `nvjet 512x*`), and only 16% NCCL. Rank 3 does not wait much while the others do, so in steady state the last stage looks like the critical path, and the stages may overlap partly. I cannot confirm this from the summary, because the windows stop at staggered times (rank 3 has a 550 ms idle tail) and I could not count steps per window. A stage imbalance (lm_head + sampling on rank 3) is a likely second cause inside class L.
- Prefill role, c256 window: 96–98% busy. 23–27% is `SendRecv` (stage waits), and 23–31% is `fused_moe_kernel`.

**Bottleneck now.** The decode step is at its serial PP4 bytes floor (class L: one batch through 4 serial stages, with 3 of 4 GPUs spinning in the token broadcast; maybe also an overloaded last stage). Throughput per GPU is capped by that, by max-num-seqs 256, and by the half of the GPUs that sit in prefill. Within the targets, the next limit is TTFT. At c256, mean TTFT is 807 ms against 1 s, and P99 TTFT is 4.0 s. This comes from the transfer/admission remainder (O) plus prefill-role bursts (O, P:D ratio, with a serial PP4 prefill). ITL still has room: P99 ITL is 32 ms against 50 ms.

### Verdict
The hypothesis is confirmed, and the run moved the /random/1024/512 frontier. Without prefill steps, the PP4 decode role keeps P99 ITL ≤ 32 ms up to 256 in flight (e0003: about 100 ms at c ≥ 8). c16–c256 enter the frontier, up to 1.17k tok/s/GPU at 40 user tok/s and 0.75k at 52 user tok/s (8 GPUs). The decode step runs at its serial bytes floor. TTFT (807 ms mean, 4.0 s P99 at c256) will bind before ITL does.

### Next
1. **Loop (2 nodes):** `disaggregated-pd-pp4-decode-pp4+mooncake-max-wr-2048+decode-seqs-1024` on `benchmarks/pareto-decode-c1024.tsv`. This is the matched control for e0006 (EP4 decode, same suite), which the layer description asks for. It shows whether PP4 still gains above 256 in flight (expected TPOT about 31–36 ms at c512, about 1.5k tok/s/GPU) and whether mean TTFT crosses 1 s first (O / P:D).
2. **For a person (config, not code):** a `role_server`/environment layer for the decode role with `VLLM_PP_LAYER_PARTITION` (for example 11,11,11,9) that moves layers away from the last stage (lm_head + sampling). This is the class L setting not yet tried, and the evidence is the c256 profile, where rank 3 has the most compute. Also a decode-role `moe-backend: triton` layer for EP4 (see e0004 notes).
3. **Later, kernel/scheduler (needs item 2 first):** real PP micro-batching in the vLLM V1 scheduler for the decode role. Cap each scheduled batch at about running/pp, so 4 batches are in flight. Bytes floors allow about 3x at c8 and 1.5x at c64. There is little gain at c256 with uniform/English routing.
4. Add a PD TTFT split in the harness (proxy-side times for prefill done, KV transfer done, first decode token) to separate the 449 ms remainder at c256 into transfer and admission.
