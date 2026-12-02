
[2026-12-02T04:41] **Analysis by the loop (opus-5.5, medium effort; experiment e0006)**

## e0006: Chonk FP8 PD, PP4 prefill (1 node) + TP1 x DP4 / EP4 decode (1 node, DeepGEMM, all-gather/reduce-scatter), pareto-decode-c1024, profiled

**Question.** Change only the suite (from e0004). Above 256 in flight, does the EP4 decode role (1024-sequence cap) reach a region of /random/1024/512 that PP4 (256-sequence cap) cannot reach? Target: general. Parent: 20261202T021308Z-5507969 (e0004). Matched PP4 control: e0007 (20261202T032728Z-5508718).

### Looked at
- `results/20261202T032811Z-5508717-.../summary.tsv`, and `raw/decode-c*/repetition-1.json` for ITL percentiles
- Trace summary of the torch windows (decode-c1, decode-c1024) under `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5508717/{decode,prefill}-node0`
- `config/scenarios/disaggregated-pd-ep4-decode-ep4.json`, `benchmarks/poisson-decode.tsv`
- Parent notes `notes/20261202T021308Z-5507969-.../NOTES.md` (e0004: floors, the decode-role yaml, startup KV 1,254,400 tokens per engine), and the e0005/e0007 results in the loop history
- Not re-read: config.json and safetensors headers. I used the same model facts as in e0004 (listed below). The tools that ran shell commands were not available, so I took ITL percentiles from the raw JSON with grep, and I did not run new trace scripts.

### Analysis

**Validity (Q).** All 10 points are `ok`. There are 0 preemptions. Prompts are 4–16x concurrency at c≤256, and 10x at c512/c1024 (one pass each). Random tokens with `ignore_eos`, and the prefix cache is off. KV usage peaks at 0.62 at c1024. On the decode engines this cannot be the KV of the running requests: 899 running x ~1.3k tokens is ~0.23 of 4 x 1.25M tokens. So the 0.62 is probably the PP4 prefill node, which keeps blocks until the decode side pulls them. That supports a transfer/admission wait (class O), but I did not confirm which server reports it. This is a closed loop, so it runs in waves: P99 server queue is 2.1 s at c256, 4.5 s at c512 and 9.0 s at c1024.

**Floors (decode role, per GPU; assumptions as in e0004).** 42 layers (31 KDA + 11 full attention, 7 KV heads x 128 → ~39 KB/token BF16 KV). 39 MoE layers, each with 256 latent experts of ~10.3 MB FP8, top-8. ~8 GB of BF16 always-read weights are replicated on every DP rank. KDA state is ~28 MB/seq. Average context is ~1.28k tokens (1024 + 256), so KV is ~50 MB/seq. HBM 4 TB/s. From c256 on, the all-gather sends ≥1.7k routed rows per step, so all 64 local experts are touched: 25.7 GB → 6.4 ms. Running requests are split evenly over the 4 DP ranks.

| Point | Running (per rank) | Floor (experts + dense + KDA + KV) | TPOT | Ratio | Median / P99 ITL | PP4 (e0005/e0007) TPOT |
|---|---|---|---|---|---|---|
| c64 | 56 (14) | ~2.5–4.9 + 2 + 0.3 ≈ 5–7 ms | 19.1 | 2.7–3.8x | 19.3 / 20.9 | 17.0 |
| c256 | 216 (54) | 6.4 + 2 + 0.4 + 0.7 ≈ 9.5 ms | 23.4 | 2.5x | 23.5 / 27.4 | 24.8 |
| c512 | 440 (110) | 6.4 + 2 + 0.8 + 1.4 ≈ 10.6 ms | 29.7 | 2.8x | 29.8 / 37.5 | 33.9 (P99 ITL 95) |
| c1024 | 899 (225) | 6.4 + 2 + 1.6 + 2.9 ≈ 12.9 ms | 44.4 | 3.4x | 44.7 / 64.5 | (misses all) |

Compute is not a limit. With the all-gather at c1024 there are ~1.8k real routed rows per GPU (~1.5 TFLOP, <1 ms at FP8 peak). But contiguous DeepGEMM pads each local expert to 128 rows, and at ~28 rows/expert that is still ~4.5x the rows. The step fits TPOT ≈ 16.5 + 0.030 x running ms (c256→c1024). The intercept is ~2x the saturated weight floor (8.4 ms). The slope is ~4x the per-sequence floor (KDA + KV ≈ 0.005 ms, plus per-token compute ≈ 0.003 ms per running sequence). That is the per-token kernel work (quant, activation, all-gathered rows, padding) seen in e0004.

**Profile.** The decode-c1024 window (430 ms, 95–97% busy, no idle gaps) holds ~47.7k kernels. That is about the count of e0004's ~20-step c64 window. The window started when the load arrived, so it probably caught the ramp at ~20 ms steps, not the steady 899-running state. Its shares: DeepGEMM grouped GEMMs 35–37%, per-token FP8 quant 6%, `_sssglu_and_mul` 5.5%, KDA decode 6%, SM80 `cutlass_80_tensorop_bf16 ... align2` GEMM 5.5%, flash attention 3%, NCCL AG+RS 5–8.5%. So the MoE path (≈47%) is the largest part. Communication (class I) and attention are small. The decode-c1 window (span 21 s, mostly idle between requests) shows the same low-batch fixed cost as e0004: c1 TPOT 11.8 ms against ~2.5 ms floor, while PP4 is ~7.9 ms. In the prefill c1024 window, the PP4 prefill node is 73–98% busy. Rank 0 and rank 3 spend 21–25% of their time in `SendRecv` (PP stage waits). So the prefill node is near its capacity at ~40 req/s.

**TTFT split (closed loop).**

| Point | Mean TTFT | Queue | Prefill | Remainder (transfer + admission + proxy) | PP4 remainder (e0007) |
|---|---|---|---|---|---|
| c256 | 868 ms | 106 | 266 | ~496 ms | ~455 ms |
| c512 | 1,198 ms | 238 | 319 | ~641 ms | ~1,060 ms |
| c1024 | 1,709 ms | 485 | 348 | ~876 ms | ~8,300 ms |

The remainder grows much more slowly behind the EP4 decode role than behind PP4: 4 DP engines admit in parallel, and the role has the capacity for 1024 sequences. But the remainder is still the largest single part of TTFT.

**Frontier (/random/1024/512, pareto-decode-c1024).**
- c256 is new on the frontier: 1.22k tok/s/GPU at 42.7 user tok/s. That is a +4% gain on throughput at a 7% higher per-user speed than e0005's PP4 c256 (1.17k at 40), within the ~5% pass spread on throughput.
- c512 would be 1.92k tok/s/GPU at 33.7 user tok/s, +58% over the c256 point. It meets both ITL targets (P99 37.5 ms). It is excluded only by mean TTFT of 1.2 s (P99 7.5 s, inflated by the waves).
- c1024 (2.59k at 22.5) misses the targets on P99 ITL (64 ms) and TTFT.
- c1–c128 are dominated by PP4, by 4–87%. EP4 still has a larger fixed cost per step at low batch.

Against the hypothesis:
- c256 TPOT was 23.4 ms (predicted 24–27): confirmed.
- c512 TPOT was 29.7 ms (predicted 30–40): confirmed. c1024 was 44.4 ms: above the range.
- P99 ITL < 50 ms held at c512, but not at c1024.
- Throughput was 1.9–2.6k tok/s/GPU at 22–34 user tok/s: in the predicted region. But the stated TTFT risk came true at c512.

**Bottleneck.** Within the targets, TTFT binds first above 256 in flight. This is class O, the PD transfer/admission path and the P:D ratio. At c512, the ~640 ms remainder after prefill plus ~560 ms of prefill queue and prefill take mean TTFT over 1 s, while ITL has margin (P99 37.5 ms). The closed-loop waves (P99 queue 4.5 s) inflate both parts, so it is not yet clear how much of the limit is real. Under it, the decode step is 2.5–3.4x its bytes floor, with the GPU busy: the padded DeepGEMM MoE path and per-token kernels (step 7, "far above floor, busy").

### Verdict
The /random/1024/512 frontier moved a little, by +4% at c256 (EP4 1.22k tok/s/GPU at 42.7 user tok/s against PP4 1.17k at 40). Above 256 in flight, EP4 decode beats PP4: at c512, TPOT is 29.7 vs 33.9 ms and P99 ITL is 37.5 vs 95 ms. But c512 (1.92k tok/s/GPU at 34 user tok/s) misses mean TTFT, at 1.2 s, so it is not on the frontier yet. EP4 still loses at ≤128 in flight.

### Next
1. **In the loop (2 nodes):** run the same scenario on `benchmarks/poisson-decode.tsv`. It is the EP4-decode match for e0008 (PP4 decode on Poisson). The goal is to separate the closed-loop wave artifact from a real TTFT limit at the load where EP4 has ITL margin. r30 ≈ c512 by Little's law (~460 running, ~30 ms TPOT).
2. **For a person (config only):** add a `role_server` layer that sets `moe-backend: triton` on the decode role (e0004 Next item 2). The all-gather path does not need DeepGEMM. Triton's small M blocks avoid the 128-row padding that costs both the intercept and the per-token slope. That is the cheapest test of the MoE-path gap (2.5–3.4x the floor), and the precondition for any kernel proposal.
3. Later: if Poisson r30 still misses TTFT with the remainder > 400 ms, look at the TTFT split in the harness and the Mooncake transfer and admission (class O). Then look at the P:D ratio: the PP4 prefill node is near saturation at ~40 req/s.
