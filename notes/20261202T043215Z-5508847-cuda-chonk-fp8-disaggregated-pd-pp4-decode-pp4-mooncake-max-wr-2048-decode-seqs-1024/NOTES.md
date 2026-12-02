
[2026-12-02T05:15] **Analysis by the loop (opus-5.5, medium effort; experiment e0008)**

## e0008: Chonk FP8 PD, PP4 prefill (1 node) + PP4 decode (1 node, 1024 seqs), poisson-decode (1024 in / 512 out, 5–100 req/s), profiled at r5 and r100

**Question.** Did closed-loop waves cause e0007's c512 failures (mean TTFT 1.6 s, P99 ITL 95 ms)? Or is the PD transfer/admission path (class O) a real limit? Target: general. Workload: poisson-decode, shape /random/1024/512. Parent: e0007 (20261202T032728Z-5508718). The only change is the suite.

### Looked at
- `results/20261202T043215Z-5508847-.../summary.tsv` and `raw/poisson-decode-r*/repetition-1.json` (median and P99 ITL and TTFT, duration, completed, failed)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5508847/serve-decode-node0.log`: KV cache 5,047,296 tokens; `max_cudagraph_capture_size` 512; 10 s engine stats (running, waiting/deferred, generation tok/s) during r30–r100
- Trace summary of the torch windows (r5, r100) in `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5508847/{decode,prefill}-node0`
- Model `config.json` (checkpoint chonk-fp8-all-mlps)
- Parent notes e0007 and e0005 (safetensors-derived byte counts, TTFT split); layers `decode-seqs-1024`, `disaggregated-pd-decode-tp4(-pp2)`; suites `poisson-decode.tsv`, `poisson-mixed.tsv`

### Analysis

**Validity (Q).** There are 0 failed requests and 0 preemptions. Every point has the `overloaded` flag, but at r5–r30 the flag is a harness artifact. Each point has only 60 s of arrivals, and `duration` includes the drain of the last requests (512 tokens × TPOT, 8–18 s). So completed/duration is below the offered rate even with no backlog. Example: r20 ran 70.4 s, against 60 s of arrivals + about 13 s of decode for the last request. r30 ran 74.1 s, which is also within the no-backlog drain time. Real overload starts at r40: 112 s for 60 s of arrivals. The harness should compute the achieved rate over the arrival window only. Prompts are random tokens with fixed lengths, `ignore_eos`, prefix cache off, one pass per point (spread assumed about 5%). r5 has only 300 samples, so its P99 is weak.

**Floors (decode role, per step).** I took the byte counts from config.json and from the safetensors-header numbers in e0005/e0007. I did not read the headers again.
- Model: 42 layers. 11 full-attention layers (7 KV heads × 128) give 11 × 2 × 7 × 128 × 2 B = 39.4 KB of BF16 KV per token. 31 KDA layers give an fp32 state of 28 × 128 × 128 per layer: about 57 MB per sequence, read and written each step (I assume fp32 state).
- MoE: 39 layers, 256 experts, top-8, latent 1792 × intermediate 1920. That is 3 × 1792 × 1920 = 10.3 MB FP8 per expert, and 103 GB for all experts. About 8 GB of BF16 weights are always read, including the 1.43 GB lm_head (200064 × 3584).
- Experts touched per step: between the random-token routing profile (116 of 256 at 256 tokens, about 47 GB) and uniform routing (about 103 GB at ≥ 200 tokens).
- Serial PP4 floor = total bytes / 4 TB/s, for one batch through 4 stages one after another.

| Point | Mean running | Bytes per step | Serial floor | TPOT / median ITL | P99 ITL | Ratio |
|---|---|---|---|---|---|---|
| r5 | 35 | 8 + 40–69 + 4 GB | 13–20 ms | 16.1 / 16.2 ms | 17.8 ms | 0.8–1.2x |
| r20 | 206 | 8 + 47–103 + 22 GB | 19–33 ms | 24.7 / 25.3 ms | 31.0 ms | 0.75–1.3x |

The decode step is still at its serial bytes floor. If all 4 GPUs worked on every step, the floor would be 3–5x lower (4.8–8.3 ms at r20). Only a layout change or PP micro-batching can get that. **Prefill:** about 14 GFLOP per prompt token. r20 needs about 20.5k tok/s, which is about 0.29 PFLOP/s per node (about 4% of FP8 peak). In the r5 window the prefill ranks are 22–29% busy, so the prefill node does not limit.

**Results within the targets (mean TTFT < 1 s; mean and P99 ITL < 50 ms).**

| Point | user tok/s | tok/s/GPU (8) | median / P99 ITL | mean / median / P99 TTFT | prefill | remainder after prefill | remainder in decode steps |
|---|---|---|---|---|---|---|---|
| r5 | 62.2 | 288 | 16.2 / 17.8 | 218 / 218 / 348 ms | 103 ms | 114 ms | 7.1 |
| r10 | 54.9 | 565 | 18.3 / 20.4 | 291 / 282 / 553 ms | 117 ms | 174 ms | 9.5 |
| r15 | 48.3 | 833 | 21.0 / 24.0 | 377 / 354 / 717 ms | 144 ms | 233 ms | 11.3 |
| r20 | 40.4 | 1090 | 25.3 / 31.0 | 503 / 482 / 904 ms | 191 ms | 312 ms | 12.6 |
| r30 (out) | 28.4 | 1555 | 39.4 / 94.9 | 2565 / 1263 / 9423 ms | 290 ms | 2.27 s | – |

The prefill queue is ≤ 0.06 ms at r5–r20 and 2 ms at r30.

**Against the hypothesis.**
- (1) **Waves caused the ITL tail: confirmed.** Under Poisson arrivals, P99 ITL is at most 1.22x the median at r5–r20 (e0007 c512: 2.7x).
- (2) Mean TTFT < 1 s at r5–r20: confirmed.
- (3) Remainder < 300 ms: met at r5–r15. r20 is at the edge (312 ms).
- (4) No steep rise from r15 to r20: confirmed. The remainder rose 34% for 33% more load. In decode steps it grows slowly (7 → 13 steps), so it is mostly admission latency counted in steps, not a bytes-limited transfer. About 100 MB of KV and state per request at 20 req/s is 2 GB/s, against 100 GB/s of node NIC bandwidth.
- (5) The +10% at r20 was rejected. Throughput was 1.09k tok/s/GPU, not 1.28k, because mean running was 206, not 250.

The Poisson points are on the same per-GPU curve as closed loop: r20 is 1.09k at 40.4 user tok/s, e0005 c256 is 1.17k at 40, and r15 is 0.83k at 48 against e0005's 0.75k at 52.

**Why r30 and above fail: CUDA-graph coverage on the decode role (class M), not transfer.** Under Poisson bursts, running in the decode role drifts above 512, the largest captured CUDA graph. The decode engine log shows generation throughput at its peak, 13.1–13.8k tok/s, at 440–500 running. At 650–980 running it falls to 8.2–10k tok/s. At 983 running the step is about 120 ms, against about 62 ms from the fit TPOT ≈ 11.5 + 0.051 × running. Slower steps keep more requests running, so the effect feeds itself. Throughput saturates at 21–25 req/s (11–12.9k out tok/s) at r40–r100, while running stays below the 1024 cap, deferred (waiting for KV) stays at 0–7, and KV usage ≤ 0.75. The `decode-seqs-1024` description assumes that PP micro-batches keep each batch inside the graph sizes. That is wrong here: vLLM keeps one batch in flight under PP + async scheduling (e0003). Batches > 512 run eager. Because TTFT includes 7–13+ decode steps of admission, slow steps also inflate TTFT. That explains r30 (remainder 2.27 s mean) and the 8.3 s at e0007 c1024. At r80–r100, the prefill role also queues (2.5 s mean at r100), because back-pressure comes back from decode.

**Profile.**
- r5 window: decode ranks are 97–98% busy, but 55–75% of that is NCCL spin (`Broadcast_RING_LL` on ranks 0–2, `SendRecv` on rank 3). Each stage waits for the others: the serial pipeline (L).
- r100 window: `fused_moe_kernel` is 20–43% of kernel time, and rank 3 is still the heaviest stage. The single idle gaps on ranks 1–3 (157 / 363 / 557 ms) grow with the rank, while busy time stays the same (129–138 ms). That pattern comes from profiler start skew between ranks, not from pipeline gaps.
- Prefill windows are 22–29% busy (Triton `fused_moe_kernel` 38–46%).

**Frontier.** On the poisson-decode workload, r5–r20 are the first in-target PP4-decode points, 2–3.5x over the older EP8-decode Poisson run. On /random/1024/512 they extend the same curve as the closed-loop e0005 points. The top in-target point at about 40 user tok/s stays about 1.1–1.17k tok/s/GPU.

### Verdict
Moved the poisson-decode frontier: r5–r20 are inside the targets, up to 1.09k tok/s/GPU at 40 user tok/s, with P99 ITL ≤ 31 ms and mean TTFT ≤ 503 ms. Smooth arrivals removed e0007's ITL tail, so that tail was a wave artifact. The TTFT remainder grows in proportion to the load up to r20, and it is admission measured in decode steps, not transfer bandwidth. r30 and above fail because decode running passes the 512 CUDA-graph cap: throughput falls from 13.8k to 8–10k tok/s. Within the targets, the decode step stays at its serial-PP4 bytes floor.

### Next
1. **Loop (2 nodes):** the same scenario on `benchmarks/poisson-mixed.tsv` (8k ±75% in / 256 out, 0.5–3 req/s). It splits the TTFT remainder into a part that scales with bytes (each request moves about 3.5x more KV) and a part that scales with decode steps (light decode load, about 13 ms steps). It also places this layout on the 8k-prompt general frontier.
2. **Wait for e0009** (EP4 decode, Poisson). Its 4 DP engines each capture graphs up to 512 (2048 graphed sequences in total), so it should not hit the eager cliff at r30. Compare TPOT and running at r20–r40.
3. **Config layer (person):** a decode-role layer with `max_cudagraph_capture_size` 1024 (or `max-num-seqs` 512 with budget 512), to use with `decode-seqs-1024` on PP decode. Measured gap: about 120 ms against about 62 ms fit at about 980 running. Expected: a stable throughput of about 13.6–15k tok/s (26–29 req/s) instead of collapsing to 8–10k. This would put r25–r30 near the targets at about 1.6–1.7k tok/s/GPU and 27–30 user tok/s, if admission keeps TTFT < 1 s. Also fix the `decode-seqs-1024` description.
4. **Harness (person):** compute the achieved Poisson rate over the arrival window, not including the drain. Add the PD TTFT split (proxy times, Mooncake transfer per request, decode scheduling steps until the first token). The remainder is 7–13 decode steps at r5–r20, and the metrics cannot yet say where those steps go.
5. **Layout (person, later):** an uneven decode PP layer split (`VLLM_PP_LAYER_PARTITION`, for example 11,11,11,9) for the rank-3 critical stage, as e0007 proposed.
