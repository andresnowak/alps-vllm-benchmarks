
[2026-12-02T04:29] **Analysis by the loop (opus-5.5, medium effort; experiment e0007)**

## e0007: Chonk FP8 PD, PP4 prefill (1 node) + PP4 decode (1 node, 1024 sequences), pareto-decode-c1024 (1024 in / 512 out, 1–1024 in flight), profiled

**Question.** Does the serial PP4 decode role keep gaining above 256 in flight when its cap is 1024 (decode-seqs-1024)? Does mean TTFT or P99 ITL bind first? This is also the matched PP4 control for e0006 (EP4 decode, same suite). Target: general, frontier /random/1024/512. Parent: e0005 (20261202T022023Z-5507970). The change is decode-seqs-1024 plus the c1024 suite (c512 and c1024 added).

### Looked at
- `results/20261202T032728Z-5508718-.../summary.tsv`, `raw/decode-c{256,512,1024}/repetition-1.json` (median/P99 TTFT and ITL)
- `scripts/benchmark.py` `server_summary` (queue and prefill come from the prefill role, running and KV from the decode role)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5508718/scenario/vllm-{decode,prefill}-node0.yaml` (decode: max-num-seqs 1024, budget 1024, Triton MoE; prefill: 256 seqs, 8192-token steps)
- `serve-decode-node0.log`: KV cache 5,047,296 tokens; CUDA graphs with `max_cudagraph_capture_size` 512 (51 piecewise sizes, 2 FULL sizes); running/waiting snapshots at c1024
- `serve-prefill-node0.log`: prompt throughput and waiting snapshots at c512/c1024
- Trace summary of the torch windows (decode-c1, decode-c1024) in `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5508718/{decode,prefill}-node0`
- Parent notes e0005 (floors, TTFT split), e0002, e0004; layers `decode-seqs-1024`, `disaggregated-pd-ep4-decode-ep4`, `disaggregated-pd-ep16-ht-dbo-decode-tp1-pp4`; suites `pareto-decode-c1024.tsv`, `poisson-decode.tsv`

### Analysis

**Validity (Q).** All 10 points are `ok`. There are 0 failed requests and 0 preemptions. Prompts are 10x concurrency from c16 to c512, and 10x at c1024. Lengths vary by ±20%. The prefix cache is off, and prompts are random tokens with `ignore_eos`. Each point ran one pass (spread assumed about 5%). Max KV usage is 0.31 at c512 and 0.60 at c1024, so KV does not limit (the hybrid state blocks count, so usage is higher than tokens alone suggest). One caveat: the c1024 point runs in strong closed-loop waves. Decode running swings between about 400 and 1000 with a period of about 50 s, and the prefill role sees bursts of 152–634 waiting at the wave edges. So the c512/c1024 TTFT tails are partly a closed-loop artifact (benchmark pitfall: waves).

**Repeat below 256.** c1–c256 repeat e0005 within noise: c256 1163.9 vs 1167.6 tok/s/GPU (−0.3%), TPOT 24.9 vs 24.8 ms; c128 −1%; c64 −1.7%. The larger decode cap and budget change nothing below 256, as expected.

**Floors (decode role).** I use the same assumptions as e0005, from config.json and the safetensors headers. The model has 42 layers (31 KDA, 11 full attention with 7 KV heads × 128, 39 KB BF16 KV per token) and 39 MoE layers with 256 experts of about 10.3 MB FP8 each, top-8, plus 1 shared expert. About 8 GB of BF16 weights are always read, including the 1.43 GB lm_head. KDA state traffic is about 57 MB per sequence per step. KV is about 50 MB per sequence at a mean context of 1.3k tokens, so about 0.107 GB per sequence per step. HBM is 4 TB/s. Expert bytes range from random-token routing (116 of 256 experts at 256 tokens) to all experts (103 GB). Serial floor = total bytes / 4 TB/s, for one batch through 4 stages.

| Point | Running | Bytes per step | Serial floor | TPOT (median ITL) | Ratio |
|---|---|---|---|---|---|
| c256 | 224 | 8 + 47–103 + 24 GB | 20–34 ms | 24.9 (25.1) ms | 0.73–1.25x |
| c512 | 440 | 8 + 47–103 + 47 GB | 25.5–39.5 ms | 33.9 (35.0) ms | 0.86–1.33x |
| c1024 | 751 | 8 + 47–103 + 80 GB | 34–48 ms | 49.9 (65.6) ms | 1.04–1.47x |

The decode step stays at its serial bytes floor up to about 450 running. The marginal cost is 0.042 ms per sequence from c256 to c512 and 0.051 from c512 to c1024, against a floor of 0.027. A fit gives TPOT ≈ 11.5 + 0.051 × running (ms), so the decode role alone tends toward about 19.6k tok/s (about 38 req/s). At c1024 there is some extra cost: batches of 750–1000 are above the largest CUDA graph (512), so they run without graphs, and waves add to it. With all 4 GPUs busy, the floor is about 4x lower (6.4–9.9 ms at c512). Real micro-batching re-reads experts per micro-batch, so its gain at about 440 running is only about 1.3–1.5x.

**Prefill floor and load.** About 7B active parameters per prompt token give about 14 GFLOP per token. At the measured burst peak of 81k prompt tok/s (05:08:24, 634 waiting drained in about 10 s), that is about 0.28 PFLOP/s per GPU-node, or 7% of the FP8 peak per GPU. At c512 the average load is only 26–27k tok/s, about 1/3 of that peak. **The prefill node is not the throughput limit. It only queues bursts.**

**Points above 256 (outside the targets).**

| Point | user tok/s | tok/s/GPU (8) | median / P99 ITL | mean / median / P99 TTFT | req/s |
|---|---|---|---|---|---|
| c512 | 29.5 | 1676 | 35.0 / 94.8 ms | 1603 / 1233 / 7571 ms | 26.2 |
| c1024 | 20.0 | 1827 | 65.6 / 286 ms | 10.05 / 9.8 / 21.2 s | 28.6 |

Against the hypothesis: c512 TPOT was 33.9 ms (predicted 31–36), and throughput was 1.68k tok/s/GPU at 29.5 user tok/s (predicted about 1.5k at 28–32). c1024 TPOT was 49.9 ms (predicted 50–60). These were all confirmed. But c512 fails **two** targets: mean TTFT is 1.6 s, and P99 ITL is 95 ms, 2.7x its median. The predicted P99 ITL < 50 ms is rejected. The stated risk (the TTFT path binds) came true.

**Frontier.** The verdict is "first run of this workload" only because the suite hash is new. On /random/1024/512, c1–c256 equal e0005, and c512/c1024 are excluded. **The frontier does not move.** The top in-target point stays at c256: 1.16–1.17k tok/s/GPU at 40 user tok/s.

**TTFT split** (TTFT − prefill-role queue − prefill = transfer + decode admission + proxy + first step):

| | c128 | c256 | c512 | c1024 |
|---|---|---|---|---|
| queue ms | 38 | 96 (P99 1.9 s) | 241 (P99 4.5 s) | 1402 (P99 9.3 s) |
| prefill ms | 197 | 255 | 306 | 377 |
| remainder ms | 319 | 455 | 1057 | 8272 |

The remainder after prefill dominates and grows faster than the load: 37 ms at c1 (e0005), 455 ms at c256, 1.06 s at c512, 8.3 s at c1024. Request throughput levels off at 26 → 29 req/s while concurrency doubles. At c1024, 27% of the 1024 slots are held in the TTFT path, not in decode (751 running), so the decode role never fills up. On the decode role, waiting/deferred stay at 0–9. So the time is spent before the decode engine sees the request, or in the KV pull: proxy, decode API server, Mooncake transfer. The current metrics cannot separate these. The KV bytes do not explain it: about 70 MB per request is about 1.8 GB/s at 26 req/s, against 4 × 25 GB/s of NIC bandwidth.

**ITL P99 at c512.** The decode role never prefills, and at c512 running (≤ 512) stays inside the CUDA graph sizes. So the 95 ms P99 against a 35 ms median is not a prefill chunk or an eager step. The most likely cause is wave admission: hundreds of requests whose KV arrives together get scheduled and pulled on the engine process, or the single decode API server / proxy stalls while streaming about 13k tok/s. Nothing measured yet tells these apart (no ITL time series against arrivals).

**Profile (decode-c1024 window, likely at about 500–600 running in the wave).** Per step, ranks 0–2 do about 14 ms of compute, plus 57–58% of their kernel time in the sampled-token `Broadcast_RING_LL` / `SendRecv`. Rank 3 (last ~10 layers + lm_head + sampling) does about 25 ms of compute per step and spends only 16.6% in NCCL. `fused_moe_kernel` is 39% (about 12 ms against a 6.4 ms floor for its 25.7 GB of experts). The ~4 steps in the 131 ms window (about 2,300–2,900 kernels per step) give about 33 ms per step, less than the sum of stage compute (about 67 ms). So at high load the stages overlap partly, and **rank 3 is the critical stage**. It is about 2.3x its own bytes floor (about 44 GB → 11 ms). This supports e0005's suggestion of an uneven PP layer split. The prefill windows are 74–98% busy, with Triton `fused_moe_kernel` at 24–39% and 5–24% `SendRecv` stage waits.

**Bottleneck now.** Within the targets, the TTFT path binds above 256 in flight (class O). The time after prefill (1.06 s at c512) is larger than queue + prefill (0.55 s), while the prefill node is used only about 1/3 on average and the decode engine has no queue. A P99 ITL spike at wave admission comes on top. Underneath, the decode step stays at its serial-PP bytes floor (L), and rank 3 is the critical stage. The decode role alone could reach about 1.7k tok/s/GPU at 30 user tok/s if TTFT and the tail were fixed.

### Verdict
The decode-step part of the hypothesis is confirmed (c512 TPOT 33.9 ms, 1.68k tok/s/GPU at 29.5 user tok/s), but the run does not move the frontier. c512 misses mean TTFT (1.6 s) and P99 ITL (95 ms), and c1024 misses everything. c1–c256 repeat e0005 within 2%. Above 256 in flight, the PD TTFT path (remainder 1.06 s → 8.3 s, class O) binds before the decode step does.

### Next
1. **Loop (2 nodes):** the same scenario on `benchmarks/poisson-decode.tsv` (suite change only). Poisson arrivals remove the closed-loop waves. If the TTFT remainder and the P99 ITL spike are wave artifacts, r20 (about 250 running, TPOT about 24 ms) should be inside the targets at about 1.28k tok/s/GPU and 41 user tok/s, which would move the frontier past c256 by about 10%. If the remainder still grows with the rate under smooth arrivals, the transfer/admission path (O) is confirmed as real, and the work is item 3.
2. **Wait for e0006** (EP4 decode, same suite) and compare at c512/c1024. Both layouts share the same prefill and the same TTFT path, so compare TPOT and running at matched points, not only the frontier.
3. **Harness (person):** add the PD TTFT split. Record proxy-side times for prefill response, decode request sent, and first decode token, plus the Mooncake transfer time per request. This splits the 1.06 s remainder at c512 into proxy, transfer and admission. It is the measurement missing for class O since e0002.
4. **Config layers for a person:** (a) a decode-role `VLLM_PP_LAYER_PARTITION` (for example 11,11,11,9) to move layers off rank 3, which has about 25 ms of compute per step against about 14 ms on ranks 0–2; (b) add `max-cudagraph-capture-size: 1024` (or capture sizes up to 1024) to `decode-seqs-1024`, because steps of 750–1000 sequences run without graphs at c1024; (c) more API-server processes on the decode role if item 3 shows the frontend is the delay.
