
[2026-12-02T01:55] **Analysis by the loop (opus-5.5, medium effort; experiment e0003)**

## e0003: Chonk FP8 TP1 x PP4 on one node, decode Pareto (1–256 in flight)

**Question.** This run changes only the suite against e0001, from standard.tsv to pareto-decode.tsv (1024 tokens in, 512 out, ±20%, 1–256 in flight). It measures the step time against the floor at each batch, the batch at which ITL reaches 50 ms, and the per-GPU ceiling of the serial pipeline. Target: general. Parent: 20261201T232208Z-5507083 (e0001).

### Looked at
- `results/20261202T010514Z-5507791-cuda-chonk-fp8-tp1-pp4-min-nodes-1-seqs-256-moe-triton/summary.tsv` and `raw/decode-c*/repetition-1.json` (median, P90 and P99 ITL; failed counts)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5507791/scenario/vllm-single-node0.yaml`: 2048-token steps, 256 seqs, async scheduling, Triton MoE, BF16 KV, chunked prefill mixed with decode
- `.../logs/run-5507791/serve-single-node0.log`: KV cache 5,043,712 tokens; stage loads 20.2 / 28.7 / 28.7 / 27.4 GiB
- Trace summary of the torch windows (decode-c1, decode-c256) under `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5507791`
- Parent notes `notes/20261201T232208Z-5507083-.../NOTES.md` (structure, floors) and e0002 notes `notes/20261202T010505Z-5507790-.../NOTES.md` (PD PP4 decode role)
- For context: Poisson PD runs `results/20261130T075519Z-5492997-...pd-pp4-decode-pp4...` and `results/20261130T065246Z-5492526-...pd-pp4-decode-ep4...` (poisson-decode.tsv)

### Analysis

**Validity (Q).** All 8 points are `ok`, with 0 failed requests. There are 10x prompts at c≥16 (16x at c8, 128x at c1). Lengths are spread ±20%, and the prefix cache is off. Each point has one pass, so the spread is unknown, and about 5% is assumed. Prompts are random tokens with `ignore_eos`. Expert routing is therefore more concentrated than on real text: the routing profile shows 116 of 256 experts at 256 tokens per step, against 240 on English text. At c256, P99 TTFT (4.4 s) and P99 queue (4.1 s, max 190 waiting) show closed-loop waves (a known suite pitfall). Mean TTFT is still 434 ms.

**Floors.** The assumptions are the same as in e0001:
- 42 layers: 31 KDA and 11 full attention (7 KV heads x 128).
- 39 MoE layers, each with 256 experts (top-8, 1 shared expert). One FP8 expert is about 10.3 MB, so one expert across all layers is about 0.40 GB.
- About 8 GB of BF16 weights is read on every pass (including the 1.4 GB lm_head).
- KDA state is about 28 MB per sequence, read and written (about 56 MB of traffic per step).
- Full-attention KV is 39 KB per token in BF16. At about 1.3k tokens of context this is about 50 MB per sequence.
- HBM bandwidth is 4 TB/s.
- With one batch in flight, the serial PP4 floor is total bytes / 4 TB/s.
- Experts touched per step are given as two values. "Random" is my interpolation toward the measured 116 at 256 tokens. "Uniform" is E(1-(1-k/E)^T).

| Point | running | median ITL | P99 ITL | mean TPOT | tok/s/GPU | user tok/s | serial floor (random–uniform) | median / floor |
|---|---|---|---|---|---|---|---|---|
| c1 | 1.0 | 9.0 | 9.1 | 9.0 | 27.2 | 111 | 2.8 ms | 3.2x |
| c4 | 3.9 | 10.0 | 11.7 | 10.5 | 93.1 | 95 | 4.4–5.1 ms | 2.0–2.3x |
| c8 | 7.5 | 11.7 | 97.6 | 12.8 | 151 | 78 | 5.6–7.7 ms | 1.5–2.1x |
| c16 | 14.7 | 14.6 | 99.3 | 16.4 | 234 | 61 | 9.4–12.5 ms | 1.2–1.6x |
| c32 | 29.7 | 16.4 | 100.4 | 20.7 | 371 | 48 | 11.8–18.6 ms | 0.9–1.4x |
| c64 | 60 | 18.2 | 101.8 | 26.1 | 589 | 38 | 14–26 ms | 0.7–1.3x |
| c128 | 120.5 | 21.0 | 121.9 | 35.6 | 865 | 28 | 17–31 ms | 0.7–1.3x |
| c256 | 243 | 26.6 | 136.0 | 51.1 | 1208 | 20 | 20–34 ms | 0.8–1.3x |

- From c16 upward, the median decode step is **at the serial-PP bytes floor**. At c≥32 it is below the uniform-routing floor, which confirms that random tokens touch fewer experts.
- Step time grows sub-linearly with batch, as predicted: 9.0 → 26.6 ms for 1 → 243 sequences. At c256 it is about 20 ms of expert weights plus about 25 ms of per-sequence state and KV.
- Without prefill stalls, c256 would give about 243 / 26.6 ms = 9.1k tok/s, about 2.3k tok/s per GPU.
- The floor when all 4 GPUs work on every step is 4x lower: about 5–8.5 ms at c256. The serial layout leaves a gap of 3–5x (class L).
- At c1, the gap is 3.2x from small-kernel latency: about 2.3–2.9k kernels per rank per window. Batch 1 cannot use the idle stages.

**Frontier (/random/1024/512, first run of this suite version).** Only decode-c1 (111 user tok/s, 27.2 tok/s/GPU) and decode-c4 (95.3, 93.1) meet the targets. Points c8 to c256 fail the P99 ITL target (98–136 ms), even where mean TPOT is 13–36 ms. c256 also fails mean TPOT (51.1 ms).

**TTFT split.** Mean TTFT is 110–434 ms. Server prefill is 101–132 ms. Queue time is small up to c128 (mean ≤ 80 ms). No admission limit binds:
- running < 256
- KV usage ≤ 15.6% of 5.04 M tokens
- 0 preemptions

At c256 the 2048-token budget, shared with about 243 decode tokens, leaves about 1.8k prefill tokens per step. With wave arrivals this gives the P99 queue of 4 s. It is not binding on the mean.

**ITL mean vs P99: class E.** The P99 ITL of about 100 ms is the same at every point from c8 upward. It is one serial-PP4 step that carries a 1–2k-token prefill chunk, which reads all 256 experts in 4 stages one after another. A point fails the P99 target as soon as more than 1% of steps carry a chunk. With 512 output tokens per request, that happens at about 5 or more in flight. This is why c4 passes (0.8% of steps) and c8 fails (about 1.5%).

The prefill stall share of mean TPOT grows with load: 9% at c8, 30% at c64, 48% at c256 (mean TPOT 51.1 vs median 26.6 ms). On this single-node layout, class E alone caps the frontier at c4, and class E halves per-GPU throughput at c256.

**Profile.**
- **decode-c1:** ranks 0–2 are 77–80% NCCL (`Broadcast_RING_LL` sampled-token broadcast and `SendRecv`), and rank 3 is 67% `SendRecv`. Each stage waits for the others: serial PP.
- **decode-c256:** real compute per rank over the window (busy minus NCCL) is about 316 / 352 / 360 / 530 ms. The active spans are about 700–860 ms.
  - The summed compute (about 1.56 s) is about 2x the span. So at c256 the stages partly overlap, unlike c64 in e0001 (sum ≈ span). My interpretation: waiting prefills form a second batch in the batch queue while the decode batch is in flight. The windows start at staggered times, so this is an estimate.
  - Rank 3 (last 10 layers, lm_head, logits, sampling) has about 1.5x the compute of the other ranks. As soon as the pipeline overlaps, rank 3 becomes the limiting stage. This is a hint for an uneven layer split.
  - `fused_moe_kernel` is the largest compute kernel (40% on rank 3). The step is at its serial-bytes floor, so the kernel is not the limit.

**Consistency with PD.** e0002's prefill-free PP4 decode role at c64 (TPOT 16.7 ms, 46 running) matches this run's median ITL at c64 (18.2 ms). So the decode step is the same, and the only difference is the prefill tail. In the older Poisson PD runs, PP4 decode saturates near 12.4k out tok/s on 8 GPUs (about 1.1k/GPU at TPOT 25 ms, r20). EP4 decode reaches 16.4k at TPOT 34 ms (r40). That supports e0004.

### Verdict
This is the first run of this suite version, and it sets the /random/1024/512 frontier at two points: c1 (111 user tok/s, 27 tok/s/GPU) and c4 (95 user tok/s, 93 tok/s/GPU). The hypothesis is confirmed. Decode throughput grows sub-linearly: the median step goes from 9.0 to 26.6 ms between 1 and 243 sequences, and is at 0.7–1.6x the serial bytes floor from c16 upward. Above c4, chunked-prefill steps of about 100 ms (class E) push P99 ITL to 98–136 ms, and at c256 they double mean TPOT. Below class E is class L: the serial pipeline is 3–5x above the 4-GPU-parallel floor.

### Next
- The two experiments already queued are the ones this run calls for:
  - **e0005** (PD PP4 + PP4 decode on pareto-decode) removes class E on this suite. It should keep P99 ITL ≈ median (about 20–30 ms) up to c256 at about 1.1–1.2k tok/s/GPU on 8 GPUs.
  - **e0004** (PD with an EP4 decode role) attacks class L.
- I do not propose new runs until they report. Once both have run, the next step is their cross: `disaggregated-pd-pp4-decode-ep4+mooncake-max-wr-2048` on pareto-decode.
- If the PP4 decode role stays on the frontier, a person can work on PP micro-batching in the V1 scheduler, or on an uneven layer split that unloads rank 3. The data from this run for that brief: serial step 26.6 ms at 243 sequences against a 4-GPU floor of about 5–8.5 ms. The `tried` list needs e0004 first.
- Not runnable today: a single-mode small step-budget layer, the first class-E change for non-PD layouts.
