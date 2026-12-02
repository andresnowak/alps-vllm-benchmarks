
[2026-12-02T01:52] **Analysis by the loop (opus-5.5, medium effort; experiment e0002)**

## e0002: Chonk FP8 PD, PP4 prefill (1 node) + PP4 decode (1 node), standard suite, profiled

**Question.** In e0001 (single node TP1 x PP4), P99 ITL of 98–129 ms removed conc-c4..c64 from the frontier (class E). If the decode role never prefills, do these points meet the targets and enter the /random/1024/128 frontier at 8 GPUs? Target: general (benchmarks/standard.tsv). Parent: 20261201T232208Z-5507083.

### Looked at
- `results/20261202T010505Z-5507790-.../summary.tsv` and `raw/*/repetition-1.json` (ITL and TTFT percentiles, failed counts)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5507790/scenario/vllm-{prefill,decode}-node0.yaml` (prefill: 8192-token steps; decode: 256-token steps, 256 seqs; both PP4, Triton MoE, async scheduling, Mooncake over CXI)
- `.../logs/run-5507790/serve-decode-node0.log` (KV cache 5,095,424 tokens, 155x at 32k)
- Trace summary of the torch windows (conc-c1, conc-c64) in `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5507790` (decode-node0, prefill-node0)
- Parent notes `notes/20261201T232208Z-5507083-.../NOTES.md` (floors, structure), e0003 results `results/20261202T010514Z-5507791-.../summary.tsv` (single-node pareto-decode, for comparison)
- `scripts/frontier.py` (targets: mean TTFT < 1 s, mean TPOT < 50 ms, P99 ITL < 50 ms)
- `config/scenarios/disaggregated-pd-pp4-decode-ep4.json`

### Analysis

**Validity (Q).** All points `ok`, 0 failed requests. Prompts are 2–10x concurrency (10x at conc points), lengths ±20%, prefix cache off. Random tokens with `ignore_eos`, so expert routing is more concentrated than on real text. Single pass for conc points; decode points 3 passes (stddev ≤ 1.6%).

**Floors.** Assumptions are the same as in e0001 (from config.json and the safetensors index): 42 layers (31 KDA + 11 full attention, 7 KV heads), 39 MoE layers with 256 experts of about 10.3 MB FP8 each (top-8, 1 shared), about 8 GB of always-read BF16 weights per token pass (incl. 1.4 GB lm_head), KDA state about 28 MB per sequence (read and written per step), full-attention KV 39 KB per token (BF16). HBM 4 TB/s. Serial PP4 with one batch in flight means the step reads all bytes one stage after another, so the floor is total bytes / 4 TB/s, not a quarter of it.

| Point (decode role) | Bytes per step | Serial floor | Measured | Ratio |
|---|---|---|---|---|
| conc-c1 | 8 + 3.2 GB (8 experts x 39) | 2.8 ms | TPOT 7.8 ms (e0001: 9.0) | 2.8x |
| decode-128, 8 in flight (7.3 running) | 8 + 18–23 GB | 6.5–7.7 ms | TPOT 11.4 ms (e0001: 12.1) | 1.5–1.75x |
| conc-c64 (45.8 running) | 8 + 40–79 GB experts (random vs uniform; 197 of 256 at uniform) + 2.6 GB KDA | 12.5–22 ms | TPOT 16.7 ms, median ITL 16.9 ms | 0.75–1.3x |

So the decode role at c64 runs **at the serial-PP floor**. The floor with all 4 GPUs working on every step (micro-batches or a DP/EP layout) is about 4x lower, about 3–5.5 ms. This gap is class L, and it is now the main limit of the decode role.

Prefill role: an 8192-token step is about 131 TFLOP; with 4 pipelined stages at a blended ~1 PFLOP/s per GPU the floor is about 33 ms per step (about 250k tok/s per node). prefill-16k reaches 75k total tok/s, about 30% of that.

**Frontier.** Moved. conc-c4, c16, c32 and c64 are new on /random/1024/128 (8 GPUs). Before, only conc-c1 of e0001 was inside the targets:

| Point | user tok/s | tok/s/GPU | median / P99 ITL | mean / P99 TTFT |
|---|---|---|---|---|
| conc-c1 | 128.8 | 14.2 | 7.8 / 7.9 ms | 138 / 149 ms |
| conc-c4 | 107.6 | 46.5 | 8.9 / 10.9 ms | 191 / 315 ms |
| conc-c16 | 75.4 | 124.0 | 13.6 / 15.5 ms | 310 / 594 ms |
| conc-c32 | 66.2 | 209.0 | 15.3 / 17.3 ms | 442 / 932 ms |
| conc-c64 | 60.0 | 354.1 | 16.9 / 19.4 ms | 675 / 1300 ms |

The hypothesis predicted P99 ITL 15–45 ms and 300–360 tok/s/GPU at 40–50 user tok/s for c64. The result is better on per-user speed (60 user tok/s at 354 tok/s/GPU). P99 ITL fell 5–7x (98–129 ms -> 11–19 ms). Decode-only points lose about 45% per GPU against 5504917 (8 vs 4 GPUs), as expected, but are still on their frontiers at a higher per-user speed (decode-128: 87.9 vs 75.3 user tok/s). prefill-16k (mean TTFT 1488 ms) is out of targets.

**TTFT split.** No admission limit binds on the decode role: running < 256, KV usage ≤ 3.6% of 5.1 M tokens, no preemptions, queue small (mean 0–14 ms). TTFT minus `server_mean_prefill_ms` grows with load: 35 / 89 / 165 / 250 / 388 ms at c1..c64. Prefill time also grows (103 -> 287 ms) because the 8192-token budget packs several prompts into each serial-PP prefill step (3598 mean step tokens at c64). The KV payload is small (about 40 MB attention KV + about 28 MB KDA state per 1k-token request, about 1.5 GB/s at 22 req/s against 4 x 25 GB/s NICs), so bandwidth does not explain the 388 ms. It is probably scheduling: the decode role admits a request only after the transfer completes, at step boundaries. This is a class O candidate. It does not fail the mean TTFT target yet, but P99 TTFT is 1.3 s at c64 and will bind first at higher load. I could not tell from summary.tsv alone which role reports the server prefill time.

**Profile.**
- Decode role: on ranks 0–2, 58–78% of kernel time is `ncclDevKernel_Broadcast_RING_LL`. This is the sampled-token broadcast from the last stage. The ranks spin in it while the later stages compute, which is the serial-PP signal (L), the same as in e0001. Rank 3 (last 10 layers, lm_head, sampling) has the most real compute: at c64, `fused_moe_kernel` 38%, GEMMs 30%, NCCL only 11%. `fused_moe_kernel` is the largest compute kernel, but the step is at its serial-bytes floor, so the kernel is not the limit. The idle gaps in later ranks (156–549 ms) come from profiler windows that stop at staggered times.
- Prefill role: at c1 it is idle 98% of the time. At c64 it is 96–98% busy, of which about 20–29% is `SendRecv` (stage waits) and about 25–29% MoE. So at c64 the prefill node is about 70% loaded on this shape. For 1024/128, P:D 1:1 is near balance at about c64–c100. Above that, TTFT will grow from prefill queueing.

**Bottleneck now.** The class E tail is fixed. The decode role is at its serial-PP floor (class L): 3 of 4 decode GPUs spin in NCCL most of the step. Below that, TTFT overhead grows with load (class O candidate), and it will bind before ITL does (P99 ITL 19 ms against a 50 ms target).

### Verdict
The hypothesis is confirmed and the frontier moved. PD removes prefill from the decode steps. P99 ITL drops from 98–129 ms to 11–19 ms. conc-c4..c64 enter the /random/1024/128 frontier, up to 354 tok/s/GPU at 60 user tok/s (8 GPUs). The decode role now runs at the serial PP4 floor (L). Per-GPU throughput is capped because 3 of 4 decode GPUs wait in the token broadcast, and half the GPUs are prefill.

### Next
1. **Parallel decode layout, same prefill:** `disaggregated-pd-pp4-decode-ep4+mooncake-max-wr-2048` on standard.tsv (2 nodes). It changes only the decode role, from serial PP4 to DP4 x EP4 with DeepGEMM. All 4 GPUs then work on every step. This attacks L directly, and its floor is about 4x lower. Without prefill, DP ranks no longer stall on each other's prefills, which is the reason EP4 lost to PP4 on one node in e0001.
2. **Same layout, decode Pareto:** `disaggregated-pd-pp4-decode-pp4+mooncake-max-wr-2048` on `benchmarks/pareto-decode.tsv` (2 nodes). It changes only the suite. It finds how far the prefill-free PP4 decode role goes (up to 256 in flight) before ITL reaches 50 ms or TTFT reaches 1 s. It compares directly with e0003 (single-node, same suite), where the prefill steps raise TPOT to 26 ms at c64 and 51 ms at c256.
3. For a person, later: a PP micro-batching change in the V1 scheduler (split the running set into `pp_size` batches) or an uneven layer split (rank 3 carries the most compute). This needs the `tried` list first, and item 1 is the first layout step on that list. Also add a TTFT split for PD (proxy-side KV-transfer time) to confirm or reject class O.
