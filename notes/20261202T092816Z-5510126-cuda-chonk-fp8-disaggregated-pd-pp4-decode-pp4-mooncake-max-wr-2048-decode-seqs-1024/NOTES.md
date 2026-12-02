
[2026-12-02T09:53] **Analysis by the loop (opus-5.5, medium effort; experiment e0010)**

## e0010: Chonk FP8 PD, PP4 prefill (1 node) + PP4 decode (1 node, 1024 seqs), poisson-mixed (8k ±75% in / 256 out, 0.5–3 req/s), profiled at r0.5 and r3

**Question.** Is the PD TTFT remainder after prefill set by admission (decode steps) or by transfer bytes? Each request now moves about 3.8x more bytes than on poisson-decode. Target: general. This suite is not a judging suite, so this run is a **diagnostic**. Parent: e0008 (20261202T043215Z-5508847). The only change is the suite.

### Looked at
- `results/20261202T092816Z-5510126-.../summary.tsv` and `raw/poisson-in8k-var-r*/repetition-1.json` (median/P99 ITL, median TTFT, duration, completed, failed)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5510126/serve-decode-node0.log`: KV cache 5,047,296 tokens; PP split `[10,11,11,10]`
- Trace summary of the torch windows (r0.5, r3) in `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5510126/{decode,prefill}-node0`
- Model `config.json` (chonk-fp8-all-mlps): 42 layers (11 full attention, 31 KDA), 3 dense then 39 MoE layers, 256 experts top-8, latent 1792 x 1920, vocab 200064, untied lm_head, **no MTP layers** (`num_nextn_predict_layers: null`)
- Parent notes e0008 and e0001; layers `disaggregated-pd-pp4-decode-pp4`, `decode-seqs-1024`, `decode-cudagraph-1024`, `disaggregated-pd-decode-tp4(-pp2)`, `speculative-mtp`, `disaggregated-pd-prefill-no-async`
- vLLM source (`~/open_source/vllm`, a local checkout, not the image build): `config/vllm.py` `max_concurrent_batches` (PP4 gives 4 batch-queue slots on the V1 runner, with or without async scheduling); `config/scheduler.py` (`max_num_batched_tokens >= max_num_seqs` is required, so you cannot micro-batch the running set with a setting); `distributed/utils.py` (`VLLM_PP_LAYER_PARTITION`; the default puts the 2 extra layers on stages 1 and 2)

### Analysis

**Validity (Q).** 0 failed requests, 0 preemptions. Achieved rate is 0.49–2.85 req/s, against 0.5–3 offered. The gap is the drain after 60 s of arrivals, with no backlog (r3: 63 s duration). Prompts are random tokens (2k–14k), `ignore_eos`, prefix cache off, one pass per point. Each point has only 100–180 requests, so P99 values are weak.

**Floors.** Byte counts come from config.json and the header-derived numbers in e0005/e0007/e0008. I did not read the headers again.
- KV is 39.4 KB/token (BF16, 11 layers x 7 KV heads x 128). KDA state is about 57 MB/seq (fp32 28x128x128 x 31 layers, assumed).
- Per request, the transfer is 8.3k x 39.4 KB = 330 MB of KV + 57 MB of state, about 385 MB. On poisson-decode it was about 97 MB.
- Wire floor: each PP stage sends its own quarter over its own NIC (25 GB/s), so about 4 ms per request.
- **Decode** at r0.5 (1.6 running): about 16 experts touched x 39 layers x 10.3 MB = 6.4 GB, plus about 8 GB always read. That gives a serial-PP4 floor of about 3.6 ms, against a measured TPOT of 8.5 ms (2.3x). At r3 (8.9 running): about 63 experts → 25 GB + 8 GB, so about 8 ms serial against 12.5 ms.
- **Prefill**: about 14 GFLOP/token plus attention, about 120 TFLOP for an 8.3k prompt. On one GPU at a time (serial PP4), that is 61 ms at FP8 peak, or about 150–200 ms at a realistic 30–40% of mixed BF16/FP8. Measured: 307 ms at r0.5.

**Results (all points are inside the targets: mean TTFT < 2 s, P99 ITL < 50 ms).**

| Point | user tok/s | tok/s/GPU (8) | median / P99 ITL | mean / P99 TTFT | prefill | remainder after prefill | remainder in decode steps | running |
|---|---|---|---|---|---|---|---|---|
| r0.5 | 118 | 15.8 | 8.1 / 11.3 | 475 / 912 ms | 307 ms | 167 ms | 20 | 1.6 |
| r1.0 | 109 | 31.1 | 9.1 / 14.3 | 540 / 1015 ms | 317 ms | 222 ms | 24 | 2.7 |
| r1.5 | 97 | 45.9 | 10.7 / 14.9 | 566 / 1041 ms | 325 ms | 239 ms | 23 | 3.8 |
| r2.0 | 94 | 61.6 | 10.3 / 15.9 | 608 / 1211 ms | 340 ms | 264 ms | 25 | 5.1 |
| r2.5 | 85 | 76.8 | 11.2 / 19.5 | 670 / 1267 ms | 356 ms | 310 ms | 26 | 7.4 |
| r3.0 | 80 | 91.2 | 11.7 / 20.1 | 740 / 1368 ms | 375 ms | 356 ms | 28 | 8.9 |

(Remainder = mean TTFT − server queue − server prefill. The server queue is 0.7–8 ms.)

**Against the hypothesis.** Neither branch holds cleanly.
- The remainder at low load is 167 ms. That is above the 100–130 ms the admission-only branch predicted, and below the ≥ 400 ms of the "slow transport" branch.
- In decode steps it is 20–28 steps, against 7–13 on poisson-decode. So it does **not** count in decode steps.
- A two-point fit, e0008 r5 (97 MB, 114 ms) against this r0.5 (385 MB, 167 ms), gives about **95 ms fixed + ~5 GB/s effective per request**. That is about 5% of the node's NIC bandwidth, or about 15x the wire floor per request.
- The remainder also doubles from r0.5 to r3 (167 → 356 ms). Over the same range, decode running stays below 9 and the transfer load is only 0.2 → 1.1 GB/s. So something in the transfer or connector path is serial per request, or it waits on polling, in addition to the bytes. The metrics cannot split proxy, Mooncake transfer and decode admission (the harness TTFT split is still missing).
- It does not bind the targets at these rates.

**Where TTFT goes on this shape.** Prefill is 51–65% of TTFT. The serial PP4 prefill node does 25k tok/s at r3, and its profile windows are 55–75% busy. That puts its capacity near 35–45k tok/s, about 4–5 req/s of 8k prompts. The decode node meanwhile runs fewer than 9 sequences (P:D badly mismatched for this shape, class O, rate matching). The suite stops at 3 req/s, so the 20–80 user tok/s bands of /random/8192/256 have no measured point.

**Profile (decode).**
- r0.5 window: ranks 0–2 spend 74–79% of kernel time in NCCL (`Broadcast_RING_LL` sampled-token broadcast, `SendRecv`). Summed per-rank compute (9.3 + 8.6 + 10.0 + 11.9 ms) is about the 40–44 ms span, so the stages run one after another (L).
- r3 window: summed compute is 23.1 + 23.6 + 24.9 + 42.3 ms, which is about 1.9x the about 60 ms span. With Poisson arrivals, requests admitted at different times fill different batch-queue slots, so up to 2 batches overlap. In that regime the slowest stage sets the step.
- **Rank 3 is the slowest: 42 ms of compute against 23–25 ms on the others.** It holds 10 MoE layers plus the lm_head (`nvjet 512x8`, about 1.1 ms per step against a 0.36 ms floor), the sampler (`gatherTopK`) and more "other" kernels. Rank 0 holds only 7 MoE layers (3 dense layers), and ranks 1–2 hold 11.
- The same stage was critical in e0001 (163 vs 129–136 ms) and e0007.

**Profile (prefill).** `fused_moe_kernel` (Triton) is 24–32% of kernel time. Ranks 1–3 wait 30–38% in `SendRecv` for the upstream stage, which is the serial pipeline again.

**Frontier.** This is the first data on /random/8192/256/poisson (score 0 → 83 tok/s/GPU over 20–100 user tok/s, not judged). Only the 80–100 band is measured. The judged frontiers (/random/1024/512 closed loop and Poisson) do not change.

### Verdict
Diagnostic, no verdict. All six points are inside the targets: mean TTFT 0.47–0.74 s, P99 ITL ≤ 20 ms, 80–118 user tok/s, up to 91 tok/s/GPU. The TTFT remainder after prefill (167–356 ms) is neither pure admission nor bytes-limited. It looks like about 95 ms fixed + about 5 GB/s effective per request, plus growth with load that the decode load does not explain. On this shape TTFT is mostly serial PP4 prefill, and the decode node is nearly idle.

### Next
1. **Loop (2 nodes): `VLLM_PP_LAYER_PARTITION=13,10,10,9`** on e0008's scenario and poisson-decode (judged). It moves 1 MoE layer off rank 3 and 3 MoE layers onto rank 0, so the MoE layers per stage become 10 / 10 / 10 / 9 + lm_head (now 7 / 11 / 11 / 10). If Poisson phases overlap batches, it should give 5–10% lower TPOT at r10–r20.
2. **Loop (2 nodes): `async-scheduling: false` on the PP4 decode role**, same base. It tests whether the 4 batch-queue slots fill with arrival-phase micro-batches without the sampled-token broadcast spin. It is also the "async scheduling" item a later class-L kernel brief needs in `tried`.
3. Wait for e0011 (decode CUDA graphs to 1024, the 20–40 band for PP4) and e0013 (EP4 + Triton, the 40–80 bands).
4. **Person, layout:** a 1-node PP4 prefill + 1-node **TP4** decode layer (none exists; the TP4 decode layers are 8-node EP16). Its floor at r5–r20 is about 4–8 ms per step (bytes split over 4 GPUs plus about 2 ms of NVLink all-reduce), against 16–25 ms for serial PP4. That is the largest gain the floors allow for the 40–100 bands.
5. **Person, harness:** add the PD TTFT split (proxy, Mooncake transfer per request, decode steps until the first token). The fixed ~95 ms and the ~5 GB/s effective transfer rate are worth a transport look once it shows where they go. For 8k-prompt shapes, a 2-prefill : 1-decode layout would rate-match the load.
6. **Person, kernel (later, once 1–2 are in `tried`):** PP micro-batching in the V1 scheduler. `max_num_batched_tokens >= max_num_seqs` prevents splitting the running set with settings.
