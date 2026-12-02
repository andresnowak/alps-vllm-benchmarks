
[2026-12-02T10:53] **Analysis by the loop (opus-5.5, medium effort; experiment e0015)**

## Looked at

- Run record: `results/20261202T100712Z-5510663-...-decode-no-async/summary.tsv` and the parent `results/20261202T043215Z-5508847-...-decode-seqs-1024/summary.tsv` (e0008: the same scenario with async on).
- Layer: `config/scenarios/decode-no-async.json`. The server logs (`/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5510663/serve-decode-node0.log:9`) show `async_scheduling: False` on decode and `True` on prefill. The setting was applied as intended.
- The trace_summary output for the profile windows in `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5510663` (decode r5 and r100, prefill r5).
- The frontier.py output, and the e0008, e0011 and e0014 verdicts in the loop history.

## Analysis

**Target and frontier.** The target is general, and poisson-decode is a judging suite. The run is **dominated**. Every point is −52% to −83% against e0013 (EP4 + Triton decode). The /random/1024/512/poisson score stays at 1008.4.

**Floors.** I reuse the header-derived numbers from the parent analyses and did not re-read the headers in this step. Assumptions:
- FP8 routed experts are 1792 (latent) × 1920 × 3 matrices, about 10.3 MB each. Block scales are ignored. 256 experts × 39 MoE layers ≈ 103 GB, which is about 26 GB per PP stage and about 6.5 ms per stage when every expert is touched.
- Experts touched follow uniform routing (random-token prompts). At ≥ 250 running, nearly all experts are touched.
- The per-sequence KDA fp32 state plus KV is about 0.027 ms/seq of HBM time over the 4 serial stages (from e0005).

So the serial-PP4 floor is about 19–33 ms at r20, and e0008's 24.7 ms sits on it. Turning async off does not change any bytes. The floor is the same.

**Result against e0008 (one change: async off on the PP4 decode role).**

| point | TPOT e0008 → e0015 | user tok/s | out tok/s | mean running |
|---|---|---|---|---|
| r5 | 16.1 → 21.3 ms (+32%) | 62 → 47 | 2302 → 2236 | 35 → 44 |
| r10 | 18.2 → 24.0 ms (+31%) | 55 → 42 | 4518 → 4357 | 77 → 99 |
| r15 | 20.7 → 26.8 ms (+29%) | 48 → 37 | 6660 → 6391 | 131 → 159 |
| r20 | 24.7 → 30.7 ms (+24%) | 40 → 33 | 8723 → 8402 | 206 → 242 |
| r30 | 35.2 → 44.5 ms (+27%) | out of targets in both | | |

- The step fits TPOT ≈ 19.2 + 0.048 × running ms, against 11.5 + 0.051 in e0008. The per-sequence slope does not change, but the fixed cost per step grows by about 7.7 ms.
- Requests stay longer, so mean running grows by 17–28% at the same offered rate.
- Mean TTFT does not change (r20: 488 vs 503 ms). The prefill role was not touched.
- r30 and higher still fail. The decode node saturates at about 22–24 req/s, as in e0008.

**Profile (decode r5 window).**
- Busy share falls along the pipeline: ranks 0/1/2/3 are 85/50/31/20% busy.
- The largest idle gaps grow stage by stage: 62 ms on rank 1, 123 ms on rank 2, 187 ms on rank 3.
- Rank 0 still spends 77% of kernel time in `ncclDevKernel_Broadcast_RING_LL`. In the r100 window it is 62%.

So the hypothesis was wrong about the mechanism. The broadcast is not caused by async scheduling. It is the PP sampled-token broadcast that runs every step either way, and it shows as communication only because NCCL spins while it waits for rank 3. With async off, the scheduler and the input preparation for the next step run only after the sampled tokens return, so this CPU time is now serial with the GPU. That gives the about 7.7 ms extra per step and the idle gaps on the downstream ranks.

The Poisson-phase micro-batches that the hypothesis expected did not form. TPOT would have fallen if they had.

**Bottleneck.** The class is still L (serial PP4 decode), and this layer adds exposed CPU time (an M signal) on top of it. The class-L setting changes in the diagnosis skill have now all been tried on this layout:
- async scheduling: e0015, worse by 24–32%
- uneven layer split: e0014, worse by 8–29%
- CUDA-graph coverage (the M check): e0011, no change
- uniform chunks do not apply, because the decode role never prefills.

**Is PP micro-batching worth a kernel brief?** The only change left for L is a scheduler change that runs PP micro-batches. Floor estimate: micro-batching keeps the weight term (each stage still reads about 6.5 ms of experts per micro-batch once they saturate) and cuts only the state term by about 4x.
- r20 (250 running): about 24–25 ms, a gain of about 0%.
- 800 running: about 32 ms against about 48 ms serial.

Even at that floor it would only match what EP4 + Triton decode measures now (11.8 + 0.033 × 800 ≈ 38 ms). EP4's own per-GPU floor at 800 running is about 14 ms, so the EP4 kernel path (brief e0016) has more room.

## Verdict

Rejected and dominated. With async off, PP4 decode is 24–32% slower than e0008 at r5–r30: about 7.7 ms more fixed cost per step and the same per-sequence slope. The NCCL broadcast stays, and no Poisson micro-batches formed. The frontier does not move (score 1008.4, held by e0013 EP4 + Triton).

## Next

- Stop the PP4-decode line. Its class-L settings are exhausted (e0011, e0014, e0015), and EP4 + Triton decode beats it by 35–66% at every load.
- The frontier work belongs to the EP4 / EP8 decode lines: e0017 (EP8 closed loop, running) and the e0016 brief (EP4 fixed cost outside the MoE).
- Do not reopen PP micro-batching unless EP decode stalls. Its floor gain at r5–r20 is close to zero, and at high load it only reaches EP4's measured level.
