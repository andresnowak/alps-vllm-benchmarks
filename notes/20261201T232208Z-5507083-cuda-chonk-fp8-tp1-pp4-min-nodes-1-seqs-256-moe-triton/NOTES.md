
[2026-12-02T00:49] **Analysis by the loop (opus-5.5, medium effort; experiment e0001)**

## e0001: Chonk FP8 TP1 x PP4 on one node, standard suite, profiled

**Question.** What limits Chonk FP8 TP1 x PP4 (1 node, Triton MoE, 256 seqs, 2048-token steps, async scheduling), and what moves its frontier? Target: general (benchmarks/standard.tsv). No parent run. Same scenario as run 20261201T153557Z-5504917, which is its frontier reference.

### Looked at
- `results/20261201T232208Z-5507083-cuda-chonk-fp8-tp1-pp4-min-nodes-1-seqs-256-moe-triton/manifest.json`, `summary.tsv`, `raw/*/repetition-1.json` (ITL percentiles)
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5507083/serve-single-node0.log` (load size per stage, KV capacity, graph sizes)
- Checkpoint `config.json` and `model.safetensors.index.json` (tensor names) under `/iopsstor/scratch/cscs/anowak/tmp/hfconverter-chonk-fp8-all-mlps-20261106T1554/chonk-fp8-all-mlps`
- Trace summary of the torch profile windows (conc-c1, conc-c64) in `/ritom/scratch/cscs/anowak/alps-vllm-benchmarks/profiles/run-5507083`
- For comparison: `results/20261201T230947Z-5507053-cuda-chonk-fp8-min-nodes-1-moe-triton-eplb/summary.tsv` (EP4 + EPLB on one node, same suite) and `notes/20261201T224615Z-5506942-.../NOTES.md` (routing profile)
- vLLM source (`~/open_source/vllm`): `config/vllm.py` `max_concurrent_batches`, `v1/engine/core.py` batch queue, `v1/worker/gpu_model_runner.py` `_pp_broadcast_prev_sampled_token_ids`, scheduler. This is a local checkout, not the image's `0.31.0+apertus2.1` build.

### Analysis

**Validity (Q).** All points `ok`. Prompts are 10x concurrency or more, lengths spread ±20%, prefix cache off, no failed requests. Random-token prompts with `ignore_eos` mean routing is skewed: fewer distinct experts per step than uniform routing gives. The routing profile counts 116 of 256 experts at 256 tokens per step.

**Floors.** Assumptions:
- Structure, from config.json: 42 layers (31 KDA + 11 full attention, 7 KV heads x 128). The first 3 layers are dense (8960). 39 MoE layers have 256 experts, top-8, latent 1792, expert intermediate 1920, and 1 shared expert.
- Precision: only the MLPs are FP8 (block 128). Attention, the latent projections, embeddings and lm_head are BF16. The KV cache is BF16.
- Per-expert size: 3 x 1792 x 1920 FP8, about 10.3 MB, so 2.64 GB per MoE layer. The per-stage load sizes confirm this split, 10/11/11/10 layers: 20.2 / 28.7 / 28.7 / 27.4 GiB. 11 MoE layers x 2.46 GiB = 27.1 GiB.
- Always-read weights: about 8 GB per token pass (about 160 MB per layer plus 1.4 GB lm_head).
- KDA state: about 28 MB per sequence (31 x 28 x 128 x 128, assumed BF16), read and written each step.
- Full-attention KV: 39 KB per token. It is negligible at these lengths.
- No MTP heads in the checkpoint (`num_nextn_predict_layers: null`), so the speculation layers do not apply. TP>1 is not possible (7 KV heads).

Decode floors (HBM at 4 TB/s):

| Point | Bytes per step | Floor | Measured | Ratio |
|---|---|---|---|---|
| c1 | about 8 + 3.2 (8 experts x 39 layers) = 11 GB | 2.7 ms | TPOT 8.98 ms | 3.3x |
| c8 decode, one batch through 4 serial stages | 8 + 18 to 23 GB experts (35 to 57 per layer; random vs uniform routing) | 6.5–7.7 ms | TPOT 12.1–13.5 ms | 1.6–1.9x |
| c8 decode, 4 micro-batches of 2 kept in flight | — | about 3.6 ms | — | 3.4–3.7x off |
| c64 decode-only, one batch | 8 + about 28 GB (random) to 89 GB (uniform) + 1.8–3.6 GB KDA state | 10–25 ms | 31 ms/step, TPOT 43.9 ms (prefill included) | — |

- A 1024-token prefill touches all experts. It reads about 110 GB (27 ms) and does about 16 TFLOP (about 8B active params, 15–25 ms at blended peak), so its floor is about 30–40 ms. Measured: 101 ms (conc-c1 server prefill), about 2.5–3x the floor.
- prefill-16k: 52.7k total tok/s, about 0.84 PFLOP/s for the node, about 21% of 4 GPUs at BF16 peak.

**Frontier.** Verdict "moved the frontier" comes only from conc-c1 (111 user tok/s, 25.6 tok/s/GPU), the first point within the targets for the 1024/128 shape. The decode points are -0.6% to -1.3% against the same-config run 5504917. That is noise, so this is a repeat, not a gain. conc-c4 to conc-c64 are **not on the frontier**: they fail the P99 ITL target.

**TTFT split.** Queue time is small: mean 0–35 ms, P99 queue 699 ms only at c64. TTFT is mostly prefill time (101–126 ms for 1k prompts). No admission limit binds:
- running < 256 seqs
- KV usage ≤ 2% of 5.04 M tokens
- no preemptions
- graphs captured up to 512

So the run is not in class A, B, C or D.

**ITL mean against P99: class E.** Median ITL 10–18 ms at c4–c64, but P99 ITL is 98 / 103 / 123 / 129 ms at c4 / c16 / c32 / c64. On decode-only points it is 15–43 ms, and on prefill-4k and prefill-16k 143–165 ms. Each step that carries a 1k–2k-token prefill chunk stops every running decode for about 90–100 ms. The chunk reads all 256 experts in all 4 stages one after another, so a smaller chunk does not help much: any chunk of ≥ 512 random tokens touches nearly all experts. This tail removes all mid-concurrency points from the frontier, even where mean TPOT is 12–44 ms.

**Profile: class L, structural, not idle gaps.** Every rank is about 95% "busy". But 74–80% of that is NCCL spin: `Broadcast_RING_LL` on ranks 0–2 and `SendRecv`. Real compute per rank in the c64 window, over about 20 steps:

| Rank | Compute |
|---|---|
| 0 | 129 ms |
| 1 | 131 ms |
| 2 | 136 ms |
| 3 | 163 ms |

The sum is 560 ms, about the same as rank 0's span (628 ms). So the four stages run **one after another, not overlapped**, and each GPU does useful work about 25% of the time. The vLLM code explains it:
- With async scheduling and PP, the last stage broadcasts the sampled tokens to all stages every step (`_pp_broadcast_prev_sampled_token_ids`).
- The scheduler schedules each running request again only once per pipeline round trip.
- Nothing splits the running set into PP micro-batches, so one batch holds all requests and the other three batch-queue slots stay empty.

The idle gaps in the later ranks' windows (up to 700 ms) come from profiler windows that stop at staggered times, not from the pipeline.

At c1, about 2300 kernels per rank per window, averaging about 4.5 µs each, make the 3.3x gap: small-kernel latency. Batch 1 cannot use the idle stages, so this is inherent to the layout.

**MoE kernel.** `fused_moe_kernel` on rank 3 at c64 takes about 0.37 ms per layer. With about 70–90 experts touched (random routing), the floor is 0.18–0.23 ms, so the ratio is 1.6–2x. This is fine, and the kernel is not the limit.

**Other layouts already measured.** EP4 + EPLB on the same node (run 5507053) is worse at every point: decode-1024 TPOT 12.7 ms vs 12.1 ms; c64 1245 vs 1388 tok/s. So EP4 does not beat the serial pipeline here.

### Verdict
A repeat of 5504917, within noise on the decode points. Its only new frontier point is conc-c1. Two limits:
- **E.** Prefill chunks in decode steps push P99 ITL to about 100–130 ms. This removes conc-c4..c64 from the frontier.
- **L.** The PP4 stages execute one after another, about 25% duty per GPU. This caps tok/s per GPU at about 1.6–1.9x the single-batch bytes floor, against a micro-batched floor about 2x lower.

### Next
1. **PD with PP4 prefill and PP4 decode** (`disaggregated-pd-pp4-decode-pp4+mooncake-max-wr-2048`, 2 nodes) on standard.tsv. This takes prefill out of decode steps, so the conc points should meet P99 ITL < 50 ms and enter the 1024/128 frontier, even at 8 GPUs.
2. **Decode Pareto of this layout** (`benchmarks/pareto-decode.tsv`, 1 node). It measures step/floor at matched batches up to 256 in flight, as the base for a PP micro-batching change.
3. Not runnable with the existing layers, for a person:
   - Add a single-mode small step budget (e.g. `steps-256`/`steps-512`), the first class-E change in the skill's order.
   - Add a single-mode `async-scheduling: false` layer for PP4, to test whether the batch queue then keeps more than one micro-batch in flight.
   - If both leave L in place, a later kernel brief: split the running set into PP-size micro-batches in the V1 scheduler (or use the V2 model runner path, `pp_size + 1` batches). Gain allowed by the floors: c8 decode TPOT 12.1 → about 3.6–7 ms; about 2x tok/s per GPU at c64. The driver needs the `tried` list first.
