
[2026-12-02T10:08] **Analysis by the loop (opus-5.5, medium effort; experiment e0011)**

## e0011: Chonk FP8 PD, PP4 prefill + PP4 decode (1024 seqs, CUDA graphs up to 1024), poisson-decode (1024 in / 512 out, r5–r100), profiled at r5 and r100

**Question.** e0008 found that r30 and above fail because decode batches above 512 ran without CUDA graphs (class M). This run changes only `max_cudagraph_capture_size` on the decode role, from 512 to 1024. Target: general. Shape: /random/1024/512/poisson. Parent: e0008 (run 5508847).

### Looked at
- `results/20261202T092521Z-5510124-.../summary.tsv` and `raw/poisson-decode-r*/repetition-1.json` (median and P99 ITL, median TTFT, duration, completed, failed). Compared with e0008's `summary.tsv`.
- `/ritom/scratch/cscs/anowak/tmp/alps-vllm-benchmarks/logs/run-5510124/serve-decode-node0.log`. The config shows `max_cudagraph_capture_size: 1024` and `max_num_batched_tokens: 1024`. There are 83 PIECEWISE graphs and 2 FULL graphs. KV cache is 5,054,464 tokens. I also read the 10 s engine stats for r30–r100.
- `scenario/vllm-decode-node0.yaml`: 1 API server, async scheduling, PP4, Triton MoE.
- The trace summary in this prompt (torch windows at r5 and r100).
- Model `config.json`: 42 layers (31 KDA + 11 full attention), 28 linear heads × 128 × 128, 7 KV heads × 128, 256 experts top-8, latent 1792 × 1920, vocab 200064.
- Notes of e0008. The summary and decode log of e0013 (run 5510141, EP4 + Triton decode), which now holds the whole poisson-decode frontier.

### Analysis

**Validity (Q).** 0 failed requests and 0 preemptions. As in e0008, the `overloaded` flag at r5–r30 is an artifact: the duration includes the drain of the last requests. Real overload starts at r40 (106.9 s for 60 s of arrivals). Prompts are random tokens with fixed lengths. Prefix cache is off. Each point ran once (spread about 5%).

**Did the change take effect?** Yes. The decode engine config has `max_cudagraph_capture_size: 1024`, and graph capture took 0.81 GiB per rank, against 0.45–0.50 GiB for the smaller set.

**Results against e0008.**

| Point | out tok/s (e0011 / e0008) | mean TPOT ms | median / P99 ITL ms | mean TTFT ms | in targets |
|---|---|---|---|---|---|
| r5 | 2303 / 2302 | 16.2 / 16.1 | 16.4 / 17.5 | 220 / 218 | yes |
| r10 | 4514 / 4518 | 18.2 / 18.2 | 18.3 / 20.0 | 291 / 291 | yes |
| r15 | 6646 / 6660 | 20.7 / 20.7 | 20.8 / 23.7 | 374 / 377 | yes |
| r20 | 8709 / 8723 | 25.0 / 24.7 | 25.4 / 32.2 | 487 / 503 | yes |
| r30 | 12440 / 12442 | 34.5 / 35.2 | 38.7 / 89.6 | 2403 / 2565 | no (TTFT, P99 ITL) |
| r40 | 11498 / 10983 | 62.1 / 64.6 | 67.5 / 188 | 12.7 s / 15.2 s | no |
| r60–r100 | 12.5–13.6k / 11.6–12.9k | 59–66 | 86–88 / 430–480 | 34–36 s | no |

r5–r20 repeat e0008 within 1% (throughput within 0.2%). r30 is unchanged. Above saturation (r40–r100), throughput is about 5% higher, but every point stays far outside the targets. The hypothesis is rejected: r25–r30 did not reach 13.6–15k tok/s inside the targets.

**The graph cliff was not the cause.** The decode engine log shows the same throughput collapse as e0008, now with graphs:
- 13.8k tok/s at 490 running
- 13.0k at 543 running
- 10.9k at 713 running
- 9.7–10.3k at 816–820 running
- 8.3k at 845–986 running

So class M (graph coverage) from e0008 is falsified. The eager path cost only about 5%.

**Floors (decode role, serial PP4, per step).** One batch goes through 4 stages one after another, so the floor is total bytes / 4 TB/s. Assumptions:
- Dense weights read every step: 8 GB BF16, including the 1.43 GB lm_head (byte counts from e0005/e0007; I did not read the headers again).
- Experts: 10.3 MB FP8 per expert, 103 GB for all 256. At 500–1000 tokens per step, random-token routing touches 60–103 GB (the routing profile gives 116 of 256 experts at 256 tokens; uniform routing gives all of them).
- KDA state: 28 × 128 × 128 × 4 B × 31 layers = 57 MB per sequence, read and written each step (114 MB). **The log confirms that the state is fp32**: vLLM sets the attention block to 544 tokens so that the attention page (1.95 MB) is at least the mamba page (1.835 MB = 28 × 128² × 4 B).
- Full-attention KV: 39.4 KB per token BF16, about 1.28k tokens of average context, so about 50 MB per sequence.
- The fixed part is about 68–111 GB (17–28 ms). The per-sequence part is about 164 MB (0.041 ms per sequence).

| Running | Floor | Measured step | Ratio |
|---|---|---|---|
| 206 (r20) | 25–36 ms | 25.0 ms TPOT | 0.7–1.0x |
| 490 | 37–48 ms | 35.5 ms (490 / 13.8k) | 0.75–0.95x |
| 670–880 (r40–r100 mean) | 45–62 ms | 59–66 ms TPOT | 1.0–1.3x |
| 820 / 986 (10 s samples) | 51–61 / 57–68 ms | 85 / 119 ms | 1.4–2.1x |

So the decode role sits at its serial-PP4 bytes floor at every load. At high load the floor is set by per-sequence state traffic: the fp32 KDA state alone is 70% of the per-sequence bytes. Bursts above about 550 running give transient steps 1.4–2x above the floor. With graphs present, the remaining causes are CPU per-request work (one engine core, one API server, and the PD proxy for 800–1000 streams) or KDA kernel efficiency at large batch. These transients matter only beyond saturation.

**Ceiling of this layout.** With a 17–28 ms fixed part and 0.041 ms per sequence, a 50 ms step holds at most about 550–800 running. That is at most about 1.4–1.7k tok/s/GPU at 20–25 user tok/s, even at the floor. Measured r30 is already 1.55k at 29 user tok/s, and it fails TTFT: 2.1 s of remainder after a 0.29 s prefill, because bursts slow the steps and admission takes 7–13+ decode steps. The 4-GPU-parallel floor is 3–5x lower, but only a layout change or PP micro-batching can reach it (e0014 and e0015 test the class-L settings).

**Frontier.** This run is dominated. EP4 + Triton decode (e0013, run 5510141) now holds every band of /random/1024/512/poisson:

| Band (user tok/s) | e0013 point | Best PP4 point |
|---|---|---|
| 60–80 | 853 tok/s/GPU at 64.4 | r5: 288 at 61.5 |
| 40–60 | 1670 at 50.5 (r30); 1135 at 59.6 (r20) | r15: 831 at 48.4 |
| 20–40 | 2164 at 39.6 (r40) | r20: 1089 at 40 |

Against e0013, the PP4 points lose 35–66%. A perfect class-L fix (PP4 at its 4-GPU-parallel floor) is not a settings change. Optimistic settings gains (10–20% TPOT from e0014 or e0015) would put PP4 r20 at about 1.1k at 45–48 user tok/s, still below e0013. The PP4 ceiling in the 20–40 band (≤ 1.7k) is also below e0013's 2.16k.

**Note on e0013, for its own analysis.** At r60, EP4 decode keeps ITL inside the targets (TPOT 37 ms, P99 TPOT 40.5 ms; 2.73k tok/s/GPU at 26.8 user tok/s). It fails only on mean TTFT (3.4 s), because the decode role saturates at about 43 req/s (achieved 42.7 of 60). The per-GPU floor at 192 running per rank is about 16 ms (8 GB dense + 25.7 GB local experts + 21.9 GB KDA state + 9.7 GB KV), so the step is about 2.3x the floor, with the GPU busy (kernel path, as in e0009). From r80, KV reaches 1.0 and preemptions start (7–10).

### Verdict
Hypothesis rejected. With CUDA graphs captured up to 1024, r5–r20 repeat e0008 within 1%. r30 still fails (mean TTFT 2.4 s, P99 ITL 90 ms). Throughput above saturation rises only about 5%, and the collapse to 8–10k tok/s at 650–980 running is still there. The PP4 decode step is at its serial bytes floor, and fp32 KDA state traffic dominates it. The run is dominated on /random/1024/512/poisson by e0013 (EP4 + Triton decode) in every band.

### Next
- **Stop this line (PP4 decode).** Its in-target points lose 35–66% against e0013 in every band. Its floor-limited ceiling in the 20–40 band (≤ 1.7k tok/s/GPU) is below e0013's measured 2.16k. e0014 (layer split) and e0015 (async off) are already running and give the class-L `tried` entries. If either one moves PP4 by more than 20%, look at this again.
- **Continue on the EP4 + Triton decode line (e0013).** At r60, ITL is inside the targets at 2.73k tok/s/GPU (+26% over the current 20–40 band). It fails only on throughput saturation at about 43 req/s (step 2.3x its per-GPU floor). The next steps there come from e0013's own analysis: its profile, the kernel path, then KV/state capacity at r80+.
- **For a person:** fix the description of `decode-seqs-1024` and `decode-cudagraph-1024` (PP decode loses only about 5% above 512 without graphs). Also check the KDA state dtype: fp32 state is 70% of the per-sequence decode bytes and of the hybrid KV pages. A BF16 SSM state would cut per-sequence bytes by about 35% on every layout, but it needs an accuracy check first. It also needs to be supported for KDA in this vLLM, and the PD roles must match.
