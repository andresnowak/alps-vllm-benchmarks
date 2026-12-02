
[2026-12-02T12:47] **Analysis by the loop (opus-5.5, medium effort; experiment e0017)**

## Looked at
- `results/20261202T105505Z-5511069-…-decode-ep8-…-decode-moe-triton/summary.tsv` and `raw/*/repetition-1.json` (median and P99 ITL for each point)
- Parent `results/20261202T092637Z-5510125-…-decode-ep4-…-decode-moe-triton/summary.tsv` (e0012). Its notes and the e0013 notes for the EP4 step fit and the intra-node AG/RS cost.
- Model `config.json`: hidden 3584, MoE latent 1792, 42 layers (3 dense + 39 MoE), 256 experts, top-8, 1 shared expert, 31 KDA + 11 full-attention layers (7 KV heads x 128).
- Layer `config/scenarios/disaggregated-pd-pp4-decode-ep8.json`. Decode is TP1 x DP8 over 2 nodes, default all-gather/reduce-scatter, 256 sequences per engine. Triton MoE comes from decode-moe-triton.
- Torch profile summary (`profiles/run-5511069`, decode-c1 and decode-c1024 windows, all 8 decode ranks).
- Frontier output for /random/1024/512/closed.

## Analysis
**Target and measurement.** Target is general, judged on pareto-decode-c1024. All points are valid. Preemptions are 0. Max KV usage is 0.26, so class C does not apply. Running reaches 898, below the 2048 cap, so class B does not apply. The prefill side does not change against e0012: prefill 297–339 ms, and mean TTFT at c1024 is 1.67 s in both runs.

**Result against the parent (EP4 + Triton, 8 GPUs):**

| point | TPOT EP8 / EP4 (ms) | P99 ITL EP8 | out tok/s/GPU EP8 (12 GPUs) / EP4 (8 GPUs) |
|---|---|---|---|
| c1 | 11.05 / 8.82 | 15.1 | 7.3 / 13.7 |
| c64 | 19.97 / 13.64 | 23.1 | 248 / 531 |
| c256 | 23.60 / 18.52 | 28.9 | 808 / 1,518 |
| c512 | 29.61 / 24.79 | 39.6 | 1,285 / 2,269 |
| c1024 | 43.62 / 39.36 | **63.0** (EP4: 58) | 1,760 / 2,913 |

EP8 is slower at every load, even at c1024. Total output also falls there (21.1k against 23.3k tok/s) on 4 more GPUs. c1024 still misses P99 ITL (63 ms, median 43.4). The run is dominated at every point: gain is −43% to −96%. The score stays at 1077.2.

**Floors (assumptions):** HBM 4 TB/s, NIC 25 GB/s per GPU, NVLink 150 GB/s per pair. Expert weights are FP8: 3 x 1792 x 1920 B = 10.3 MB per expert, so 2.64 GB per layer and 103 GB over 39 layers. An EP4 rank holds 25.7 GB (6.4 ms). An EP8 rank holds 12.9 GB (3.2 ms). The 7.8 GB of dense weights are replicated (about 2 ms). The vLLM all-gather EP path sends every token to every rank, and each collective is a NCCL ring (the kernels are `AllGather_RING_LL` and `ReduceScatter_RING_LL`). In a ring, every link carries (N−1)/N of all the gathered bytes. So the two inter-node hops carry almost the whole batch, not only the half that comes from the other node. That is where the e0017 estimate went wrong: it predicted about 65 µs per collective and about 5 ms per step.

**Where the extra time goes (class I, EP collective over Slingshot).** I compared points with about the same number of sequences per rank:
- EP8 c512 (55 per rank, 444 gathered tokens) is 29.6 ms. EP4 c256 (53 per rank) is 18.5 ms. That is +11 ms.
- EP8 c1024 (112 per rank, 898 tokens) is 43.6 ms. EP4 c512 (109 per rank) is 24.8 ms. That is +18.8 ms.
- At c1, EP8 adds +2.2 ms.

So the network adds about 2–3 ms of fixed latency plus about 18 µs per gathered token per step. Over 78 collectives (39 layers x AG + RS), that is 0.23 µs per token per collective. At 7/8 x 7.2 KB (BF16 hidden) per token, that is about 27 GB/s, which is the NIC line rate. The cross-node collectives run at the ring bandwidth floor of the NIC (about 1.0x). This is a byte-count problem, not a slow implementation. The profile agrees:
- Communication is 33–37% of busy time at high load and 43–44% in the c1 window. That is about 4.6 ms of AG/RS per 11 ms step at one token, against about 1.2 ms on one node in e0013, because inter-node collective latency is about 60 µs each.
- `fused_moe` falls to about 6% of busy time, because the experts halve as planned.

**What EP8 would give without the network cost:** the step at c1024 would be close to EP4's step at c512 (about 22–25 ms). That is about 3.3–3.5k tok/s/GPU at about 45 user tok/s, so EP8 would win per GPU. The network term of about 17 ms at 900 tokens removes all of that gain.

**Options I looked at and did not propose:**
- DeepEP or UCCL low-latency for EP8. It sends FP8 tokens only to the ranks that hold their experts: about 2.6 remote ranks per token, about 3.1 MB per rank per layer against 11.3 MB in the ring. That cuts the network term to about 5 ms plus latency. But the LL path needs DeepGEMM masked MoE, which is 3–5 ms per step slower than Triton here (e0006 against e0012). Estimate: c1024 about 31–34 ms, P99 about 45–50 ms, about 2.3k tok/s/GPU at about 31 user tok/s. That is 0–5% over the 2,269 in the 20–40 band, within noise, on 3 nodes. c≤512 stays dominated.
- Smaller decode seq caps on EP4. In a closed loop at c1024 they move the time into TTFT (about 8 s).
- FP8 KV. Attention is 1–2% of the step.
- These remain open as person-side work: MoE config tuning (e0018) and the BF16-GEMM/elementwise kernel brief (e0016).

## Verdict
Hypothesis rejected and the run is dominated. Two-node EP8 decode with all-gather/reduce-scatter is slower than one-node EP4 at every concurrency: TPOT +11% at c1024 and +19–46% at c1–c512. c1024 still misses P99 ITL (63 ms). Per GPU it gives 40–57% less. Cross-node ring collectives run at the NIC line rate (about 18 µs per gathered token per step plus about 2–3 ms latency), so this layout cannot be tuned out of the problem. EP across nodes with the all-gather backend is ruled out for decode. The /random/1024/512/closed score stays at 1077.2 (e0012).

## Next
- e0020 (the same EP8 layout on poisson-decode, 3 nodes) will very likely be dominated for the same reason: about 18 µs per token per step on the network. Cancelling it frees 3 nodes of the loop budget.
- The change these numbers support is a person-side deployment: 1P:2D with **two separate one-node EP4 + Triton decode replicas** behind the proxy, with no cross-node collectives. At c1024 each replica holds about 512 sequences. e0012 measured that load at TPOT 24.8 ms and P99 ITL under 40 ms. Expect about 36k out tok/s over 12 GPUs, about 3.0k tok/s/GPU at about 40 user tok/s. That would be about +30% in the 20–40 and 40–60 bands, with c1024 inside the targets. The risk is the one-node PP4 prefill: it must serve about 70 req/s x 1k tokens, about 73k tok/s against an 81k burst peak, so mean TTFT may pass 2 s. This needs harness and proxy support for more than one decode deployment, so it is not a layer.
- Also person-side: e0018 (tuned GH200 fused_moe configs) and e0016 (sm80 BF16 GEMM fallback and elementwise fusion) for the EP4 step.
- This line has no setting-only change left whose expected gain is above noise, so I stop it.
