# Routing profile, Chonk FP8 (job 5506942)

[2026-12-01T22:54] **Question.** How evenly does Chonk route tokens to its 256 experts, per text source, and what does that mean for EP sizes? First routing profile (benchmarks/routing.tsv); no parent run. Layout TP1 x DP4 (EP4), Triton MoE, 1 node; routing does not depend on the layout.

[2026-12-01T22:54] **Looked at.** manifest.json (routing summaries per point and phase), routing/counts.npz; raw routes under $ROUTING_RAW_ROOT/20261201T224615Z-5506942-cuda-chonk-fp8-min-nodes-1-moe-triton-routing-capture (1.2 GB). 19 points, 10.5 min job, 267 s of capture. 39 MoE layers (3-41), layers 0-2 dense.

[2026-12-01T22:54] **Analysis.** Factor on the MoE part of a step (busiest rank / mean rank, summed over layers), whole profile, prefill:

| Source | EP4 | EP8 | EP16 | EP32 | EP16 after EPLB, 0 / 16 redundant |
|---|---|---|---|---|---|
| random tokens | 1.46 | 2.01 | 2.97 | 4.50 | 1.62 / 1.00 |
| web_en | 1.07 | 1.15 | 1.28 | 1.50 | 1.00 / 1.00 |
| web_de | 1.25 | 1.54 | 2.06 | 3.06 | 1.33 / 1.00 |
| web_zh | 1.26 | 1.62 | 2.24 | 3.33 | 1.41 / 1.00 |
| code | 1.24 | 1.54 | 2.19 | 3.33 | 1.28 / 1.00 |
| math | 1.30 | 1.70 | 2.45 | 3.58 | 1.26 / 1.00 |
| chat | 1.13 | 1.26 | 1.53 | 2.01 | 1.07 / 1.00 |
| mixed | 1.09 | 1.19 | 1.39 | 1.71 | 1.02 / 1.00 |

- Outside English, many layers have an expert that nearly every token picks: share up to 0.124 of all picks, the 1/8 ceiling with top-8 (web_de layer 6 expert 255; code layer 37 expert 207). On random tokens the median layer's busiest expert has 27x the mean load. Those experts act as always-on experts, and the rank that holds them gets every token.
- Random tokens are the worst case, not a uniform one: EP16 factor 2.97 against 1.28 on English web text.
- The sources use different experts (Jensen-Shannon 0.15-0.55 bits between sources; repeated captures 0.002), so the mixed blend balances better (1.39 at EP16) than any single non-English source.
- Decode routing is close to prefill routing of the same source (EP16 factor within 0.1).
- Single steps are worse than the whole profile because of sampling: decode batch of 64 tokens at EP16, P50 1.52 (web_en) to 3.10 (random).
- Fan-out: a token's 8 experts reach 3.6 / 5.3 / 6.5 / 7.3 ranks at EP4 / 8 / 16 / 32, close to random placement.

[2026-12-01T22:54] **Verdict.** EP above 4 pays a large imbalance factor on random tokens and on non-English, code and math text; English and mixed text are mild. vLLM's EPLB placement removes most of the whole-profile imbalance offline (16 redundant experts reach 1.00), but not the per-step sampling part.

[2026-12-01T22:54] **Next.** (1) Benchmark EP16 with EPLB (redundant experts) against plain EP16 on real text, to see whether the offline factor shows in TPOT. (2) Treat random-token EP results as a pessimistic case; check EP layouts on standard-mixed too. (3) Same profile for Megachonk (EP16 layout) and the BF16 Chonk checkpoint.
