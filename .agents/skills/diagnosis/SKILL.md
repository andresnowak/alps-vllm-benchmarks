---
name: diagnosis
description: How to analyse a finished inference benchmark run - name the target (general or agentic), work out the floors from the architecture (roofline, bandwidth, network), place the run on its Pareto frontier, find the bottleneck class from its signals, and choose the next change. Use when analysing results, profiles or a routing profile, or when deciding what to try next.
---

# Diagnosing a serving bottleneck

Draft from a literature review (2026-12-02): vLLM, SGLang, TensorRT-LLM and Dynamo docs and blogs,
DeepSeek's inference notes, SemiAnalysis InferenceX, Inferact's PP study and papers (DistServe,
Splitwise, Sarathi-Serve, METRO, Step3 and others; sources at the end). [M] = measured in the
source; [RoT] = rule of thumb; [calc] = arithmetic for GH200, check before you rely on it.
Measurements this repository records are named as they appear in `summary.tsv` and the manifest.

## Principles

- **Name the target first.** An experiment optimizes for one kind of traffic: general serving
  (standard, mixed text, Poisson arrivals, multi-turn chat) or agentic work (AgentX sessions, then
  poisson-agentic). The target picks the judging suites (the loop's `target_suites` setting;
  by default general → pareto-decode-c1024 and poisson-decode, agentic → AgentX), and their request shapes
  are the frontiers the run is judged on. A run on other shapes is a diagnostic: good for finding
  a cause, but it gets no verdict. A win on random-token concurrency says little about agentic
  sessions. AgentX is the closest to real agentic traffic.
- **Theory first.** Kernels can always get better (FlashAttention reached a floor that attention
  kernels were far from), so measured numbers never show the limit. Before reading a profile,
  work out from the architecture what bounds each step: weight and KV bytes against HBM
  bandwidth, FLOPs against tensor-core peak, bytes on NVLink and Slingshot (Floors, below). The
  floor shows how much room there is and which resource binds; the profile shows where the
  implementation loses it.
- **Judge on the frontier.** Per request shape, plot output tok/s per GPU against tok/s per user
  (1000 / TPOT) within the serving targets (`scripts/frontier.py`). A change counts when it moves
  that frontier by more than the pass spread (about 5%) at the same or a higher per-user speed,
  not when one point improves. Fewer GPUs at the same speed is better, so the axis is per GPU.
  A frontier is per model and request shape (client, dataset, lengths, arrival mode), across suite
  files. Its score is the mean output per GPU over 20-100 tok/s per user; a speed band with no
  measured point is where the curve is weakest known, so aim the next run at it.

## Classes

| Class | Signals | Tell apart from | Changes, in order (what gets worse) |
|---|---|---|---|
| **Q. Harness** | achieved request rate < offered; failed requests; PD proxy CPU near one core; server queue empty while the client reports latency | everything: check first | more client processes or proxy workers; never compare until fixed |
| **A. Overload / queueing** | `server_mean_queue_ms` dominates TTFT while `server_mean_prefill_ms` stays flat; waiting requests grow; served < 90% of offered Poisson rate (`overloaded` flag); P99 TTFT grows when the same rate runs longer | B, C, D: no engine limit binds (running < max-num-seqs, KV < 1, no preemptions) | add replicas or DP ranks; a router that balances queued work (more GPUs) |
| **B. Sequence cap** | running = max-num-seqs, waiting > 0, KV usage < 0.9 | C has preemptions and KV ~ 1 | raise max-num-seqs and the CUDA-graph capture sizes (ITL rises; graph memory). TRT-LLM [M]: cap 64 cost ~20% vs 512 |
| **C. KV capacity / preemption** | preemptions > 0; KV usage ~ 1; startup "maximum concurrency" below the load; preempted requests recompute, which inflates prefill time | B (no preemptions); a queue with KV < 0.9 is a scheduling limit, not capacity | GPU memory share; FP8 KV (accuracy); free memory (graph mode, fewer redundant experts); DP attention instead of TP for MLA (TP duplicates the latent KV); more GPUs. CPU offload helps reuse, not active capacity |
| **D. Step budget** (max-num-batched-tokens) | prefill time grows with prompt / budget; tokens per step at the budget | A: queue small, prefill large; E if a big budget hurts ITL P99 | largest budget that meets the ITL target: ~2048 favours ITL, > 8192 TTFT and throughput [RoT]; multiples of 256 (257 tokens ran 32% slower than 256 [M]) |
| **E. Prefill-decode interference** | ITL P99 bad, mean and P50 fine; ITL spikes when prefills arrive; with DP+EP one long prefill stalls the whole EP group | F/G/H: steadily high ITL; spikes without prefills are PP bubbles, EPLB rebalances or preemptions | smaller budget; long-prefill threshold and partial prefills; route long prompts apart; PD (TTFT up; PD does not raise throughput, it fixes the tail and lets TTFT and ITL be tuned apart) |
| **F. HBM-bound decode** | step ~1.2-2x the bytes floor (section Floors); DRAM bandwidth high, tensor cores low (nsys GPU metrics); throughput grows almost linearly with batch | far above the floor: G, H, I, J or M | bigger batch until ITL binds; FP8 weights; FP8 KV; MTP or speculation (gain shrinks with batch); in MoE decode balance activated experts per rank, not tokens |
| **G. Compute-bound prefill** | tensor cores busy; prefill time linear in tokens; good deployments reach ~25-35% of FP8 peak [calc] | N if the SM clock drops | FP8 GEMMs (DeepGEMM); bigger budget; dual-batch overlap for prefill (+27-35% at 16k tokens per device [M]); PD with a prefill layout |
| **H. Expert imbalance** (EP) | routing profile (busiest rank / mean, per layer); step time drops a lot with `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random`; fast ranks wait inside dispatch/combine | I: comm time stays under uniform routing | EPLB with redundant experts (`eplb` layer; needs EP > 1, so not TP x PP layouts); another EP size. Judge EPLB only on real routing: random-token suites run with simulated uniform routing, perfectly balanced, where EPLB can only cost. The clearest tests are the mixed dataset and each of its sources (`real-text-sources.tsv`: web en/de/fr/zh, code, math, chat) and WildChat (`chat.tsv`; base models add `chat-template-plain`), then the target's own real-text suites; `routing.tsv` (`+routing-capture`) shows the hot experts and ranks per source, prefill and decode apart. Its memory: each redundant expert per rank holds 3 x hidden x moe_intermediate weights per MoE layer (work it out from the model config: it comes out of the KV cache); the engine limits may move after it, and num_redundant_experts is a setting. Sources disagree: SGLang [M] 1.49x prefill and 2.54x decode at large EP; METRO [M] token-balancing EPLB raised TPOT ~14% on small EP, because memory-bound decode cares about activated experts (memory for replicas; rebalance stalls; a placement tuned on one dataset may not fit another) |
| **I. EP all-to-all** | dispatch/combine share of step stays with uniform routing; grows with nodes, not with skew | H | backend per phase (DeepEP HT prefill, LL with graphs for decode, allgather for small EP); DBO (hurts small batches); FP8 dispatch; keep EP inside fewer nodes |
| **J. DP-rank stragglers** | uneven tokens or KV per DP rank; empty ranks; Inferact [M]: only 8% of steps had ranks within 1.2x, one rank empty in 38% | H is about experts, J about requests and KV per attention rank | route to DP ranks by work (tokens, KV), not by request count; PD |
| **K. TP all-reduce** | all-reduce share per layer at every load (TP2 all-reduce was 18% of GPU time [M]) | scales with TP and layers, not with skew | TP inside a node, PP or DP+EP across nodes; TP stays best for single-request latency |
| **L. PP bubbles** | idle gaps alternating between stages, shrinking with load (29% idle at 2.2 req/s per GPU [M]) | M: gaps on all GPUs at once | uniform chunks (budget ~1536 with PP); async scheduling; uneven layer split |
| **M. CPU / launch overhead** | gaps on all GPUs together; batches above the largest captured graph run eager; measured step >> floor at low batch | FP8 or kernel changes do not help | graph capture sizes covering the batch; async scheduling; larger stream interval; more API servers and CPU cores |
| **N. Power / clock** (660 W module cap, CPU served first) | SM clock drops in prefill; decode unaffected | G | measure clocks before comparing prefill-heavy setups; keep CPU load off GPU nodes; PD puts prefill power apart |
| **O. PD transfer and P:D ratio** | PD TTFT minus prefill time; KV-transfer time in the hundreds of ms; one pool queues while the other idles | A on one pool only | fix the transfer path and block size; overlap; rate-match P:D to the load |
| **P. Prefix-cache locality** | hit rate below the workload's reuse; multi-turn TTFT ~ cold; round robin over N replicas gives ~1/N hits | | session or prefix-aware routing; KV offload (load skew, see J) |

## Diagnosis order (one change per experiment)

0. Name the target (general or agentic), and so the suite and frontier.
1. Place the run on its frontier (`scripts/frontier.py RUN_ID`): dominated, better only in one region, or moving the frontier; and its distance to the theoretical frontier from the floors.
2. Validate the measurement (Q): achieved vs offered rate, failed requests, steady state, prompts >= 5x concurrency with spread lengths, prefix cache state known, client and proxy CPU.
3. Compute the floors (below) and the KV capacity from the startup log.
4. Split TTFT: queue, prefill, and in PD the KV transfer. Queue dominates -> 5; prefill -> D, G or N; transfer -> O.
5. Find the admission limit: running = max-num-seqs -> B; KV ~ 1 or preemptions -> C; tokens per step at the budget -> D; none -> A.
6. ITL mean vs P99 against 50 ms: P99 only -> E (check against prefill arrivals, PP bubbles, preemptions, EPLB); mean -> 7.
7. Decode at a matched batch: step / floor ~1.2-2x and DRAM-bound -> F; far above -> profile: idle gaps -> M, communication -> 8, tensor busy -> compute.
8. For EP, rerun with uniform-random routing: big drop -> H; none -> I; uneven tokens or KV per rank -> J.
9. Check clocks and power in prefill (N) before comparing prefill-heavy setups.
10. Only then change the layout (TP, EP, PP, PD, replicas). The verdict is the frontier: moved by more than the pass spread at the same or a higher per-user speed, per GPU, within the targets.

## Floors

Work the floors out for each analysis; they are reasoning, not a number from a script. The
physics is the same for every model (bytes against HBM bandwidth, FLOPs against tensor-core
peak, bytes against NVLink or Slingshot), but how to count depends on the model and the engine.
Exact weight sizes and dtypes come from the safetensors headers (a few KB per file, no weights
read) and the structure from `config.json`. Go through this checklist before trusting a floor,
and say in the notes which assumptions you made:

| Check | Why it changes the floor |
|---|---|
| Tensor names | which tensors are routed experts and which are always read (DeepSeek `mlp.experts.N`, Mixtral `block_sparse_moe.experts.N.w1`; some checkpoints fuse all experts into one `[E, ...]` tensor) |
| Attention type, per layer | GQA/MHA: KV = 2 x KV heads x head dim per token; MLA: one latent (e.g. 512 + 64) per token; linear attention or SSM: a fixed state per sequence; sliding window: KV capped at the window. Hybrids mix them (Chonk: 31 linear + 11 full layers) |
| Precision as served | header dtypes are the checkpoint's; online quantization (`fp8-mlp`), the KV-cache dtype and MXFP4/int4 formats come from the server config |
| MoE structure | shared experts, latent experts (Chonk 1792), dense first layers, grouped routing (`n_group`, `topk_group`), MTP layers (count only with speculation) |
| Routing | `E x (1 - (1 - k/E)^T)` assumes uniform routing. Use the routing profile's active experts per step when there is one: Chonk at 256 tokens per step uses 116 of 256 experts on random tokens and 240 on English |
| Engine behaviour | PP micro-batches (each activates fewer experts; Chonk TP1 x PP4 at 8 in flight: ~7 ms floor for one batch, ~3 ms with 4 micro-batches), CUDA-graph and DP padding to capture sizes, the EP backend (allgather sends every token to every rank; DeepEP only to the ranks it needs), tied embeddings |
| Extra parts | vision or audio encoders of multimodal models |

- Decode step: T >= B x KV per sequence / HBM BW + max(2 x B x active params / FLOPs, weight bytes / HBM BW). GH200: 990 BF16 or 1,979 FP8 TFLOPS over 4 TB/s ~ 250-500 FLOP/B [calc].
- MoE: expert GEMMs turn compute-bound only near ~8k tokens per step across the EP group (256 experts, top 8) [calc], so MoE decode is memory or communication bound. Experts touched per step: E x (1 - (1 - k/E)^T) for T tokens routed (57 of 256 at T = 8, 163 at T = 32). Count weight bytes, not activations (activations < 0.6% of weight traffic).
- MLA KV: (512 + 64) x layers elements per token (~70 KB BF16, 35 KB FP8 for 61 layers) [calc].
- EP network: ~3 x hidden bytes per routed copy (FP8 dispatch, BF16 combine). Example [calc]: 4 nodes, 64 tokens per GPU, 25 GB/s per GPU -> ~0.33 ms per layer, ~19 ms per step over 58 layers if not overlapped; inside a node ~6x cheaper.
- Prefill: T >= 2 x active params x tokens / (peak x MFU) + attention (dominant above ~4k tokens).
- Compare: MBU = bytes per step / step time / peak BW (55-60% at batch 1 is good [M]). With floors per resource (HBM, FLOPs, network, KV), the max is an optimistic floor and the sum a pessimistic ceiling; profile only when the measured step is far from both.
- Public decode numbers (DeepSeek 1.85k tok/s per GPU at ~45-50 ms ITL; SGLang 2.8k at ~100 ms) are not comparable without their ITL.

## Benchmark pitfalls

- Closed-loop waves (same lengths released together): spread lengths, >= 5-10x concurrency prompts; use Poisson arrivals beyond capacity.
- Warmup: JIT, DeepGEMM and graph capture outside the measured window; salted warmups so the prefix cache is not primed.
- Random-token prompts distort MoE routing (Chonk: EP16 factor 2.97 random vs 1.28 English) and speculation acceptance; say which prompts you used.
- Prefix-cache contamination from reused seeds; `ignore_eos` distorts output-dependent numbers.
- P99 needs >= 1,000 samples; A/B claims need repeated runs.
- A setting "win" can be a different graph or padding path (DBO pads to the largest rank).

## Not measured yet (candidates)

ITL time series against prefill arrivals, per-DP-rank tokens and KV, a uniform-routing control per EP setup, SM clocks and power, KV-transfer time, NIC counters, step time against the floor, speculation acceptance on real text, CUDA-graph coverage.

## Sources

vLLM docs: optimization, expert-parallel and data-parallel deployment, DBO, CUDA graphs, metrics, engine args, bench serve, disaggregated prefill, parallelism scaling (docs.vllm.ai). vLLM blog: large-scale serving, DeepSeek-R1 on GB200, v0.6 performance, gpt-oss optimizations, disaggregated serving guide, KV offloading (vllm.ai/blog). SGLang: hyperparameter tuning, benchmark and profiling (docs.sglang.io); LMSYS large-scale EP (lmsys.org/blog/2025-05-05-large-scale-ep). DeepSeek: open-infra-index day 6, profile-data, EPLB, DeepEP (github.com/deepseek-ai). NVIDIA: TensorRT-LLM tuning guides and wide-EP blog; Dynamo disaggregated serving and tuning. SemiAnalysis InferenceMAX/InferenceX. Inferact, pipeline parallelism in the agentic era. Papers: Sarathi-Serve (2403.02310), DistServe (2401.09670), Splitwise (2311.18677), Orca, PagedAttention (2309.06180), Step3 (2507.19427), METRO (2512.09277), SBS (2512.16134), ORNL GH200 (2505.21758), DeepSeek-V2 (2405.04434), UCCL-EP (2512.19849), IETF draft-gaikwad-llm-benchmarking-methodology. Databricks LLM inference best practices; JAX scaling book (inference); Anyscale reproducible metrics; TNG blog on long prompts.
