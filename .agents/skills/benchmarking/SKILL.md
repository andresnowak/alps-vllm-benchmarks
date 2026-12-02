---
name: benchmarking
description: Ideas for optimizing LLM inference speed on a GPU cluster - which server facts to check first, and which scenarios to benchmark (random prompts, real-world text, PD). Use when planning benchmark scenarios or choosing a parallelism config.
---

# Optimizing Inference speed


## You first have to check the type of server you are in:
- Check amount of GPU cards per node
- Check amount of NICs per Node
- Check bandwidth speed of NICs
- Check bandwidth speed of Intranode connection (like NVLink)
- Check if the Nodes are of unified memory type (like GH200 that have fast C2C)
- Check Memory speed of GPU RAM and CPU RAM

## General ideas:
- We understand that TP can help in decode as it removes the memory bottleneck of loading the weights
- Always try to see if you can use options that help overlap work or communications (like dual batch overlap for EP)

## Choosing the suite (what to measure)
First choose what you want to measure, then the scenario (model and layout layers). The suites in `benchmarks/`:

| Suite | Load | What it shows |
|---|---|---|
| `standard.tsv` (random tokens) | 1 to 64 in flight | General speed of a layout: concurrency, prefill and decode shapes |
| `pareto-decode.tsv`, `pareto-prefill.tsv` | 1 to 256 in flight | Per user against per GPU (Pareto), one phase at a time |
| `poisson-decode.tsv` | 5 to 100 req/s | PD against a single deployment at a fixed offered load; queues show in TTFT |
| `poisson-agentic.tsv` (with `+agentic-prefill`) | 0.8 to 2.8 req/s | Agentic prefill after Inferact's PP study: 100K cached prefix plus about 10K new tokens, 1 token out |
| `poisson-mixed.tsv` | 0.5 to 3 req/s | Prompts of very different sizes (8K ± 75%) in the same steps |
| `agentx.tsv` | 1 to 8 sessions | Real coding-agent sessions: long prompts, prefix reuse, subagents, idle gaps |
| `standard-mixed.tsv` (mixed real text) | 1 to 64 in flight | Real text routes tokens to experts unevenly: MoE balance |
| `real-text-sources.tsv` | 16 in flight | The same shapes on each text source (web EN/DE/FR/ZH, code, math, chat), to see how much the source changes speed |
| `multi-turn.tsv` | 1 to 64 clients | Normal chat: shared prefix, growing history, prefix cache |
| `long-context.tsv` | 8 in flight | 32K, 128K and 256K prompts with 128 tokens out: long-context prefill and KV capacity (needs `+context-256k` for 256K) |
| `routing.tsv` (with `+routing-capture`, MoE only) | data, not timed | Which experts each token uses, per source, prefill and decode apart: hot experts, rank imbalance for every EP size, all-to-all fan-out, what EPLB would gain. Run once per model and weights before choosing an EP layout |

The `-c64`, `-c128` and `-c1024` variants of the Pareto sweeps add higher concurrency points.

- Random prompts:
  - Here the idea is we just check for speed (as the expert balancing should be somewhat uniform). We want to understand the TTFT, ITL, TPOT (can also visualize this as tok/s per user) that each parallelism config can get. 
    - For now we understand that in settings like CSCS Alps (https://docs.cscs.ch/) it seems it can be faster to have PP (https://inferact.ai/news/pipeline-parallelism-in-agentic-era) compared to EP as we don't have NVL72 and paying the internode bandwidth in each MoE layer compared to just in each PP is costly, so one needs to understand when the kernels become the bottleneck (like high concurrencies) so that now it is necessary to instead have all the gpus help in the work (like EP with MoE layers).
    - Measured on Chonk PD with Poisson arrivals (2026-11-30): PP4 decode has the best TPOT at low load but stops near 38k total tok/s; EP4 decode on the same 8 GPUs reaches about 56k, and loses speed more slowly as the load grows.
  - In random prompts PD doesn't make sense so we just want to see decode and prefill separate.
    - Exception: with Poisson arrivals (`poisson-decode.tsv`) PD separates the phases under a real offered load, and on Chonk it beat the single deployment by far in TTFT and throughput.
  - You also always need to check you are using the optimized kernels for that parallelism config
  - Closed-loop points with a fixed output length and few prompts per slot (prompts about 2× concurrency) move in waves: all requests start and end together, so high-concurrency points measure the waves, not steady throughput. Use Poisson arrivals for high load.
- Agentic:
  - `poisson-agentic.tsv` measures how fast new tokens on top of a long cached context get prefilled (TTFT against arrival rate). All its requests share one prefix, so it is kinder to the cache than real sessions.
  - `agentx.tsv` replays real sessions with their own histories and idle time; it needs a chat template (not the Apertus2 base models).
- Real world examples:
  - Here now we care about testing PD also, as it should now help because each prompt and expert balancing will vary
- Multi-turn chat:
  - Here we turn prefix caching on, to see how much each parallelism config reuses the earlier turns. vLLM sends each request to the DP engine with the least load (its running and waiting queues, https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html), not to the engine that has the conversation cached, so more engines get fewer cache hits (on GLM-5.3, TP2×DP8 got about 45–53% of the prompt tokens from the cache, against 79–88% on the single-engine TP4×PP4).

## Comparing setups
- Compare per GPU, or at equal GPUs, within the serving targets (TTFT < 1 s, mean and P99 ITL < 50 ms). A bigger layout can win on total throughput only because it has more GPUs, while a smaller one could be copied behind a load balancer.
- Always split TTFT into its two parts: the queue wait before the prefill starts (`server_mean_queue_ms`, `server_p99_queue_ms` in `summary.tsv`) and the prefill time once running (`server_mean_prefill_ms`). A TTFT that grows with load while the prefill time stays flat is queueing (no free sequence slot or step budget), not compute.
- The step budget (`max-num-batched-tokens`) caps the tokens of one step. A prompt longer than the budget takes several steps, so it sets TTFT and prefill throughput. Without PD, prefill chunks share steps with the running decodes, so a larger budget makes decode steps longer (check ITL and TPOT P99); with PD, the prefill role can take a large budget without that cost.
- Check that the harness is not the limit before you compare: one PD proxy process capped every PD setup near 13k output tok/s until the proxy ran several processes (`scripts/pd-proxy.py`).

## Finding the bottleneck
- The `diagnosis` skill (`.agents/skills/diagnosis/SKILL.md`): the bottleneck classes, the signals that separate them, the changes to try in order, a diagnosis order, speed-of-light floors and benchmark pitfalls, with sources.

## Agent notes
- Write what you learn from a run to its notes folder, not to the scratchpad: `$NOTES_ROOT/<notes.path>`, or `notes/<notes.path>` in this repository when `NOTES_ROOT` is unset (`notes.path` in the run's `manifest.json` is the run id).
- One `NOTES.md` per run, with timestamped entries: question and parent run, what you looked at (with paths), analysis (bottleneck and numbers against the peaks), verdict, next run. `notes/README.md` has the details.

## References
- https://vllm.ai/
- https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html
- https://github.com/eth-cscs/alps-extended-images
- https://docs.cscs.ch/
