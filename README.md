# GLM-5.3 inference on Alps

Reproducible vLLM serving and benchmarking for `zai-org/GLM-5.3` on Alps:

- NVIDIA GH200 over Slingshot/CXI;
- AMD MI300A over Slingshot/CXI.

Container images are selected by the accelerator platform profiles. CUDA jobs can instead use an
installed uenv as their software stack; the serving scenarios and vLLM configuration are unchanged.
Optional UCCL-EP, Mooncake, and offload components are enabled only by explicit scenarios.

## Software stacks

| Platform | Default stack | Model loader |
|---|---|---|
| GH200 | OCI image from [`config/platforms/cuda.env`](config/platforms/cuda.env) | Run:ai Model Streamer |
| MI300A | OCI image from [`config/platforms/rocm.env`](config/platforms/rocm.env) | Standard vLLM loader |
| GH200 uenv | Explicit `--uenv` reference and `--view` | Platform-profile loader |

For containers, job startup resolves `IMAGE_REF` through the registry and records its immutable OCI
digest. For uenvs, startup resolves the supplied reference through the local uenv repository and
records its immutable SquashFS digest. Resolution failures stop the job before serving.

The EDF remains the authoritative source for runtime environment variables. The launcher exports
its `[env]` table to every `srun` step. Container steps additionally receive the EDF through
`--environment`; uenv steps receive `--uenv` and `--view` instead. Model files use the EDF bind
mount in containers and their shared host path in uenvs.

### UCCL-EP overlay

GH200 container jobs use a newer UCCL-EP than the image provides. The image keeps vLLM, its
patches, and Mooncake (used for disaggregated prefill/decode and the KV store). Only the `uccl`
and `deep_ep` Python packages are replaced.

`config/platforms/cuda.env` pins the upstream commit in `UCCL_OVERLAY_COMMIT`. The overlay is
built by hand, once per commit and image, from the repository root:

```bash
./tools/build-uccl-overlay.sh
```

The build runs on one `normal` GH200 node inside the pinned image and writes a read-only
directory `uccl-<commit>-<image digest>` (first 12 characters of each) under `UCCL_OVERLAY_ROOT`
(Ritom scratch by default), with an `overlay.json` that records the commit, image, build flags,
and any patch from `tools/uccl-overlay/patches/`. The command does nothing when the directory
already exists. Rebuild by hand after changing `IMAGE_REF` or `UCCL_OVERLAY_COMMIT`: a job whose
overlay directory does not exist stops at start and points to this command, instead of loading
an overlay built for another image. After changing the build flags in
`tools/uccl-overlay/build.sh` or adding a UCCL patch, remove the old directory first; the
command prints how.

At job start, the launcher mounts the overlay read-only and puts it first on `PYTHONPATH` for the
vLLM processes. Each node's runtime record stores the overlay's commit, image digest, build flags,
and patches, and the record is invalid if `uccl.ep` or `deep_ep` load from another location.
Benchmark experiment fingerprints therefore separate overlay runs from image-only runs.

Set `UCCL_OVERLAY_COMMIT=` (empty) to use the image's UCCL. uenv jobs do not use the overlay,
because it is built against the container's PyTorch.

### Runtime patches

Fixes that upstream has merged but the image does not have yet are applied as git patches when
a job starts, without rebuilding the image. `RUNTIME_PATCHES` in `config/platforms/cuda.env` lists
the patch files under `patches/`, separated by spaces and applied in order:

| Patch | What it fixes | In upstream from |
|---|---|---|
| `vllm/0001-pr60735-deepep-ht-dbo-record-stream.patch` | DBO with DeepEP high-throughput: an illegal memory access in `ep_scatter` (seen as a hang of all ranks with 2048-token steps) | vLLM 0.33 ([#60735](https://github.com/vllm-project/vllm/pull/60735)) |
| `vllm/0002-numa-bind-workers-to-cpu-nodes.patch` | `numa-bind` bound each worker's memory to its own CPU node, so online FP8 loading (BF16 weights held while quantizing) was killed; binds to every CPU node instead | ours |
| `vllm/0003-pr48659-dbo-ubatch-attn-metadata-cache-key.patch` | DBO with FlashAttention: the second microbatch reused the first one's attention metadata. It ran with wrong sequence lengths, and a step whose second microbatch has more requests failed in a DBO thread (seen as a hang of all ranks at 32,640-token prompts with 4,096-token steps) | not yet ([#48659](https://github.com/vllm-project/vllm/pull/48659), open) |

The directory of a patch names the package it targets, and the patch uses that project's own
repository paths, so `git format-patch` output from upstream works unchanged. To add one:

```bash
gh api repos/vllm-project/vllm/commits/<sha> -H "Accept: application/vnd.github.patch" \
  > patches/vllm/0002-<short-name>.patch
```

On every node, `scripts/serve-worker.sh` runs `scripts/runtime-patches.py` inside the container
before vLLM starts. The container layer is writable and belongs to the job alone, so the image
never changes. Each patch is applied when it applies cleanly and skipped when the image already
contains it, for example after an image update to a release with the fix. Otherwise the node
stops with git's reason before vLLM starts. Files of the patch outside the package, such as
tests, are ignored. `logs/run-<job>/patches-<role>-node<N>.json` lists each patch with its hash,
its result (`applied` or `already-present`), and the hashes of the patched files. The runtime
record and the benchmark provenance carry the same list, so results show which code they ran.

Set `RUNTIME_PATCHES=` (empty) to run the image unpatched. uenv jobs skip the patches, because a
uenv's packages are read-only; the status file records the skip.

## Repository layout

| Path | Purpose |
|---|---|
| `config/platforms/` | Image, EDF, loader, NUMA, and runtime defaults for each accelerator platform |
| `config/scenarios/` | Declarative, composable serving scenarios |
| `edf/` | Container definitions and authoritative per-platform runtime environment |
| `scripts/submit-serve.py` | Scenario- and software-stack-aware Slurm submission entrypoint |
| `sbatch/serve.sbatch` | Multi-node serving and benchmark workload |
| `sbatch/download.sbatch` | Resumable model download job |
| `benchmarks/` | Standard short-context and production-parity long-context suites |
| `tools/vllm-multi-turn/` | vLLM's multi-turn chat benchmark, vendored for multi-turn suite points |
| `scripts/client-env.sh` | Installs benchmark clients (AgentX) with uv into a RAM-backed environment at run time |
| `results/` | Versionable benchmark records |
| `notes/` | Agent notes on each run, one folder per run id (`notes/README.md`) |
| `logs/` | Ignored Slurm, server, smoke, and cache logs |
| `tools/install-bencher.sh` | Pinned repository-local Bencher CLI installer |
| `tools/build-uccl-overlay.sh` | Builds the pinned UCCL-EP runtime overlay for the CUDA image |
| `patches/` | Git patches applied to the image's packages at job start (`scripts/runtime-patches.py`) |

## Prerequisites and model

Install `uv` once. Host-side Python uses a managed Python 3.12 because the compute-node system
Python is too old for the scripts; no virtual environment is required.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install the Hugging Face CLI once:

```bash
uv tool install 'huggingface_hub[cli]'
```

Run submission commands from the repository root. The wrapper always passes
`--uenv-passthrough=ignore`: an active submitter uenv is never inherited, because serving uses the
repository EDF.

The native FP8 checkpoint is pinned to revision
`aca966e4e02791568aa6a4ced368624b3d897f42` and is approximately 704 GiB. Download it to the
default ignored directory, `models/GLM-5.3`:

```bash
sbatch sbatch/download.sbatch
```

Download progress is written to `logs/download-<jobid>.out` and failures to
`logs/download-<jobid>.err`. The download is resumable. Set `MODEL_REVISION` deliberately when
testing another revision.

Serving defaults to `models/GLM-5.3`. A different checkpoint must be visible from every allocated
node:

```bash
./scripts/submit-serve.py --model /path/to/checkpoint
```

The EDF mounts the resolved host directory read-only at `/models/GLM-5.3`. `MODEL_CONTAINER` may
override that absolute container path when an image requires a different location.

### Model profiles

`--model-profile` selects the model. Each profile is `config/models/<profile>.env`: the
checkpoint, the container path, the image and the API. A profile can also have a
`<profile>.json` server layer. That layer comes after the platform defaults and before the
scenario layers. A `null` value in it leaves the option out, and `tensor_parallel_sizes` limits TP.

| Profile | Model | Image | API |
| --- | --- | --- | --- |
| `glm-5.3` (default) | GLM-5.3; its settings are in `baseline.json` | `config/platforms/cuda.env` | chat |
| `chonk` | Apertus2 Chonk: TP1 only (7 KV heads), 4 nodes | `vllm-apertus2-v031-cuda` (vLLM 0.31, [alps-extended-images#67](https://github.com/eth-cscs/alps-extended-images/pull/67)) | completions |
| `megachonk` | Apertus2 Megachonk: 8 nodes at least | as `chonk` | completions |
| `chonk-fp8`, `megachonk-fp8` | The same models from block-FP8 checkpoints ([swiss-ai/hfconverter#8](https://github.com/swiss-ai/hfconverter/pull/8)): routed and shared experts and dense MLPs in FP8, 128x128 blocks | as `chonk` | completions |

```bash
./scripts/submit-serve.py --model-profile chonk --benchmark-suite benchmarks/standard.tsv
```

The Apertus2 checkpoints are base models without a chat template. Their profiles use raw
`/v1/completions`. Random-token suites run as they are. Real-text suites need prompt files cut to
raw token counts with the model's tokenizer, in the profile's `DATASET_DIR` (see
[Real-text prompts](#real-text-prompts)). The harness refuses multi-turn and AgentX points for them,
because those clients send chat requests. They pin their own UCCL
overlay (UCCL main 1c9e39bb, built with `MODEL_PROFILE=<profile> tools/build-uccl-overlay.sh`) and
apply the runtime patches `0001`, `0002` and `0003` (see [Runtime patches](#runtime-patches)).
`0002` is for online FP8: vLLM's `numa-bind` binds each worker's memory to its own CPU node, and
online FP8 holds a worker's BF16 weights while it quantizes them (about 105 GiB per worker for
Megachonk TP4 x PP4 on ~120 GiB nodes), so a bound worker was killed. The patch binds each worker
to every CPU node; a preferred policy would spill into the GPUs' HBM nodes on GH200 instead.

## Scenarios

`scripts/scenario.py` resolves layers in this order: `config/scenarios/baseline.json`, the selected
`config/platforms/<platform>.json`, then scenario components from left to right. Platform defaults
own the common CUDA and ROCm NUMA maps, CUDA's 0.88 memory budget, and
`VLLM_ROCM_USE_AITER=1`. A scenario component can still override those defaults; its selected
`platform_overrides` layer is applied immediately after that component's general settings. The
resolver then validates platform and topology constraints and emits the exact vLLM YAML plus
`scenario.env`.

Each layer's `description` says what it changes and why, with the jobs behind it. List them:

```bash
for f in config/scenarios/*.json; do echo "$(basename "$f" .json): $(jq -r .description "$f")"; done
```

`production` tracks the active vLLM parameters in `glm-5-3-fp8_tp_dp.yaml`: FlashMLA sparse
attention, DCP=4 with `ag_rs`, custom all-reduce enabled, MTP=1, and EPLB and Mooncake disabled.
The benchmark image, Slurm runtime, network environment, and resource settings remain owned by
this repository's platform configuration rather than the Kubernetes deployment.

The resolver rejects the incompatibilities it explicitly encodes; ordered overlays otherwise use
normal last-component-wins deep-merge semantics. On ROCm, `uccl-ll` uses 0.70 GPU memory
utilization and eager execution. On CUDA, `uccl-ht` pins DeepGEMM because automatic selection
chose FlashInfer CUTLASS and stalled distributed engine initialization; the working path used
DeepGEMM with `DeepEPHTPrepareAndFinalize`. DeepEP HT and LL both need DeepGEMM on CUDA, so
`uccl-ht`, `uccl-ll`, and both `disaggregated-pd` roles pin it. ROCm retains its platform-native
MoE selection. Use `moe-deep-gemm` to pin DeepGEMM in other CUDA runs.

DeepEP low-latency sizes its RDMA buffers from `max-num-batched-tokens`: for GLM-5.3 about
12.6 MB per token per GPU, so a 1024-token budget took about 12 GiB from the KV cache (job
5037516 ran out of memory at 2048). A decode step carries one token per running sequence, so the
PD decode roles, which never prefill, set the budget equal to their sequence cap (16 or 32). The
single-mode LL scenarios (`uccl-ll`, `uccl-ll-tp4`) use 256 tokens: their engines also prefill,
and with every slot decoding a budget equal to the slots would leave almost no tokens for a new
prompt. 256 keeps room for prefill, keeps the buffer at about 3 GiB, and lets every slot fit in the
KV cache. The resolver (`size_low_latency_steps` in `scripts/scenario.py`) raises the budget to
`max-num-seqs x (1 + speculative tokens)` when a later layer adds sequences or MTP tokens, as
vLLM requires, and keeps a larger explicit budget such as the one-million-token profile's 1024.

`uccl-ll+million-context` records the attempted native 1,048,576-token target on four GH200 nodes;
it is a failure reproducer, not a supported serving profile. Job 5037564 measured only
15.86 GiB/GPU available for KV cache without offload, versus 52.68 GiB required, and estimated a
315,776-token ceiling. Job 5037589 tried 42 GiB/GPU of UVA weight offload, reached
405,443,520 KiB (about 387 GiB) step RSS while loading, and was OOM-killed. Job 5037650 accepted
a 40 GiB native CPU KV-offload configuration but applied the same local-KV startup check:
15.85--15.87 GiB available and an
estimated 315,392--315,904-token ceiling. Native KV offload therefore did not extend the maximum
single active request on this vLLM/model path.

The existing `mooncake-cpu` component is complementary, not a demonstrated solution to this
limit. Its `MooncakeStoreConnector` externalizes reusable prefix blocks and currently has
`enable_offload=false`; it does not satisfy the observed startup requirement that one active
`max-model-len` request fit local KV capacity. Do not combine it with the reproducer until active
single-request paging is supported and verified.

Evidence from the predecessor investigation found the high-throughput backend unsuitable for
decode, but `uccl-ht` remains available as a prefill-heavy experiment on either platform.
`disaggregated-pd` uses high throughput for prefill and low latency with 0.90 CUDA memory
utilization for decode. A decode step carries one token per running sequence, so decode sets
`max-num-batched-tokens` equal to `max-num-seqs` (16); DeepEP LL sizes its buffers from that cap.

## Submit serving

Use the wrapper rather than invoking `sbatch/serve.sbatch` directly. It resolves the scenario
before submission and requests the correct allocation.

```bash
./scripts/submit-serve.py
```

Node selection follows the scenario constraints:

- exact-size scenarios request their required node count;
- scalable scenarios default to `min_nodes` and accept `--nodes`;
- `disaggregated-pd` derives its allocation from its prefill and decode role counts.

Examples:

```bash
./scripts/submit-serve.py --scenario uccl-ll
./scripts/submit-serve.py --scenario uccl-ll+eplb --nodes 8
./scripts/submit-serve.py --scenario uccl-ll+million-context --smoke-only --time 04:00:00
./scripts/submit-serve.py --scenario production
./scripts/submit-serve.py --scenario disaggregated-pd
./scripts/submit-serve.py --platform rocm
```

To use the installed vLLM 0.31 uenv on GH200 instead of the CUDA container:

```bash
./scripts/submit-serve.py \
  --scenario baseline \
  --platform cuda \
  --uenv 'vllm/0.31:rc1@daint%gh200' \
  --view vllm \
  --smoke-only
```

`--view` defaults to `vllm` when `--uenv` is supplied. The wrapper continues to pass
`--uenv-passthrough=ignore` to `sbatch`, so an unrelated uenv active in the submitting shell cannot
leak into the allocation.

Common Slurm overrides are explicit wrapper options:

```bash
./scripts/submit-serve.py --platform rocm --nodes 8 \
  --account csstaff --partition <partition> --time 02:00:00
```

The default CUDA allocation is four nodes with four GPUs each:

```text
TP = 2
DP = 8
EP = DP x TP = 16
```

Distributed serving steps use `--distribution=block:cyclic` and leave Slurm CPU binding disabled;
vLLM binds accelerator workers to their local NUMA resources. Container runs use
`--environment=<edf>`; uenv runs use `--uenv=<reference> --view=<view>`.
The default single service uses all allocated nodes; its OpenAI-compatible endpoint is served on
port 8000 of the first allocated node. After readiness, the job performs one real chat completion.
Without a benchmark suite or `--smoke-only`, the server remains active until the job is cancelled.

Logs are split by purpose:

```text
logs/serve-<jobid>.out       Slurm standard output
logs/serve-<jobid>.err       Slurm standard error
logs/run-<jobid>/            Scenario, per-node runtime, server, smoke, and cache records
```

Scenario materialization writes one complete vLLM YAML per role-local node under
`logs/run-<jobid>/scenario/`, for example `vllm-single-node0.yaml` or
`vllm-decode-node3.yaml`. Each file includes the model, topology, coordinator, rank, and API
settings used by that process. Workers launch only `vllm serve --config <node-yaml>`; no vLLM
settings are appended by the Slurm launcher.

## Run the standard benchmark

Pass the suite to the submission wrapper. The job exits after readiness, smoke completion, cache
publication, and all benchmark points complete.

```bash
./scripts/submit-serve.py --benchmark-suite benchmarks/standard.tsv
./scripts/submit-serve.py --platform rocm \
  --benchmark-suite benchmarks/standard.tsv
```

The standard suite contains 11 points:

- concurrency scaling at 1024 input and 128 output tokens;
- prefill scaling at concurrency 8 with 1K, 4K, and 16K input tokens;
- decode scaling at concurrency 8 with 128, 512, and 1024 output tokens.

Its closed-loop points, and those of `pareto-decode.tsv` and `pareto-decode-c1024.tsv`, send
`max(128, 10 × concurrency)` prompts and spread prompt and answer lengths by ±20%
(`input_range_ratio`, `output_range_ratio`; prefill points spread only the prompts). With about
two prompts per slot and fixed answers, requests that start together also end together, and a
point measures those waves instead of steady throughput (Chonk PD at 512 and 1,024 in flight,
jobs 5489503-5489505). SemiAnalysis InferenceX sends 10 × concurrency prompts with spread lengths for the
same reason. The lengths are means, so earlier runs of these suites are not exactly comparable.

The long-context suite preserves the standard suite for historical comparison and separately tests
32K, 128K, and 256K input contexts with 128 output tokens at concurrency 8. Run it against the
four-node TP=4/DCP=4 production-parity scenario, whose 1,048,576-token context limit,
32-sequence scheduler, and 4096-token batch cap match the external deployment's active vLLM
parameters:

```bash
./scripts/submit-serve.py --scenario production \
  --benchmark-suite benchmarks/long-context.tsv --time 08:00:00
```

Long-context points retain 128 requests so their p99 values have the same meaning as the
standard suite. As random-token points they get one measured pass (see below); the eight-hour
allocation was sized for three.

### Real-text prompts

Random token IDs do not route through the experts like real text. `benchmarks/standard-mixed.tsv`
repeats the 11 standard shapes with `dataset=mixed`: real prompts taken in turn from English,
German, French, and Chinese web text (FineWeb-Edu, FineWeb-2), code (InstructCoder), math
(NuminaMath-CoT), and chat (WildChat-1M). Keep the random suite as the control; a difference
between the two suites for one scenario is the effect of real routing.

`benchmarks/real-text-sources.tsv` adds `prefill-4k`, `decode-512` and `conc-c16` on each source
alone (`dataset=web_en`, `web_de`, `web_fr`, `web_zh`, `code`, `math` or `chat`), after the 11
mixed points, to show how much the source of the text changes a setup's speed.

Build the prompt files once on a login node, which has internet access. Each prompt has exactly
the point's input length under the chat template:

```bash
./scripts/make-dataset.py --tokenizer models/GLM-5.3 \
  --lengths 256 1024 4096 16384 --out-dir datasets
for source in web_en web_de web_fr web_zh code math chat; do
  ./scripts/make-dataset.py --tokenizer models/GLM-5.3 --source "$source" \
    --lengths 256 1024 4096 --out-dir datasets
done
./scripts/submit-serve.py --benchmark-suite benchmarks/standard-mixed.tsv
```

For a model without a chat template (`MODEL_API=completions`), build the files with
`--no-chat-template` into the directory that its profile names in `DATASET_DIR`. Each prompt then
has exactly the point's input length as raw text, which is what `/v1/completions` sends, and the
build record says `"chat_template": false`. The harness runs real-text points for such a model
only from files with that record. Token counts depend on the tokenizer, so each tokenizer needs its own directory:

```bash
./scripts/make-dataset.py --tokenizer <megachonk checkpoint> --no-chat-template \
  --lengths 256 1024 4096 16384 --out-dir datasets/megachonk
./scripts/submit-serve.py --model-profile megachonk-fp8 --benchmark-suite benchmarks/standard-mixed.tsv
```

A point reads `<DATASET_DIR>/<dataset>-in<input_len>.jsonl` (default `datasets/`) through vLLM's `custom` dataset. The run
stops before serving traffic if a file is missing or has fewer prompts than the point needs, and
the manifest records each file's SHA-256. `datasets` can be a symlink to scratch storage that the
EDF mounts. The files are not in git: they are generated, and they hold text from third-party
datasets under their own licences.

### Multi-turn chat

`benchmarks/multi-turn.tsv` sends whole conversations instead of single requests, so it measures
how prefix caching and KV capacity hold up as each conversation's history grows. Its points set
`driver=multi-turn`, which runs vLLM's multi-turn chat benchmark (`tools/vllm-multi-turn`, from
vLLM v0.31.0) through `scripts/multi_turn.py`.

Each conversation has 10 user turns of 512 tokens and 10 answers of 256 tokens, after a
2,000-token prefix shared by all conversations (like a system prompt) and 3,000 tokens of its
own. Every turn resends the whole history, up to about 12,700 tokens, which fits the 32K context
of the default scenarios. The points step concurrency (clients, one request in flight each) from
1 to 64, with twice as many conversations open as clients, so finished turns wait in the KV cache
for their next turn.

The conversations are cut from a plain-text book, The Count of Monte Cristo (Project Gutenberg
#1184). The suite reads the Hugging Face copy in `sedthh/gutenberg_english` (row 892), which has
the Gutenberg licence header and footer removed, as `datasets/monte-cristo-hf.txt`; it is not
byte-identical to gutenberg.org's `pg1184.txt`, hence the separate name. Fetch it once on a login
node:

```bash
uv run --no-project python - <<'PY'
import json, urllib.parse, urllib.request
where = urllib.parse.quote('"METADATA" LIKE \'%"text_id": 1184,%\'')
url = ("https://datasets-server.huggingface.co/filter?dataset=sedthh/gutenberg_english"
       f"&config=default&split=train&where={where}&length=1")
row = json.load(urllib.request.urlopen(url, timeout=180))["rows"][0]["row"]
assert json.loads(row["METADATA"])["text_id"] == 1184
open("datasets/monte-cristo-hf.txt", "w", encoding="utf-8").write(row["TEXT"])
PY
./scripts/submit-serve.py --scenario prefix-caching \
  --benchmark-suite benchmarks/multi-turn.tsv
```

Run it with `prefix-caching` composed into the scenario (also for PD, e.g.
`disaggregated-pd+prefix-caching`); without it every turn prefills the whole history again.
Each invocation reads the book from its own seeded offset, so no pass or point finds another's
prefixes in the cache. The manifest records the seed, the offset, the generated conversation
config, and the prefix-cache hits and queries of each engine role for each invocation (read from
`/metrics`, from both roles in PD). With several data-parallel engines (TP2 x DP8), vLLM places
each request by load, not by prefix, so a conversation's next turn often runs on an engine that
does not hold its history; the server's hit count shows how much of the cache was used. Each
answer has exactly `output_len` tokens (`ignore_eos`), reasoning included: the run fails if
the server's count for any request differs. The request count is exact.

### Poisson arrivals and shared prefixes

Four optional suite columns change how a random-token point sends its requests:

- `request_rate`: requests start as a Poisson process at this many requests per second
  (`vllm bench --request-rate`); `concurrency` is then only a cap.
- `input_range_ratio` r: prompt lengths spread evenly over `input_len` × [1 − r, 1 + r], so steps
  of different sizes meet in one point.
- `output_range_ratio` r: answer lengths spread the same way over `output_len` × [1 − r, 1 + r],
  so requests that start together do not all end together.
- `random_prefix_len`: the same random prefix of this many tokens goes before every prompt of the
  point (`--random-prefix-len`). With prefix caching on, it becomes a shared cached prefix, and
  `input_len` is then the new part only. vllm bench draws the prefix after the prompt lengths from
  one seeded generator, so two points share a prefix only when they have the same prompt count.

`benchmarks/poisson-mixed.tsv` sends 8k prompts (±75%) with 256 tokens out at 0.5 to 3 requests
per second. `benchmarks/poisson-agentic.tsv` sends a 100K shared prefix plus 7.5K to 12.5K new
tokens at 0.8 to 2.8 requests per second; run it with `+agentic-prefill` (128K context, prefix
cache on, 16,384-token steps, at most 8,192 tokens of one request per step).

### AgentX: recorded coding-agent sessions

`benchmarks/agentx.tsv` replays real Claude Code sessions with the
[AgentX harness](https://github.com/SemiAnalysisAI/agentx-harness) (a fork of NVIDIA AIPerf):
long, growing prompts (median 142K tokens), short answers, more than 96% prefix reuse, subagents,
and the recorded idle time between turns. Its points set `driver=agentx` and name a public
dataset, the number of sessions replayed at once (`concurrency`, each with its subagents), and
the seconds of replay per measured pass (`duration`) and in the warmup pass (`warmup_duration`).
The harness refuses replays shorter than 900 seconds, so the suite parser does too.

The harness is not in the vLLM image. When a suite has AgentX points, `scripts/benchmark.py`
installs the pinned version from `scripts/agentx.py` with `uv pip install` into container `/tmp`
(RAM) before the first point; `scripts/client-env.sh` does the install. uv's package and Python
caches and the downloaded traces stay in `CLIENT_CACHE`
(default `/ritom/scratch/cscs/$USER/alps-vllm-benchmarks/client-cache`), so after the first job
the install takes seconds. Right after the install, the benchmark process (on node 0) downloads
the suite's traces. This is the only step that goes to the Hugging Face Hub: the replays keep the
job's `HF_HUB_OFFLINE=1` and read the cache. Nothing needs to be set up beforehand.

The server must fit the dataset's context (256K for the `_256k` datasets) and keep prefix caching
on; `production` (512K context, prefix caching) does both:

```bash
./scripts/submit-serve.py --scenario production \
  --benchmark-suite benchmarks/agentx.tsv --time 06:00:00
```

Each point runs a 15-minute warmup and one 15-minute measured pass, the shortest replays the
harness accepts (`passes` 1 in the suite: over three passes on GLM-5.3, throughput varied by at
most 0.4% and TTFT by 2-9%), so the three points take about an hour and a half, plus a few minutes
for the first download (569 MB) and corpus rebuild. The summary maps AIPerf's TTFT, inter-token
latency and throughput onto the usual columns. Each pass's record in the manifest adds the output
tokens per second each session sees (`output_tok_s_per_user`: avg, p50, p90, p99; AIPerf's
interactivity) and AgentX's `submission_valid` flag where it sets one; `raw/` keeps the full
`profile_export_aiperf.json`.

Every point uses deterministic greedy sampling (`temperature=0`) with random prompt generation seeded
to zero. Each measured repetition contains at least 128 requests (10 × concurrency above 12), so every
reported p99 is derived from at least 128 request observations.

The benchmark requires the server `/tokenize` endpoint, verifies raw and chat-template tokenization
before measurement, and fails if measured input-token totals differ from the expected
post-template lengths. `summary.tsv` records both requested `input_len` and
`effective_input_len`.

Before measurement, the harness runs every suite point once with the same input/output lengths,
concurrency, seed, and sampling settings but an explicit smaller `warmup_prompts` count. The
standard suite uses `min(prompts, max(16, 2 * concurrency))`: at least two concurrency waves and
at least 16 requests, without paying for statistically meaningful sample counts in an unmeasured
phase. This full shape pass retains every suite shape and at least two scheduler waves; its
diagnostic results are retained under `warmup/`.

Measurement then runs each point's measured passes. Random-token points get one pass: from
2026-11-20 to 2026-11-30, their total tok/s varied by a median 0.6% between passes (P90 4.7%,
1,081 points). Real-text, multi-turn and AgentX points get `--repetitions` passes (default 3). A
suite's optional `passes` column sets the count of one point: `standard.tsv` gives its `decode-*`
points three, because PP layouts land on one of two TPOT levels per pass at 8 requests in flight
(Chonk TP1×PP4 `decode-512`: 21.6, 15.1 and 15.1 ms, job 5447761), and `multi-turn.tsv` and
`agentx.tsv` give their points two. The passes run suite-wide: pass 2
runs every point that has a second pass, and so on. `summary.tsv` reports the arithmetic mean and,
with two passes or more, the sample standard deviation of each run-level metric (blank for one
pass); `repetitions` is the point's pass count. `bencher.json` publishes that mean, with
`lower_value` and `upper_value` one sample standard deviation below and above it when there is
one.

Around every warmup and measured invocation the harness also reads vLLM's `/metrics` from the
engines (the server, or both roles in PD; the proxy has none) and keeps the difference. The
client sees only the whole TTFT; the server splits it into the time a request waited before it
started running (`vllm:request_queue_time_seconds`) and its prefill
(`vllm:request_prefill_time_seconds`). It also records how long each request spent decoding
(`vllm:request_decode_time_seconds`), from its first output token to its last. The manifest
records mean and estimated p50/p90/p99 of these and of the server-side TTFT for every repetition
and engine role, with prefix-cache counts; `summary.tsv` adds `server_mean_queue_ms`,
`server_p99_queue_ms` and `server_mean_prefill_ms` (the prefill role in PD) and
`server_mean_decode_ms` (the decode role in PD). Percentiles come from vLLM's histogram buckets, so they are approximate.

Slurm output uses UTC `[status ...]` lines for scenario materialization, worker launch, readiness,
smoke, cache publication, and benchmark phases. Readiness reports once per minute. Every warmup,
measurement, or cache-publication subprocess reports a heartbeat every 60 seconds and a completion
line with elapsed time.

Each completed run is written under `results/<run-id>/`:

```text
manifest.json                    Run state, provenance, topology, commands, and fingerprints
summary.tsv                      Human-readable metrics for every point
bencher.json                     Bencher custom-measure payload
submitted-batch-script.sbatch    Exact Slurm spool script executed by the job
raw/<point>/repetition-<n>.json  Original vLLM result for each measured repetition
warmup/<point>.json              Unmeasured full-suite warmup result for each point
```

### Reasoning chat (WildChat) and agentic coding sessions

The chat, agentic and RL suites follow the workload profiles of [Benchmarking Workload Profiles for LLM Serving](https://datatracker.ietf.org/doc/html/draft-mondal-llm-serving-workload-profiles-00) (IETF draft-mondal-llm-serving-workload-profiles-00, April 2026, individual and informational, expired October 2026): CHAT with REAS outputs (chat), AGNT (agentic), batch mode with REAS (RL). We differ from it in three places: the TTFT target is 2 s, not its informative 500 ms; chat replays WildChat's own conversation depths (4.3 exchanges on average) instead of fixed depths 1, 5, 10 and 20; and the draft has no RL rollout profile, so the RL suites follow swiss-ai/rl-infra and NeMo-RL.

Both run through the multi-turn driver and need a chat template; for a base model (the Apertus2
checkpoints) add the `chat-template-plain` layer, and `prefix-caching`, as real chat reuses its
history:

- `benchmarks/chat.tsv` replays real conversations from WildChat-1M (`source=conversations`;
  4,000 non-toxic conversations with at least two exchanges: 4.3 on average, p90 8) as a
  reasoning model serves them: every answer generates its own length (lognormal, median 2,500,
  cap 8,192: thinking plus answer), while the history keeps WildChat's answer, the visible answer a
  chat client sends back. A shared 2,000-token system prompt opens every conversation. Clients
  wait 20 s on average (Poisson) before each request. Built by
  `scripts/make-chat.py --tokenizer <checkpoint> --out-dir datasets`.
- `benchmarks/agentic.tsv` generates coding-agent sessions with the length distributions of
  `benchmarks/conversations/agentic-coding.json` (`lengths` column), measured on Swiss AI's and
  NeMo-RL's agentic coding RL: a shared 5K system prompt with tools, a 250-1.5K issue, then 10-35
  turns of a generated tool call (p50 300, cap 6,144) and a tool output (p50 250, p99 about 5.6K,
  cap 8,192), 3 s of tool time between turns. Sessions stay under about 55K tokens, so add
  `context-64k`. The SemiAnalysis traces of `agentx.tsv` peak at 222K tokens (median); 8 of their
  393 sessions fit in 64K.

```bash
B=min-nodes-1+seqs-256+moe-triton+steps-16384+prefix-caching+chat-template-plain
./scripts/submit-serve.py --model-profile chonk-fp8 --scenario $B --nodes 1 --benchmark-suite benchmarks/chat.tsv
./scripts/submit-serve.py --model-profile chonk-fp8 --scenario $B+context-64k --nodes 1 --benchmark-suite benchmarks/agentic.tsv
```

### RL agentic: one step of coding-agent episodes

`benchmarks/rl-agentic.tsv` (driver `agentic-rollout`, `scripts/agentic_rollout.py`) runs the
generation of one GRPO step of a coding agent: coding tasks sampled 8 times, all episodes at once
(one point caps them at 200 in flight, as an RL framework caps its sandboxes). An episode is a chain
of turns on raw `/v1/completions` (base models need no chat template): the history, then exactly the
turn's tokens at temperature 1; the tool runs for its tool time and its output joins the history.
`scripts/make-agentic-rollouts.py --tokenizer <checkpoint> --out-dir datasets` builds the episodes:
turns median 20 (cap 30, swiss-ai/rl-infra Harbor), generated tokens per turn median 300 and tool
output median 250 (NeMo Gym SWE RL), tool time from the AgentX traces' gaps between turns (median
2.0 s) plus test runs on 10% of the turns (median 15 s), a shared 5K system prompt, and a 32K
context that ends 13% of the episodes early. The step ends with its slowest episode; the speed
axis is 1000 / P99 TPOT, as for rollout points.

### Pretraining evals: a share of a real eval pass

`benchmarks/eval.tsv` replays the pretraining evals as lm-evaluation-harness sends them to a vLLM
server (`local-completions`, `/v1/completions`, no streaming): log-likelihood scoring (context plus
one answer choice per request, `echo` with prompt log-probabilities, one generated token), greedy
and sampled generation (GSM8K, MATH, HumanEval, MBPP) and Uncheatable bits per byte. The requests
come from one real pass, fixed as the reference: Megachonk 114200 EMA-10 alpha 0.01 (392,120
requests: 97% scoring, about 144M prompt tokens, 2.27M generated). `scripts/make-eval-requests.py`
builds `datasets/eval-megachonk-114200-ema10-alpha0p01.jsonl` from that pass's saved samples (text,
so it serves any model; generations keep the token counts they had).

Its points set `driver=eval` (`scripts/eval_replay.py`): one stream per harness process (English
0/5/10-shot, multilingual, GSM8K, MATH, code, Uncheatable), `concurrency` requests in flight per
stream (the harness uses 32), longest prompts first, and `share` of each task's questions (0.1:
38,607 requests), the same ones every run; a generation produces exactly its reference length. It is
batch work: the frontier counts input and output tokens per GPU over the pass, against the speed of
the slowest generations, which finish it. The record keeps each stream's time.

### RL rollouts: one training step's generation

`benchmarks/rl-coding.tsv` and `benchmarks/rl-reasoning.tsv` replay the generation of a GRPO-style
training step, as swiss-ai/rl-infra and NeMo-RL run it: every prompt 16 times (the group) as
separate requests, each sampled (temperature 1) to its own length up to a cap, the whole step
sent at once. The step ends when its slowest rollout ends, so the long tail matters as much as
throughput; in asynchronous RL, the time one rollout takes also sets how stale its samples are.

Their points set `driver=rollout` (`scripts/rollout.py`) and name a rollout file, the requests in
the step (`prompts`, whole groups) and the warmup requests. vllm bench serve sends them with each
request's own output length (`--output-len -1`, `ignore_eos`) in file order, and its `duration`
is the step time. Every invocation takes the next unused rows of the file, so no two share a
prompt. The frontier judges a rollout point by the speed of its slowest rollouts (1000 / P99
TPOT) against output per GPU over the whole step; it has no latency target.

`scripts/make-rollouts.py` builds the rollout files (in `datasets/`, for the profile's tokenizer):

| File | Prompts | Output (lognormal, capped at 16,384) |
|---|---|---|
| `rl-coding-16k` | competitive programming, rl-infra's main coding task (p50 549 tokens, max 2.1K) | median 8,192, mean 9.0K, 12% at the cap |
| `rl-reasoning-16k` | DAPO-Math-17k (p50 129 tokens) | median 5,500, mean 7.0K, 11% at the cap |

```bash
T=<checkpoint>  # its tokenizer counts the prompt tokens
scripts/make-rollouts.py --source coding --tokenizer $T --median 8192 --sigma 0.6 --cap 16384 \
    --name rl-coding-16k --out-dir datasets
scripts/make-rollouts.py --source math --tokenizer $T --median 5500 --sigma 0.9 --cap 16384 \
    --name rl-reasoning-16k --out-dir datasets
```

### Profiles: where the step time goes

Every server starts with vLLM's torch profiler armed (`TORCH_PROFILE=1`, CUDA and CPU activity;
`TORCH_PROFILE_CPU=0` drops the CPU side); armed but idle it records nothing and costs nothing. CPU
activity is what makes vLLM label each step in the trace with the requests, tokens and KV lengths
it scheduled in prefill and decode; it adds the profiler's own host cost to the window, so host-side
gaps in a window are an upper bound (the step log below has the step times without a profiler). After the last measured pass, `benchmark.py`
replays the suite's lowest- and highest-load points (`PROFILE_POINTS` names others, or `none`).
Driver points replay with their own driver and fresh prompts: a rollout point its whole step, a
multi-turn point fresh conversations, an eval point its warmup share; AgentX points are not
profiled (a replay lasts at least 15 minutes). The server's gauges (`/metrics`, every 0.25 s) decide
when windows open:

- **peak:** when every engine runs its sequence cap, or the running requests have stopped growing
  for 3 s; a rollout waits at least 60 s first (its requests all start at once, and the first minute
  is their prefill). If the running requests start to fall first, the window opens at once
  (`after-peak`). PD runs, whose roles set their caps in their own configs, use the plateau rule.
- **drain**, for points whose load ends (rollout, agentic rollout, eval): when the running requests
  fall to 25% of their highest with none waiting, the slow tail of the step or pass.

In each window every worker records `TORCH_PROFILE_STEPS` (50) engine steps, with kernels inside
CUDA graphs, NCCL/DeepEP kernels and idle gaps, as one Chrome trace per rank (Perfetto opens them).
A window is over when its trace files stop appearing; if the replay ends first, the window is
stopped so the steps it recorded are kept. The manifest records each window's kind, trigger, start
time and the gauges at its start and end, and the replay's gauges are kept in
`raw/<point>/profile-gauges.jsonl`. nsys records one window per run: the peak. The windows come last because after
one, TTFT stays about 11% higher at low load. Traces go to `$PROFILE_ROOT/run-<job>/` (by default
`/ritom/scratch/cscs/$USER/alps-vllm-benchmarks/profiles`, gzipped after the run); the manifest's
`profiles` records the path relative to that root, each window and any failure, which does not fail
the run (`scripts/profiling.py`).

`trace_summary.py` writes `summary.json` per run: per rank and window, busy time, kernel time by
class (copies and memsets as `copy`), idle gaps (a histogram from 5 µs; each gap of 20 µs or more
by kind: between steps, inside a step, before a collective or PP transfer, window start or end,
server idle; the ten longest with the operation before and after and their step), and first a comparison of the ranks of each window (`windows`). Fast ranks
wait for a slow one inside the collective kernels, so a straggler shows as more compute and less
communication: `compute` and `moe` give the slowest rank and its compute over the mean (1.0 even),
`waiting_share` each rank's share of time in communication, and with pipeline stages
`stage_compute_ms` and the slowest stage. The server metrics add the other kind of uneven work,
uneven requests across DP engines: each engine's running and waiting requests and KV use, and
`server_dp_imbalance` in `summary.tsv` (the busiest engine's mean running requests over the mean).

Collective kernels spin until every rank of their group has arrived, so their time mixes waiting
with data movement. `scripts/collectives.py` matches each collective across the ranks of its group
(TP when TP > 1, else DP/EP; a broadcast spans every rank) by its end time and splits it: a rank's
wait is from its own start to the last rank's start, the transfer is from the last start to the
end. Per window, `collectives` gives per group and operation each rank's wait, the transfer, how
often each rank arrived last (the straggler), and `overlapped_share`, the part of the waiting during
which other kernels kept the GPU busy (a collective on a side stream overlaps compute; one on the
compute stream blocks it). `pipeline` pairs the send/receive kernels of neighbouring PP stages: the
receiver's wait is the stage waiting for the one before it (the bubble), the sender's wait is
back-pressure from the next stage, and `latency_us` is the usual delay from send end to receive
end. Across nodes, the clocks are aligned on a collective that spans nodes and ends together (a
broadcast or a cross-node DP/EP collective), from another window if this one has none; the offsets
and their source are in the summary. Every matched instance, with each rank's start and end, is in
`collectives.jsonl` next to `summary.json`. With step labels, the idle gaps use the labelled steps,
each trace's `steps` gives its steps by kind (decode only, mixed, prefill only) with their mean GPU
time and tokens, and every labelled step of every rank is a row of `steps.jsonl` (requests, tokens
and KV lengths per phase, GPU time, busy and communication time inside the step).

### Step log: every engine step of the run

The profile windows hold 50 steps; the step log holds all of them, for the measured passes too, with
no profiler on (`STEP_LOG=1`, the default). A vLLM stat-logger plugin (`tools/vllm-step-log`,
loaded through its entry point when serve-worker.sh puts it on `PYTHONPATH`) writes one JSON line
per engine step from the API server: the requests and tokens in prefill and in decode, the engine's
time for the step, running and waiting requests, KV use, the padded batch size and CUDA graph mode,
tokens produced, preemptions and prefix-cache hits. The server needs
`--enable-logging-iteration-details` and `--cudagraph-metrics` for it; the plugin keeps their
per-step lines out of the server log. The whole log goes to `$PROFILE_ROOT/run-<job>/steps/`
(gzipped after the run); `benchmark.py` (`scripts/steps.py`) copies each pass's span to
`raw/<point>/steps-repetition-<n>.jsonl.gz` and each profile replay's to
`raw/<point>/profile-steps.jsonl.gz`, and records `steps_series` and a `step_summary` (steps by kind
with their share of the time, the time between steps, padding share, graph modes) in the manifest.
Eval passes also keep every request with its stream, start and end time (Unix) and tokens in
`raw/<point>/repetition-<n>.requests.jsonl.gz`, so the tail of a pass can be traced to its requests.

For HBM bandwidth, SM and tensor-core activity and NVLink traffic, run a profiling job with
`+nsys+nsys-gpu-metrics`: Nsight Systems wraps the servers and records one 5 s window on the
highest-load point. Idle nsys adds 7-9% TTFT, so compare speed only between runs without it.

### Random tokens run with uniform routing

Random token IDs are inputs a MoE router never saw, and it does not spread them out: it sends them
to a few catch-all experts. On Chonk FP8 the busiest EP rank carries 1.46x the mean at EP4 and
2.97x at EP16 on random tokens, against 1.07x and 1.28x on English web text (routing profile, job
5506942). So a suite whose every point uses random tokens (`standard`, `pareto-*`, `poisson-*`,
`long-context`) runs with the `routing-uniform` layer: vLLM's
`VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random` replaces the router with uniform random top-k
experts. `submit-serve.py` and the harness add it on their own; these runs are on their own
frontier (`[uniform routing]` in the shape), apart from runs with the model's router. Suites with
real text (`chat`, `agentic`, `agentx`, `standard-mixed`, `real-text-sources`, `multi-turn`,
`rl-*`) and the routing profile keep the model's router. The generated text is meaningless; the
lengths are fixed by `ignore_eos`, so the speed is not.

### Routing profile: which experts the tokens use (MoE models)

`benchmarks/routing.tsv` times nothing. It records which experts each token goes to in every MoE
layer, to understand the model before choosing an expert-parallel layout. Its points set
`driver=routing` (`scripts/routing.py`): each sends `prompts` prompts of one dataset as
non-streamed `/v1/completions` requests. Every dataset runs on its own: random tokens, the seven
real-text sources (web EN/DE/FR/ZH, code, math, chat) and mixed. Prefill points ask for 1 output
token; decode points ask for 256 at temperature 0, so the output tokens give the decode routing.

```bash
./scripts/submit-serve.py --model-profile chonk-fp8 --scenario min-nodes-1+moe-triton+routing-capture \
  --benchmark-suite benchmarks/routing.tsv
```

- The `routing-capture` layer turns on vLLM's `enable-return-routed-experts` (with the prefix
  cache, which it needs; each request has its own `cache_salt`). Experts do not move: this is not
  EPLB. vLLM refuses it with pipeline parallelism and with PD, so use a DP/EP layout; the scenario
  resolver stops such a combination before submission.
- Routing depends on the weights and the tokens, not on the layout, so one run per model, weights
  and dataset covers every EP size. Per-token routing is not bit-exact across DP ranks and batches
  (near-tied router scores), but the per-layer expert counts agree within 0.1%.
- The manifest records, per point and phase (`scripts/routing_analysis.py`): the hottest experts
  per layer; for every EP size, the busiest rank against the mean rank summed over layers (the
  factor on the MoE part of a step) for the whole profile and for single steps (decode batches of 8
  to 256 tokens, prefill chunks of 2,048 and 8,192 tokens, P50/P90/P99); the EP ranks a token
  reaches (all-to-all fan-out); and the factor after vLLM's EPLB placement with 0, 16 and 32
  redundant experts. `routing.distances` compares the datasets (Jensen-Shannon divergence of the
  expert counts). Placement is vLLM's default: rank r holds a contiguous block of experts.
- `routing/counts.npz` holds the tokens per (layer, expert) of every point and phase. The raw
  routes (about 100 MB per point) go to `$ROUTING_RAW_ROOT/<run id>/`, by default
  `/ritom/scratch/cscs/$USER/alps-vllm-benchmarks/routing-raw`; the manifest stores the path
  relative to that root.

## Inference optimization harness

`scripts/harness.py` runs an optimization loop over these benchmarks. Plain code drives it: an
append-only ledger (`harness/ledger.jsonl`) and short, stateless ticks that check, submit and
collect runs. An agent (`claude -p`, `pi -p` or `agy -p`, in a sandbox) analyses each finished run, writes its
notes and proposes next runs. The loop runs jobs on its own up to a node budget; a larger job
waits for your approval, and kernel work goes to an interactive session. You steer the agent in
`harness/instructions.md`; the loop's numbers are settings (`harness.py config`). Design:
[docs/harness.md](docs/harness.md).

```bash
H="uv run --no-project --python 3.12 scripts/harness.py"
$H propose --model-profile chonk-fp8 --scenario min-nodes-1+moe-triton \
  --suite benchmarks/standard.tsv --target general --hypothesis "EP4 baseline"
nohup $H loop --set max_analyses=16 > loop.log &   # tick, submit, analyse until a budget ends
$H config                    # the settings and their defaults
$H tick --submit             # one step by hand: check, submit within budget, collect
$H analyze e0001             # one agent call on a finished run (costs money)
$H status                    # is the loop running; what waits for approval, runs, finished
$H approve e0002             # or reject; open/close for kernel work
```

## Persistent JIT cache

Compiler hot paths stay in container-local `/tmp`. Benchmark jobs run the full-suite warmup, then
capture every node's local artifacts and publish an immutable generation under `.cache/jit` before
measurement starts. Jobs without a benchmark suite publish after smoke instead. A compatible later
job hydrates that generation before vLLM starts. Compatibility includes the image, Python and
package versions, CUDA or ROCm version, and accelerator identity; scenarios are not a compatibility
dimension.

Cache capture is a strict barrier for benchmark jobs: capture errors stop the run before the first
measured request. A publication conflict caused by another job advancing the same namespace keeps
that complete generation and records the conflict, but does not discard the already-warmed
allocation or block measurement.

The wrapper exposes the operational cache modes directly:

- `readwrite` (default): hydrate and publish;
- `read`: hydrate without publishing;
- `off`: use clean node-local caches without reading or publishing.

```bash
./scripts/submit-serve.py --jit-cache-mode off
./scripts/submit-serve.py --jit-cache-mode read
./scripts/submit-serve.py --smoke-only
```

`--smoke-only` exits after smoke and cache publication when no benchmark suite is selected.
FlashInfer's rank-local autotune JSON is excluded because partial hits can desynchronize collective
profiling. Snapshots include FlashInfer, Triton, TorchInductor, Torch extensions, vLLM, and
TensorRT-LLM DeepGEMM artifacts.

Controls:

- `JIT_CACHE_ROOT`: shared root, default `.cache/jit`;
- `JIT_CACHE_LOCK_SECONDS`: publication lock deadline, default 300;
- `JIT_CACHE_BUNDLE_SECONDS`: node-bundle deadline, default 1800;
- `JIT_CACHE_KEEP_GENERATIONS`: retained generation count, default 3;
- `JIT_CACHE_SEED_IMAGE_REFS`: explicit comma-separated source images for a migration.

The current CUDA profile carries one explicit seed from its preceding image. Seed reuse still
requires every non-image compatibility field to match, and reused artifacts are republished under
the current image namespace. Missing, invalid, or conflicting snapshots fall back to clean local
caches without changing inference correctness.

## Benchmark provenance and Bencher

`manifest.json` schema 2 records the repository state, selected runtime backend, software-stack
reference and immutable digest, the exact Slurm spool script, model identity, EDF environment
source, resolved scenario, topology, per-node runtime identities, complete executed server and
benchmark commands, cache status, and result hashes. It also records:

- `setup_fingerprint`: the hash of what is served and how (model, image, scenario, topology,
  runtime, serving-path harness files), without the suite or the harness revision. Runs of one
  setup share it across suites and commits, so it keys a curve and the parent of a next run.
- `harness`: the SHA-256 of each serving-path file (`serve.sbatch`, the workers, `pd-proxy.py`,
  the Mooncake proxy, `scenario.py`) and `PD_PROXY_WORKERS`, so a run shows which proxy it used
  even from an uncommitted tree.
- `notes`: where agents write their notes on the run, relative to a root that can move:
  `$NOTES_ROOT/<path>`, or `notes/<path>` in this repository when `NOTES_ROOT` is unset. `path`
  is the run id; see `notes/README.md`.
- `stages` and `stage_seconds`: job start, server ready, benchmark start, warmup end, measurement
  start and end, and completion, with the seconds of startup, smoke and cache, warmup and
  measurement.
- `validity` on each point and for the run (`scripts/validity.py`): `failed_requests` makes a
  point invalid; `server_metrics_missing`, `overloaded` (served under 90% of the offered Poisson
  rate), `slow_pass` (a pass over twice as long as the fastest), `rising_passes` (every pass
  faster than the last: warmup too short) and `kv_hit_gap` (prefix-cache hits more than 25 points
  under what a shared prefix allows) are warnings. `summary.tsv` has the status and flag ids in its
  `validity` column.
- `error_class` for a failed run (`scripts/failures.py`): the stage, a failure type such as
  `failed-requests` or `gpu-out-of-memory`, whether a retry may help, and the line that shows it.

Every job also writes `logs/run-<job>/job-event.json` when it ends (`scripts/job-event.py`, from
the batch script's EXIT trap): the stage it reached, its timestamps and, for a failed job, the same
failure class read from the job's logs. A job that fails before the benchmark starts, for example
out of memory at startup, has no results manifest, so this is its only record.

Benchmark initialization also creates `reproduction/` in the result directory. Its `vllm/`
subdirectory contains byte-for-byte copies of every role/node YAML, `environment.json` contains
the allowlisted environment captured for each process, and `bundle.json` records their checksums.
The allowlist includes every EDF runtime setting, software-stack identity, uenv selection when
applicable, and scenario-declared variables; unrelated process environment is excluded. These
artifacts are created before warmup and remain available when a later benchmark phase fails.

Two fingerprints separate experiment identity from record integrity:

- `experiment_fingerprint` covers relevant tracked and untracked source files, the executed Slurm
  batch-script checksum, model metadata and shard inventory, software stack, EDF environment
  source, scenario, topology, stable runtime identity, the reproduction bundle's normalized
  identity, and suite definition;
- `record_fingerprint` additionally covers the completed output artifacts, including the archived
  batch script and exact reproduction bundle.

Hostnames, timestamps, concrete node names, coordinator addresses, and run-local cache paths are
excluded from experiment identity so equivalent runs on the same allocation shape retain the same
fingerprint. Their exact measured values remain checksummed in the reproduction bundle and are
therefore covered by record integrity.

Install the pinned Bencher CLI into `tools/bin/<arch>/`:

```bash
tools/install-bencher.sh
```

The installer supports aarch64 and x86_64, verifies the downloaded binary against the checksum in
the script, and does not modify `$HOME` or `PATH`. To upgrade, change `BENCHER_VERSION` and the
corresponding checksums in `tools/install-bencher.sh`.

Upload a completed result; only `BENCHER_API_KEY` is required at publication time:

```bash
BENCHER_API_KEY=bencher_run_... scripts/publish-bencher.sh results/<run-id>/
```

Publication metadata comes from the manifest:

- project: `glm-5-3-inference` by default;
- testbed: `alps-gh200` or `alps-mi300a`;
- benchmark variant: `glm53-<platform>-<nodes>n-<gpus>g-tp<tp>-dp<dp>-ep<ep>-<scenario>`;
- branch and hash: the measured repository state;
- publishable: true only for a clean worktree.

The publisher prefixes every benchmark name with the variant. It does not pass the variant as
Bencher's `--spec`: that option selects remote Runner hardware, requires `--image`, and would
incorrectly rerun rather than upload the measurements produced on Alps.

Known generated paths and root-level Linux core dumps are excluded from source identity. Other
untracked files remain fingerprinted and make the run non-publishable because they may affect the
measured code or configuration.

`BENCHER_PROJECT`, `BENCHER_TESTBED`, `BENCHER_BRANCH`, `BENCHER_SPEC`, and `BENCHER_HASH` may
deliberately override manifest values. The publisher rejects incomplete runs and dirty-tree runs
unless `BENCHER_HASH` is supplied explicitly.

Custom measure names encode their units:

- `request-throughput-req-per-sec`;
- `output-throughput-tok-per-sec`;
- `total-throughput-tok-per-sec`;
- `mean-ttft-ms`, `p99-ttft-ms`;
- `mean-tpot-ms`, `p99-tpot-ms`.

## Measurement boundaries

This repository provides reproducible serving and measurement plumbing, not performance claims.
The four-node baseline floor is currently applied to both platforms. It comes from predecessor
GH200 work; MI300A memory fit and optimal parallelism remain unmeasured. Results belong in
`results/`, and launcher defaults should change only after measurement.
