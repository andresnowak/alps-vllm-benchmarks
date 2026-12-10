# Inference optimization harness

A loop that tries serving setups, measures them, finds the bottleneck and picks the next setup.
Code runs the loop. An agent decides what to try. You approve large jobs and do kernel work.

## The loop

```mermaid
flowchart TB
    subgraph Job[Slurm job]
        direction LR
        S(Scenario) --> B[Benchmark] --> P[Profile] --> R[(Run record)]
    end
    subgraph Driver[Driver: harness.py]
        direction LR
        K{Check} <--> L[(Ledger)] <--> C[Collect + frontier]
    end
    subgraph Agent[Agent: claude -p / pi -p / agy -p]
        direction LR
        A([Analyse]) --> N[/Notes + proposals/] --> NT[(Notes)]
    end
    Y((You)) -- target + first proposal --> L
    K -- submit --> S
    R --> C
    R -- run, profile --> A
    L -- history, lineage --> A
    N -- proposals --> L
    K -. over max_loop_nodes .-> Y
    Y -. approve / reject .-> L
    K -. kernel .-> X[[Claude Code session]]
    X -. close + new proposal .-> L

    classDef job fill:#e6f4ea,stroke:#34a853
    classDef agent fill:#e8f0fe,stroke:#4285f4
    classDef you fill:#fef7e0,stroke:#f9ab00
    class S,B,P,R job
    class A,N,NT agent
    class Y,X you
```

1. You name the target: general serving, chat, agentic, RL rollouts (rl), RL agentic episodes (rl-agentic) or pretraining evals (eval). It picks the judging suites, and their request shapes are the frontiers the run is judged on.
2. The job serves the scenario, runs the suite and writes the run record.
3. The driver collects the run and places it on its frontier.
4. The agent reads the run, writes its notes and proposes at most `max_proposals` next runs.
5. The driver checks each proposal and submits it, or parks it for you.

## Experiment states

The ledger (`harness/ledger.jsonl`) is a list of events. An experiment's state is its last event.
Nothing waits in memory, so the driver runs as short ticks, and you can answer a day later.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> proposed
    proposed --> queued
    proposed --> queued: layer (written first)
    proposed --> awaiting_approval: over max_loop_nodes
    proposed --> kernel_work: kernel
    proposed --> refused: invalid, duplicate, gate, line stopped
    awaiting_approval --> submitted: approve
    queued --> submitted
    submitted --> done
    submitted --> failed
    done --> analyzed
    kernel_work --> closed
```

Smaller paths: `reject` ends a parked job; a retriable failure goes back to `queued` once; a failed
analysis can run again with `harness analyze`.

## Commands

| Command | What it does |
|---|---|
| `harness.py propose --model-profile P --scenario S --suite F --target general\|chat\|agentic\|rl\|eval --hypothesis "..."` | Add an experiment (`--parent RUN`, `--nodes N`, `--instructions "..."`, `--kind layer --layer FILE`, `--kind kernel`, `--sweep ROLE.SETTING=V1,V2,...` and `--rerun` (run a setup that already has a complete run again: new instruments, a noise check) are optional) |
| `harness.py loop [--set KEY=VALUE ...] [--detach]` | Run the loop: tick, submit and analyse every `interval_s` until a budget ends. `--detach` runs it as the systemd user unit `harness-loop-<folder>`, outside the terminal, so a terminal or Rex restart does not stop it (`setsid nohup` does not survive that); its output goes to `<loop folder>/loop.log`, `systemctl --user stop harness-loop-<folder>` stops it, and a stop by a signal is recorded as the reason it ended. See [When the loop stops](#when-the-loop-stops) |
| `harness.py config [KEY VALUE]` | List the settings, or change one |
| `harness.py tick` | Collect, check, and print what it would submit |
| `harness.py tick --submit [--analyze]` | The same, but submit, and analyse finished runs |
| `harness.py analyze ID [--agent A] [--effort E]` | One agent call on a finished run |
| `harness.py status` | Whether the loop runs; your instructions; what waits for you, runs, finished |
| `harness.py approve\|reject ID` | Answer a parked job |
| `harness.py open ID` / `close ID --reason "..."` | Start or resume the session for kernel work / end it |

Run it as `./scripts/harness.py` (it uses uv and Python 3.12).

## Your instructions

Tell the agent what you want, in plain words:

- **For the whole loop:** `harness/instructions.md`. Each analysis reads it again, so a change applies to the next analysis. Text in `<!-- -->` is not sent.
- **For one line:** `propose --instructions "..."`. The agent's proposals from that line inherit it.

They can narrow or redirect the work. They cannot lift the rules below: the driver enforces those.

## Loop folders

Each loop has its own folder, chosen with `HARNESS_DIR` (default `harness/`): its ledger, settings
(`config.json`), instructions and lock. The same program runs every loop; only these change.

```bash
HARNESS_DIR=harness/chonk-rl-coding ./scripts/harness.py status
HARNESS_DIR=harness/chonk-rl-agentic ./scripts/harness.py loop   # start a loop
```

| Folder | Model | Target |
|---|---|---|
| `harness/` | chonk-fp8 | general (the first loop) |
| `harness/megachonk-eval/` | megachonk (BF16) | eval |
| `harness/chonk-rl-coding/` | chonk-fp8 | rl (rl-coding) |
| `harness/chonk-rl-agentic/` | chonk-fp8 | rl-agentic |

The agent (Pi or Claude Code) sees the other loops' ledgers in its prompt and may read them and
their runs' notes when another loop measured what it needs. It follows only its own loop's
instructions: they come in its prompt, and the sandbox hides every loop's `instructions.md`
(see [The sandbox](#the-sandbox)).

### When the loop stops

`loop` counts the analyses it makes itself (`max_analyses`, default 16) and stops at the first of:

- **The analysis budget.** Each tick analyses the finished runs that this loop submitted first, then
  older runs left from before it started. A tick never goes past the budget. At the budget the loop
  submits nothing more, but it waits for the runs it submitted and analyses them before it stops, so
  it never leaves its own results without a verdict. Their proposals stay `queued` for the next loop.
- **Nothing left:** no experiment is open.
- **The time budget** (`max_hours`, default 24): this stops the loop even while its own runs are open.

## Settings

Every number the loop decides with is a setting (`scripts/loop_config.py`): node budgets, `min_gain`, `line_stop`, serving targets, judging suites, the agent, and when `loop` stops. `harness.py config` lists them with their defaults and meaning. Your values go to `harness/config.json` (a value you set stays there, even at its default; you can also edit the file); the driver reads them at every step, and `loop` records them in the ledger when it starts.

## Rules

| Rule | Value |
|---|---|
| The loop's jobs, without approval | at most `max_loop_nodes` nodes in total |
| Your running nodes | at most `max_user_nodes` |
| A proposal must | resolve, not repeat a complete run (same profile, scenario, suite file, nodes), fit the budget |
| Before submit | all checks again (a result may have come in since) |
| Retriable failure | submitted `retries` more times |
| New setting (`kind: layer`) | the driver writes the layer to `config/scenarios/` and runs it, no approval; settings only (`server`, `role_server`, `environment`), no layout, no code; commit it once its run passes (`git status` shows it) |
| FP8 KV cache (`kv-cache-dtype` fp8, any role) | refused unless the model profile sets the constraint `fp8_kv_cache` (only `glm-5.3`, from vLLM's recipe); runs that used one are not rivals on the frontier and get the verdict `blocked` |
| Random-token suite | the driver (and `submit-serve.py`) adds `routing-uniform`: uniform simulated MoE routing, since the router sends random tokens to a few catch-all experts; such runs are on their own frontier |
| Sweep (`sweep`, `--sweep`) | `max-num-seqs` or `max-num-batched-tokens` for the prefill or decode role (or `server` without PD), at most `max_sweep` values; one layer run per value (`<role>-<setting>-<value>`), all with the same parent, so it does not extend a line. A sequence cap above 512 brings the CUDA graph sizes along; a decode role's step budget follows its cap. A value that does not take effect, or a step budget below the sequence cap, is refused |
| A line (a run and its parents) | ends after `line_stop` runs in a row that did not move the frontier (diagnostics count as not moving); the agent must start from another run (`parent`) |
| Kernel or library work | never run by the loop; an interactive session that you steer |
| Agent kernel proposal, gate | a profiled run, a floor gap of at least `kernel_min_gap`, and setting or layout changes already tried |

## The analysis agent

| Agent (setting `agent`) | Runs through | Model |
|---|---|---|
| `opus-5.5` (default) | `claude -p` | `claude-opus-5-5` |
| `sol-6.2` | `pi -p` | `openai-codex/gpt-6.2-sol` |
| `luna-6` | `pi -p` | `openai-codex/gpt-6-luna` |
| `gemini-4-neon` | `agy -p` | `gemini-4-neon` |
| `gemini-4-hydrogen` | `agy -p` | `gemini-4-hydrogen` |
| `gemini-4-carbon` | `agy -p` | `gemini-4-carbon` |

The thinking effort is the setting `effort` (default medium).

- It loads the `benchmarking` and `diagnosis` skills.
- **Theory first:** it works out the floors from the architecture (bytes, FLOPs, network) before it reads the profile. There is no floors script, on purpose.
- It has every tool (shell, Python through `uv`, file edits) inside a sandbox, and analyses the raw
  data: client results, server logs, full profile traces. The summaries are where it starts, not the
  limit. See [The sandbox](#the-sandbox).
- It answers with JSON: notes, verdict, bottleneck, proposals, stop.
- The driver writes the notes to the run's `NOTES.md` and adds the proposals, with the run as their parent.
- Stdin is closed for every CLI. Pi waits for piped input otherwise.
- agy runs with `--dangerously-skip-permissions`: in print mode it would otherwise wait for an
  approval of each tool call. The sandbox decides what the tools can change, as for the others.
  agy names its own conversations, so `harness.py open` starts a new agy session each time.

What the agent gets:

| Input | From |
|---|---|
| Your instructions | `harness/instructions.md` and the line's `--instructions` |
| The run | manifest, `summary.tsv`, raw results, logs, model checkpoint |
| Where GPU time went | `summary.json` of the profile windows (`trace_summary.py`; a peak window, and a drain window for RL steps and eval passes, opened on the server's gauges), with the ranks of each window compared (straggler, its compute over the mean, waiting shares, slowest pipeline stage) and the idle gaps of each rank (histogram from 5 µs; kind: between steps, inside a step, before a collective or PP transfer, window start or end, server idle; the longest with the operation before and after and their step); collectives split into wait and transfer per group (straggler counts, the part of the waiting that overlaps compute) and the PP stages' send/receive waits (`collectives.py`), with every instance in `collectives.jsonl`; vLLM's step labels in the traces (requests, tokens and KV lengths per step), with every labelled step's GPU, busy and communication time in `steps.jsonl`; the raw traces (one Chrome trace per rank and window) to analyse further; with the nsys layers also `nsys-summary.json` and each report's SQLite |
| Server state | queue, prefill and decode times; running and waiting requests; KV use; tokens per step; preemptions; prefix cache hit rate (`server_prefix_cache_hit_rate`, also per point in the manifest); per DP engine, and `server_dp_imbalance` |
| Frontier position | `frontier.py` |
| History | every experiment with its verdict; the lineage of parent runs with their notes |
| What it may propose | model profiles, scenario layers, suites, budget rules |

### The sandbox

The agent runs inside bubblewrap (`bwrap`, `scripts/harness_agent.py` `sandbox`). The sandbox, not a
tool list, decides what it can change. If `bwrap` is missing, the analysis fails: it never runs
without the sandbox.

| | In the sandbox |
|---|---|
| Read | the whole file system: results, logs, raw traces, the repository, other loops' ledgers |
| Run | bash, `uv run --with <packages> python` (pandas, duckdb, matplotlib, ...), its own scripts, checked with `uvx ruff` and `uvx ty` (uv's tool folder and ruff's cache are in its scratch folder) |
| Write | its work folder `notes/<run>/analysis/<experiment>/` (kept: its scripts and small outputs, named in the notes), and a scratch folder (`$TMPDIR`, under `$SCRATCH/tmp/harness-agent/`, deleted after the call) |
| Also writable | what its CLI and `uv` must update: `~/.pi/agent` or `~/.claude` (logins, locks, sessions) and the uv cache. The parts that hold code (Pi extensions, Claude plugins) stay read-only, so nothing written there runs in a later session |
| Read-only | the repository (it can `git clone` it into its work folder and change that copy), `$HOME`, and scratch outside the folders above |
| Slurm | its own GPU jobs, to test what the data suggests (time a kernel, check a patch), in the run's container. `sbatch`, `srun`, `salloc` and `scancel` are wrappers (`scripts/agent-slurm/`) first on its PATH, see below |
| Hidden | SSH keys, `gh`, `.netrc`, git credentials, the Hugging Face token, every loop's `instructions.md` |
| Off | your Pi extensions and skills (`--no-extensions --no-skills --no-mcp`; the two skills come with `--skill`), MCP servers and claude.ai connectors |
| Processes | its own PID namespace: it cannot see or stop the loop, jobs or your other processes |
| Network | on, for its model API and the CSCS documentation (`curl`) |

The agent's own Slurm jobs have two guardrails (`scripts/agent-slurm/agent_slurm.py`):

- **Size and time:** at most `agent_job_nodes` nodes (default 8) and `agent_job_hours` hours
  (default 2) per job, and `agent_nodes` nodes (default 8) over all its jobs. These nodes are extra to
  the loop's (`max_loop_nodes`); your total (`max_user_nodes`) still holds. A job without `--time` gets
  the hour limit, without `--nodes` one node, without account or partition those of
  `sbatch/serve.sbatch`. After `sbatch`, the job Slurm made is checked again and cancelled if it
  breaks a limit.
- **Own jobs only:** every job is named `agent-<loop folder>-<experiment>`. `scancel` takes only job ids
  with that name, and `srun --jobid` only goes into such an allocation.

`sbatch` output and working folder default to the work folder; the jobs run outside the sandbox, so
the prompt tells the agent to write only there and to `$TMPDIR`. Each call is logged to the work
folder's `slurm.log`, and the driver cancels the analysis's jobs that still run when it ends. Audit
them with `sacct --name='agent-*'`. The guardrails catch mistakes; they do not stop a deliberate
bypass, since the real commands stay on the system.

Proposals still go through the ledger and its rules (node budget, approval, output check, kernel
gate). Limits per call: `TIMEOUT` (3 h, so it can wait for one of its jobs) and `MAX_TURNS` (150,
Claude Code).

## Judging a run

The targets and what each optimizes follow the profiles of [Benchmarking Workload Profiles for LLM Serving](https://datatracker.ietf.org/doc/html/draft-mondal-llm-serving-workload-profiles-00) (IETF draft-mondal-llm-serving-workload-profiles-00, April 2026, individual and informational, expired October 2026): chat is its CHAT profile with REAS (reasoning) outputs, agentic its AGNT, rl its batch mode with REAS. The per-target metrics are in `harness/instructions.md`.

- One frontier per model and request shape (client, dataset, lengths, arrival mode), across suite files.
- Axes: output tok/s per GPU against tok/s per user (1000 / mean TPOT).
- A point counts within the targets only (settings `ttft_target_ms`, `tpot_target_ms`): by default TTFT < 1 s, mean TPOT < 50 ms, P99 ITL < 50 ms.
- The target judges only the shapes of its suites (setting `target_suites`; by default general:
  `pareto-decode-c1024`, `poisson-decode`; chat: `chat`; agentic: `agentx`, `agentic`; rl: `rl-coding`, `rl-reasoning`; rl-agentic: `rl-agentic`; eval: `eval`). A run with none of these shapes is a
  **diagnostic**: it gets no verdict.
- A run **moved the frontier** when a judged point gains more than 5% at the same or a higher per-user speed. A point faster than all others counts only when it is more than 5% faster.
- **RL targets** (`rl-coding`, `rl-reasoning`, `driver=rollout`; `rl-agentic`, `driver=agentic-rollout`): no latency target; the speed axis is that of the slowest rollouts (1000 / P99 TPOT), which sets the step's tail and the samples' staleness, and output per GPU counts the whole step.
- **Output check:** every run ends with one (`scripts/quality.py`, after the measured passes and profiles, so it never touches their timings), on a fixed file from `scripts/make-quality-set.py`: the log-probabilities of 32 long texts (coding problems with long reasoning answers and WildChat conversations, 2K-16K tokens; 266K tokens in all), read back with echo, and greedy GSM8K (500, 5-shot) and HumanEval (164, run against their tests). `frontier.py` compares it with the model's reference run (setting `quality_reference`, per model profile): mean |Δ logprob| per token, the share of tokens with the same most likely token, accuracy change and flipped questions. A run that fails (settings `quality_max_logprob_diff`, `quality_min_top1_agreement`, `quality_max_accuracy_drop`) can't move the frontier, and its points are no rival for other runs. Token equality is no test, since vLLM's results depend on the batch. The check belongs to the serving setup: a run without one (older runs) takes the newest check of the same model profile and scenario, which a short run on `benchmarks/quality.tsv` (a 1% share of the eval pass: raw completions, so base models run it) gives. Runs with simulated uniform routing are not checked.
- **Score:** the mean output tok/s per GPU over 20-100 tok/s per user, before and after the run. **Bands** of 20 tok/s per user show where the curve is; a band with no measured point is where it is weakest known.

## Data a run leaves

| Data | Where | Path in the manifest |
|---|---|---|
| Run record | `results/<run>/` | |
| Server gauges every second (running, waiting, waiting by reason, KV use; per engine), one JSON line per server and sample | `results/<run>/raw/<point>/gauges-repetition-<n>.jsonl` | per repetition `gauges_series` |
| Step log: every engine step (requests and tokens in prefill and decode, engine time, running, waiting, KV use, padded size and CUDA graph mode, preemptions), one JSON line per step, for each pass and profile replay; the whole run's log on Ritom | `results/<run>/raw/<point>/steps-repetition-<n>.jsonl.gz`, `profile-steps.jsonl.gz`; `$PROFILE_ROOT/run-<job>/steps/` | per repetition and window `steps_series`, `step_summary` |
| Eval requests: stream, kind, start and end (Unix time), tokens | `results/<run>/raw/<point>/repetition-<n>.requests.jsonl.gz` | |
| Output check: per-token log-probabilities, answers, per-question results | `results/<run>/quality.json.gz` | `quality` |
| Notes | `$NOTES_ROOT/<run>/`, default `notes/` | `notes` |
| Profile traces and `summary.json` | `$PROFILE_ROOT/run-<job>/`, on Ritom | `profiles.dir` |
| Nsight Systems reports (nsys layers): `.nsys-rep`, its SQLite export (every kernel and the GPU counters), and `nsys-summary.json` (achieved DRAM bandwidth, SM and tensor-core activity per GPU and kernel class; `scripts/nsys_summary.py`). Use `nsys-gpu-metrics-fast` (50 kHz, 1 s window) to split by kernel class: at 1 kHz every sample holds several whole layers, and the summary says the split is unresolved | `$PROFILE_ROOT/run-<job>/<role>-node<N>/nsys/` and the run folder | `profiles.dir` |
| Raw expert routes (routing profile) | `$ROUTING_RAW_ROOT/<run>/`, on Ritom | per point `raw` |

Paths are stored as `{root_env, default_root, path}`, so you can move a folder and old records still find it.

## Two jobs outside the loop

- **nsys profiling run** (`+nsys+nsys-gpu-metrics`): HBM, SM, tensor-core and NVLink activity. Idle nsys adds 7-9% TTFT, so do not compare its speed.
- **MoE routing profile** (`benchmarks/routing.tsv` + `routing-capture`): which experts each token uses, per text source, once per model and weights.

## Files

| File | Role |
|---|---|
| `scripts/harness.py` | driver: ledger, ticks, loop, checks, kernel gate, sessions |
| `scripts/loop_config.py`, `harness/config.json` | settings: defaults, your values |
| `harness/instructions.md` | your instructions for the agent |
| `scripts/harness_agent.py`, `scripts/harness-analysis-prompt.md` | agent models, prompt, answer check |
| `scripts/frontier.py` | frontier and verdict |
| `scripts/quality.py`, `scripts/make-quality-set.py`, `benchmarks/quality.tsv` | output check, its request file, a check-only suite |
| `scripts/profiling.py`, `scripts/trace_summary.py`, `scripts/collectives.py` | profile windows, their summary, and the collective and pipeline split |
| `scripts/server_metrics.py`, `scripts/validity.py`, `scripts/failures.py` | server state, validity flags, failure classes |
| `.agents/skills/benchmarking`, `.agents/skills/diagnosis` | what the agent knows |

## Not built yet

- A second model that reviews kernel proposals.
- A shared `notes/FINDINGS.md`.
- A notification channel. Check `status`.
