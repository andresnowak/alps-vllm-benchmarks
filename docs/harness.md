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
    subgraph Agent[Agent: claude -p / pi -p]
        direction LR
        A([Analyse]) --> N[/Notes + proposals/] --> NT[(Notes)]
    end
    Y((You)) -- target + first proposal --> L
    K -- submit --> S
    R --> C
    R -- run, profile --> A
    L -- history, lineage --> A
    N -- proposals --> L
    K -. over 24 nodes .-> Y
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

1. You name the target: general serving or agentic. It picks the judging suites, and their request shapes are the frontiers the run is judged on.
2. The job serves the scenario, runs the suite and writes the run record.
3. The driver collects the run and places it on its frontier.
4. The agent reads the run, writes its notes and proposes at most two next runs.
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
    proposed --> awaiting_approval: over 24 nodes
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
| `harness.py propose --model-profile P --scenario S --suite F --target general\|agentic --hypothesis "..."` | Add an experiment (`--parent RUN`, `--nodes N`, `--instructions "..."`, `--kind layer --layer FILE`, `--kind kernel` are optional) |
| `harness.py loop [--set KEY=VALUE ...]` | Run the loop: tick, submit and analyse every `interval_s` until a budget ends. Run it with `nohup` |
| `harness.py config [KEY VALUE]` | List the settings, or change one |
| `harness.py tick` | Collect, check, and print what it would submit |
| `harness.py tick --submit [--analyze]` | The same, but submit, and analyse finished runs |
| `harness.py analyze ID [--agent A] [--effort E]` | One agent call on a finished run |
| `harness.py status` | Whether the loop runs; your instructions; what waits for you, runs, finished; layers not committed yet |
| `harness.py approve\|reject ID` | Answer a parked job |
| `harness.py open ID` / `close ID --reason "..."` | Start or resume the session for kernel work / end it |

Run it as `./scripts/harness.py` (it uses uv and Python 3.12).

## Your instructions

Tell the agent what you want, in plain words:

- **For the whole loop:** `harness/instructions.md`. Each analysis reads it again, so a change applies to the next analysis. Text in `<!-- -->` is not sent.
- **For one line:** `propose --instructions "..."`. The agent's proposals from that line inherit it.

They can narrow or redirect the work. They cannot lift the rules below: the driver enforces those.

## Settings

Every number the loop decides with is a setting (`scripts/loop_config.py`). Your values go to `harness/config.json`, and the driver reads them at every step. `harness.py config` lists them; the loop records the values it starts with in the ledger.

| Setting | Default | What it does |
|---|---|---|
| `target_suites` | general: `pareto-decode-c1024`, `poisson-decode`; agentic: `agentx` | suites whose request shapes judge each target |
| `ttft_target_ms`, `tpot_target_ms` | 1000, 50 | serving targets for a point to count (TPOT also for P99 ITL) |
| `min_gain` | 0.05 | smallest gain that moves the frontier |
| `score_range`, `band` | [20, 100], 20 | tok/s per user of the score, width of the bands |
| `line_stop` | 2 | runs in a row without a frontier move that end a line |
| `max_loop_nodes`, `max_user_nodes` | 24, 64 | nodes without your approval; all your running nodes |
| `retries` | 1 | resubmits of a retriable failure |
| `max_proposals`, `kernel_min_gap` | 2, 1.5 | proposals per analysis; floor gap for a kernel proposal |
| `agent`, `effort` | `opus-5.5`, agent's own | the analysis agent |
| `max_analyses`, `max_hours`, `interval_s` | 16, 24, 600 | when `harness.py loop` stops, and how often it ticks |

## Rules

| Rule | Value |
|---|---|
| The loop's jobs, without approval | at most `max_loop_nodes` nodes in total |
| Your running nodes | at most `max_user_nodes` |
| A proposal must | resolve, not repeat a complete run (same profile, scenario, suite file, nodes), fit the budget |
| Before submit | all checks again (a result may have come in since) |
| Retriable failure | submitted `retries` more times |
| New setting (`kind: layer`) | the driver writes the layer to `config/scenarios/` and runs it, no approval; settings only (`server`, `role_server`, `environment`), no layout, no code; commit it once its run passes |
| A line (a run and its parents) | ends after `line_stop` runs in a row that did not move the frontier (diagnostics count as not moving); the agent must start from another run (`parent`) |
| Kernel or library work | never run by the loop; an interactive session that you steer |
| Agent kernel proposal, gate | a profiled run, a floor gap of at least `kernel_min_gap`, and setting or layout changes already tried |

## The analysis agent

| Agent | Runs through | Model | Effort |
|---|---|---|---|
| `opus-5.5` (default) | `claude -p` | `claude-opus-5-5` | medium |
| `sol-6.2` | `pi -p` | `openai-codex/gpt-6.2-sol` | medium |
| `luna-6` | `pi -p` | `openai-codex/gpt-6-luna` | medium |

- It loads the `benchmarking` and `diagnosis` skills.
- **Theory first:** it works out the floors from the architecture (bytes, FLOPs, network) before it reads the profile. There is no floors script, on purpose.
- It reads files only. It answers with JSON: notes, verdict, bottleneck, proposals, stop.
- The driver writes the notes to the run's `NOTES.md` and adds the proposals, with the run as their parent.
- Stdin is closed for both CLIs. Pi waits for piped input otherwise.

What the agent gets:

| Input | From |
|---|---|
| Your instructions | `harness/instructions.md` and the line's `--instructions` |
| The run | manifest, `summary.tsv`, raw results, logs, model checkpoint |
| Where GPU time went | `summary.json` of the profile windows (`trace_summary.py`) |
| Server state | queue, prefill and decode times; running and waiting requests; KV use; tokens per step; preemptions |
| Frontier position | `frontier.py` |
| History | every experiment with its verdict; the lineage of parent runs with their notes |
| What it may propose | model profiles, scenario layers, suites, budget rules |

## Judging a run

- One frontier per model and request shape (client, dataset, lengths, arrival mode), across suite files.
- Axes: output tok/s per GPU against tok/s per user (1000 / mean TPOT).
- A point counts within the targets only: TTFT < 1 s, mean TPOT < 50 ms, P99 ITL < 50 ms.
- The target judges only the shapes of its suites (`TARGET_SUITES` in `frontier.py`):

  | Target | Judging suites |
  |---|---|
  | general | `pareto-decode-c1024.tsv`, `poisson-decode.tsv` |
  | agentic | `agentx.tsv` |

  A run with none of these shapes is a **diagnostic**: it gets no verdict.
- A run **moved the frontier** when a judged point gains more than 5% at the same or a higher per-user speed. A point faster than all others counts only when it is more than 5% faster.
- **Score:** the mean output tok/s per GPU over 20-100 tok/s per user, before and after the run. **Bands** of 20 tok/s per user show where the curve is; a band with no measured point is where it is weakest known.

## Data a run leaves

| Data | Where | Path in the manifest |
|---|---|---|
| Run record | `results/<run>/` | |
| Notes | `$NOTES_ROOT/<run>/`, default `notes/` | `notes` |
| Profile traces and `summary.json` | `$PROFILE_ROOT/run-<job>/`, on Ritom | `profiles.dir` |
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
| `scripts/profiling.py`, `scripts/trace_summary.py` | profile windows and their summary |
| `scripts/server_metrics.py`, `scripts/validity.py`, `scripts/failures.py` | server state, validity flags, failure classes |
| `.agents/skills/benchmarking`, `.agents/skills/diagnosis` | what the agent knows |

## Not built yet

- A second model that reviews kernel proposals.
- A shared `notes/FINDINGS.md`.
- A notification channel. Check `status`.
