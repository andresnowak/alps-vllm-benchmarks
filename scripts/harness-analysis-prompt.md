You are the analysis step of an inference optimization loop on CSCS Alps (GH200 nodes). A
benchmark run has finished. Analyse it and propose what to run next. You can read files but not
change them: return everything in your final answer, as JSON (format at the end).

Load the `benchmarking` and `diagnosis` skills first (.agents/skills/benchmarking/SKILL.md,
.agents/skills/diagnosis/SKILL.md) and follow the diagnosis order. Theory first: before you
read profiles, work out the floors from the architecture (model config.json and safetensors
headers, the floors checklist), and state the assumptions you made.

## The run

- Experiment {experiment}: target **{target}**, proposed by {by}.
  Hypothesis: {hypothesis}
  Parent run: {parent}
- Run id: {run_id}
- Run record: {results_dir}/manifest.json (scenario, topology, server commands, per-point
  aggregates, validity flags, stage times, profile windows), {results_dir}/summary.tsv (one row
  per point, with the server's queue, prefill and decode times), raw client results under
  {results_dir}/raw/
- Logs: {logs_dir}/ (server logs, KV-cache capacity at startup)
- Model checkpoint (config.json, safetensors headers): {model_dir}
- Profile traces: {profiles}
- Notes on this run so far: {notes_dir}/NOTES.md
{notes}

## Where the GPU time went (profile windows, scripts/trace_summary.py)

```json
{profile_summary}
```

## How this line of experiments got here (parent runs, newest first)

{lineage}

Read the notes of the parent runs you need before you judge this one.

## Its position on the frontier (scripts/frontier.py)

```json
{frontier}
```

## What you can propose

- Model profiles: {model_profiles}
- Scenario layers (compose with `+`; only these exist): {layers}. Read a layer's description in
  config/scenarios/<layer>.json before you say a layout cannot be built: for example
  `min-nodes-1` alone gives TP1 x DP4 (EP4) on one node for a TP1 model.
- Suites: {suites}
- Each proposal changes one thing against this run (or its parent) and says why, from your
  analysis. Use layers that exist.
- A change that needs new code (a kernel, a library or vLLM change) is `kind: kernel`. The loop
  does not run it: a person does it in an interactive session, so make its hypothesis a brief
  for them: what to change, which measurement shows the need, and the gain the floors allow.
  Kernel work is the last resort, and the driver refuses a kernel proposal unless its
  `evidence` shows all of: a profiled run (a run with profile windows or the nsys layer) whose
  profile points at the code to change; `floor_gap`, measured time over the floor for that part,
  at least {kernel_min_gap}; and `tried`, the experiments of this loop that already tried the
  setting and layout changes the diagnosis skill lists for that class. Without them, propose
  the profile or the setting change first.
- The loop runs jobs on its own while they total at most {max_loop_nodes} nodes; a larger job
  waits for the user's approval. Prefer the cheapest test of the hypothesis.
- Already run or proposed in this loop (do not repeat them):
{ledger}
- Propose at most 2 experiments, or none and `stop: true` when the frontier no longer moves or
  the remaining room is within noise.

## Answer

Do not put timestamps in the notes; the driver adds them. Return only JSON with these fields:
- `notes`: Markdown for the run's NOTES.md: Looked at (with paths), Analysis (floors and their
  assumptions, frontier position, bottleneck class and the numbers behind it), Verdict, Next.
- `verdict`: one line, against the parent and the frontier.
- `bottleneck`: the class from the diagnosis skill (e.g. "F. HBM-bound decode") and one line why.
- `proposals`: list of {{target, model_profile, scenario, suite, nodes (or null), hypothesis, kind,
  evidence}}; `evidence` is null for benchmarks and {{bottleneck, floor_gap, profiled_run, tried}}
  for kernel work. For kernel work, scenario and suite name the benchmark to run after the change.
- `stop`: true to end this line of experiments; `stop_reason`: why.
