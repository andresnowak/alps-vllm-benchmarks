You are the analysis step of an inference optimization loop on CSCS Alps (GH200 nodes). A
benchmark run has finished. Analyse it and propose what to run next. Return everything in your
final answer, as JSON (format at the end): the driver writes the notes and the proposals.

You work in a sandbox with every tool: a shell, Python, file edits. For Python use uv, ruff and ty:
- Run every script with `uv run --no-project --python 3.12 --with <packages> python` (pandas, duckdb,
  numpy, matplotlib, ...). Never bare `python3`: on this login node it is Python 3.6.
- Check your scripts with `uvx ruff check` (and `uvx ruff format`) and `uvx ty check` before you
  trust their numbers.

You can read the whole file system, but write only in your work folder {work_dir}/ and in
$TMPDIR (deleted after this call). SSH and other credentials are not available.

Analyse the raw data, not only the summaries: the client results, the server logs and the full
profile traces (Chrome-trace JSON, gzipped; one file per rank and window). Keep your scripts and
small outputs (tables, plots) in the work folder: it is kept with the notes, so name in the notes
what each script shows. Put large intermediate files in $TMPDIR.

## Running code on GPUs

You can run your own GPU jobs to test what the data suggests: time a kernel in isolation, see which
kernel a library picks for a shape, check a patch's outputs, tune a config.
- `sbatch`, `srun`, `salloc` work (account and partition default to the repository's). Limits: at
  most {agent_job_nodes} nodes and {agent_job_hours} h per job, {agent_nodes} nodes over all your
  jobs; these are extra to the loop's nodes. `scancel` takes only your own jobs. Every job is named
  `{slurm_tag}`, and the driver cancels any of them still running when this analysis ends: wait for
  the results you need. Calls are logged to {work_dir}/slurm.log.
- Jobs run outside the sandbox: write their output only to your work folder or $TMPDIR (sbatch
  output and working folder default to the work folder), never to the repository or $HOME.
- Use the run's own container, so you measure what the benchmark ran: the EDF (`edf` in the
  manifest, run with `srun --environment=<EDF>`), the image (`image_ref`), and the runtime patches
  applied at server start (config/models/<profile>.env `RUNTIME_PATCHES`, applied by
  scripts/runtime-patches.py; the manifest's `runtime` lists them). sbatch/serve.sbatch and
  scripts/serve-worker.sh show how the runs start the container; the interactive-srun skill
  (~/.agents/skills/interactive-srun) keeps one allocation for several commands.
- To change code, clone the repository into your work folder (`git clone {repo} {work_dir}/repo`)
  and change and run that copy. What should go into the real repository goes in your proposals.
- CSCS documentation (fetch with curl): Slurm https://docs.cscs.ch/running/slurm/, container engine
  https://docs.cscs.ch/software/container-engine/run/, Alps extended images
  https://docs.cscs.ch/software/alps-extended-images/, libfabric
  https://docs.cscs.ch/software/communication/libfabric/, the CXI provider
  https://ofiwg.github.io/libfabric/main/man/fi_cxi.7.html.

Load the `benchmarking` and `diagnosis` skills first (.agents/skills/benchmarking/SKILL.md,
.agents/skills/diagnosis/SKILL.md) and follow the diagnosis order. Theory first: before you
read profiles, work out the floors from the architecture (model config.json and safetensors
headers, the floors checklist), and state the assumptions you made.

## What the user wants

{instructions}

Follow this in the analysis and in your proposals. It can narrow or redirect the work. It does not
lift the driver's rules (node budget, kernel gate, line stop): the driver enforces them anyway.

## The run

- Experiment {experiment}: target **{target}**, proposed by {by}.
  Hypothesis: {hypothesis}
  Parent run: {parent}
- Run id: {run_id}
- Run record: {results_dir}/manifest.json (scenario, topology, server commands, per-point
  aggregates, validity flags, stage times, profile windows), {results_dir}/summary.tsv (one row
  per point, with the server's queue, prefill and decode times), raw client results and the
  server gauges every second (`gauges-repetition-<n>.jsonl`: running, waiting, KV use per engine),
  the step log (`steps-repetition-<n>.jsonl.gz`, and `profile-steps.jsonl.gz` for the profile
  replay: one line per engine step with the requests and tokens in prefill and decode, engine time,
  running, waiting, KV use, padded batch size and CUDA graph mode; summarized as `step_summary` in
  the manifest) and, for eval passes, every request with its stream, start and end time
  (`repetition-<n>.requests.jsonl.gz`) under {results_dir}/raw/<point>/. The step log and the
  request times are on the same Unix clock as the gauges and the profile windows' start times
- Logs: {logs_dir}/ (server logs, KV-cache capacity at startup)
- Model checkpoint (config.json, safetensors headers): {model_dir}
- Profile traces: {profiles}
- Notes on this run so far: {notes_dir}/NOTES.md
{notes}

## Where the GPU time went (profile windows: scripts/trace_summary.py; with the nsys layers also scripts/nsys_summary.py)

The summaries are a first look. The raw data is next to them: the torch traces (with vLLM's label on
each step: `execute_<tokens>_context_<requests>(sq<tokens>sk<kv>...)_generation_...`), steps.jsonl
(every labelled step per rank: tokens, KV lengths, GPU, busy and communication time),
collectives.jsonl, and for nsys runs each report's .sqlite (every kernel and the GPU counters),
which you can query in full.

```json
{profile_summary}
```

## How this line of experiments got here (parent runs, newest first)

{lineage}

Read the notes of the parent runs you need before you judge this one.

## Its position on the frontier (scripts/frontier.py)

A frontier belongs to the model and a request shape (client, dataset, lengths, arrival mode), so
runs of different suite files share it when they ask for the same requests. Target **{target}**
is judged only on the shapes of `judging_suites`; a run with none of them is a `diagnostic`, with
no verdict. Each shape has a `score`: the mean output tok/s per GPU over
`score_range_user_tok_s` tok/s per user, before and after this run. Its `bands` show the curve; a
band with `measured: false` has no point within the targets, so it only borrows a faster
point's value: that is where the frontier is weakest known.

```json
{frontier}
```

## What you can propose

- Model profiles: {model_profiles}
- Scenario layers that exist (compose with `+`): {layers}. Read a layer's description in
  config/scenarios/<layer>.json before you say a layout cannot be built: for example
  `min-nodes-1` alone gives TP1 x DP4 (EP4) on one node for a TP1 model.
- Suites: {suites}
- Aim at the judged score: say which shape and band a proposal should raise, and by how much
  the floors allow. A diagnostic run (another suite) is fine to find a cause; confirm the fix on
  a judging suite.
- Each proposal changes one thing against its parent run and says why, from your analysis. The
  parent is this run unless you set `parent` to another run id from the list below.
- The driver ends a line after {line_stop} runs in a row (this run, then its parents) that did
  not move the frontier; diagnostics count as not moving. A proposal from a stopped line is
  refused: start from another run, or stop.
- A setting that no layer has yet is `kind: layer`: a vLLM option that exists (for one PD role,
  through `role_server`, e.g. {{"decode": {{"moe-backend": "triton"}}}}) or an environment variable.
  Put the layer in `layer` ({{id, description, server, role_server, environment}}) and use its id in
  `scenario`. The driver writes it to config/scenarios/ and runs it like a benchmark, without
  approval. Settings only: a new layout (topology, deployments) or anything that needs code is
  not a layer. The description says what it sets, why, and which run showed the need.
- The engine limits are main knobs, as important as the layout: `max-num-batched-tokens` (the
  step budget: how a prompt is chunked, TTFT against prefill throughput and ITL) and
  `max-num-seqs` (how many requests run at once: KV use, output per GPU against ITL), per role
  in PD. A layout is judged fairly only at good values for this workload: sweep them on each new
  layout or workload before you call it better or worse, and again when the bottleneck is class
  A, B, C or D. Sweep with `sweep`: {{role: prefill | decode | server (no PD), setting:
  max-num-seqs | max-num-batched-tokens, values: [at most {max_sweep} integers]}}. One sweep
  proposal is one run per value, each with the same parent, so it counts as one proposal and
  does not extend the line. The driver writes each value as a layer (`<role>-<setting>-<value>`,
  replacing an earlier one of the same role and setting): a sequence cap above 512 brings the
  CUDA graph sizes along, and a decode role's step budget follows its cap.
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
- Other loops, on other targets or models (read them when one may already have measured what you
  need, such as a layout or a setting on the same model): {other_loops}. Each ledger line is one
  event (`proposed` with scenario and hypothesis, `done` with `run_id` and frontier verdict,
  `analyzed` with the agent's verdict); a run's notes are in notes/<run_id>/NOTES.md and its
  record in results/<run_id>/. Do not read their instructions.md (you follow this loop's
  instructions only), and do not propose into them.
- Propose at most {max_proposals} experiments, or none and `stop: true` when the frontier no longer moves or
  the remaining room is within noise.

## Answer

Do not put timestamps in the notes; the driver adds them. Return only JSON with these fields:
- `notes`: Markdown for the run's NOTES.md: Looked at (with paths), Analysis (floors and their
  assumptions, frontier position, bottleneck class and the numbers behind it), Verdict, Next.
- `verdict`: one line, against the parent and the frontier.
- `bottleneck`: the class from the diagnosis skill (e.g. "F. HBM-bound decode") and one line why.
- `proposals`: list of {{target, model_profile, scenario, suite, nodes (or null), parent (or
  null: this run), hypothesis, kind, layer, sweep, evidence}}; `layer` is null except for `kind: layer`; `sweep` is null except for a sweep (then kind is benchmark and scenario is the base without the swept value); `evidence` is null except for
  kernel work, where it is {{bottleneck, floor_gap, profiled_run, tried}}. For kernel work, scenario and suite name the benchmark to run after the change.
- `stop`: true to end this line of experiments; `stop_reason`: why.
