# Agent notes

What an agent (or a person) learned from a run: the question, what was looked at, the analysis and
the verdict. Results say what happened; these notes say why, and what to try next. Unlike the
scratchpad, this folder is kept.

## Where

- One folder per run: `<notes root>/<run id>/`. The run's `manifest.json` records it relative
  to the root, never as an absolute path:
  `"notes": {"root_env": "NOTES_ROOT", "default_root": "notes", "path": "<run id>"}`.
- The notes root is `$NOTES_ROOT` when it is set, else `notes/` in this repository. To move the
  notes, move the folder and set `NOTES_ROOT`; every manifest still points at the right place.
- A job that failed before the benchmark started has no manifest: use `job-<Slurm job id>/`, and
  read `logs/run-<job>/job-event.json` for its stage and failure class.
- A note on several runs goes in the folder of the newest run and links the others by run id.

## What to write

`NOTES.md` in the run folder, with a `[YYYY-MM-DDTHH:mm]` timestamp on each entry. Add to it;
do not rewrite earlier entries.

1. **Question**: the hypothesis, and the parent run it changes (run id and `setup_fingerprint`).
2. **Looked at**: results, validity flags, server metrics, profiles (nsys, torch), routing
   profile. Give paths; large files such as traces stay outside Git.
3. **Analysis**: the bottleneck and the numbers behind it: share of step time; achieved TFLOPS,
   HBM GB/s and network GB/s against the peak; expert load per rank.
4. **Verdict**: better, worse or within noise, against the parent, per GPU within the serving
   targets.
5. **Next**: the proposed next run and why, or why to stop.

Small files that support the analysis (a table, a plot, a short script) can sit next to
`NOTES.md`.
