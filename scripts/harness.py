#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Driver of the optimization loop: proposals in, Slurm jobs out, results back, all in a ledger.

The ledger (harness/ledger.jsonl, or $HARNESS_LEDGER) is an append-only list of events; the
state of an experiment is its last event. Nothing waits in memory, so the driver runs as short
ticks and an approval can come a day later.

    propose   add an experiment: model profile, scenario, suite, parent run, hypothesis
    adopt     RUN_ID: start a line from a complete run the loop did not submit
    tick      collect finished jobs (retry a retriable failure once), check new proposals,
              submit what the budget allows (--submit; without it, print the commands only)
    analyze   ID: one agent call on a finished run (harness_agent.py); the driver writes the
              agent's notes to the run's NOTES.md and adds its proposals (parent = the run)
    loop      tick, submit and analyse every interval_s until max_analyses new analyses, max_hours,
              or nothing is left (--set KEY=VALUE changes settings first)
    config    list the settings (loop_config.py, harness/config.json), or set one: config KEY VALUE
    status    what waits for approval or kernel work, what runs, what finished
    approve / reject ID
    open      ID: start (or resume) the interactive session for a kernel-work item, with its brief
    close     ID: end a kernel-work item once the change is done (or dropped)

Your instructions for the agent: harness/instructions.md for the whole loop (read at every
analysis, so you can change it any time), and `propose --instructions` for one line (its child
proposals inherit it). The numbers below are settings (loop_config.py).

Checks of a proposal: the scenario resolves; no complete run of the same model profile,
scenario, suite file and node count exists (in results/ or the ledger); the loop's jobs stay
within max_loop_nodes nodes and the user's running nodes within max_user_nodes. A proposal over
max_loop_nodes waits for approval; an approved one is checked again when it is submitted.
Kernel or library work is never run by the loop: it is handed to an interactive session (Claude
Code or Pi, `open ID`), where a person sees and steers the code change. An agent's kernel
proposal must first pass the gate: a profiled run, a part at least kernel_min_gap above its floor,
and setting or layout changes of this loop already tried; otherwise it is refused, with the reason
in the ledger for the next analysis. Its brief is the proposal's hypothesis,
with the analysis in the parent run's notes; `close ID` ends it, and the benchmark of the change is proposed like any other experiment.
A setting no layer has yet (a vLLM option or an environment variable, no code) is a `kind: layer`
proposal: the driver writes its settings layer to config/scenarios/ and runs it like a benchmark.
`status` lists the layers it wrote that are not committed yet.
A line (a run and its parent runs) ends after line_stop runs in a row that did not move the
frontier: the driver refuses an agent's next proposal from it, so the agent must start from
another run.
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import frontier
import harness_agent
import loop_config
import scenario
from scenario import DISAGGREGATED_LAYER_KEYS, resolve_scenario, select_nodes
from script_utils import file_sha256

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path(os.getenv("HARNESS_LEDGER") or ROOT / "harness" / "ledger.jsonl")
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
PLATFORM = "cuda"
ACTIVE = ("submitted",)
OPEN = ("proposed", "queued", "approved", "submitted", "done")
# Events of the loop runner itself, under the id LOOP; they are not experiments.
LOOP = "loop"
# The keys of a layer the loop may write: settings that compose with any scenario, no layout.
LAYER_KEYS = DISAGGREGATED_LAYER_KEYS
SETTINGS = ("server", "role_server", "environment")
# Frontier verdicts that count as progress for a line.
MOVED = ("moved", "first run")
TERMINAL_SLURM = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- Ledger ---------------------------------------------------------------------------------

def events() -> list[dict[str, Any]]:
    if not LEDGER.is_file():
        return []
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()]


def append(experiment: str, event: str, **data: Any) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as stream:
        stream.write(json.dumps({"at": now(), "id": experiment, "event": event, **data}) + "\n")


# Every experiment: its fields merged over its events, and its state (the last event).
def experiments() -> dict[str, dict[str, Any]]:
    state: dict[str, dict[str, Any]] = {}
    for item in events():
        if item["id"] == LOOP:
            continue
        record = state.setdefault(item["id"], {"id": item["id"], "attempts": 0})
        record.update({k: v for k, v in item.items() if k not in ("id", "event", "at")})
        record["state"], record["changed_at"] = item["event"], item["at"]
        if item["event"] == "submitted":
            record["attempts"] += 1
    return state


# Hold the ledger lock, so a tick and an approve never interleave.
@contextmanager
def locked() -> Iterator[None]:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with (LEDGER.parent / ".lock").open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


# ---- Slurm and results ----------------------------------------------------------------------

def run(command: list[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=120).stdout


def job_state(job: str) -> str:
    lines = run(["sacct", "-j", job, "-X", "-n", "-P", "-o", "State"]).split()
    return lines[0].split()[0] if lines else "PENDING"


def user_running_nodes() -> int:
    return sum(int(n) for n in run(["squeue", "-u", os.environ["USER"], "-t", "R", "-h", "-o", "%D"]).split())


# The identity a duplicate shares: model profile, scenario, suite file content, nodes.
def identity(model_profile: str, scenario: str, suite_sha256: str, nodes: int) -> str:
    return f"{model_profile}|{scenario}|{suite_sha256}|{nodes}"


def completed_runs() -> dict[str, str]:
    found = {}
    for path in glob.glob(str(RESULTS / "*" / "manifest.json")):
        manifest = json.loads(Path(path).read_text())
        if manifest.get("status") != "complete":
            continue
        key = identity(manifest["scenario"].get("model_profile", "glm-5.3"), manifest["scenario"]["id"],
                       manifest["suite"]["sha256"], manifest["topology"]["nodes"])
        found[key] = manifest["run_id"]
    return found


def run_of_job(job: str) -> dict[str, Any] | None:
    for path in glob.glob(str(RESULTS / f"*-{job}-*" / "manifest.json")):
        return json.loads(Path(path).read_text())
    return None


def job_event(job: str) -> dict[str, Any] | None:
    path = LOGS / f"run-{job}" / "job-event.json"
    return json.loads(path.read_text()) if path.is_file() else None


# ---- Tick -----------------------------------------------------------------------------------

def collect(state: dict[str, dict[str, Any]]) -> None:
    for record in state.values():
        if record["state"] not in ACTIVE or job_state(record["job"]) not in TERMINAL_SLURM:
            continue
        manifest = run_of_job(record["job"])
        if manifest and manifest.get("status") == "complete":
            append(record["id"], "done", run_id=manifest["run_id"], validity=(manifest.get("validity") or {}).get("status"),
                   frontier=verdict(manifest["run_id"], record.get("target")))
            continue
        error = (manifest or {}).get("error_class") or ((job_event(record["job"]) or {}).get("error")) or {}
        if error.get("retriable") and record["attempts"] <= loop_config.get("retries"):
            append(record["id"], "queued", retry_of=record["job"], error=error)
        else:
            append(record["id"], "failed", error=error or {"type": "unknown", "evidence": job_state(record["job"])})


# Where the run stands on its target's frontier (frontier.py); a failure here never stops a tick.
def verdict(run_id: str, target: str | None) -> str:
    try:
        return frontier.position(run_id, target=target)["verdict"]
    except Exception as error:  # noqa: BLE001 - recorded, not raised
        return f"unknown: {error!r}"


# A run with a profile: torch windows that recorded, or the nsys layer.
def profiled(run_id: str) -> bool:
    path = RESULTS / run_id / "manifest.json"
    if not path.is_file():
        return False
    manifest = json.loads(path.read_text())
    windows = (manifest.get("profiles") or {}).get("windows") or []
    return any("error" not in window for window in windows) or "nsys" in manifest["scenario"]["id"].split("+")


# Why an agent's kernel proposal may not go to an interactive session yet, or None if it may.
def kernel_gate(record: dict[str, Any], state: dict[str, dict[str, Any]]) -> str | None:
    if record.get("by", "user") == "user":
        return None
    evidence = record.get("evidence") or {}
    if not profiled(evidence.get("profiled_run") or ""):
        return "no profiled run behind it: propose a profiling run first"
    gap = loop_config.get("kernel_min_gap")
    if (evidence.get("floor_gap") or 0) < gap:
        return f"floor gap {evidence.get('floor_gap')} < {gap}: not enough room for a kernel"
    if not [t for t in evidence.get("tried") or [] if (state.get(t) or {}).get("state") in ("analyzed", "done")]:
        return "no setting or layout change for this class was tried in this loop yet"
    return None


# Why an agent may not extend the line of its parent run (the last line_stop runs of the line
# did not move the frontier; diagnostics count as not moving), or None if it may.
def line_stopped(record: dict[str, Any], state: dict[str, dict[str, Any]]) -> str | None:
    if record.get("by", "user") == "user":
        return None
    by_run = {r["run_id"]: r for r in state.values() if r.get("run_id")}
    line, parent, length = [], record.get("parent"), loop_config.get("line_stop")
    while parent in by_run and len(line) < length:
        line.append(by_run[parent])
        parent = by_run[parent].get("parent")
    if len(line) < length or any(str(r.get("frontier", "")).startswith(MOVED) for r in line):
        return None
    runs = ", ".join(f"{r['id']} ({r.get('frontier')})" for r in line)
    return f"line stopped: {runs} did not move the frontier; propose from another run"


# Write the settings layer of a `kind: layer` proposal; returns its path and whether it is new.
# The same layer again is reused; another one with the same id is refused.
def write_layer(layer: Any, scenario_id: str) -> tuple[Path, bool]:
    if not isinstance(layer, dict) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", str(layer.get("id", ""))):
        raise ValueError("a layer proposal needs a layer with an id of lowercase letters, digits and dashes")
    extra = sorted(set(layer) - LAYER_KEYS)
    if extra:
        raise ValueError(f"layer {layer['id']} sets {', '.join(extra)}; the loop writes settings layers only "
                         f"({', '.join(sorted(LAYER_KEYS))})")
    if not str(layer.get("description", "")).strip() or not any(layer.get(key) for key in SETTINGS):
        raise ValueError(f"layer {layer['id']} needs a description and at least one of {', '.join(SETTINGS)}")
    if layer["id"] not in scenario_id.split("+"):
        raise ValueError(f"scenario {scenario_id} does not use layer {layer['id']}")
    path = scenario.SCENARIO_DIR / f"{layer['id']}.json"
    if path.is_file():
        if json.loads(path.read_text()) != layer:
            raise ValueError(f"layer {layer['id']} exists with other settings; choose another id")
        return path, False
    path.write_text(json.dumps(layer, indent=2) + "\n")
    return path, True


# Resolve a proposal into its node count and identity, or say why it cannot run.
def check(record: dict[str, Any], done: dict[str, str],
          state: dict[str, dict[str, Any]] | None = None) -> tuple[str, dict[str, Any]]:
    written = None
    try:
        if record.get("kind") == "layer":
            path, new = write_layer(record.get("layer"), record["scenario"])
            written = path if new else None
        resolved = resolve_scenario(record["scenario"], PLATFORM, record["model_profile"])
        nodes = select_nodes(resolved, record.get("nodes"))
        suite = ROOT / record["suite"]
        key = identity(record["model_profile"], resolved["id"], file_sha256(suite), nodes)
    except (OSError, ValueError, KeyError) as error:
        if written:
            written.unlink()
        return "invalid", {"reason": str(error)}
    if key in done:
        return "duplicate", {"run_id": done[key]}
    stopped = line_stopped(record, state) if state is not None and record.get("kind") != "kernel" else None
    if stopped:
        return "line-stopped", {"reason": stopped}
    if record.get("kind") == "kernel":
        refused = kernel_gate(record, state or {})
        if refused:
            return "kernel-refused", {"reason": refused}
        return "kernel-work", {"reason": "kernel or library work: do it in an interactive session (harness open)"}
    limit = loop_config.get("max_loop_nodes")
    if nodes > limit:
        return "awaiting-approval", {"nodes": nodes, "key": key, "reason": f"{nodes} nodes > {limit}"}
    return "queued", {"nodes": nodes, "key": key}


def submit_command(record: dict[str, Any]) -> list[str]:
    return [sys.executable, str(ROOT / "scripts/submit-serve.py"), "--model-profile", record["model_profile"],
            "--scenario", record["scenario"], "--benchmark-suite", record["suite"], "--nodes", str(record["nodes"])]


def tick(submit: bool, analyze: bool = False, agent: str | None = None, effort: str | None = None) -> None:
    advance(submit)
    if analyze:
        finished = [r["id"] for r in experiments().values() if r["state"] == "done"]
        for experiment in finished:
            analyze_run(experiment, agent, effort)
        if finished:
            # Check and submit the new proposals now, not a tick later.
            advance(submit)


# Collect, check and submit, under the ledger lock.
def advance(submit: bool) -> None:
    with locked():
        state = experiments()
        collect(state)
        state = experiments()
        # Adopted runs have no key; their results are in completed_runs() already.
        done = completed_runs() | {r["key"]: r["run_id"] for r in state.values()
                                   if r["state"] in ("done", "analyzed") and r.get("key")}
        for record in state.values():
            if record["state"] == "proposed":
                verdict, data = check(record, done, state)
                append(record["id"], verdict, **data)
        state = experiments()
        config = loop_config.settings()
        loop_nodes = sum(r["nodes"] for r in state.values() if r["state"] in ACTIVE)
        user_nodes = user_running_nodes()
        for record in sorted(state.values(), key=lambda r: r["changed_at"]):
            if record["state"] not in ("queued", "approved"):
                continue
            # Checked again: a result may have arrived since the proposal or the approval.
            verdict, data = check(record, done)
            if verdict in ("invalid", "duplicate"):
                append(record["id"], verdict, **data)
                continue
            nodes = data["nodes"]
            approved = record["state"] == "approved"
            if (not approved and loop_nodes + nodes > config["max_loop_nodes"]) or user_nodes + nodes > config["max_user_nodes"]:
                print(f"{record['id']}: waits for nodes (loop {loop_nodes}, user {user_nodes}, needs {nodes})")
                continue
            command = submit_command({**record, **data})
            if not submit:
                print(f"{record['id']}: would submit: {' '.join(command[1:])}")
                continue
            output = run(command)
            job = re.search(r"Submitted batch job (\d+)", output)
            if not job:
                append(record["id"], "failed", error={"type": "submit", "evidence": output[-300:]})
                continue
            append(record["id"], "submitted", job=job[1], **data)
            loop_nodes += nodes
            user_nodes += nodes


# ---- Analysis -------------------------------------------------------------------------------

def summary_line(record: dict[str, Any]) -> str:
    outcome = {"analyzed": lambda: f"verdict: {record.get('verdict')}; bottleneck: {record.get('bottleneck')}",
               "kernel-refused": lambda: f"refused: {record.get('reason')}",
               "line-stopped": lambda: str(record.get("reason")),
               "duplicate": lambda: f"same as {record.get('run_id')}",
               "failed": lambda: f"failed: {(record.get('error') or {}).get('type')}"}.get(record["state"], str)()
    run = f" run {record['run_id']}" if record.get("run_id") else ""
    return (f"{record['id']} {record['state']}{run}: {record.get('model_profile')} {record.get('scenario')} "
            f"{record.get('suite')} ({record.get('target')}) - {record.get('hypothesis', '')}"
            + (f" => {outcome}" if outcome else ""))


# The parent runs of an experiment, newest first: what each changed, its verdict and its notes.
def lineage(record: dict[str, Any], state: dict[str, dict[str, Any]]) -> list[str]:
    by_run = {r["run_id"]: r for r in state.values() if r.get("run_id")}
    lines, parent, seen = [], record.get("parent"), set()
    while parent and parent not in seen:
        seen.add(parent)
        path = RESULTS / parent / "manifest.json"
        notes = harness_agent.notes_folder(json.loads(path.read_text())) / "NOTES.md" if path.is_file() else "none"
        ancestor = by_run.get(parent)
        if ancestor is None:
            lines.append(f"{parent} (outside this loop); notes: {notes}")
            break
        lines.append(f"{parent} (experiment {ancestor['id']}): {ancestor.get('scenario')} {ancestor.get('suite')} - "
                     f"{ancestor.get('hypothesis', '')} => {ancestor.get('verdict', ancestor['state'])}; "
                     f"{ancestor.get('bottleneck', '')}; notes: {notes}")
        parent = ancestor.get("parent")
    return lines


def instructions_file() -> Path:
    return LEDGER.parent / "instructions.md"


# Your instructions for this analysis: the loop's file (HTML comments dropped) and the line's own.
def instructions(record: dict[str, Any]) -> str:
    path = instructions_file()
    text = re.sub(r"<!--.*?-->", "", path.read_text(), flags=re.DOTALL).strip() if path.is_file() else ""
    parts = [f"For the whole loop ({path}):\n{text}"] if text else []
    if record.get("instructions"):
        parts.append(f"For this line of experiments:\n{record['instructions']}")
    return "\n\n".join(parts) or "(none: use your judgment within the target)"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# One agent call on a done experiment. The call runs outside the lock (it takes minutes); its
# notes and proposals are written under it. A failed call is recorded and can be run again.
def analyze_run(experiment: str, agent: str | None = None, effort: str | None = None) -> None:
    config = loop_config.settings()
    agent, effort = agent or config["agent"], effort or config["effort"]
    record = experiments()[experiment]
    if record["state"] not in ("done", "analysis-failed"):
        raise SystemExit(f"{experiment} has no finished run to analyse ({record['state']})")
    manifest = json.loads((RESULTS / record["run_id"] / "manifest.json").read_text())
    print(f"{experiment}: analysing {record['run_id']} with {agent}", flush=True)
    try:
        state = experiments()
        told = instructions(record)
        text = harness_agent.prompt(record, manifest, frontier.position(record["run_id"], target=record.get("target")),
                                    [summary_line(r) for r in state.values()], lineage(record, state), told)
        result = harness_agent.analyze(agent, text, effort, harness_agent.readable_dirs(manifest))
    except Exception as error:  # noqa: BLE001 - recorded in the ledger, then reported
        with locked():
            append(experiment, "analysis-failed", agent=agent, error=repr(error)[-500:])
        print(f"{experiment}: analysis failed: {error!r}"[:600])
        return
    notes = harness_agent.notes_folder(manifest) / "NOTES.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    effort = effort or harness_agent.AGENTS[agent]["effort"]
    with notes.open("a") as stream:
        stream.write(f"\n[{now()[:16]}] **Analysis by the loop ({agent}, {effort} effort; experiment {experiment})**\n\n"
                     f"{result['notes'].strip()}\n")
    with locked():
        # A proposal extends this run unless it names another run of the results as its parent.
        ids = [add_proposal({**proposal, "by": agent, "instructions": record.get("instructions"),
                             "parent": proposal["parent"] if (RESULTS / str(proposal.get("parent"))).is_dir() else record["run_id"]})
               for proposal in result["proposals"]]
        append(experiment, "analyzed", agent=agent, effort=effort, verdict=result["verdict"],
               bottleneck=result["bottleneck"], stop=result["stop"], stop_reason=result.get("stop_reason"),
               proposals=ids, notes=str(notes), meta=result.get("_meta"), instructions_sha256=sha256(told))
    print(f"{experiment}: {result['verdict']} | {result['bottleneck']} | proposals {ids or 'none'}")


# ---- Commands -------------------------------------------------------------------------------

# Add a proposal under the lock the caller holds; returns its experiment id.
def add_proposal(fields: dict[str, Any]) -> str:
    experiment = f"e{len(experiments()) + 1:04d}"
    append(experiment, "proposed", **{k: v for k, v in fields.items() if v is not None})
    return experiment


def adopt(args: argparse.Namespace) -> None:
    path = RESULTS / args.run_id / "manifest.json"
    if not path.is_file() or json.loads(path.read_text())["status"] != "complete":
        raise SystemExit(f"{args.run_id} is not a complete run under {RESULTS}")
    manifest = json.loads(path.read_text())
    with locked():
        experiment = add_proposal({"model_profile": manifest["scenario"].get("model_profile"),
                                   "scenario": manifest["scenario"]["id"], "suite": manifest["suite"]["path"],
                                   "target": args.target, "hypothesis": args.hypothesis, "by": "user"})
        append(experiment, "done", run_id=args.run_id, validity=(manifest.get("validity") or {}).get("status"),
               frontier=verdict(args.run_id, args.target), adopted=True)
    print(experiment)


def propose(args: argparse.Namespace) -> None:
    fields = {k: v for k, v in vars(args).items() if k not in ("command", "func")}
    if fields.get("layer"):
        fields["layer"] = json.loads(Path(fields["layer"]).read_text())
    with locked():
        experiment = add_proposal(fields)
    print(experiment)


BRIEF = """# Kernel work {id}

{hypothesis}

- Evidence: {evidence}
- Parent run: {parent} (results/{parent}/, its notes: {parent_notes})
- Benchmark to run after the change: {model_profile} {scenario} {suite}

How to work:
- Theory first (the `diagnosis` skill): confirm the gap against the floor and the profile before
  changing code; write what you find to the parent run's notes.
- Work in a scratch copy or a git worktree, not in the main working tree. Land the change as a
  runtime patch under patches/ with a scenario layer (README, "Runtime patches"); commit only
  when the user asks.
- When it works: `scripts/harness.py propose --parent {parent} --target {target} ...` for the
  benchmark, then `scripts/harness.py close {id} --reason "..."`.
"""


# The brief of a kernel-work item: in the parent run's notes folder.
def brief(record: dict[str, Any]) -> Path:
    parent = record.get("parent")
    manifest = RESULTS / (parent or "") / "manifest.json"
    folder = (harness_agent.notes_folder(json.loads(manifest.read_text())) if parent and manifest.is_file()
              else harness_agent.root_dir(harness_agent.NOTES | {"path": f"kernel-{record['id']}"}))
    path = folder / f"kernel-{record['id']}.md"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(BRIEF.format(**{**record, "parent": parent or "none", "parent_notes": folder / "NOTES.md",
                                        "evidence": json.dumps(record.get("evidence"))}))
    return path


# Start, or resume, the interactive session of a kernel-work item; it replaces this process.
def open_session(args: argparse.Namespace) -> None:
    with locked():
        record = experiments().get(args.id)
        if record is None or record["state"] != "kernel-work":
            raise SystemExit(f"{args.id} is not kernel work ({record['state'] if record else 'unknown'})")
        spec = harness_agent.AGENTS[args.agent]
        resume = record.get("session") if record.get("agent") == args.agent else None
        session = resume or str(uuid.uuid4())
        path = brief(record)
        append(args.id, "kernel-work", agent=args.agent, session=session, brief=str(path))
    effort = args.effort or spec["effort"]
    start = f"Read {path} and the files it names, then do the kernel work it describes, with me."
    if spec["cli"] == "claude":
        command = (["claude", "--resume", session] if resume else
                   ["claude", "--model", spec["model"], "--effort", effort, "--session-id", session, start])
    else:
        command = ["pi", "--model", spec["model"], "--thinking", effort, "--session-id", session,
                   *([] if resume else [start])]
    print(f"{args.id}: {'resuming' if resume else 'starting'} {spec['cli']} session {session}; brief {path}")
    os.chdir(ROOT)
    os.execvp(command[0], command)


def close(args: argparse.Namespace) -> None:
    with locked():
        record = experiments().get(args.id)
        if record is None or record["state"] != "kernel-work":
            raise SystemExit(f"{args.id} is not kernel work ({record['state'] if record else 'unknown'})")
        append(args.id, "closed", close_reason=args.reason)


def decide(args: argparse.Namespace) -> None:
    with locked():
        record = experiments().get(args.id)
        if record is None or record["state"] != "awaiting-approval":
            raise SystemExit(f"{args.id} is not awaiting approval ({record['state'] if record else 'unknown'})")
        append(args.id, "approved" if args.command == "approve" else "rejected", decision_reason=args.reason)


def tracked(path: Path) -> bool:
    return subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=ROOT, capture_output=True,
                          check=False).returncode == 0


# The layers the loop wrote that git does not track yet, with the state of their latest experiment.
def uncommitted_layers(state: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    layers = {r["layer"]["id"]: r for r in state.values() if r.get("kind") == "layer" and isinstance(r.get("layer"), dict)}
    return {name: r for name, r in layers.items()
            if (scenario.SCENARIO_DIR / f"{name}.json").is_file() and not tracked(scenario.SCENARIO_DIR / f"{name}.json")}


# The last loop runner: its start event, whether it still runs (same host, live pid), its end.
def loop_state() -> dict[str, Any] | None:
    runs = [e for e in events() if e["id"] == LOOP]
    starts = [e for e in runs if e["event"] == "loop-started"]
    if not starts:
        return None
    start = starts[-1]
    ended = next((e for e in runs[runs.index(start) + 1:] if e["event"] == "loop-ended"), None)
    alive = False
    if ended is None and start.get("host") == socket.gethostname():
        try:
            os.kill(start["pid"], 0)
            alive = True
        except OSError:
            pass
    return {**start, "running": alive, "ended": ended}


def analysed(state: dict[str, dict[str, Any]]) -> int:
    return sum(1 for r in state.values() if r["state"] == "analyzed")


def loop(args: argparse.Namespace) -> None:
    if args.set:
        loop_config.save(dict(loop_config.parse(item) for item in args.set))
    running = loop_state()
    if running and running["running"]:
        raise SystemExit(f"a loop already runs (pid {running['pid']}, since {running['at']}); stop it first")
    config = loop_config.settings()
    with locked():
        first = analysed(experiments())
        append(LOOP, "loop-started", pid=os.getpid(), host=socket.gethostname(), settings=config,
               analysed_before=first, instructions_sha256=sha256(instructions({})))
    start, reason = time.time(), None
    try:
        while reason is None:
            config = loop_config.settings()
            print(f"[{now()}] tick", flush=True)
            try:
                tick(True, True, config["agent"], config["effort"])
            except Exception as error:  # noqa: BLE001 - one failed tick must not end the loop
                print(f"[{now()}] tick failed: {error!r}", flush=True)
            state = experiments()
            new, waiting = analysed(state) - first, sum(1 for r in state.values() if r["state"] in OPEN)
            print(f"[{now()}] new analyses {new}/{config['max_analyses']}, open experiments {waiting}", flush=True)
            if new >= config["max_analyses"]:
                reason = f"analysis budget reached ({config['max_analyses']})"
            elif not waiting:
                reason = "nothing left to run or analyse"
            elif time.time() - start > config["max_hours"] * 3600:
                reason = f"time budget reached ({config['max_hours']} h)"
            else:
                time.sleep(config["interval_s"])
    except KeyboardInterrupt:
        reason = "stopped by you"
    with locked():
        append(LOOP, "loop-ended", reason=reason)
    print(f"[{now()}] loop ended: {reason}", flush=True)


def config_command(args: argparse.Namespace) -> None:
    if args.key:
        if args.value is None:
            raise SystemExit("usage: harness.py config KEY VALUE")
        loop_config.save(dict([loop_config.parse(f"{args.key}={args.value}")]))
    values, changed = loop_config.settings(), loop_config.changed()
    print(f"Settings (yours in {loop_config.PATH}; set one with: harness.py config KEY VALUE)")
    for key, (default, meaning) in loop_config.DEFAULTS.items():
        mark = f"   (default {json.dumps(default)})" if key in changed else ""
        print(f"  {key:<15} {json.dumps(values[key])}{mark}\n                  {meaning}")


def status(_: argparse.Namespace) -> None:
    state = experiments()
    runner = loop_state()
    if runner:
        since = f"since {runner['at']}, {analysed(state) - runner.get('analysed_before', 0)} new analyses"
        print(f"Loop: running (pid {runner['pid']}, {since})" if runner["running"] else
              f"Loop: not running; last ended: {(runner['ended'] or {}).get('reason', 'stopped without a record')}")
    path = instructions_file()
    told = instructions({})
    print(f"Instructions: {path}" + ("" if path.is_file() and not told.startswith("(none") else " (none; write it to steer the agent)"))
    if loop_config.changed():
        print(f"Settings you changed: {json.dumps(loop_config.changed())} (harness.py config)")
    groups = (("Awaiting your approval", ("awaiting-approval",)),
              ("Kernel work for an interactive session (harness open ID)", ("kernel-work",)), ("Running", ACTIVE),
              ("Queued", ("queued", "approved", "proposed")), ("Finished", ("done", "analyzed", "analysis-failed", "failed", "duplicate", "invalid", "rejected", "closed",
                            "kernel-refused", "line-stopped")))
    for title, states in groups:
        rows = [r for r in state.values() if r["state"] in states]
        if not rows:
            continue
        print(f"{title}:")
        for r in rows:
            detail = {"awaiting-approval": r.get("reason"), "submitted": f"job {r.get('job')}",
                      "done": f"{r.get('run_id')} ({r.get('validity')}; {r.get('frontier')})", "failed": (r["error"] if isinstance(r.get("error"), dict) else {}).get("type"),
                      "duplicate": f"same as {r.get('run_id')}", "invalid": r.get("reason"),
                      "analyzed": f"{r.get('verdict')}; {r.get('bottleneck')}; next {r.get('proposals') or 'stop'}",
                      "analysis-failed": r.get("error"),
                      "kernel-work": f"parent {r.get('parent') or 'none'}" + (f"; session {r['session']}" if r.get("session") else ""),
                      "closed": r.get("close_reason"), "kernel-refused": r.get("reason"), "line-stopped": r.get("reason")}.get(r["state"], "")
            print(f"  {r['id']}  {r['state']:<17} {r['model_profile']} {r['scenario']} {r['suite']}"
                  f"{f'  [{detail}]' if detail else ''}\n        {r.get('hypothesis', '')}")
    layers = uncommitted_layers(state)
    if layers:
        print("Layers the loop wrote to config/scenarios/, not committed:")
        for name, r in layers.items():
            advice = {"done": "its run completed: commit it", "analyzed": "its run completed: commit it",
                      "failed": "its run failed: fix or delete it"}.get(r["state"], "")
            print(f"  {name}.json  {r['id']} {r['state']}{f' - {advice}' if advice else ''}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--model-profile", required=True)
    p.add_argument("--scenario", required=True)
    p.add_argument("--suite", required=True, help="suite path relative to the repository")
    p.add_argument("--nodes", type=int)
    p.add_argument("--parent", help="run id this experiment changes")
    p.add_argument("--target", required=True, choices=("general", "agentic"),
                   help="what the experiment optimizes for; it sets the suite and the frontier it is judged on")
    p.add_argument("--hypothesis", required=True)
    p.add_argument("--kind", choices=harness_agent.KINDS, default="benchmark")
    p.add_argument("--layer", help="kind layer: a JSON settings layer; the driver writes it to config/scenarios/")
    p.add_argument("--by", default="user", help="who proposed it: user or agent")
    p.add_argument("--instructions", help="for this line: what you want; its child proposals inherit it")
    p.set_defaults(func=propose)
    d = sub.add_parser("adopt")
    d.add_argument("run_id")
    d.add_argument("--target", required=True, choices=("general", "agentic"))
    d.add_argument("--hypothesis", required=True)
    d.set_defaults(func=adopt)
    t = sub.add_parser("tick")
    t.add_argument("--submit", action="store_true", help="submit; without it, print the commands only")
    t.add_argument("--analyze", action="store_true", help="run the analysis agent on finished runs")
    agents = {"choices": list(harness_agent.AGENTS), "help": "the analysis agent (default: setting agent)"}
    t.add_argument("--agent", **agents)
    t.add_argument("--effort", help="the agent's thinking effort (default: the agent's own)")
    t.set_defaults(func=lambda a: tick(a.submit, a.analyze, a.agent, a.effort))
    a = sub.add_parser("analyze")
    a.add_argument("id")
    a.add_argument("--agent", **agents)
    a.add_argument("--effort")
    a.set_defaults(func=lambda a: analyze_run(a.id, a.agent, a.effort))
    sub.add_parser("status").set_defaults(func=status)
    lp = sub.add_parser("loop", help="tick, submit and analyse until a budget ends; run it with nohup")
    lp.add_argument("--set", action="append", metavar="KEY=VALUE", help="change a setting first (repeat it)")
    lp.set_defaults(func=loop)
    cf = sub.add_parser("config", help="list the settings, or set one")
    cf.add_argument("key", nargs="?")
    cf.add_argument("value", nargs="?", help="JSON (a bare word is a string)")
    cf.set_defaults(func=config_command)
    o = sub.add_parser("open")
    o.add_argument("id")
    o.add_argument("--agent", **agents)
    o.add_argument("--effort")
    o.set_defaults(func=open_session)
    c = sub.add_parser("close")
    c.add_argument("id")
    c.add_argument("--reason", required=True)
    c.set_defaults(func=close)
    for name in ("approve", "reject"):
        d = sub.add_parser(name)
        d.add_argument("id")
        d.add_argument("--reason")
        d.set_defaults(func=decide)
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
