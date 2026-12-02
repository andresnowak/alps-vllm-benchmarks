#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Driver of the optimization loop: proposals in, Slurm jobs out, results back, all in a ledger.

The ledger (harness/ledger.jsonl, or $HARNESS_LEDGER) is an append-only list of events; the
state of an experiment is its last event. Nothing waits in memory, so the driver runs as short
ticks and an approval can come a day later.

    propose   add an experiment: model profile, scenario, suite, parent run, hypothesis
    tick      collect finished jobs (retry a retriable failure once), check new proposals,
              submit what the budget allows (--submit; without it, print the commands only)
    analyze   ID: one agent call on a finished run (harness_agent.py); the driver writes the
              agent's notes to the run's NOTES.md and adds its proposals (parent = the run)
    status    what waits for approval or kernel work, what runs, what finished
    approve / reject ID
    open      ID: start (or resume) the interactive session for a kernel-work item, with its brief
    close     ID: end a kernel-work item once the change is done (or dropped)

Checks of a proposal: the scenario resolves; no complete run of the same model profile,
scenario, suite file and node count exists (in results/ or the ledger); the loop's jobs stay
within MAX_LOOP_NODES nodes and the user's running nodes within MAX_USER_NODES. A proposal over
MAX_LOOP_NODES waits for approval; an approved one is checked again when it is submitted.
Kernel or library work is never run by the loop: it is handed to an interactive session (Claude
Code or Pi, `open ID`), where a person sees and steers the code change. An agent's kernel
proposal must first pass the gate: a profiled run, a part at least KERNEL_MIN_GAP above its floor,
and setting or layout changes of this loop already tried; otherwise it is refused, with the reason
in the ledger for the next analysis. Its brief is the proposal's hypothesis,
with the analysis in the parent run's notes; `close ID` ends it, and the benchmark of the change is proposed like any other experiment.
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import frontier
import harness_agent
from scenario import resolve_scenario, select_nodes
from script_utils import file_sha256

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path(os.getenv("HARNESS_LEDGER") or ROOT / "harness" / "ledger.jsonl")
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
# Nodes the loop may hold without asking, and the user's total running nodes.
MAX_LOOP_NODES = 24
MAX_USER_NODES = 64
# A retriable failure (failures.py) is submitted again this many times.
RETRIES = 1
PLATFORM = "cuda"
ACTIVE = ("submitted",)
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
                   frontier=verdict(manifest["run_id"]))
            continue
        error = (manifest or {}).get("error_class") or ((job_event(record["job"]) or {}).get("error")) or {}
        if error.get("retriable") and record["attempts"] <= RETRIES:
            append(record["id"], "queued", retry_of=record["job"], error=error)
        else:
            append(record["id"], "failed", error=error or {"type": "unknown", "evidence": job_state(record["job"])})


# Where the run stands on its workload's frontier (frontier.py); a failure here never stops a tick.
def verdict(run_id: str) -> str:
    try:
        return frontier.position(run_id)["verdict"]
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
    if (evidence.get("floor_gap") or 0) < harness_agent.KERNEL_MIN_GAP:
        return f"floor gap {evidence.get('floor_gap')} < {harness_agent.KERNEL_MIN_GAP}: not enough room for a kernel"
    if not [t for t in evidence.get("tried") or [] if (state.get(t) or {}).get("state") in ("analyzed", "done")]:
        return "no setting or layout change for this class was tried in this loop yet"
    return None


# Resolve a proposal into its node count and identity, or say why it cannot run.
def check(record: dict[str, Any], done: dict[str, str],
          state: dict[str, dict[str, Any]] | None = None) -> tuple[str, dict[str, Any]]:
    try:
        resolved = resolve_scenario(record["scenario"], PLATFORM, record["model_profile"])
        nodes = select_nodes(resolved, record.get("nodes"))
        suite = ROOT / record["suite"]
        key = identity(record["model_profile"], resolved["id"], file_sha256(suite), nodes)
    except (OSError, ValueError, KeyError) as error:
        return "invalid", {"reason": str(error)}
    if key in done:
        return "duplicate", {"run_id": done[key]}
    if record.get("kind") == "kernel":
        refused = kernel_gate(record, state or {})
        if refused:
            return "kernel-refused", {"reason": refused}
        return "kernel-work", {"reason": "kernel or library work: do it in an interactive session (harness open)"}
    if nodes > MAX_LOOP_NODES:
        return "awaiting-approval", {"nodes": nodes, "key": key, "reason": f"{nodes} nodes > {MAX_LOOP_NODES}"}
    return "queued", {"nodes": nodes, "key": key}


def submit_command(record: dict[str, Any]) -> list[str]:
    return [sys.executable, str(ROOT / "scripts/submit-serve.py"), "--model-profile", record["model_profile"],
            "--scenario", record["scenario"], "--benchmark-suite", record["suite"], "--nodes", str(record["nodes"])]


def tick(submit: bool, analyze: bool = False, agent: str = harness_agent.DEFAULT_AGENT,
         effort: str | None = None) -> None:
    advance(submit)
    if analyze:
        for record in experiments().values():
            if record["state"] == "done":
                analyze_run(record["id"], agent, effort)


# Collect, check and submit, under the ledger lock.
def advance(submit: bool) -> None:
    with locked():
        state = experiments()
        collect(state)
        state = experiments()
        done = completed_runs() | {r["key"]: r["run_id"] for r in state.values() if r["state"] == "done"}
        for record in state.values():
            if record["state"] == "proposed":
                verdict, data = check(record, done, state)
                append(record["id"], verdict, **data)
        state = experiments()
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
            if (not approved and loop_nodes + nodes > MAX_LOOP_NODES) or user_nodes + nodes > MAX_USER_NODES:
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
               "duplicate": lambda: f"same as {record.get('run_id')}",
               "failed": lambda: f"failed: {(record.get('error') or {}).get('type')}"}.get(record["state"], str)()
    return (f"{record['id']} {record['state']}: {record.get('model_profile')} {record.get('scenario')} "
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


# One agent call on a done experiment. The call runs outside the lock (it takes minutes); its
# notes and proposals are written under it. A failed call is recorded and can be run again.
def analyze_run(experiment: str, agent: str, effort: str | None = None) -> None:
    record = experiments()[experiment]
    if record["state"] not in ("done", "analysis-failed"):
        raise SystemExit(f"{experiment} has no finished run to analyse ({record['state']})")
    manifest = json.loads((RESULTS / record["run_id"] / "manifest.json").read_text())
    print(f"{experiment}: analysing {record['run_id']} with {agent}", flush=True)
    try:
        state = experiments()
        text = harness_agent.prompt(record, manifest, frontier.position(record["run_id"]),
                                    [summary_line(r) for r in state.values()], lineage(record, state), MAX_LOOP_NODES)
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
        ids = [add_proposal({**proposal, "parent": record["run_id"], "by": agent}) for proposal in result["proposals"]]
        append(experiment, "analyzed", agent=agent, effort=effort, verdict=result["verdict"],
               bottleneck=result["bottleneck"], stop=result["stop"], stop_reason=result.get("stop_reason"),
               proposals=ids, notes=str(notes), meta=result.get("_meta"))
    print(f"{experiment}: {result['verdict']} | {result['bottleneck']} | proposals {ids or 'none'}")


# ---- Commands -------------------------------------------------------------------------------

# Add a proposal under the lock the caller holds; returns its experiment id.
def add_proposal(fields: dict[str, Any]) -> str:
    experiment = f"e{len(experiments()) + 1:04d}"
    append(experiment, "proposed", **{k: v for k, v in fields.items() if v is not None})
    return experiment


def propose(args: argparse.Namespace) -> None:
    with locked():
        experiment = add_proposal({k: v for k, v in vars(args).items() if k not in ("command", "func")})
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


def status(_: argparse.Namespace) -> None:
    state = experiments()
    groups = (("Awaiting your approval", ("awaiting-approval",)),
              ("Kernel work for an interactive session (harness open ID)", ("kernel-work",)), ("Running", ACTIVE),
              ("Queued", ("queued", "approved", "proposed")), ("Finished", ("done", "analyzed", "analysis-failed", "failed", "duplicate", "invalid", "rejected", "closed",
                            "kernel-refused")))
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
                      "closed": r.get("close_reason"), "kernel-refused": r.get("reason")}.get(r["state"], "")
            print(f"  {r['id']}  {r['state']:<17} {r['model_profile']} {r['scenario']} {r['suite']}"
                  f"{f'  [{detail}]' if detail else ''}\n        {r.get('hypothesis', '')}")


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
    p.add_argument("--kind", choices=("benchmark", "kernel"), default="benchmark")
    p.add_argument("--by", default="user", help="who proposed it: user or agent")
    p.set_defaults(func=propose)
    t = sub.add_parser("tick")
    t.add_argument("--submit", action="store_true", help="submit; without it, print the commands only")
    t.add_argument("--analyze", action="store_true", help="run the analysis agent on finished runs")
    agents = {"choices": list(harness_agent.AGENTS), "default": harness_agent.DEFAULT_AGENT}
    t.add_argument("--agent", **agents)
    t.add_argument("--effort", help="the agent's thinking effort (default: the agent's own)")
    t.set_defaults(func=lambda a: tick(a.submit, a.analyze, a.agent, a.effort))
    a = sub.add_parser("analyze")
    a.add_argument("id")
    a.add_argument("--agent", **agents)
    a.add_argument("--effort")
    a.set_defaults(func=lambda a: analyze_run(a.id, a.agent, a.effort))
    sub.add_parser("status").set_defaults(func=status)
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
