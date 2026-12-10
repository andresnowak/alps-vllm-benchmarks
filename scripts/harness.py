#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Driver of the optimization loop: proposals in, Slurm jobs out, results back, all in a ledger.

The ledger (harness/ledger.jsonl; $HARNESS_DIR/ledger.jsonl for another loop, or $HARNESS_LEDGER) is an append-only list of events; an
experiment's state is its last event, so the driver runs as short stateless ticks. Commands,
rules and settings: docs/harness.md.
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import re
import shutil
import signal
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
from script_utils import (
    DEFAULT_MODEL_PROFILE,
    NOTES,
    UNIFORM_ROUTING,
    canonical_sha256,
    file_sha256,
    notes_folder,
    root_dir,
    with_uniform_routing,
)

ROOT = Path(__file__).resolve().parents[1]
# One folder per loop ($HARNESS_DIR, default harness/): its ledger, settings and instructions, so
# several loops can run side by side.
LEDGER = Path(os.getenv("HARNESS_LEDGER") or Path(os.getenv("HARNESS_DIR") or ROOT / "harness") / "ledger.jsonl")
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
PLATFORM = "cuda"
ACTIVE = ("submitted",)
OPEN = ("proposed", "queued", "approved", "submitted", "done")
# Events of the loop runner itself, under the id LOOP; they are not experiments.
LOOP = "loop"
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
            record["submitted_at"] = item["at"]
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
        key = identity(manifest["scenario"].get("model_profile", DEFAULT_MODEL_PROFILE), manifest["scenario"]["id"],
                       manifest["suite"]["sha256"], manifest["topology"]["nodes"])
        found[key] = manifest["run_id"]
    return found


def manifest(run_id: str) -> dict[str, Any] | None:
    path = RESULTS / run_id / "manifest.json"
    return json.loads(path.read_text()) if path.is_file() else None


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
        if error.get("type") == "time-limit" and ((manifest or {}).get("stages") or {}).get("measurement_completed_at"):
            # The timed points had finished: the same suite under the same limit runs out of time again.
            error = {**error, "retriable": False, "measurement_completed": True}
        if error.get("retriable") and record["attempts"] <= loop_config.settings()["retries"]:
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
    record = manifest(run_id)
    if record is None:
        return False
    windows = (record.get("profiles") or {}).get("windows") or []
    return any("error" not in window for window in windows) or "nsys" in record["scenario"]["id"].split("+")


# Why an agent's kernel proposal may not go to an interactive session yet, or None if it may.
def kernel_gate(record: dict[str, Any], state: dict[str, dict[str, Any]]) -> str | None:
    evidence = record.get("evidence") or {}
    if not profiled(evidence.get("profiled_run") or ""):
        return "no profiled run behind it: propose a profiling run first"
    gap = loop_config.settings()["kernel_min_gap"]
    if (evidence.get("floor_gap") or 0) < gap:
        return f"floor gap {evidence.get('floor_gap')} < {gap}: not enough room for a kernel"
    if not [t for t in evidence.get("tried") or [] if (state.get(t) or {}).get("state") in ("analyzed", "done")]:
        return "no setting or layout change for this class was tried in this loop yet"
    return None


# Why an agent may not extend the line of its parent run (the last line_stop runs of the line
# did not move the frontier; diagnostics count as not moving), or None if it may.
def line_stopped(record: dict[str, Any], state: dict[str, dict[str, Any]]) -> str | None:
    length = loop_config.settings()["line_stop"]
    line = [exp for _, (_, exp) in zip(range(length), ancestors(record, state)) if exp]
    if len(line) < length or any(str(r.get("frontier", "")).startswith(MOVED) for r in line):
        return None
    runs = ", ".join(f"{r['id']} ({r.get('frontier')})" for r in line)
    return f"line stopped: {runs} did not move the frontier; propose from another run"


# Tuned Triton fused_moe configs a layer can carry (`files`): the file names vLLM looks up
# (get_config_file_name), each a table of batch size -> kernel config (scripts/tune_fused_moe.py).
TUNED_CONFIG_ENV = "VLLM_TUNED_CONFIG_FOLDER"
TUNED_CONFIG_NAME = re.compile(r"E=\d+,N=\d+,device_name=[\w.-]+(,dtype=\w+)?(,block_shape=\[\d+,\d+\])?\.json")
TUNED_CONFIG_KEYS = {"BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages"}


def tuned_config_dir(layer_id: str) -> Path:
    return scenario.SCENARIO_DIR.parent / "fused-moe" / layer_id


# The tuned config files of a layer, by file name: only from an analysis work folder (under the
# notes root), only vLLM fused_moe config tables.
def tuned_config_files(layer: dict[str, Any]) -> dict[str, Path]:
    files = layer.get("files")
    if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
        raise ValueError(f"layer {layer['id']}: files is a list of tuned fused_moe config paths")
    notes_root = root_dir({**NOTES, "path": ""}).resolve()
    found: dict[str, Path] = {}
    for item in files:
        path = (Path(item) if Path(item).is_absolute() else ROOT / item).resolve()
        if not path.is_relative_to(notes_root) or not path.is_file():
            raise ValueError(f"layer {layer['id']}: {item} is not a file in an analysis work folder ({notes_root})")
        if not TUNED_CONFIG_NAME.fullmatch(path.name) or path.name in found:
            raise ValueError(f"layer {layer['id']}: {path.name} is not a fused_moe config name vLLM looks up "
                             "(E=..,N=..,device_name=..[,dtype=..][,block_shape=[..,..]].json), or comes twice")
        table = json.loads(path.read_text())
        rows = {k: v for k, v in table.items() if k != "triton_version"} if isinstance(table, dict) else {}
        if not rows or not all(k.isdigit() and isinstance(v, dict) and set(v) == TUNED_CONFIG_KEYS
                               and all(isinstance(x, int) for x in v.values()) for k, v in rows.items()):
            raise ValueError(f"layer {layer['id']}: {path.name} is not a fused_moe config table "
                             f"(batch size -> {', '.join(sorted(TUNED_CONFIG_KEYS))})")
        found[path.name] = path
    return found


# The layer as the driver writes it: `files` become a folder under config/fused-moe/ that the
# environment points vLLM at, and the description records each file's sha256.
def stored_layer(layer: dict[str, Any], files: dict[str, Path]) -> dict[str, Any]:
    if not files:
        return layer
    folder = f"config/fused-moe/{layer['id']}"
    environment = layer.get("environment") or {}
    if environment.get(TUNED_CONFIG_ENV, folder) != folder:
        raise ValueError(f"layer {layer['id']}: the driver sets {TUNED_CONFIG_ENV} to {folder} for its files")
    listed = "; ".join(f"{name} (sha256 {file_sha256(path)[:12]})" for name, path in sorted(files.items()))
    stored = {k: v for k, v in layer.items() if k != "files"}
    stored["description"] = f"{str(layer['description']).rstrip()} Tuned fused_moe configs in {folder}/: {listed}."
    stored["environment"] = {**environment, TUNED_CONFIG_ENV: folder}
    return stored


# Write the settings layer of a `kind: layer` proposal; returns its path and whether it is new.
# The same layer again is reused; another one with the same id is refused.
def write_layer(layer: Any, scenario_id: str) -> tuple[Path, bool]:
    if not isinstance(layer, dict) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", str(layer.get("id", ""))):
        raise ValueError("a layer proposal needs a layer with an id of lowercase letters, digits and dashes")
    # Settings that compose with any scenario; no layout.
    extra = sorted(set(layer) - DISAGGREGATED_LAYER_KEYS - {"files"})
    if extra:
        raise ValueError(f"layer {layer['id']} sets {', '.join(extra)}; the loop writes settings layers only "
                         f"({', '.join(sorted(DISAGGREGATED_LAYER_KEYS | {'files'}))})")
    if not str(layer.get("description", "")).strip() or not (
            layer.keys() & {"server", "role_server", "environment", "files"}):
        raise ValueError(f"layer {layer['id']} needs a description and server, role_server, environment or files")
    if layer["id"] not in scenario_id.split("+"):
        raise ValueError(f"scenario {scenario_id} does not use layer {layer['id']}")
    files = tuned_config_files(layer) if "files" in layer else {}
    stored = stored_layer(layer, files)
    path = scenario.SCENARIO_DIR / f"{layer['id']}.json"
    if path.is_file():
        if json.loads(path.read_text()) != stored:
            raise ValueError(f"layer {layer['id']} exists with other settings; choose another id")
        return path, False
    if files:
        folder = tuned_config_dir(layer["id"])
        if folder.exists():
            raise ValueError(f"{folder} exists without layer {layer['id']}; choose another id")
        folder.mkdir(parents=True)
        for name, source in files.items():
            shutil.copyfile(source, folder / name)
    path.write_text(json.dumps(stored, indent=2) + "\n")
    return path, True


# Remove a layer written for a proposal that did not resolve, with its tuned config folder.
def remove_layer(path: Path) -> None:
    path.unlink()
    shutil.rmtree(tuned_config_dir(path.stem), ignore_errors=True)


SWEEP_SETTINGS = ("max-num-seqs", "max-num-batched-tokens")
SWEEP_ROLES = ("server", "prefill", "decode")  # server: a scenario without PD roles
DEFAULT_CAPTURE = 512  # vLLM captures CUDA graphs up to min(2 x max-num-seqs, 512) by default


# The settings layer of one sweep value. A sequence cap above the default CUDA graph sizes brings
# them along; in a PD decode role, which never prefills, the step budget follows the cap.
def sweep_layer(role: str, setting: str, value: int) -> dict[str, Any]:
    server: dict[str, Any] = {setting: value}
    if setting == "max-num-seqs":
        if role == "decode":
            server["max-num-batched-tokens"] = value
        if value > DEFAULT_CAPTURE:
            server["compilation-config"] = {"max_cudagraph_capture_size": value}
    where = "the server" if role == "server" else f"the {role} role"
    return {"id": f"{role}-{setting}-{value}", "description": f"Sweep layer: {setting} {value} for {where}"
            + (", with CUDA graphs up to it" if "compilation-config" in server else "")
            + (" and the same step budget (decode never prefills)" if role == "decode" and setting == "max-num-seqs" else "")
            + ". Written by the harness for a sweep proposal.",
            **({"server": server} if role == "server" else {"role_server": {role: server}})}


# A sweep proposal ({role, setting, values}) becomes one layer proposal per value, all with the
# same parent, so a sweep does not extend a line. A value replaces an earlier sweep layer of the
# same role and setting in the scenario.
def expand_sweep(proposal: dict[str, Any]) -> list[dict[str, Any]]:
    sweep = proposal.get("sweep")
    if not sweep:
        return [proposal]
    role, setting, values = sweep.get("role"), sweep.get("setting"), sweep.get("values")
    limit = loop_config.settings()["max_sweep"]
    if role not in SWEEP_ROLES or setting not in SWEEP_SETTINGS:
        raise ValueError(f"a sweep sets {' or '.join(SWEEP_SETTINGS)} for one of {', '.join(SWEEP_ROLES)}")
    if (not isinstance(values, list) or not 1 <= len(values) <= limit or len(set(values)) != len(values)
            or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values)):
        raise ValueError(f"a sweep has 1 to {limit} different positive integer values (setting max_sweep)")
    prefix = f"{role}-{setting}-"
    base = [c for c in proposal["scenario"].split("+") if not (c.startswith(prefix) and c[len(prefix):].isdigit())]
    rest = {k: v for k, v in proposal.items() if k != "sweep"}
    return [{**rest, "kind": "layer", "layer": sweep_layer(role, setting, value),
             "scenario": "+".join([*base, f"{prefix}{value}"]), "swept": {"role": role, "setting": setting, "value": value},
             "hypothesis": f"{proposal['hypothesis']}\n\n(Sweep of {role} {setting} over {values}; this run: {value}.)"}
            for value in values]


# Add a proposal, or its sweep runs; a sweep that is not valid is recorded and refused at check.
# A random-token suite gets uniform routing, as submit-serve.py gives it, so the identity and the
# duplicate check see the scenario that runs.
def add_proposals(fields: dict[str, Any]) -> list[str]:
    if fields.get("scenario") and fields.get("suite"):
        fields = {**fields, "scenario": with_uniform_routing(fields["scenario"], ROOT / fields["suite"])}
    try:
        expanded = expand_sweep(fields)
    except ValueError as error:
        expanded = [{**fields, "refused": str(error)}]
    return [add_proposal(proposal) for proposal in expanded]


# The engine settings a role runs with: the role's server over the scenario's.
def engine(resolved: dict[str, Any], role: str) -> dict[str, Any]:
    if role == "server":
        return resolved["server"]
    return scenario.deep_merge(resolved["server"], resolved.get("deployments", {}).get(role, {}).get("server", {}))


# Resolve a proposal into its node count and identity, or say why it cannot run.
def check(record: dict[str, Any], done: dict[str, str],
          state: dict[str, dict[str, Any]] | None = None) -> tuple[str, dict[str, Any]]:
    if record.get("refused"):
        return "invalid", {"reason": record["refused"]}
    written = None
    try:
        if record.get("kind") == "layer":
            path, new = write_layer(record.get("layer"), record["scenario"])
            written = path if new else None
        resolved = resolve_scenario(record["scenario"], PLATFORM, record["model_profile"])
        if fp8 := scenario.unsupported_fp8_kv(resolved, record["model_profile"]):
            raise ValueError(f"FP8 KV cache ({', '.join(fp8)}) is blocked: {record['model_profile']} is not known to "
                             "support it (model profile constraint fp8_kv_cache)")
        if UNIFORM_ROUTING in resolved.get("components", []) and any(
                engine(resolved, role).get("enable-eplb") for role in ("server", *resolved.get("deployments", {}))):
            raise ValueError("EPLB under simulated uniform routing (a random-token suite) measures only its cost: "
                             "judge it on a real-text suite")
        nodes = select_nodes(resolved, record.get("nodes"))
        suite = ROOT / record["suite"]
        key = identity(record["model_profile"], resolved["id"], file_sha256(suite), nodes)
        swept = record.get("swept")
        if swept:
            settings = engine(resolved, swept["role"])
            # A PD scenario takes its settings per role; one without roles has only the server's.
            wrong_mode = (swept["role"] == "server") == (resolved.get("mode") == "disaggregated")
            if wrong_mode or settings.get(swept["setting"]) != swept["value"]:
                raise ValueError(f"{swept['role']} {swept['setting']} {swept['value']} does not take effect in {resolved['id']}")
            if int(settings["max-num-batched-tokens"]) < int(settings["max-num-seqs"]):
                raise ValueError(f"max-num-batched-tokens {settings['max-num-batched-tokens']} is below "
                                 f"max-num-seqs {settings['max-num-seqs']}; vLLM needs at least as many")
    except (OSError, ValueError, KeyError) as error:
        if written:
            remove_layer(written)
        return "invalid", {"reason": str(error)}
    # A kernel proposal reruns a scenario after the code changes, so it is never a duplicate; neither is
    # one you asked to run again (`propose --rerun`: new instruments, a noise check).
    if key in done and record.get("kind") != "kernel" and not record.get("rerun"):
        return "duplicate", {"run_id": done[key]}
    # The line stop and the kernel gate apply to the agent's proposals, at proposal time.
    by_agent = record.get("by", "user") != "user" and state is not None
    stopped = line_stopped(record, state) if by_agent and record.get("kind") != "kernel" else None
    if stopped:
        return "line-stopped", {"reason": stopped}
    if record.get("kind") == "kernel":
        refused = kernel_gate(record, state) if by_agent else None
        if refused:
            return "kernel-refused", {"reason": refused}
        return "kernel-work", {"reason": "kernel or library work: do it in an interactive session (harness open)"}
    limit = loop_config.settings()["max_loop_nodes"]
    if nodes > limit:
        return "awaiting-approval", {"nodes": nodes, "key": key, "reason": f"{nodes} nodes > {limit}"}
    return "queued", {"nodes": nodes, "key": key}


def submit_command(record: dict[str, Any]) -> list[str]:
    return [sys.executable, str(ROOT / "scripts/submit-serve.py"), "--model-profile", record["model_profile"],
            "--scenario", record["scenario"], "--benchmark-suite", record["suite"], "--nodes", str(record["nodes"])]


# A run the loop that started at `since` submitted itself (not one left from before it).
def own(record: dict[str, Any], since: str | None) -> bool:
    return since is not None and record.get("submitted_at", "") >= since


# Advance, then analyse at most `limit` finished runs: the loop's own runs first, then older ones
# (none of those when `only_own`).
def tick(submit: bool, analyze: bool = False, since: str | None = None, limit: int | None = None,
         only_own: bool = False) -> None:
    advance(submit)
    if analyze:
        finished = sorted((r for r in experiments().values() if r["state"] == "done" and (own(r, since) or not only_own)),
                          key=lambda r: (not own(r, since), r["changed_at"]))[:limit]
        for record in finished:
            analyze_run(record["id"])
        if finished:
            # Check and submit the new proposals now, not a tick later (none once the budget is spent).
            advance(submit and (limit is None or len(finished) < limit))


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

# How an experiment stands, in a few words, for status and the agent's list of experiments.
def outcome(r: dict[str, Any]) -> str:
    error = r.get("error")
    return str({"awaiting-approval": r.get("reason"), "invalid": r.get("reason"), "kernel-refused": r.get("reason"),
                "line-stopped": r.get("reason"), "closed": r.get("close_reason"), "submitted": f"job {r.get('job')}",
                "duplicate": f"same as {r.get('run_id')}", "done": f"{r.get('run_id')} ({r.get('validity')}; {r.get('frontier')})",
                "failed": error.get("type") if isinstance(error, dict) else error, "analysis-failed": error,
                "analyzed": f"{r.get('verdict')}; {r.get('bottleneck')}; next {r.get('proposals') or 'stop'}",
                "kernel-work": f"parent {r.get('parent') or 'none'}; session {r.get('session') or 'none'}",
                }.get(r["state"]) or "")


def summary_line(record: dict[str, Any]) -> str:
    run = f" run {record['run_id']}" if record.get("run_id") else ""
    done = outcome(record)
    return (f"{record['id']} {record['state']}{run}: {record.get('model_profile')} {record.get('scenario')} "
            f"{record.get('suite')} ({record.get('target')}) - {record.get('hypothesis', '')}"
            + (f" => {done}" if done else ""))


# The parent runs of an experiment, newest first, as (run id, experiment or None outside the loop);
# the walk stops at a run outside the loop.
def ancestors(record: dict[str, Any], state: dict[str, dict[str, Any]]) -> Iterator[tuple[str, dict[str, Any] | None]]:
    # A duplicate names the run it repeats; that run belongs to the experiment that made it.
    by_run = {r["run_id"]: r for r in state.values() if r.get("run_id") and r["state"] != "duplicate"}
    parent, seen = record.get("parent"), set()
    while parent and parent not in seen:
        seen.add(parent)
        yield parent, by_run.get(parent)
        if parent not in by_run:
            return
        parent = by_run[parent].get("parent")


# What each parent run changed, its verdict and its notes, newest first.
def lineage(record: dict[str, Any], state: dict[str, dict[str, Any]]) -> list[str]:
    lines = []
    for run, ancestor in ancestors(record, state):
        found = manifest(run)
        notes = notes_folder(found) / "NOTES.md" if found else "none"
        lines.append(f"{run} (outside this loop); notes: {notes}" if ancestor is None else
                     f"{run} (experiment {ancestor['id']}): {ancestor.get('scenario')} {ancestor.get('suite')} - "
                     f"{ancestor.get('hypothesis', '')} => {ancestor.get('verdict', ancestor['state'])}; "
                     f"{ancestor.get('bottleneck', '')}; notes: {notes}")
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


# One agent call on a done experiment. The call runs outside the lock (it takes minutes); its
# notes and proposals are written under it. A failed call is recorded and can be run again.
def analyze_run(experiment: str, agent: str | None = None, effort: str | None = None) -> None:
    config = loop_config.settings()
    agent, effort = agent or config["agent"], effort or config["effort"]
    record = experiments()[experiment]
    if record["state"] not in ("done", "analysis-failed"):
        raise SystemExit(f"{experiment} has no finished run to analyse ({record['state']})")
    run = manifest(record["run_id"])
    print(f"{experiment}: analysing {record['run_id']} with {agent}", flush=True)
    try:
        state = experiments()
        told = instructions(record)
        text = harness_agent.prompt(record, run, frontier.position(record["run_id"], target=record.get("target")),
                                    [summary_line(r) for r in state.values()], lineage(record, state), told)
        result = harness_agent.analyze(agent, text, effort, harness_agent.readable_dirs(run),
                                       harness_agent.work_dir(run, experiment))
    except Exception as error:  # noqa: BLE001 - recorded in the ledger, then reported
        with locked():
            append(experiment, "analysis-failed", agent=agent, error=repr(error)[-500:])
        print(f"{experiment}: analysis failed: {error!r}"[:600])
        return
    notes = notes_folder(run) / "NOTES.md"
    notes.parent.mkdir(parents=True, exist_ok=True)
    with notes.open("a") as stream:
        stream.write(f"\n[{now()[:16]}] **Analysis by the loop ({agent}, {effort} effort; experiment {experiment})**\n\n"
                     f"{result['notes'].strip()}\n")
    with locked():
        # A proposal extends this run unless it names another run of the results as its parent.
        ids = [experiment_id for proposal in result["proposals"] for experiment_id in add_proposals(
            {**proposal, "by": agent, "instructions": record.get("instructions"),
             "parent": proposal["parent"] if (RESULTS / str(proposal.get("parent"))).is_dir() else record["run_id"]})]
        append(experiment, "analyzed", agent=agent, effort=effort, verdict=result["verdict"],
               bottleneck=result["bottleneck"], stop=result["stop"], stop_reason=result.get("stop_reason"),
               proposals=ids, notes=str(notes), meta=result.get("_meta"), instructions_sha256=canonical_sha256(told))
    print(f"{experiment}: {result['verdict']} | {result['bottleneck']} | proposals {ids or 'none'}")


# ---- Commands -------------------------------------------------------------------------------

# Add a proposal under the lock the caller holds; returns its experiment id.
def add_proposal(fields: dict[str, Any]) -> str:
    experiment = f"e{len(experiments()) + 1:04d}"
    append(experiment, "proposed", **{k: v for k, v in fields.items() if v is not None})
    return experiment


def adopt(args: argparse.Namespace) -> None:
    run = manifest(args.run_id)
    if not run or run["status"] != "complete":
        raise SystemExit(f"{args.run_id} is not a complete run under {RESULTS}")
    with locked():
        experiment = add_proposal({"model_profile": run["scenario"].get("model_profile"),
                                   "scenario": run["scenario"]["id"], "suite": run["suite"]["path"],
                                   "target": args.target, "hypothesis": args.hypothesis, "by": "user"})
        append(experiment, "done", run_id=args.run_id, validity=(run.get("validity") or {}).get("status"),
               frontier=verdict(args.run_id, args.target), adopted=True)
    print(experiment)


def propose(args: argparse.Namespace) -> None:
    fields = {k: v for k, v in vars(args).items() if k not in ("command", "func")}
    if not fields.get("rerun"):
        fields.pop("rerun", None)
    if fields.get("layer"):
        fields["layer"] = json.loads(Path(fields["layer"]).read_text())
    if fields.get("sweep"):
        name, sep, values = fields["sweep"].partition("=")
        role, _, setting = name.rpartition(".")
        if not sep:
            raise SystemExit("--sweep ROLE.SETTING=V1,V2,... (e.g. decode.max-num-seqs=256,512,1024)")
        fields["sweep"] = {"role": role or "server", "setting": setting, "values": [int(v) for v in values.split(",")]}
    with locked():
        print("\n".join(add_proposals(fields)))


BRIEF = """# Kernel work {id}

{hypothesis}

- Evidence: {evidence}
- Parent run: {parent} (results/{parent}/, its notes: {parent_notes})
- Benchmark to run after the change: {model_profile} {scenario} {suite}

How to work:
- Theory first (the `diagnosis` skill): confirm the gap against the floor and the profile before
  changing code; write what you find to the parent run's notes.
- Work in a scratch clone, not in the main working tree (not a git worktree: jobs cannot record
  its source files). Land the change as a
  runtime patch under patches/ with a scenario layer (README, "Runtime patches"); commit only
  when the user asks.
- When it works: `scripts/harness.py propose --parent {parent} --target {target} ...` for the
  benchmark, then `scripts/harness.py close {id} --reason "..."`.
"""


# The brief of a kernel-work item: in the parent run's notes folder.
def brief(record: dict[str, Any]) -> Path:
    parent = record.get("parent")
    run = manifest(parent) if parent else None
    folder = notes_folder(run) if run else root_dir(NOTES | {"path": f"kernel-{record['id']}"})
    path = folder / f"kernel-{record['id']}.md"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(BRIEF.format(**{**record, "parent": parent or "none", "parent_notes": folder / "NOTES.md",
                                        "evidence": json.dumps(record.get("evidence"))}))
    return path


# The experiment, if it is in this state; the caller holds the lock.
def record_in(experiment: str, state: str) -> dict[str, Any]:
    record = experiments().get(experiment)
    if record is None or record["state"] != state:
        raise SystemExit(f"{experiment} is not {state} ({record['state'] if record else 'unknown'})")
    return record


# Start, or resume, the interactive session of a kernel-work item; it replaces this process.
def open_session(args: argparse.Namespace) -> None:
    config = loop_config.settings()
    agent, effort = args.agent or config["agent"], args.effort or config["effort"]
    with locked():
        record = record_in(args.id, "kernel-work")
        spec = harness_agent.AGENTS[agent]
        # agy names its own conversations, so its sessions start again instead of resuming.
        resume = record.get("session") if record.get("agent") == agent and spec["cli"] != "agy" else None
        session = resume or str(uuid.uuid4())
        path = brief(record)
        append(args.id, "kernel-work", agent=agent, session=session, brief=str(path))
    start = f"Read {path} and the files it names, then do the kernel work it describes, with me."
    if spec["cli"] == "claude":
        command = (["claude", "--resume", session] if resume else
                   ["claude", "--model", spec["model"], "--effort", effort, "--session-id", session, start])
    elif spec["cli"] == "agy":
        command = ["agy", "--model", spec["model"], "--effort", effort, "-i", start]
    else:
        command = ["pi", "--model", spec["model"], "--thinking", effort, "--session-id", session,
                   *([] if resume else [start])]
    print(f"{args.id}: {'resuming' if resume else 'starting'} {spec['cli']} session {session}; brief {path}")
    os.chdir(ROOT)
    os.execvp(command[0], command)


def close(args: argparse.Namespace) -> None:
    with locked():
        record_in(args.id, "kernel-work")
        append(args.id, "closed", close_reason=args.reason)


# Withdraw open experiments: the loop never submits, collects or analyses them again. A job still in
# Slurm is cancelled; a finished job keeps its run in results/.
CANCELLABLE = ("proposed", "queued", "submitted", "awaiting-approval")


def cancel(args: argparse.Namespace) -> None:
    with locked():
        state = experiments()
        for experiment in args.ids:
            record = state.get(experiment)
            if record is None or record["state"] not in CANCELLABLE:
                raise SystemExit(f"{experiment} is not open ({record['state'] if record else 'unknown'})")
        for experiment in args.ids:
            record = state[experiment]
            job = record.get("job") if record["state"] == "submitted" else None
            if job and job_state(job) not in TERMINAL_SLURM:
                run(["scancel", job])
            append(experiment, "cancelled", cancel_reason=args.reason)
            print(f"{experiment}: cancelled{f' (job {job})' if job else ''}")


def decide(args: argparse.Namespace) -> None:
    with locked():
        record_in(args.id, "awaiting-approval")
        append(args.id, "approved" if args.command == "approve" else "rejected", decision_reason=args.reason)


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


# A signal that ends the loop (SIGTERM from `systemctl --user stop`, SIGHUP): a BaseException, so a
# tick's error handling does not swallow it, and the loop records why it ended.
class Stopped(BaseException):
    pass


def stopped(signum: int, _frame: Any) -> None:
    raise Stopped(signal.Signals(signum).name)


# Environment variables of the terminal the detached loop does not take: its own session's, and the
# bookkeeping systemd gives the terminal's unit. Names systemd cannot take (BASH_FUNC_ml%%) are skipped.
TERMINAL_ONLY = ("CLAUDE", "REX_", "TERM", "SSH_", "TMUX", "_", "SHLVL", "PWD", "OLDPWD", "INVOCATION_ID",
                 "JOURNAL_STREAM", "MANAGERPID", "SYSTEMD_EXEC_PID")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# Start the loop as its own systemd user unit, outside the terminal's process tree: a terminal or
# multiplexer restart stops everything it started (setsid included), not a unit. Linger keeps the
# user's systemd running without a login.
def detach() -> None:
    unit = f"harness-loop-{loop_config.PATH.parent.name}"
    if not shutil.which("systemd-run"):
        raise SystemExit("systemd-run is not available here: run the loop with nohup instead")
    if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], check=False).returncode == 0:
        raise SystemExit(f"{unit} already runs: systemctl --user stop {unit} first")
    names = sorted(k for k in os.environ if ENV_NAME.fullmatch(k) and not k.startswith(TERMINAL_ONLY))
    log = (loop_config.PATH.parent / "loop.log").resolve()  # systemd takes absolute paths
    run(["systemd-run", "--user", f"--unit={unit}", "--collect", f"--working-directory={ROOT}",
         f"--property=StandardOutput=append:{log}", f"--property=StandardError=append:{log}",
         *(f"--setenv={name}" for name in names), str(ROOT / "scripts" / "harness.py"), "loop"])
    print(f"started {unit}. Follow: tail -f {log}   Stop: systemctl --user stop {unit}")


def loop(args: argparse.Namespace) -> None:
    if args.set:
        loop_config.save(dict(loop_config.parse(item) for item in args.set))
    running = loop_state()
    if running and running["running"]:
        raise SystemExit(f"a loop already runs (pid {running['pid']}, since {running['at']}); stop it first")
    if getattr(args, "detach", False):
        detach()
        return
    config = loop_config.settings()
    with locked():
        first, since = analysed(experiments()), now()
        append(LOOP, "loop-started", pid=os.getpid(), host=socket.gethostname(), settings=config,
               analysed_before=first, instructions_sha256=canonical_sha256(instructions({})))
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stopped)
    start, reason = time.time(), None
    try:
        while reason is None:
            config = loop_config.settings()
            # At the budget the loop submits nothing more, but still analyses the runs it submitted.
            left = config["max_analyses"] - (analysed(experiments()) - first)
            print(f"[{now()}] tick", flush=True)
            try:
                tick(left > 0, True, since=since, limit=max(left, 0) or None, only_own=left <= 0)
            except Exception as error:  # noqa: BLE001 - one failed tick must not end the loop
                print(f"[{now()}] tick failed: {error!r}", flush=True)
            state = experiments()
            new, waiting = analysed(state) - first, sum(1 for r in state.values() if r["state"] in OPEN)
            mine = sorted(r["id"] for r in state.values() if r["state"] in ("submitted", "done") and own(r, since))
            print(f"[{now()}] new analyses {new}/{config['max_analyses']}, open experiments {waiting}", flush=True)
            if new >= config["max_analyses"] and mine and time.time() - start <= config["max_hours"] * 3600:
                print(f"[{now()}] budget reached; waiting for this loop's own runs: {', '.join(mine)}", flush=True)
                time.sleep(config["interval_s"])
            elif new >= config["max_analyses"]:
                reason = f"analysis budget reached ({config['max_analyses']})"
            elif not waiting:
                reason = "nothing left to run or analyse"
            elif time.time() - start > config["max_hours"] * 3600:
                reason = f"time budget reached ({config['max_hours']} h)"
            else:
                time.sleep(config["interval_s"])
    except KeyboardInterrupt:
        reason = "stopped by you"
    except Stopped as signal_name:
        reason = f"stopped by signal {signal_name}"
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
    groups = {"Awaiting your approval": ("awaiting-approval",), "Running": ACTIVE,
              "Kernel work for an interactive session (harness open ID)": ("kernel-work",),
              "Queued": ("queued", "approved", "proposed")}
    listed = {s for states in groups.values() for s in states}
    for title, states in [*groups.items(), ("Finished", None)]:
        rows = [r for r in state.values() if (r["state"] in states if states else r["state"] not in listed)]
        if not rows:
            continue
        print(f"{title}:")
        for r in rows:
            detail = outcome(r)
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
    p.add_argument("--target", required=True, choices=harness_agent.TARGETS,
                   help="what the experiment optimizes for; it sets the suite and the frontier it is judged on")
    p.add_argument("--hypothesis", required=True)
    p.add_argument("--kind", choices=harness_agent.KINDS, default="benchmark")
    p.add_argument("--layer", help="kind layer: a JSON settings layer; the driver writes it to config/scenarios/")
    p.add_argument("--instructions", help="for this line: what you want; its child proposals inherit it")
    p.add_argument("--sweep", help="ROLE.SETTING=V1,V2,...: one run per value of max-num-seqs or max-num-batched-tokens "
                                   "for the prefill or decode role (or server, without PD), e.g. decode.max-num-seqs=256,512,1024")
    p.add_argument("--rerun", action="store_true",
                   help="run it although the same setup has a complete run (new instruments, a noise check)")
    p.set_defaults(func=propose)
    d = sub.add_parser("adopt")
    d.add_argument("run_id")
    d.add_argument("--target", required=True, choices=harness_agent.TARGETS)
    d.add_argument("--hypothesis", required=True)
    d.set_defaults(func=adopt)
    t = sub.add_parser("tick")
    t.add_argument("--submit", action="store_true", help="submit; without it, print the commands only")
    t.add_argument("--analyze", action="store_true", help="run the analysis agent on finished runs")
    t.set_defaults(func=lambda a: tick(a.submit, a.analyze))
    agents = {"choices": list(harness_agent.AGENTS), "help": "the agent (default: setting agent)"}
    a = sub.add_parser("analyze")
    a.add_argument("id")
    a.add_argument("--agent", **agents)
    a.add_argument("--effort")
    a.set_defaults(func=lambda a: analyze_run(a.id, a.agent, a.effort))
    sub.add_parser("status").set_defaults(func=status)
    lp = sub.add_parser("loop", help="tick, submit and analyse until a budget ends")
    lp.add_argument("--set", action="append", metavar="KEY=VALUE", help="change a setting first (repeat it)")
    lp.add_argument("--detach", action="store_true",
                    help="run it as a systemd user unit (harness-loop-<folder>), so terminal restarts do not stop it")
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
    k = sub.add_parser("cancel", help="withdraw open experiments; a job still in Slurm is cancelled")
    k.add_argument("ids", nargs="+")
    k.add_argument("--reason", required=True)
    k.set_defaults(func=cancel)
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
