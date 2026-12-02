"""The analysis step of the loop: one agent call per finished run (harness.py analyze / tick --analyze).

The agent gets the run, its frontier position and what it may propose (scripts/
harness-analysis-prompt.md), reads files with read-only tools, and answers with JSON: the notes
for the run's NOTES.md, a verdict, the bottleneck class, and at most two proposals. It changes no
file; the driver writes the notes and adds the proposals to the ledger. The agent runs through
Claude Code (`claude -p`) or Pi (`pi -p`); AGENTS lists the models.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from loop_config import settings
from script_utils import NOTES

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "scripts" / "harness-analysis-prompt.md"
SKILLS = ("benchmarking", "diagnosis")
# The models the loop may use. Analysis runs on Opus 5.5 at medium effort unless told otherwise.
AGENTS = {
    "opus-5.5": {"cli": "claude", "model": "claude-opus-5-5", "effort": "medium"},
    "sol-6.2": {"cli": "pi", "model": "openai-codex/gpt-6.2-sol", "effort": "medium"},
    "luna-6": {"cli": "pi", "model": "openai-codex/gpt-6-luna", "effort": "medium"},
}
# Read-only tools: Claude Code permission rules, Pi tool names.
CLAUDE_TOOLS = ("Read", "Grep", "Glob", "Bash(ls:*)", "Bash(du:*)", "Bash(head:*)", "Bash(zcat:*)")
PI_TOOLS = "read,grep,find,ls"
MAX_TURNS = 80
TIMEOUT = 1800
KINDS = ("benchmark", "layer", "kernel")
TARGETS = ("general", "agentic")
PROPOSAL = {"target": TARGETS, "model_profile": str, "scenario": str, "suite": str, "hypothesis": str, "kind": KINDS}


# The answer's JSON schema; at most max_proposals proposals.
def schema(max_proposals: int) -> dict[str, Any]:
    return {
        "type": "object",
        "required": ["notes", "verdict", "bottleneck", "proposals", "stop"],
        "properties": {
            "notes": {"type": "string"}, "verdict": {"type": "string"}, "bottleneck": {"type": "string"},
            "stop": {"type": "boolean"}, "stop_reason": {"type": "string"},
            "proposals": {"type": "array", "maxItems": max_proposals, "items": {
                "type": "object", "required": [*PROPOSAL, "nodes"],
                "properties": {
                    "target": {"enum": list(TARGETS)}, "kind": {"enum": list(KINDS)},
                    "model_profile": {"type": "string"}, "scenario": {"type": "string"},
                    "suite": {"type": "string"}, "hypothesis": {"type": "string"},
                    "nodes": {"type": ["integer", "null"]}, "parent": {"type": ["string", "null"]},
                    "layer": {"type": ["object", "null"], "properties": {
                        "id": {"type": "string"}, "description": {"type": "string"}, "server": {"type": "object"},
                        "role_server": {"type": "object"}, "environment": {"type": "object"},
                    }},
                    "evidence": {"type": ["object", "null"], "properties": {
                        "bottleneck": {"type": "string"}, "floor_gap": {"type": "number"},
                        "profiled_run": {"type": "string"}, "tried": {"type": "array", "items": {"type": "string"}},
                    }},
                },
            }},
        },
    }


def root_dir(record: dict[str, Any]) -> Path:
    """A folder recorded relative to a root that can move: {root_env, default_root, path}."""
    root = os.getenv(record["root_env"]) or record["default_root"]
    base = Path(os.path.expandvars(root))
    return (base if base.is_absolute() else ROOT / base) / record["path"]


# The host checkpoint of a model profile: the last MODEL_DIR= its env file (or a sourced one) sets.
def model_dir(profile: str) -> str | None:
    found = None
    for line in (ROOT / "config/models" / f"{profile}.env").read_text().splitlines():
        if line.startswith("source "):
            found = model_dir(Path(line.split('"')[-2]).stem if '"' in line else line.split()[-1]) or found
        elif line.startswith("MODEL_DIR="):
            found = line.split("=", 1)[1].strip().strip('"')
    return found


# The run's logs; logs/ is often a link to scratch, which file tools do not follow, so resolve it.
def logs_dir(manifest: dict[str, Any]) -> Path:
    return (ROOT / "logs" / f"run-{manifest['slurm']['job_id']}").resolve()


# Folders outside the repository the agent reads: the checkpoint (config.json, safetensors
# headers), the logs and the profile traces.
def readable_dirs(manifest: dict[str, Any]) -> list[str]:
    dirs = [model_dir(manifest["scenario"].get("model_profile", "glm-5.3")), str(logs_dir(manifest))]
    if manifest.get("profiles"):
        dirs.append(str(root_dir(manifest["profiles"]["dir"])))
    return [d for d in dirs if d and Path(d).exists()]


# Runs from before 2026-12-02 have no notes record; they use the default root.
def notes_folder(manifest: dict[str, Any]) -> Path:
    return root_dir(manifest.get("notes") or NOTES | {"path": manifest["run_id"]})


def names(directory: Path, pattern: str) -> str:
    return ", ".join(sorted(path.stem for path in directory.glob(pattern)))


# The trace summary of a run's profile windows (trace_summary.py, written by the job), or why not.
def profile_summary(manifest: dict[str, Any]) -> str:
    profiles = manifest.get("profiles")
    if not profiles:
        return "no profile windows in this run"
    path = root_dir(profiles["dir"]) / "summary.json"
    if not path.is_file():
        return f"no summary.json in {path.parent}; run scripts/trace_summary.py on it"
    traces = json.loads(path.read_text())
    return json.dumps(traces, indent=1)[:30000]


def prompt(experiment: dict[str, Any], manifest: dict[str, Any], frontier: dict[str, Any],
           ledger: list[str], lineage: list[str], instructions: str) -> str:
    config = settings()
    notes_dir = notes_folder(manifest)
    notes_file = notes_dir / "NOTES.md"
    profiles = manifest.get("profiles")
    return PROMPT.read_text().format(
        experiment=experiment["id"], target=experiment.get("target", "general"), by=experiment.get("by", "user"),
        hypothesis=experiment.get("hypothesis", ""), parent=experiment.get("parent") or "none",
        run_id=manifest["run_id"], results_dir=ROOT / "results" / manifest["run_id"],
        model_dir=model_dir(manifest["scenario"].get("model_profile", "glm-5.3")) or "unknown",
        logs_dir=logs_dir(manifest),
        profiles=(f"{root_dir(profiles['dir'])} ({profiles['profiler']}; windows: "
                  f"{json.dumps(profiles['windows'])})" if profiles else "none for this run"),
        notes_dir=notes_dir, notes=f"\n{notes_file.read_text()}" if notes_file.is_file() else "(none yet)",
        frontier=json.dumps(frontier, indent=1)[:20000],
        model_profiles=names(ROOT / "config/models", "*.json"), layers=names(ROOT / "config/scenarios", "*.json"),
        suites=", ".join(sorted(f"benchmarks/{p.name}" for p in (ROOT / "benchmarks").glob("*.tsv"))),
        profile_summary=profile_summary(manifest),
        lineage="\n".join(f"  - {line}" for line in lineage) or "  (no parent: this run starts the line)",
        max_loop_nodes=config["max_loop_nodes"], kernel_min_gap=config["kernel_min_gap"],
        line_stop=config["line_stop"], max_proposals=config["max_proposals"], instructions=instructions, ledger="\n".join(f"  - {line}" for line in ledger) or "  (nothing yet)",
    )


def command(agent: str, text: str, effort: str | None = None, dirs: list[str] = ()) -> list[str]:
    spec = AGENTS[agent]
    effort = effort or spec["effort"]
    if spec["cli"] == "claude":
        return ["claude", "-p", text, "--model", spec["model"], "--effort", effort, "--output-format", "json",
                "--json-schema", json.dumps(schema(settings()["max_proposals"])), "--permission-mode", "dontAsk", "--max-turns", str(MAX_TURNS),
                *(arg for d in dirs for arg in ("--add-dir", d)), "--allowedTools", *CLAUDE_TOOLS]
    skills = [arg for name in SKILLS for arg in ("--skill", str(ROOT / ".agents/skills" / name))]
    return ["pi", "-p", "--model", spec["model"], "--thinking", effort, "--tools", PI_TOOLS, "--no-session",
            *skills, text]


# Pi lists the models it can reach; refuse one it does not, instead of falling back to another.
def check_available(agent: str) -> None:
    spec = AGENTS[agent]
    if spec["cli"] == "pi":
        listed = subprocess.run(["pi", "--list-models", spec["model"].split("/")[-1]], check=False, capture_output=True,
                                text=True, timeout=120, stdin=subprocess.DEVNULL).stdout
        if spec["model"].split("/")[-1] not in listed:
            raise RuntimeError(f"{spec['model']} is not in Pi's model list (pi --list-models)")


# The JSON answer: Claude Code's structured output, or the last JSON object in Pi's reply.
def answer(agent: str, stdout: str) -> dict[str, Any]:
    if AGENTS[agent]["cli"] == "claude":
        envelope = json.loads(stdout)
        if envelope.get("is_error"):
            raise RuntimeError(f"agent error: {envelope.get('result')}")
        data = envelope.get("structured_output")
        result = data if isinstance(data, dict) else json.loads(envelope["result"])
        result["_meta"] = {k: envelope.get(k) for k in ("session_id", "num_turns", "total_cost_usd", "duration_ms")}
        return result
    decoder = json.JSONDecoder()
    for start in reversed([m.start() for m in re.finditer(r"\{", stdout)]):
        try:
            value, _ = decoder.raw_decode(stdout, start)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and "notes" in value:
            return value
    raise RuntimeError(f"the agent's reply has no JSON answer: {stdout[-300:]!r}")


def validate(result: dict[str, Any]) -> dict[str, Any]:
    max_proposals = settings()["max_proposals"]
    missing = [key for key in schema(max_proposals)["required"] if key not in result]
    if missing:
        raise ValueError(f"answer is missing {', '.join(missing)}")
    proposals = result["proposals"]
    if not isinstance(proposals, list) or len(proposals) > max_proposals:
        raise ValueError(f"proposals must be a list of at most {max_proposals}")
    for proposal in proposals:
        for key, rule in PROPOSAL.items():
            value = proposal.get(key)
            if not (isinstance(value, str) and (value in rule if isinstance(rule, tuple) else value.strip())):
                raise ValueError(f"proposal field {key}={value!r} is not valid")
        if proposal.get("nodes") is not None and not isinstance(proposal["nodes"], int):
            raise ValueError("proposal nodes must be an integer or null")
        evidence = proposal.get("evidence")
        if proposal["kind"] == "kernel" and not isinstance(evidence, dict):
            raise ValueError("a kernel proposal needs evidence")
        layer = proposal.get("layer")
        if proposal["kind"] == "layer" and not (isinstance(layer, dict)
                                                and layer.get("id") in proposal["scenario"].split("+")):
            raise ValueError("a layer proposal needs a layer whose id its scenario uses")
    return result


def analyze(agent: str, text: str, effort: str | None = None, dirs: list[str] = ()) -> dict[str, Any]:
    check_available(agent)
    done = subprocess.run(command(agent, text, effort, dirs), check=False, capture_output=True, text=True, timeout=TIMEOUT, cwd=ROOT,
                          stdin=subprocess.DEVNULL)
    if done.returncode:
        raise RuntimeError(f"{AGENTS[agent]['cli']} exited {done.returncode}: {(done.stderr or done.stdout)[-500:]}")
    return validate(answer(agent, done.stdout))
