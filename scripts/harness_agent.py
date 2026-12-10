"""The analysis step of the loop: one agent call per finished run (harness.py analyze / tick --analyze).

The agent gets the run, its frontier position and what it may propose (scripts/
harness-analysis-prompt.md), and answers with JSON: the notes for the run's NOTES.md, a verdict,
the bottleneck class, and at most two proposals; the driver writes the notes and adds the proposals
to the ledger. The agent runs through Claude Code (`claude -p`), Pi (`pi -p`) or Antigravity
(`agy -p`); AGENTS lists the models.

It has every tool (shell, Python through uv, file edits) inside a bubblewrap sandbox (`sandbox`):
it reads the whole file system, but writes only in its work folder (notes/<run>/analysis/<id>/,
kept with the notes so a person sees how it reached its verdict), in a scratch folder deleted after
the call, and in what its CLI and uv must update. Slurm (the munge socket), SSH keys and other
credentials are hidden, so is every loop's instructions.md (its own comes in the prompt), and it
sees no process outside the sandbox. It reaches the network for its model API.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import loop_config
from loop_config import settings
from script_utils import DEFAULT_MODEL_PROFILE, notes_folder, root_dir

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "scripts" / "harness-analysis-prompt.md"
SKILLS = ("benchmarking", "diagnosis")
# The models the loop may use. Analysis runs on Opus 5.5 at medium effort unless told otherwise.
AGENTS = {
    "opus-5.5": {"cli": "claude", "model": "claude-opus-5-5"},
    "sol-6.2": {"cli": "pi", "model": "openai-codex/gpt-6.2-sol"},
    "luna-6": {"cli": "pi", "model": "openai-codex/gpt-6-luna"},
    "gemini-4-neon": {"cli": "agy", "model": "gemini-4-neon"},
    "gemini-4-hydrogen": {"cli": "agy", "model": "gemini-4-hydrogen"},
    "gemini-4-carbon": {"cli": "agy", "model": "gemini-4-carbon"},
}
# Every tool: the sandbox, not the tool list, decides what the agent can change.
CLAUDE_TOOLS = ("Bash", "Read", "Write", "Edit", "Grep", "Glob")
PI_TOOLS = "read,bash,edit,write,grep,find,ls"
MAX_TURNS = 150
TIMEOUT = 3 * 3600  # long enough to wait for one of its own GPU jobs (agent_job_hours) and read it
HOME = Path.home()
# Hidden in the sandbox: credentials it does not need. Slurm stays reachable through SLURM_WRAPPERS.
HIDDEN = (HOME / ".ssh", HOME / ".config/gh", HOME / ".netrc", HOME / ".git-credentials",
          HOME / ".huggingface", Path(os.environ.get("HF_HOME", HOME / ".cache/huggingface")) / "token")
# Hidden too: the user's global instructions for each CLI. The agent follows the repository only:
# its prompt, the loop's instructions and the repository's skills.
GLOBAL_INSTRUCTIONS = (HOME / ".claude/CLAUDE.md", HOME / ".pi/agent/AGENTS.md", HOME / ".pi/agent/CLAUDE.md",
                       HOME / ".gemini/config/AGENTS.md", HOME / ".gemini/GEMINI.md")
# What each CLI must write (sessions, locks, token refresh), with the parts that hold code (Pi
# extensions, Claude plugins) kept read-only, so nothing planted there runs in a later session. The
# third part is code the CLI writes again on each start (agy's shell helper, built-in plugins and
# updater state): it gets an empty folder that ends with the sandbox.
# sbatch, srun, salloc and scancel with the agent's guardrails (size, time, own jobs only), first on its PATH.
SLURM_WRAPPERS = ROOT / "scripts" / "agent-slurm"
CLI_STATE = {"pi": ((HOME / ".pi/agent",), ("extensions", "agents", "bin", "npm", "git", "themes", "sessions"), ()),
             "claude": ((HOME / ".claude", HOME / ".claude.json"), ("plugins", "dev-mods", "ide", "daemon", "jobs", "backups"), ()),
             "agy": ((HOME / ".gemini/antigravity-cli", HOME / ".config/antigravity"), (), ("bin", "builtin", "updater"))}
KINDS = ("benchmark", "layer", "kernel")
TARGETS = ("general", "chat", "agentic", "rl", "rl-agentic", "eval")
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
                    "sweep": {"type": ["object", "null"], "properties": {
                        "role": {"enum": ["server", "prefill", "decode"]},
                        "setting": {"enum": ["max-num-seqs", "max-num-batched-tokens"]},
                        "values": {"type": "array", "items": {"type": "integer"}},
                    }},
                    "evidence": {"type": ["object", "null"], "properties": {
                        "bottleneck": {"type": "string"}, "floor_gap": {"type": "number"},
                        "profiled_run": {"type": "string"}, "tried": {"type": "array", "items": {"type": "string"}},
                    }},
                },
            }},
        },
    }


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
    dirs = [model_dir(manifest["scenario"].get("model_profile", DEFAULT_MODEL_PROFILE)), str(logs_dir(manifest))]
    if manifest.get("profiles"):
        dirs.append(str(root_dir(manifest["profiles"]["dir"])))
    return [d for d in dirs if d and Path(d).exists()]


# The other loops' ledgers (loop folders under harness/, each with its ledger.jsonl): path, models,
# targets and experiments, for the agent to read when another loop measured something it needs.
def other_loops(current: Path) -> str:
    found = []
    for ledger in sorted((ROOT / "harness").glob("**/ledger.jsonl")):
        if ledger.parent.resolve() == current.resolve():
            continue
        events = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
        proposed = [e for e in events if e.get("event") == "proposed"]
        models = sorted({e.get("model_profile", "?") for e in proposed})
        targets = sorted({e.get("target", "general") for e in proposed})
        found.append(f"{ledger.relative_to(ROOT)} ({', '.join(models)}; targets {', '.join(targets)}; "
                     f"{len(proposed)} experiments)")
    return "; ".join(found) or "none"


def names(directory: Path, pattern: str) -> str:
    return ", ".join(sorted(path.stem for path in directory.glob(pattern)))


# A short digest of the run's TraceLens reports (tracelens_report.py, written by the job): the GPU
# timeline of every window trace and the top ops of the first one; the CSVs hold everything.
def tracelens_digest(folder: Path, max_traces: int = 32, top_ops: int = 15) -> str | None:
    reports = sorted(p.parent.parent for p in (folder / "tracelens").glob("*/*/csv/gpu_timeline.csv"))
    if not reports:
        return None
    lines = [(f"TraceLens reports (scripts/tracelens_report.py) in {folder / 'tracelens'}: per window trace "
              "<node>/<trace>/csv/ (gpu_timeline, ops_summary, ops_unique_args, one sheet per op category "
              "with TFLOP/s and TB/s), per window collectives/window-<n>/csv/. GPU timeline, % of window:")]
    for report in reports[:max_traces]:
        with open(report / "csv/gpu_timeline.csv") as f:
            share = {row["type"]: float(row["percent"]) for row in csv.DictReader(f)}
        lines.append(f"  {report.parent.name}/{report.name}: compute {share.get('computation_time', 0):.1f}, "
                     f"exposed comm {share.get('exposed_comm_time', 0):.1f}, "
                     f"exposed memcpy {share.get('exposed_memcpy_time', 0):.1f}, idle {share.get('idle_time', 0):.1f}")
    if len(reports) > max_traces:
        lines.append(f"  ... {len(reports) - max_traces} more")
    first = reports[0] / "csv/ops_summary.csv"
    if first.is_file():
        with open(first) as f:
            rows = list(csv.DictReader(f))[:top_ops]
        lines.append(f"Top ops by GPU time, {reports[0].parent.name}/{reports[0].name}:")
        lines += [f"  {row['name']}: {float(row['total_direct_kernel_time_ms']):.1f} ms, {row['Count']} calls, "
                  f"{float(row['Percentage (%)']):.1f}%" for row in rows]
    return "\n".join(lines)


# The trace summary of a run's profile windows (trace_summary.py, written by the job), or why not.
def profile_summary(manifest: dict[str, Any]) -> str:
    profiles = manifest.get("profiles")
    if not profiles:
        return "no profile windows in this run"
    folder = root_dir(profiles["dir"])
    found = [f"{name} ({tool}):\n{(folder / name).read_text()[:30000]}"
             for name, tool in (("summary.json", "trace_summary.py"), ("nsys-summary.json", "nsys_summary.py"))
             if (folder / name).is_file()]
    if digest := tracelens_digest(folder):
        found.append(digest)
    return "\n\n".join(found) or f"no summary.json in {folder}; run scripts/trace_summary.py on it"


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
        model_dir=model_dir(manifest["scenario"].get("model_profile", DEFAULT_MODEL_PROFILE)) or "unknown",
        logs_dir=logs_dir(manifest),
        profiles=(f"{root_dir(profiles['dir'])} ({profiles['profiler']}; windows: "
                  f"{json.dumps(profiles['windows'])})" if profiles else "none for this run"),
        notes_dir=notes_dir, work_dir=work_dir(manifest, experiment["id"]),
        slurm_tag=slurm_tag(work_dir(manifest, experiment["id"])), repo=ROOT, agent_job_nodes=config["agent_job_nodes"],
        agent_job_hours=config["agent_job_hours"], agent_nodes=config["agent_nodes"], notes=f"\n{notes_file.read_text()}" if notes_file.is_file() else "(none yet)",
        frontier=json.dumps(frontier, indent=1)[:20000],
        model_profiles=names(ROOT / "config/models", "*.json"), layers=names(ROOT / "config/scenarios", "*.json"),
        suites=", ".join(sorted(f"benchmarks/{p.name}" for p in (ROOT / "benchmarks").glob("*.tsv"))),
        profile_summary=profile_summary(manifest),
        lineage="\n".join(f"  - {line}" for line in lineage) or "  (no parent: this run starts the line)",
        max_loop_nodes=config["max_loop_nodes"], kernel_min_gap=config["kernel_min_gap"],
        line_stop=config["line_stop"], max_proposals=config["max_proposals"], max_sweep=config["max_sweep"], instructions=instructions, other_loops=other_loops(loop_config.PATH.parent), ledger="\n".join(f"  - {line}" for line in ledger) or "  (nothing yet)",
    )


# The agent's writable folder for one analysis: its scripts and small outputs, kept with the notes.
def work_dir(manifest: dict[str, Any], experiment: str) -> Path:
    return notes_folder(manifest) / "analysis" / experiment


# The bubblewrap prefix: the file system read-only except `writable`, the CLI's state and uv's cache;
# HIDDEN and the loops' instructions masked; own PID namespace; network shared (the model API);
# `env` set inside, and the Slurm wrappers first on PATH.
def sandbox(cli: str, writable: list[Path], scratch: Path, env: dict[str, str] | None = None) -> list[str]:
    if not shutil.which("bwrap"):
        raise RuntimeError("bwrap is not installed: the analysis agent runs only inside its sandbox")
    state, read_only, fresh = CLI_STATE[cli]
    uv_cache = [Path(os.environ["UV_CACHE_DIR"])] if os.environ.get("UV_CACHE_DIR") else []
    args = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    # A hidden file reads as empty: /dev/null mounted there cannot be opened (the mount allows no devices).
    empty = scratch / "hidden-empty"
    scratch.mkdir(parents=True, exist_ok=True)
    empty.write_text("")
    for path in [*writable, scratch, *state, *uv_cache]:
        if path.exists():  # bwrap takes absolute paths
            args += ["--bind", str(path.resolve()), str(path.resolve())]
    for name in read_only:
        if (state[0] / name).exists():
            args += ["--ro-bind", str(state[0] / name), str(state[0] / name)]
    for name in fresh:
        if (state[0] / name).exists():
            args += ["--tmpfs", str(state[0] / name)]
    for path in [*map(Path, HIDDEN), *GLOBAL_INSTRUCTIONS, *(ROOT / "harness").glob("**/instructions.md")]:
        path = path.resolve() if path.is_symlink() else path  # bwrap cannot mount over a link
        if path.is_dir():
            args += ["--tmpfs", str(path)]
        elif path.exists():
            args += ["--ro-bind", str(empty), str(path)]
    # uv's tool folder and ruff's cache would land in $HOME and the repository: point them at scratch.
    for name, path in (("TMPDIR", scratch), ("XDG_CACHE_HOME", scratch / "cache"), ("UV_TOOL_DIR", scratch / "uv-tools"),
                       ("UV_TOOL_BIN_DIR", scratch / "uv-tools" / "bin"), ("RUFF_CACHE_DIR", scratch / "ruff-cache")):
        args += ["--setenv", name, str(path)]
    for name, value in {**(env or {}), "PATH": f"{SLURM_WRAPPERS}{os.pathsep}{os.environ.get('PATH', '')}"}.items():
        args += ["--setenv", name, value]
    return [*args, "--setenv", "ENABLE_CLAUDEAI_MCP_SERVERS", "false",
            "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session", "--chdir", str(ROOT)]


def command(agent: str, text: str, effort: str, dirs: list[str] = ()) -> list[str]:
    spec = AGENTS[agent]
    if spec["cli"] == "claude":
        return ["claude", "-p", text, "--model", spec["model"], "--effort", effort, "--output-format", "json",
                "--json-schema", json.dumps(schema(settings()["max_proposals"])), "--permission-mode", "dontAsk",
                "--max-turns", str(MAX_TURNS), "--strict-mcp-config",
                *(arg for d in dirs for arg in ("--add-dir", d)), "--allowedTools", *CLAUDE_TOOLS]
    if spec["cli"] == "agy":
        # Its tools ask before they run unless told not to: the sandbox decides what they can change.
        return ["agy", "-p", text, "--model", spec["model"], "--effort", effort, "--output-format", "json",
                "--json-schema", json.dumps(schema(settings()["max_proposals"])), "--dangerously-skip-permissions",
                "--disable-slash-commands", *(arg for d in dirs for arg in ("--add-dir", d))]
    skills = [arg for name in SKILLS for arg in ("--skill", str(ROOT / ".agents/skills" / name))]
    return ["pi", "-p", "--model", spec["model"], "--thinking", effort, "--tools", PI_TOOLS, "--no-session",
            "--no-extensions", "--no-skills", "--no-mcp", *skills, text]


# Pi and agy list the models they can reach; refuse one they do not, instead of falling back to another.
def check_available(agent: str) -> None:
    spec = AGENTS[agent]
    name = spec["model"].split("/")[-1]
    listing = {"pi": ["pi", "--list-models", name], "agy": ["agy", "models"]}.get(spec["cli"])
    if listing:
        listed = subprocess.run(listing, check=False, capture_output=True, text=True, timeout=120,
                                stdin=subprocess.DEVNULL).stdout
        if name not in listed:  # agy lists each model once per effort: <model>-<effort>
            raise RuntimeError(f"{spec['model']} is not in the model list ({' '.join(listing)})")


# The JSON answer: Claude Code's or agy's structured output, or the last JSON object in Pi's reply.
def answer(agent: str, stdout: str) -> dict[str, Any]:
    if AGENTS[agent]["cli"] == "agy":
        envelope = json.loads(stdout)
        if envelope.get("status") != "SUCCESS":
            raise RuntimeError(f"agent error: {envelope.get('status')}: {str(envelope.get('response'))[-300:]}")
        data = envelope.get("structured_output")
        result = data if isinstance(data, dict) else json.loads(envelope["response"])
        result["_meta"] = {k: envelope.get(k) for k in ("conversation_id", "num_turns", "duration_seconds", "usage")}
        return result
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
        # The driver checks layers and kernel evidence itself; a wrong type here would crash it.
        if proposal.get("nodes") is not None and not isinstance(proposal["nodes"], int):
            raise ValueError("proposal nodes must be an integer or null")
    return result


# The name of an analysis's own Slurm jobs: agent-<loop folder>-<experiment>.
def slurm_tag(work: Path) -> str:
    return f"agent-{loop_config.PATH.parent.name}-{work.name}"


# The account and partition the repository's jobs use (sbatch/serve.sbatch), for the agent's jobs.
def slurm_defaults() -> dict[str, str]:
    found = dict(re.findall(r"^#SBATCH --(account|partition)=(\S+)", (ROOT / "sbatch/serve.sbatch").read_text(), re.MULTILINE))
    return {f"AGENT_SLURM_{key.upper()}": value for key, value in found.items()}


# What the Slurm wrappers enforce for one analysis (agent-slurm/agent_slurm.py). The agent's nodes
# are extra to the loop's (max_loop_nodes); the user's total (max_user_nodes) still holds.
def slurm_env(work: Path) -> dict[str, str]:
    config = settings()
    return {"AGENT_SLURM_TAG": slurm_tag(work), "AGENT_SLURM_JOB_NODES": str(config["agent_job_nodes"]),
            "AGENT_SLURM_JOB_HOURS": str(config["agent_job_hours"]), "AGENT_SLURM_NODES": str(config["agent_nodes"]),
            "AGENT_SLURM_USER_NODES": str(config["max_user_nodes"]), "AGENT_SLURM_WORK": str(work),
            "AGENT_SLURM_LOG": str(work / "slurm.log"), **slurm_defaults()}


# Cancel the analysis's jobs that still run or wait when it ends: nothing it started outlives it.
def cancel_jobs(tag: str) -> None:
    listed = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "--name", tag, "-o", "%i"],
                            capture_output=True, text=True, check=False).stdout.split()
    if listed:
        subprocess.run(["scancel", *listed], check=False)


# One sandboxed agent call: `work` is its writable folder (kept), the scratch folder is deleted after,
# and its own Slurm jobs are cancelled.
def analyze(agent: str, text: str, effort: str, dirs: list[str], work: Path) -> dict[str, Any]:
    check_available(agent)
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    scratch = Path(os.environ.get("SCRATCH", "/tmp")) / "tmp" / "harness-agent" / f"{work.parent.parent.name}-{work.name}-{os.getpid()}"
    (scratch / "cache").mkdir(parents=True, exist_ok=True)
    try:
        prefix = sandbox(AGENTS[agent]["cli"], [work], scratch, slurm_env(work))
        done = subprocess.run([*prefix, *command(agent, text, effort, [*dirs, str(work)])], check=False, capture_output=True,
                              text=True, timeout=TIMEOUT, cwd=ROOT, stdin=subprocess.DEVNULL)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        cancel_jobs(slurm_tag(work))
    if done.returncode:
        raise RuntimeError(f"{AGENTS[agent]['cli']} exited {done.returncode}: {(done.stderr or done.stdout)[-500:]}")
    return validate(answer(agent, done.stdout))
