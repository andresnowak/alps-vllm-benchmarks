#!/usr/bin/env -S uv run --no-project --python 3.12 -- python
"""Slurm for the analysis agent, with two guardrails (scripts/harness_agent.py puts this first on its PATH).

Linked as sbatch, srun, salloc and scancel; it acts by the name it is called with:
- sbatch, salloc, and srun outside an allocation: refused above AGENT_SLURM_JOB_NODES nodes or
  AGENT_SLURM_JOB_HOURS hours per job, or when the agent's jobs would hold more than
  AGENT_SLURM_NODES nodes, or the user's running jobs more than AGENT_SLURM_USER_NODES. A job
  without --time gets the hour limit; without --nodes, one node; without account or partition,
  the repository's (sbatch/serve.sbatch). Every job is named AGENT_SLURM_TAG, so the driver
  finds and cancels it when the analysis ends. sbatch output and working folder default to the
  agent's work folder. After sbatch, the job Slurm actually made is checked again and cancelled
  if it breaks a limit.
- srun inside an allocation (--jobid, or SLURM_JOB_ID set): only into the agent's own jobs.
- scancel: only plain job ids of the agent's own jobs.
Every call is logged as one JSON line to AGENT_SLURM_LOG. These guardrails catch mistakes; they
do not stop a determined bypass (the real commands stay on the system).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = os.environ
TAG = ENV.get("AGENT_SLURM_TAG", "agent")
JOB_NODES = int(ENV.get("AGENT_SLURM_JOB_NODES", "8"))
JOB_HOURS = float(ENV.get("AGENT_SLURM_JOB_HOURS", "2"))
AGENT_NODES = int(ENV.get("AGENT_SLURM_NODES", "8"))
USER_NODES = int(ENV.get("AGENT_SLURM_USER_NODES", "64"))
WORK = ENV.get("AGENT_SLURM_WORK", os.getcwd())
ALLOCATING = ("sbatch", "salloc", "srun")


def real(command: str) -> str:
    path = os.pathsep.join(p for p in ENV.get("PATH", "").split(os.pathsep) if p and Path(p).resolve() != HERE)
    found = shutil.which(command, path=path)
    if not found:
        sys.exit(f"agent-slurm: no {command} on PATH")
    return found


def log(command: str, args: list[str], outcome: str) -> None:
    if ENV.get("AGENT_SLURM_LOG"):
        with open(ENV["AGENT_SLURM_LOG"], "a") as stream:
            stream.write(json.dumps({"t": round(time.time(), 1), "command": command, "args": args, "outcome": outcome}) + "\n")


def refuse(command: str, args: list[str], reason: str) -> None:
    log(command, args, f"refused: {reason}")
    sys.exit(f"agent-slurm: {command} refused: {reason}")


# The value of an option (-N 2, -N2, --nodes 2, --nodes=2); the last one wins, as in Slurm.
def option(args: list[str], short: str | None, long: str) -> str | None:
    value = None
    for i, arg in enumerate(args):
        if arg == f"--{long}" or (short and arg == f"-{short}"):
            value = args[i + 1] if i + 1 < len(args) else None
        elif arg.startswith(f"--{long}="):
            value = arg.split("=", 1)[1]
        elif short and arg.startswith(f"-{short}") and len(arg) > 2 and not arg.startswith("--"):
            value = arg[2:]
    return value


def without(args: list[str], short: str, long: str) -> list[str]:
    kept, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg in (f"-{short}", f"--{long}"):
            skip = True
        elif not (arg.startswith(f"--{long}=") or (arg.startswith(f"-{short}") and len(arg) > 2 and not arg.startswith("--"))):
            kept.append(arg)
    return kept


# Slurm time formats in hours: M, M:S, H:M:S, D-H, D-H:M, D-H:M:S.
def hours(text: str) -> float:
    days = 0
    if "-" in text:
        day, text = text.split("-", 1)
        days = int(day)
        h, m, s = ([int(p) for p in text.split(":")] + [0, 0])[:3]
    else:
        parts = [int(p) for p in text.split(":")]
        h, m, s = {1: (0, parts[0], 0), 2: (0, *parts)}.get(len(parts), tuple(parts[:3]))
    return days * 24 + h + m / 60 + s / 3600


def nodes(text: str) -> int:
    return max(int(n) for n in re.split(r"[-,]", text) if n)


# The #SBATCH lines of the first argument that is a batch script, as options.
def script_options(args: list[str]) -> list[str]:
    for arg in args:
        path = Path(arg)
        if not arg.startswith("-") and path.is_file():
            try:
                lines = path.read_text(errors="replace").splitlines()
            except OSError:
                return []
            if lines and lines[0].startswith("#!"):
                return [token for line in lines if line.startswith("#SBATCH") for token in line.split()[1:]]
            return []
    return []


def squeue(*fields: str) -> list[list[str]]:
    out = subprocess.run([real("squeue"), "-h", "-u", ENV.get("USER", ""), "-o", "|".join(fields)],
                         capture_output=True, text=True, check=False).stdout
    return [line.split("|") for line in out.splitlines() if line]


def job_name(job: str) -> str | None:
    out = subprocess.run([real("squeue"), "-h", "-j", job.split(".")[0].split("_")[0], "-o", "%j"],
                         capture_output=True, text=True, check=False).stdout.strip()
    return out or None


def check_new_job(command: str, args: list[str], wanted_nodes: int, wanted_hours: float) -> None:
    if wanted_nodes > JOB_NODES:
        refuse(command, args, f"{wanted_nodes} nodes > {JOB_NODES} per job")
    if wanted_hours > JOB_HOURS:
        refuse(command, args, f"{wanted_hours:g} h > {JOB_HOURS:g} h per job")
    jobs = squeue("%j", "%D", "%T")
    held = sum(int(n) for name, n, _ in jobs if name.startswith("agent-"))
    if held + wanted_nodes > AGENT_NODES:
        refuse(command, args, f"the agent's jobs would hold {held + wanted_nodes} nodes > {AGENT_NODES}")
    running = sum(int(n) for _, n, state in jobs if state == "RUNNING")
    if running + wanted_nodes > USER_NODES:
        refuse(command, args, f"your running jobs would hold {running + wanted_nodes} nodes > {USER_NODES}")


def allocate(command: str, args: list[str]) -> list[str]:
    seen = script_options(args) + args if command == "sbatch" else args
    wanted_nodes = nodes(option(seen, "N", "nodes") or "1")
    time_text = option(seen, "t", "time")
    wanted_hours = hours(time_text) if time_text else JOB_HOURS
    check_new_job(command, args, wanted_nodes, wanted_hours)
    added = [f"--job-name={TAG}"]
    if option(seen, "N", "nodes") is None:
        added.append("--nodes=1")
    if time_text is None:
        added.append(f"--time={int(JOB_HOURS * 60)}")
    for short, long, env in (("A", "account", "AGENT_SLURM_ACCOUNT"), ("p", "partition", "AGENT_SLURM_PARTITION")):
        if option(seen, short, long) is None and ENV.get(env):
            added.append(f"--{long}={ENV[env]}")
    if command == "sbatch":
        if option(seen, "o", "output") is None:
            added.append(f"--output={WORK}/slurm-%j.out")
        if option(seen, "D", "chdir") is None:
            added.append(f"--chdir={WORK}")
    return added + without(args, "J", "job-name")


def after_sbatch(args: list[str], output: str) -> None:
    job = re.search(r"(\d+)", output)
    if not job:
        return
    info = subprocess.run([real("scontrol"), "show", "job", job[1], "-o"], capture_output=True, text=True, check=False).stdout
    count, limit = re.search(r"NumNodes=(\d+)", info), re.search(r"TimeLimit=(\S+)", info)
    too_big = count and int(count[1]) > JOB_NODES
    too_long = limit and limit[1] not in ("UNLIMITED", "Partition_Limit") and hours(limit[1]) > JOB_HOURS + 1e-6
    if too_big or too_long:
        subprocess.run([real("scancel"), job[1]], check=False)
        refuse("sbatch", args, f"job {job[1]} came out at {count[1] if count else '?'} nodes, "
                               f"{limit[1] if limit else '?'}: cancelled")


def main() -> int:
    command, args = Path(sys.argv[0]).name, sys.argv[1:]
    if command == "scancel":
        if not args or any(not re.fullmatch(r"\d+([._]\d+)?", a) for a in args):
            refuse(command, args, "give only job ids (no filters such as -u or --name)")
        for job in args:
            if job_name(job) != TAG:
                refuse(command, args, f"job {job} is not this analysis's own (name {job_name(job)!r}, own {TAG!r})")
    elif command == "srun" and (option(args, None, "jobid") or ENV.get("SLURM_JOB_ID")):
        job = option(args, None, "jobid") or ENV["SLURM_JOB_ID"]
        if job_name(job) != TAG:
            refuse(command, args, f"job {job} is not this analysis's own allocation")
    elif command in ALLOCATING:
        args = allocate(command, args)
    else:
        sys.exit(f"agent-slurm: unknown command {command}")
    if command == "sbatch":
        done = subprocess.run([real(command), *args], capture_output=True, text=True, check=False)
        sys.stdout.write(done.stdout)
        sys.stderr.write(done.stderr)
        log(command, args, f"exit {done.returncode}: {done.stdout.strip()[-200:]}")
        if done.returncode == 0:
            after_sbatch(args, done.stdout)
        return done.returncode
    log(command, args, "run")
    os.execv(real(command), [command, *args])
    return 0


if __name__ == "__main__":
    sys.exit(main())
