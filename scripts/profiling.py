"""Profile windows after the measured passes: where step time goes, without touching the numbers.

Every server starts with vLLM's torch profiler armed (scripts/serve-worker.sh, TORCH_PROFILE=1,
CUDA activity only): it records nothing until POST /start_profile, and armed but idle it cost no
TTFT on Chonk PD. After the last measured pass, benchmark.py replays a few points (by default the
lowest and the highest load) and opens one window in each: it waits until the server runs
requests, waits DELAY seconds more (ROLLOUT_DELAY for RL rollouts), then calls /start_profile on every engine API server. Each
worker records TORCH_PROFILE_STEPS engine steps and stops by itself, writing one Chrome trace per
rank (kernels inside CUDA graphs, NCCL/DeepEP kernels, idle gaps) under
$PROFILE_ROOT/run-<job>/<role>-node<N>/torch/. The window comes last because once one has run,
TTFT stays about 11% higher at low load for the rest of the server's life (TPOT and throughput do
not change), and because a window opened before the client sends requests records idle GPUs.

The nsys layer replaces the torch profiler with Nsight Systems and GPU hardware metrics (HBM,
SM, tensor-core and NVLink activity). nsys must wrap the server from the start (+7-9% TTFT
while idle) and records one window per run (repeat mode crashes nsys 2026.3.1), so it is a
separate profiling run: one window on the highest-load point, stopped after NSYS_SECONDS (the
environment variable of that name overrides it, for short windows sampled fast).
Measured in /ritom/scratch/cscs/anowak/tmp/nsys-check-20261201 (jobs 5506683-5506918).
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.request import Request, urlopen

import server_metrics

# Where the traces go, relative to a root that can move (as notes and routing raw data).
PROFILES = {"root_env": "PROFILE_ROOT", "default_root": "/ritom/scratch/cscs/$USER/alps-vllm-benchmarks/profiles"}
# Seconds of running load before a window opens, so it records steady steps.
DELAY = 3
LOAD_TIMEOUT = 180
NSYS_SECONDS = 5
# A replayed closed-loop point keeps this many requests per slot, so the load outlasts the window.
REQUESTS_PER_SLOT = 4
# Drivers whose points a window can replay; AgentX replays last at least 15 minutes, routing points
# collect routes and time nothing.
DRIVERS = ("", "rollout", "multi-turn", "eval", "agentic-rollout")
# Seconds of load before a rollout window opens: the step's contexts have grown by then, so the
# window records the KV pressure of a long-generation step, not its first steps after the prompts.
ROLLOUT_DELAY = 60


# The profiler the servers carry: "nsys" (nsys layer: profiler-config cuda), "torch", or None.
def kind(scenario: dict[str, Any]) -> str | None:
    if ((scenario.get("server") or {}).get("profiler-config") or {}).get("profiler") == "cuda":
        return "nsys"
    return "torch" if os.getenv("TORCH_PROFILE") == "1" else None


def load(point: dict[str, Any]) -> tuple[float, int]:
    return point.get("request_rate", 0.0), point["prompts"] if point.get("driver") == "rollout" else point["concurrency"]


# The points replayed with a window: PROFILE_POINTS (comma-separated names; "none" for none),
# else the lowest- and the highest-load points a window can replay. nsys records one window: the last.
def chosen_points(points: list[dict[str, Any]], profiler: str | None) -> list[dict[str, Any]]:
    bench = [point for point in points if point.get("driver", "") in DRIVERS]
    if profiler is None or not bench:
        return []
    names = os.getenv("PROFILE_POINTS")
    if names is not None:
        wanted = [name for name in names.split(",") if name and name != "none"]
        unknown = set(wanted) - {point["name"] for point in bench}
        if unknown:
            raise ValueError(f"PROFILE_POINTS names no point of the suite a window can replay: {', '.join(sorted(unknown))}")
        chosen = [point for point in bench if point["name"] in wanted]
    else:
        low, high = min(bench, key=load), max(bench, key=load)
        chosen = [low] if low is high else [low, high]
    return chosen[-1:] if profiler == "nsys" else chosen


# The replay of a point: the warmup volume, raised for closed-loop points so that the load lasts past
# the window. A rollout point replays its whole step (fresh rows) and an eval point its warmup share
# (questions the pass does not use); each driver takes new prompts or conversations.
def replay_point(point: dict[str, Any]) -> dict[str, Any]:
    if point.get("driver") in ("rollout", "agentic-rollout"):
        return point
    if point.get("driver") == "eval":
        return {**point, "warmup": True}
    prompts = point["warmup_prompts"]
    if "request_rate" not in point:
        prompts = min(point["prompts"], max(prompts, REQUESTS_PER_SLOT * point["concurrency"]))
    return {**point, "prompts": prompts}


# POST one profiler call to every engine API server at once (the PD proxy does not forward it).
def post(urls: dict[str, str], path: str) -> dict[str, int | str]:
    def call(url: str) -> int | str:
        try:
            with urlopen(Request(f"{url}/{path}", data=b"", method="POST"), timeout=120) as response:
                return response.status
        except OSError as error:
            return f"error: {error}"

    with ThreadPoolExecutor(len(urls)) as pool:
        futures = {role: pool.submit(call, url) for role, url in urls.items()}
    return {role: future.result() for role, future in futures.items()}


# Open one window once the replay's requests run; the thread fills `record`. Torch windows stop
# themselves after TORCH_PROFILE_STEPS steps; nsys windows stop after NSYS_SECONDS.
def window(urls: dict[str, str], profiler: str, record: dict[str, Any], delay: float = DELAY) -> threading.Thread:
    load_url = urls.get("decode") or next(iter(urls.values()))

    def run() -> None:
        started = time.monotonic()
        while server_metrics.running(load_url) <= 0:
            if time.monotonic() - started > LOAD_TIMEOUT:
                record["error"] = f"no running requests within {LOAD_TIMEOUT} s"
                return
            time.sleep(0.25)
        time.sleep(delay)
        record["start"] = post(urls, "start_profile")
        if profiler == "nsys":
            time.sleep(float(os.getenv("NSYS_SECONDS", NSYS_SECONDS)))
            record["stop"] = post(urls, "stop_profile")

    thread = threading.Thread(target=run, name="profile-window", daemon=True)
    thread.start()
    return thread
