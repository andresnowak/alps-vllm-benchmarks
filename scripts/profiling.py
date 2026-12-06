"""Profile windows after the measured passes: where step time goes, without touching the numbers.

Every server starts with vLLM's torch profiler armed (scripts/serve-worker.sh, TORCH_PROFILE=1,
CUDA activity only): it records nothing until POST /start_profile, and armed but idle it cost no
TTFT on Chonk PD. After the last measured pass, benchmark.py replays a few points (by default the
lowest and the highest load) and opens windows in each (Windows), on what the server's gauges say
(read every POLL_SECONDS from /metrics):
- peak: after MIN_LOAD_SECONDS of load, when every engine runs its sequence cap, or the running
  requests have stopped growing for PLATEAU_SECONDS. If they start to fall first, the window opens
  at once (`after-peak`).
- drain, for points whose load ends (DRAINING: an RL step, an eval pass): when the running
  requests fall to DRAIN_SHARE of their highest with none waiting, the slow tail of the step.
Each opens with /start_profile on every engine API server; each worker records TORCH_PROFILE_STEPS
engine steps and stops by itself, writing one Chrome trace per rank (kernels inside CUDA graphs,
NCCL/DeepEP kernels, idle gaps) under $PROFILE_ROOT/run-<job>/<role>-node<N>/torch/. A window is
over when its trace files stop appearing. The manifest records each window's kind, trigger, start
time and the gauges at its start and end; the replay's gauges are kept at POLL_SECONDS in
raw/<point>/profile-gauges.jsonl. The windows come after the measured passes, so they never touch
the timed numbers. The window comes last because once one has run,
TTFT stays about 11% higher at low load for the rest of the server's life (TPOT and throughput do
not change), and because a window opened before the client sends requests records idle GPUs.

The nsys layer replaces the torch profiler with Nsight Systems and GPU hardware metrics (HBM,
SM, tensor-core and NVLink activity). nsys must wrap the server from the start (+7-9% TTFT
while idle) and records one window per run (repeat mode crashes nsys 2026.3.1), so it is a
separate profiling run: one peak window on the highest-load point, stopped after NSYS_SECONDS
(the environment variable of that name overrides it, for short windows sampled fast).
Measured in /ritom/scratch/cscs/anowak/tmp/nsys-check-20261201 (jobs 5506683-5506918).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import server_metrics

# Where the traces go, relative to a root that can move (as notes and routing raw data).
PROFILES = {"root_env": "PROFILE_ROOT", "default_root": "/ritom/scratch/cscs/$USER/alps-vllm-benchmarks/profiles"}
LOAD_TIMEOUT = 180  # seconds for the replay's first running request
POLL_SECONDS = 0.25
CAP_SHARE = 0.95  # an engine running this share of its sequence cap is full
PLATEAU_SECONDS = 3.0  # running requests steady this long (within PLATEAU_SHARE) is the peak
PLATEAU_SHARE = 0.02
FALLING_SHARE = 0.9  # running below this share of its highest before a peak window: open now
DRAIN_SHARE = 0.25
TRACE_SETTLE_SECONDS = 3.0  # a window is over when no new trace file appeared for this long
WINDOW_TIMEOUT = 300
# Drivers whose load ends (one RL step, one eval pass): they also get a drain window.
DRAINING = ("rollout", "agentic-rollout", "eval")
# Seconds of load before a peak window may open. A rollout step starts all its requests at once, so
# its running count is flat from the start, during the prompts' prefill: after a minute the contexts
# have grown and the window records a long-generation step. Others skip only their first seconds.
MIN_LOAD_SECONDS = {"rollout": 60.0, "agentic-rollout": 60.0}
DEFAULT_MIN_LOAD_SECONDS = 3.0
NSYS_SECONDS = 5
# A replayed closed-loop point keeps this many requests per slot, so the load outlasts the window.
REQUESTS_PER_SLOT = 4
# Drivers whose points a window can replay; AgentX replays last at least 15 minutes, routing points
# collect routes and time nothing.
DRIVERS = ("", "rollout", "multi-turn", "eval", "agentic-rollout")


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


# The sequence cap of one engine, from the resolved scenario; None for PD, whose roles set theirs in
# their own vLLM configs (the plateau rule finds their peak).
def engine_cap(scenario: dict[str, Any]) -> int | None:
    if scenario.get("mode") == "disaggregated":
        return None
    cap = (scenario.get("server") or {}).get("max-num-seqs")
    return int(cap) if cap else None


def snapshot(reading: dict[str, Any]) -> dict[str, Any]:
    return {role: None if g is None else {k: g[k] for k in ("running", "waiting", "kv_usage", "engines")}
            for role, g in reading.items()}


class Windows(threading.Thread):
    """Open the peak window, and for a draining point the drain window, during one replay. `record`
    gets `windows` (kind, trigger, Unix start, gauges at start and end, /start_profile answers) and
    `error` if a window could not open. Start it before the replay; call finish() after."""

    def __init__(self, urls: dict[str, str], profiler: str, record: dict[str, Any], *, cap: int | None,
                 drain: bool, traces: Path | None, min_load: float = DEFAULT_MIN_LOAD_SECONDS) -> None:
        super().__init__(name="profile-windows", daemon=True)
        self.urls, self.profiler, self.record, self.cap, self.min_load = urls, profiler, record, cap, min_load
        self.load_started: float | None = None
        self.drain = drain and profiler == "torch"  # nsys records one window per run
        self.traces = traces
        self.load_role = "decode" if "decode" in urls else next(iter(urls))
        self.samples: list[dict[str, Any]] = []
        self.history: list[tuple[float, float]] = []  # (time, running) of the load role
        self.done = threading.Event()
        record["windows"] = []

    def run(self) -> None:
        try:
            self.windows()
        except Exception as error:  # noqa: BLE001 - recorded; the replay and the run carry on
            self.record["error"] = repr(error)

    def finish(self, gauges_file: Path | None = None) -> None:
        self.done.set()
        self.join(timeout=WINDOW_TIMEOUT)
        if gauges_file is not None:
            gauges_file.parent.mkdir(parents=True, exist_ok=True)
            gauges_file.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in self.samples))

    def sample(self) -> dict[str, Any]:
        reading = {role: server_metrics.gauges(url) for role, url in self.urls.items()}
        now = time.time()
        self.samples.append({"t": round(now, 3), **reading})
        load = reading.get(self.load_role)
        if load is not None:
            self.history.append((now, load["running"]))
        return reading

    # Sample until `trigger` names a reason (or the replay ends: None), and return it with the reading.
    def wait(self, trigger: Callable[[dict[str, Any]], str | None]) -> tuple[str | None, dict[str, Any]]:
        reading: dict[str, Any] = {}
        while not self.done.is_set():
            reading = self.sample()
            load = reading.get(self.load_role)
            reason = trigger(load) if load is not None else None
            if reason:
                return reason, reading
            self.done.wait(POLL_SECONDS)
        return None, reading

    def highest(self) -> float:
        return max((running for _, running in self.history), default=0.0)

    def peak(self, load: dict[str, Any]) -> str | None:
        if load["running"] <= 0 or time.time() - (self.load_started or time.time()) < self.min_load:
            return None
        engines = [e.get("running", 0.0) for e in load.get("engines", {}).values()]
        if self.cap and engines and min(engines) >= CAP_SHARE * self.cap:
            return "cap"
        recent = [running for t, running in self.history if t >= self.history[-1][0] - PLATEAU_SECONDS]
        covered = self.history[-1][0] - self.history[0][0] >= PLATEAU_SECONDS
        if covered and max(recent) - min(recent) <= PLATEAU_SHARE * max(recent):
            return "plateau"
        if load["running"] < FALLING_SHARE * self.highest():
            return "after-peak"
        return None

    def drained(self, load: dict[str, Any]) -> str | None:
        if 0 < load["running"] <= DRAIN_SHARE * self.highest() and load["waiting"] <= 0:
            return "drain"
        return None

    def trace_count(self) -> int:
        if self.traces is None or not self.traces.is_dir():
            return 0
        return sum(1 for p in self.traces.rglob("*") if p.name.endswith((".pt.trace.json", ".pt.trace.json.gz")))

    # Open one window and wait until it is over (its trace files stop appearing; nsys: NSYS_SECONDS).
    def open(self, kind: str, trigger: str, reading: dict[str, Any]) -> None:
        window: dict[str, Any] = {"kind": kind, "trigger": trigger, "t": round(time.time(), 3), "gauges_start": snapshot(reading)}
        self.record["windows"].append(window)
        before = self.trace_count()
        window["start"] = post(self.urls, "start_profile")
        if self.profiler == "nsys":
            time.sleep(float(os.getenv("NSYS_SECONDS", NSYS_SECONDS)))
            window["stop"] = post(self.urls, "stop_profile")
        else:
            began, last_count, last_change = time.monotonic(), before, time.monotonic()
            while time.monotonic() - began < WINDOW_TIMEOUT:
                self.sample()
                count = self.trace_count()
                if count != last_count:
                    last_count, last_change = count, time.monotonic()
                elif count > before and time.monotonic() - last_change >= TRACE_SETTLE_SECONDS:
                    if "stopped_early" in window or "stopped_late" in window:
                        break
                    # A rank still recording now ends here. An idle DP rank runs dummy batches, which
                    # vLLM does not count as steps: it would record for minutes until it gets real
                    # ones, into a trace of tens of GB. Stopping a rank that has finished does nothing.
                    window["stopped_late"] = post(self.urls, "stop_profile")
                    last_change = time.monotonic()
                elif count == before and self.done.is_set() and "stopped_early" not in window:
                    # The replay ended before the window's steps: no step will end it, so stop it and
                    # keep the steps it recorded.
                    window["stopped_early"] = post(self.urls, "stop_profile")
                time.sleep(POLL_SECONDS)
            else:
                window["timeout"] = f"no complete traces within {WINDOW_TIMEOUT} s"
            window["traces"] = last_count - before
        window["gauges_end"] = snapshot(self.sample())

    def windows(self) -> None:
        started = time.monotonic()
        reason, reading = self.wait(lambda load: "load" if load["running"] > 0 or time.monotonic() - started > LOAD_TIMEOUT else None)
        if reason is None:
            self.record["windows"].append({"kind": "peak", "skipped": "the replay ended before any request ran"})
            return
        if (reading.get(self.load_role) or {}).get("running", 0) <= 0:
            self.record["error"] = f"no running requests within {LOAD_TIMEOUT} s"
            return
        self.load_started = time.time()
        self.history.clear()  # the plateau and the highest count from the load's start
        reason, reading = self.wait(self.peak)
        if reason is None:
            self.record["windows"].append({"kind": "peak", "skipped": "the replay ended before its peak"})
            return
        self.open("peak", reason, reading)
        if self.drain:
            reason, reading = self.wait(self.drained)
            if reason is None:
                self.record["windows"].append({"kind": "drain", "skipped": "the load ended before it fell to "
                                                                          f"{DRAIN_SHARE:.0%} of its highest"})
            else:
                self.open("drain", reason, reading)
