"""vLLM stat-logger plugin: one JSON line per engine step, for the run's step log (scripts/steps.py).

vLLM's API server loads it through the entry point in vllm_step_log-1.0.dist-info (group
vllm.stat_logger_plugins) when this folder is on PYTHONPATH; scripts/serve-worker.sh does that when
STEP_LOG=1. It appends to STEP_LOG_DIR/steps-<host>-<pid>.jsonl, line-buffered, so a reader sees every
written step. It runs in the API server, beside vLLM's own loggers: the engine does no extra work
apart from what the two server flags below ask of it.

The API server only puts each line on a queue; a thread of its own writes them. A write to a shared
file system can block for minutes, and in the server's thread it held back every response and
/metrics until it returned. While the queue keeps up, the thread also writes, at most once a second,
the time up to which every line is in the file to steps-<host>-<pid>.written (scripts/steps.py waits
for it before it cuts a pass). Each line keeps the time its step arrived, not the time it was written.

The server must run with --enable-logging-iteration-details (the requests and tokens scheduled in
each step, and the engine's time for it) and --cudagraph-metrics (the padded batch size and the
CUDA graph mode). With those flags vLLM's default logger would also print a line per step and a table
every log interval; this plugin drops those two messages from the server log, as its file holds the
same data.

Fields of a line (absent when vLLM did not send them for that step):
  t             wall-clock time the API server received the step's output (s, Unix epoch)
  engine        engine index (data parallel rank)
  running, waiting, kv
                scheduler requests running and waiting, and KV cache usage (0-1), after the step
  step          the engine's iteration index
  ctx_reqs, ctx_tokens
                requests in prefill (no output token yet; chunked prefill included) and their tokens
  gen_reqs, gen_tokens
                requests in decode and their tokens
  engine_ms     engine time from the step's start to its result; with the PP batch queue, only the
                time the engine blocked waiting for that result
  dummy         a data-parallel dummy step (no requests)
  tokens, padded, graph
                tokens run, the padded batch size, and the CUDA graph mode (FULL, PIECEWISE, NONE)
  generated, finished, preempted
                output tokens produced, requests finished, requests preempted
  cache_queries, cache_hits
                prefix cache tokens looked up and found for requests scheduled in this step
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import socket
import threading
import time
from typing import Any

from vllm.v1.metrics.loggers import AggregateStatLoggerBase

# Messages of vllm.v1.metrics.loggers this plugin replaces: the per-step line and the CUDA graph table.
SILENCED = ("%sIteration(", "**CUDAGraph Config")
# Seconds between updates of the written-up-to mark; also its margin for a line queued during a check.
MARK_SECONDS = 1.0
MARK_SUFFIX = ".written"
# Seconds the server's exit waits for the queue to be written.
CLOSE_SECONDS = 30.0


def _write_mark(path: str, written_up_to: float) -> None:
    try:
        with open(path + ".tmp", "w") as out:
            out.write(f"{written_up_to:.3f}")
        os.replace(path + ".tmp", path)
    except OSError:  # a missed mark only makes a reader wait for the next one
        pass


class _Silence(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not (isinstance(record.msg, str) and record.msg.startswith(SILENCED))


class StepLog(AggregateStatLoggerBase):
    def __init__(self, vllm_config: Any, engine_indexes: list[int] | None = None) -> None:
        self.lines: queue.SimpleQueue[str | None] | None = None
        directory = os.environ.get("STEP_LOG_DIR")
        if directory:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"steps-{socket.gethostname()}-{os.getpid()}.jsonl")
            self.lines = queue.SimpleQueue()
            self.writer = threading.Thread(target=self._write, args=(path,), name="step-log-writer", daemon=True)
            self.writer.start()
            atexit.register(self.close)
            logging.getLogger("vllm.v1.metrics.loggers").addFilter(_Silence())

    def _write(self, path: str) -> None:
        mark, marked = path.removesuffix(".jsonl") + MARK_SUFFIX, 0.0
        with open(path, "a", buffering=1) as stream:
            while True:
                try:
                    line = self.lines.get(timeout=MARK_SECONDS)
                except queue.Empty:
                    line = ""
                if line is None:  # closed: every line is written
                    _write_mark(mark, time.time())
                    return
                stream.write(line)
                now = time.time()
                if now - marked >= MARK_SECONDS and self.lines.empty():
                    _write_mark(mark, now - MARK_SECONDS)
                    marked = now

    def close(self) -> None:
        """Write what is queued and stop the writer (at the server's exit)."""
        if self.lines is not None and self.writer.is_alive():
            self.lines.put(None)
            self.writer.join(CLOSE_SECONDS)

    def record(self, scheduler_stats: Any, iteration_stats: Any, mm_cache_stats: Any = None, engine_idx: int = 0) -> None:
        if self.lines is None or scheduler_stats is None:
            return
        row: dict[str, Any] = {"t": round(time.time(), 4), "engine": engine_idx, "running": scheduler_stats.num_running_reqs,
                               "waiting": scheduler_stats.num_waiting_reqs, "kv": round(scheduler_stats.kv_cache_usage, 4)}
        if (details := scheduler_stats.iteration_details) is not None:
            row.update(step=details.iteration_index, ctx_reqs=details.num_ctx_requests, ctx_tokens=details.num_ctx_tokens,
                       gen_reqs=details.num_generation_requests, gen_tokens=details.num_generation_tokens,
                       engine_ms=round(details.elapsed_ms, 3))
            if details.is_dummy:
                row["dummy"] = True
        if (graph := scheduler_stats.cudagraph_stats) is not None:
            row.update(tokens=graph.num_unpadded_tokens, padded=graph.num_padded_tokens,
                       graph=str(graph.runtime_mode).rsplit(".", 1)[-1])
        if iteration_stats is not None:
            row.update(generated=iteration_stats.num_generation_tokens, finished=len(iteration_stats.finished_requests))
            if iteration_stats.num_preempted_reqs:
                row["preempted"] = iteration_stats.num_preempted_reqs
        if (prefix := scheduler_stats.prefix_cache_stats) is not None and prefix.queries:
            row.update(cache_queries=prefix.queries, cache_hits=prefix.hits)
        self.lines.put(json.dumps(row, separators=(",", ":")) + "\n")

    def log_engine_initialized(self) -> None:
        pass
