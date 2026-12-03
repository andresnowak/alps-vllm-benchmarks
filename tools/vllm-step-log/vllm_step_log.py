"""vLLM stat-logger plugin: one JSON line per engine step, for the run's step log (scripts/steps.py).

vLLM's API server loads it through the entry point in vllm_step_log-1.0.dist-info (group
vllm.stat_logger_plugins) when this folder is on PYTHONPATH; scripts/serve-worker.sh does that when
STEP_LOG=1. It appends to STEP_LOG_DIR/steps-<host>-<pid>.jsonl, line-buffered, so a reader sees every
finished step. It runs in the API server, beside vLLM's own loggers: the engine does no extra work
apart from what the two server flags below ask of it.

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

import json
import logging
import os
import socket
import time
from typing import Any

from vllm.v1.metrics.loggers import AggregateStatLoggerBase

# Messages of vllm.v1.metrics.loggers this plugin replaces: the per-step line and the CUDA graph table.
SILENCED = ("%sIteration(", "**CUDAGraph Config")


class _Silence(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not (isinstance(record.msg, str) and record.msg.startswith(SILENCED))


class StepLog(AggregateStatLoggerBase):
    def __init__(self, vllm_config: Any, engine_indexes: list[int] | None = None) -> None:
        self.stream = None
        directory = os.environ.get("STEP_LOG_DIR")
        if directory:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"steps-{socket.gethostname()}-{os.getpid()}.jsonl")
            self.stream = open(path, "a", buffering=1)  # noqa: SIM115 - open for the server's lifetime
            logging.getLogger("vllm.v1.metrics.loggers").addFilter(_Silence())

    def record(self, scheduler_stats: Any, iteration_stats: Any, mm_cache_stats: Any = None, engine_idx: int = 0) -> None:
        if self.stream is None or scheduler_stats is None:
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
        self.stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    def log_engine_initialized(self) -> None:
        pass
