#!/usr/bin/env python3
"""Write logs/run-<job>/job-event.json when a serve job ends, whether it passed or failed.

serve.sbatch calls this from its EXIT trap with the stage it had reached and its exit code. The
record holds the stage timestamps the batch script exported (JOB_STARTED_AT, SERVER_READY_AT) and,
for a failed job, the failure class from failures.py with the log line that shows it. A job that
fails before the benchmark starts (out of memory at startup, a server that never gets ready) has
no results manifest, so this is its only record.

usage: job-event.py --logdir DIR --log-root DIR --stage STAGE --exit-code N
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from failures import classify
from script_utils import atomic_json

# Read only the end of each log: the cause is near where the job stopped.
TAIL_BYTES = 1 << 20


def tail(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - TAIL_BYTES))
        return stream.read().decode("utf-8", "replace")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--exit-code", type=int, required=True)
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID", "")
    event = {
        "schema_version": 1,
        "job_id": job,
        "stage": args.stage,
        "exit_code": args.exit_code,
        "stages": {
            "job_started_at": os.environ.get("JOB_STARTED_AT"),
            "server_ready_at": os.environ.get("SERVER_READY_AT"),
            "ended_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "error": None,
    }
    if args.exit_code:
        # The batch script's own output first, then the server, proxy and worker logs.
        logs = [args.log_root / f"serve-{job}.{suffix}" for suffix in ("err", "out")]
        logs += sorted(args.logdir.glob("*.log"))
        texts = [(str(path), tail(path)) for path in logs if path.is_file()]
        event["error"] = classify(args.stage, texts)
    atomic_json(args.logdir / "job-event.json", event)
    return 0


if __name__ == "__main__":
    sys.exit(main())
