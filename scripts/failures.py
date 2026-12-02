"""Classify why a job failed: the stage, a failure type, whether a retry may help, and the line
that shows it. Shared by benchmark.py (errors during the suite) and job-event.py (every job end).

The types come from failures this harness has hit; the first rule that matches any text wins, so
specific causes come before general ones.
"""

from __future__ import annotations

import re
from typing import Any

EVIDENCE_CHARS = 300

# (type, retriable, pattern)
RULES: list[tuple[str, bool, re.Pattern[str]]] = [
    # Megachonk with 16384-token prefill steps (job 5489506).
    ("gpu-out-of-memory", False, re.compile(
        r"No available memory for the cache blocks|CUDA out of memory|OutOfMemoryError")),
    # benchmark.py's check that every request of a pass completed.
    ("failed-requests", True, re.compile(r"completed=\d+/\d+, failed=\d+")),
    # Keep-alive races between client, proxy and servers (job 5491002).
    ("connection-reset", True, re.compile(
        r"Connection reset by peer|ServerDisconnectedError|RemoteProtocolError")),
    ("token-mismatch", False, re.compile(r"input length mismatch|differs from the server's count")),
    # The container image did not mount from Ritom in time (job 5508936); the server never started.
    ("container-start", True, re.compile(r"pyxis: container start failed|Failed to mount: .*too slow")),
    ("server-exited", False, re.compile(r"exited before .* readiness")),
    ("server-not-ready", True, re.compile(r"did not become ready")),
    ("communication-error", True, re.compile(r"NCCL error|ncclInternalError|ncclSystemError")),
    ("time-limit", True, re.compile(r"DUE TO TIME LIMIT")),
    ("cancelled", False, re.compile(r"CANCELLED AT")),
]
PYTHON_ERROR = re.compile(r"^\S*(Error|Exception)\b.*", re.MULTILINE)


# texts: (source, text) pairs, most specific first. Returns the failure record.
def classify(stage: str, texts: list[tuple[str, str]]) -> dict[str, Any]:
    def record(kind: str, retriable: bool | None, source: str | None, line: str | None) -> dict[str, Any]:
        evidence = line.strip()[:EVIDENCE_CHARS] if line else None
        return {"stage": stage, "type": kind, "retriable": retriable, "source": source, "evidence": evidence}

    for kind, retriable, pattern in RULES:
        for source, text in texts:
            match = pattern.search(text)
            if match:
                start = text.rfind("\n", 0, match.start()) + 1
                end = text.find("\n", match.end())
                return record(kind, retriable, source, text[start:end if end >= 0 else None])
    for source, text in texts:
        errors = [match.group(0) for match in PYTHON_ERROR.finditer(text)]
        if errors:
            return record("python-error", None, source, errors[-1])
    return record("unknown", None, None, None)
