"""Shared file, hashing, and package helpers for repository scripts."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, BinaryIO
from urllib.request import Request, urlopen

# The model served when no --model-profile is given (config/models/glm-5.3.env).
DEFAULT_MODEL_PROFILE = "glm-5.3"
# How a model profile is benchmarked: chat uses /v1/chat/completions and the chat template;
# completions uses raw /v1/completions, for a base model without a chat template.
MODEL_APIS = ("chat", "completions")


# Hash a value by its stable JSON form (sorted keys, no spaces), as fingerprints use.
def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


# Hash a binary stream without loading it into memory.
def stream_sha256(stream: BinaryIO) -> str:
    return hashlib.file_digest(stream, "sha256").hexdigest()


# Hash a file without loading it into memory.
def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return stream_sha256(stream)


# Atomically replace a text file after syncing its complete contents.
UNIFORM_ROUTING = "routing-uniform"


# Random token IDs are inputs the router never saw: it sends them to a few catch-all experts
# (config/scenarios/routing-uniform.json). A suite whose every point uses random tokens therefore
# runs with uniform simulated routing; real-text, multi-turn, rollout and routing suites keep the
# model's own router.
def with_uniform_routing(scenario: str, suite: Path) -> str:
    if not suite.is_file() or UNIFORM_ROUTING in scenario.split("+"):
        return scenario
    with suite.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or any((r.get("driver") or "").strip() or (r.get("dataset") or "").strip() not in ("", "random") for r in rows):
        return scenario
    return UNIFORM_ROUTING if scenario == "baseline" else f"{scenario}+{UNIFORM_ROUTING}"


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


# Serialize JSON through the shared atomic text writer.
def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


# Read installed distribution versions while retaining missing packages.
def distribution_versions(names: Iterable[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


# The notes folder of a run, relative to a root that can move (manifest "notes"): $NOTES_ROOT/<path>,
# or <repository>/notes/<path> when NOTES_ROOT is unset (notes/README.md).
NOTES = {"root_env": "NOTES_ROOT", "default_root": "notes"}
ROOT = Path(__file__).resolve().parents[1]


# A folder recorded relative to a root that can move: {root_env, default_root, path}.
def root_dir(record: dict[str, Any]) -> Path:
    base = Path(os.path.expandvars(os.getenv(record["root_env"]) or record["default_root"]))
    return (base if base.is_absolute() else ROOT / base) / record["path"]


# A run's notes folder; runs from before 2026-12-02 have no notes record and use the default root.
def notes_folder(manifest: dict[str, Any]) -> Path:
    return root_dir(manifest.get("notes") or NOTES | {"path": manifest["run_id"]})


# The token count the server's /tokenize gives for one payload (a prompt or chat messages).
def tokenize(base_url: str, payload: dict[str, Any], timeout: float) -> int:
    endpoint = f"{base_url.rstrip('/')}/tokenize"
    request = Request(endpoint, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"},
                      method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"tokenize failed at {endpoint}: {error}") from error
    tokens = result.get("tokens") if isinstance(result, dict) else None
    if not isinstance(tokens, list) or not all(isinstance(token, int) for token in tokens):
        raise RuntimeError(f"tokenize returned an invalid response from {endpoint}: {str(result)[:200]}")
    return len(tokens)
