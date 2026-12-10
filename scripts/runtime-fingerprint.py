#!/usr/bin/env python3
"""Capture the software, accelerator, environment, and exact server command per node."""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
from pathlib import Path
from typing import Any

from script_utils import atomic_json, distribution_versions

RUNTIME_PACKAGES = (
    "vllm",
    "torch",
    "triton",
    "flashinfer-python",
    "deep-gemm",
    "uccl",
    "mooncake-transfer-engine",
    "nixl",
    "runai-model-streamer",
)

RUNTIME_ENVIRONMENT_NAMES = frozenset(
    {
        "ALL2ALL",
        "FLASHINFER_WORKSPACE_BASE",
        "IMAGE_DIGEST",
        "IMAGE_REF",
        "JIT_CACHE_MODE",
        "JIT_CACHE_ROOT",
        "LOAD_FORMAT",
        "MAX_JOBS",
        "OMP_NUM_THREADS",
        "PLATFORM",
        "RUNTIME_BACKEND",
        "PMIX_MCA_psec",
        "SCENARIO_ID",
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "TORCH_HOME",
        "TP_SIZE",
        "TRITON_CACHE_DIR",
        "TRTLLM_DG_CACHE_DIR",
        "VLLM_CACHE_ROOT",
        "XDG_CACHE_HOME",
        "UENV_DIGEST",
        "UENV_REF",
        "UENV_VIEW",
    }
)


# Capture only scenario-declared and explicitly reviewed runtime variables.
def captured_environment() -> dict[str, str]:
    scenario_names = filter(None, os.getenv("SCENARIO_ENV_NAMES", "").split(","))
    return {
        name: os.environ[name]
        for name in sorted(RUNTIME_ENVIRONMENT_NAMES.union(scenario_names))
        if name in os.environ
    }



# Describe every accelerator visible to the serving process.
def accelerator_identity() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"available": False}

    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": properties.name,
                "total_memory": properties.total_memory,
                "multi_processor_count": properties.multi_processor_count,
                "major": properties.major,
                "minor": properties.minor,
            }
        )
    return {
        "available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "devices": devices,
    }


# Describe the UCCL overlay and check that Python resolves its packages from the overlay.
def uccl_overlay() -> dict[str, Any] | None:
    root = os.getenv("UCCL_OVERLAY")
    if not root:
        return None
    import importlib.util

    overlay = Path(root).resolve()
    modules = {}
    for name in ("uccl.ep", "deep_ep"):
        spec = importlib.util.find_spec(name)
        origin = Path(spec.origin).resolve() if spec and spec.origin else None
        if origin is None or not origin.is_relative_to(overlay):
            raise RuntimeError(f"{name} resolves to {origin}, not the UCCL overlay {overlay}")
        modules[name] = str(origin)
    manifest = json.loads((overlay / "overlay.json").read_text())
    inputs = manifest.get("inputs", manifest)  # builds before the simplification nest them
    return {
        "path": str(overlay),
        "modules": modules,
        "identity": {key: inputs.get(key) for key in ("commit", "image_digest", "build_env", "patches")},
    }


# Check that Python resolves vllm from the vLLM overlay; its version is in "packages".
def vllm_overlay() -> dict[str, Any] | None:
    root = os.getenv("VLLM_OVERLAY")
    if not root:
        return None
    import importlib.util

    overlay = Path(root).resolve()
    spec = importlib.util.find_spec("vllm")
    origin = Path(spec.origin).resolve() if spec and spec.origin else None
    if origin is None or not origin.is_relative_to(overlay):
        raise RuntimeError(f"vllm resolves to {origin}, not the vLLM overlay {overlay}")
    return {"path": str(overlay), "module": str(origin)}


# Capture runtime identity and the exact server command for one node.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--command-output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("server command is empty")

    environment = captured_environment()
    jit_cache = None
    status_file = os.getenv("JIT_CACHE_STATUS_FILE")
    if status_file:
        jit_cache = json.loads(Path(status_file).read_text())
    patches = None
    patch_status = os.getenv("RUNTIME_PATCHES_STATUS_FILE")
    if patch_status and Path(patch_status).is_file():
        patches = json.loads(Path(patch_status).read_text())
    identity = {
        "schema_version": 1,
        "hostname": socket.gethostname(),
        "node_rank": int(os.getenv("SLURM_NODEID", "0")),
        "deployment_role": os.getenv("DEPLOYMENT_ROLE", "single"),
        "python": sys.version,
        "platform": platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "packages": distribution_versions(RUNTIME_PACKAGES),
        "accelerator": accelerator_identity(),
        "uccl_overlay": uccl_overlay(),
        "vllm_overlay": vllm_overlay(),
        "runtime_patches": patches,
        "environment": environment,
        "jit_cache": jit_cache,
    }
    atomic_json(args.output, identity)
    atomic_json(args.command_output, {"argv": command})


if __name__ == "__main__":
    main()
