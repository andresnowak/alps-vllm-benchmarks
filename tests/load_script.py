"""Import a script whose file name is not a module name (scripts/jit-cache.py and the like)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(file_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(Path(file_name).stem.replace("-", "_"), SCRIPTS / file_name)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
