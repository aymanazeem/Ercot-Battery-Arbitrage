"""Tests for streamlit_app.py, the repository root entry point Streamlit Community Cloud runs."""

import runpy
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.dashboard

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENTRY = _REPO_ROOT / "streamlit_app.py"


def _package_modules() -> list[str]:
    return [name for name in sys.modules if name == "ercot_bess" or name.startswith("ercot_bess.")]


def test_each_run_imports_the_package_from_disk(monkeypatch):
    # the real modules come back when the test ends, so later tests keep their imports
    for name in _package_modules():
        monkeypatch.setitem(sys.modules, name, sys.modules[name])
    stale = types.ModuleType("ercot_bess.stale_example")
    monkeypatch.setitem(sys.modules, stale.__name__, stale)
    launched = {}

    def record_launch(path: str, run_name: str) -> None:
        launched.update(path=path, run_name=run_name, left=_package_modules())

    monkeypatch.setattr(runpy, "run_path", record_launch)
    code = compile(_ENTRY.read_text(), str(_ENTRY), "exec")
    exec(code, {"__file__": str(_ENTRY), "__name__": "__main__"})

    assert launched == {
        "path": str(_REPO_ROOT / "src" / "ercot_bess" / "dashboard" / "app.py"),
        "run_name": "__main__",
        "left": [],
    }
