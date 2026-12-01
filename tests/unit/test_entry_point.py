"""Tests for streamlit_app.py, the repository root entry point Streamlit Community Cloud runs."""

import runpy
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.dashboard

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENTRY = _REPO_ROOT / "streamlit_app.py"


def _in_package(name: str) -> bool:
    return name.split(".")[0] == "ercot_bess"


@pytest.fixture
def isolated_package(monkeypatch):
    """Let a test replace the package's modules, then put the originals back for later tests."""
    saved = {name: module for name, module in sys.modules.items() if _in_package(name)}
    monkeypatch.setattr(sys, "path", [*sys.path])
    yield
    for name in [name for name in sys.modules if _in_package(name)]:
        del sys.modules[name]
    sys.modules.update(saved)


def _run_entry(monkeypatch, app) -> None:
    """Run the entry point with the app script swapped for a stand-in."""
    monkeypatch.setattr(runpy, "run_path", lambda path, run_name: app())
    exec(compile(_ENTRY.read_text(), str(_ENTRY), "exec"), {"__file__": str(_ENTRY)})


def test_a_package_imported_before_a_push_is_replaced_by_the_code_on_disk(
    isolated_package, monkeypatch
):
    # the process imported the package before a push added picked_hours to backtest.build
    for name in [name for name in sys.modules if _in_package(name)]:
        del sys.modules[name]
    sys.modules["ercot_bess"] = types.ModuleType("ercot_bess")
    sys.modules["ercot_bess.backtest.build"] = types.ModuleType("ercot_bess.backtest.build")
    found = {}

    def app() -> None:
        from ercot_bess.backtest.build import picked_hours

        found["picked_hours"] = picked_hours

    _run_entry(monkeypatch, app)

    assert callable(found["picked_hours"])


def test_an_unchanged_package_is_not_imported_again(isolated_package, monkeypatch):
    seen = []

    def app() -> None:
        import ercot_bess.backtest.build

        seen.append(ercot_bess.backtest.build)

    _run_entry(monkeypatch, app)
    _run_entry(monkeypatch, app)

    assert seen[0] is seen[1]
