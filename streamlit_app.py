"""Repository root entry point for the Streamlit dashboard.

Streamlit Community Cloud runs the file at the repository root, but the app lives at
src/ercot_bess/dashboard/app.py and imports the ercot_bess package absolutely. This shim puts
src on the import path and then runs the app script fresh on every rerun, run_path with a main
run name, much as Streamlit runs a top level script. So the dashboard behaves the same locally
and when deployed, with no editable install needed on the host.
"""

from __future__ import annotations

import importlib
import runpy
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Community Cloud keeps one process across pushes, and Streamlit evicts modules only when an open
# session's watcher sees a change, but run_path reads app.py afresh, so a quiet push would run the
# new app on the old package. Drop the package when its source changes; dropping it on every run
# would break other sessions' imports in progress. The data caches key on function source and
# arguments, so they survive the reimport.
_stamp = sorted((str(path), path.stat().st_mtime_ns) for path in (_SRC / "ercot_bess").rglob("*.py"))
if getattr(sys.modules.get("ercot_bess"), "source_stamp", None) != _stamp:
    for _name in [name for name in list(sys.modules) if name.split(".")[0] == "ercot_bess"]:
        sys.modules.pop(_name, None)
    importlib.import_module("ercot_bess").source_stamp = _stamp

runpy.run_path(str(_SRC / "ercot_bess" / "dashboard" / "app.py"), run_name="__main__")
