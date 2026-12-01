"""Tests for the config loader and the project scaffold."""

import tomllib
from datetime import date, time
from pathlib import Path

import pytest
from pydantic import ValidationError

from ercot_bess.config import load_config

pytestmark = pytest.mark.config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_FILES = ("battery.yaml", "market.yaml", "data.yaml", "model.yaml")
_MODULES = (
    "config",
    "ingest",
    "validate",
    "features",
    "forecast",
    "optimise",
    "backtest",
    "api",
    "dashboard",
)


def test_load_config_returns_populated_typed_objects():
    cfg = load_config()

    assert cfg.battery.battery.power_mw == 1.0
    assert cfg.battery.battery.round_trip_efficiency == 0.85
    # the headline battery runs at most one full cycle a day, as most warranties allow
    assert cfg.battery.battery.cycles_per_day_cap == 1.0
    assert cfg.battery.cost.cycling_cost_per_mwh == 0.0

    assert cfg.market.market.primary_settlement_point == "HB_HUBAVG"
    assert cfg.market.market.day_ahead_bid_deadline == time(10, 0)
    assert {r.name for r in cfg.market.regimes} == {"pre2022", "swcap5000", "rtcb"}

    window = cfg.data.window
    assert window.data_start <= window.backtest_start <= window.backtest_end <= window.data_end
    assert window.backtest_start.year == 2025

    assert cfg.model.features.price_lag_days == [1, 2, 3, 7]
    assert isinstance(cfg.model.seed, int)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("data_start: 2024-01-01", "data_start: 2025-02-01"),
        ("data_end: 2025-11-30", "data_end: 2025-06-30"),
        ("backtest_end: 2025-11-30", "backtest_end: 2024-12-31"),
    ],
    ids=["data starts after the backtest", "data ends before the backtest", "backtest ends first"],
)
def test_a_misordered_window_is_rejected(tmp_path, old, new):
    for name in _CONFIG_FILES:
        (tmp_path / name).write_text((_REPO_ROOT / "config" / name).read_text())

    data = tmp_path / "data.yaml"
    data.write_text(data.read_text().replace(old, new))

    with pytest.raises(ValidationError, match="must sit inside the data window"):
        load_config(tmp_path)


def test_a_bid_deadline_inside_the_clock_change_hours_is_rejected(tmp_path):
    for name in _CONFIG_FILES:
        (tmp_path / name).write_text((_REPO_ROOT / "config" / name).read_text())

    market = tmp_path / "market.yaml"
    market.write_text(market.read_text().replace('"10:00:00"', '"01:30:00"'))

    with pytest.raises(ValidationError, match="03:00 or later"):
        load_config(tmp_path)


def test_a_same_day_price_lag_is_rejected(tmp_path):
    for name in _CONFIG_FILES:
        (tmp_path / name).write_text((_REPO_ROOT / "config" / name).read_text())

    model = tmp_path / "model.yaml"
    model.write_text(model.read_text().replace("price_lag_days: [1, 2, 3, 7]", "price_lag_days: [0, 1]"))

    with pytest.raises(ValidationError, match="at least 1 day"):
        load_config(tmp_path)


def test_window_span_defaults_to_the_data_window_and_takes_narrower_days():
    window = load_config().data.window
    # an open span is the whole configured window, so a refresh never pulls a stray recent day
    assert window.span() == (window.data_start, window.data_end)
    narrowed = (date(2024, 6, 1), date(2024, 6, 24))
    assert window.span(*narrowed) == narrowed


def test_corrupting_a_key_raises_a_validation_error(tmp_path):
    for name in _CONFIG_FILES:
        (tmp_path / name).write_text((_REPO_ROOT / "config" / name).read_text())

    battery = tmp_path / "battery.yaml"
    battery.write_text(battery.read_text().replace("power_mw", "power_megawatts"))

    with pytest.raises(ValidationError):
        load_config(tmp_path)


def test_a_bad_value_type_raises_a_validation_error(tmp_path):
    for name in _CONFIG_FILES:
        (tmp_path / name).write_text((_REPO_ROOT / "config" / name).read_text())

    battery = tmp_path / "battery.yaml"
    battery.write_text(battery.read_text().replace("power_mw: 1.0", "power_mw: not_a_number"))

    with pytest.raises(ValidationError):
        load_config(tmp_path)


def test_every_declared_make_target_exists():
    makefile = (_REPO_ROOT / "Makefile").read_text()
    targets = {
        line.split(":", 1)[0]
        for line in makefile.splitlines()
        if line and not line[0].isspace() and ":" in line
    }
    required = {"setup", "test", "ingest", "build", "features", "forecast", "backtest", "serve"}
    required |= {f"test-{name}" for name in _MODULES}

    missing = required - targets
    assert not missing, f"missing make targets {sorted(missing)}"


def test_markers_are_registered():
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())
    declared = pyproject["tool"]["pytest"]["ini_options"]["markers"]
    registered = {entry.split(":", 1)[0] for entry in declared}
    required = set(_MODULES)

    missing = required - registered
    assert not missing, f"unregistered markers {sorted(missing)}"
