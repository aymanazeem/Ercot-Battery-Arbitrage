"""Typed configuration loaded and validated from the YAML files under config."""

from __future__ import annotations

from datetime import date, time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

# config.py lives at src/ercot_bess, so the repo root is two parents up
_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"

_CONFIG_FILES = ("battery.yaml", "market.yaml", "data.yaml", "model.yaml")


class _Strict(BaseModel):
    # forbid unknown keys so a mistyped field raises at load time, not deep in a model
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class BatterySpec(_Strict):
    power_mw: float
    duration_h: float
    round_trip_efficiency: float
    initial_soc_frac: float
    cycles_per_day_cap: float | None


class CostSpec(_Strict):
    cycling_cost_per_mwh: float


class BatteryConfig(_Strict):
    battery: BatterySpec
    cost: CostSpec


class Regime(_Strict):
    name: str
    start: date | None
    end: date | None
    offer_cap_da_usd_per_mwh: float
    offer_cap_rt_usd_per_mwh: float


class MarketSpec(_Strict):
    timezone_display: str
    primary_settlement_point: str
    day_ahead_bid_deadline: time

    @model_validator(mode="after")
    def _deadline_clear_of_clock_changes(self) -> MarketSpec:
        # the clocks change at 02:00, so an earlier deadline would not exist or would repeat
        if self.day_ahead_bid_deadline.hour < 3:
            raise ValueError("the day-ahead bid deadline must be at 03:00 or later")
        return self


class MarketConfig(_Strict):
    market: MarketSpec
    regimes: list[Regime]


class Paths(_Strict):
    raw: str
    processed: str
    features: str
    results: str
    images: str


class Window(_Strict):
    data_start: date
    data_end: date
    backtest_start: date
    backtest_end: date

    @model_validator(mode="after")
    def _ordered(self) -> Window:
        if not self.data_start <= self.backtest_start <= self.backtest_end <= self.data_end:
            raise ValueError(
                f"the backtest window {self.backtest_start} to {self.backtest_end} must sit "
                f"inside the data window {self.data_start} to {self.data_end}, each start on or "
                "before its end"
            )
        return self

    def span(self, start: date | None = None, end: date | None = None) -> tuple[date, date]:
        """The days to download, the data window unless a caller narrows it."""
        return start or self.data_start, end or self.data_end


class ErcotSource(_Strict):
    provider: str
    api_key_env: str = "GRIDSTATUS_API_KEY"


class WeatherSource(_Strict):
    source: str


class Sources(_Strict):
    ercot: ErcotSource
    weather: WeatherSource


class DataConfig(_Strict):
    paths: Paths
    window: Window
    sources: Sources


class FeaturesSpec(_Strict):
    price_lag_days: list[int]
    calendar: list[str]
    exogenous: list[str]

    @model_validator(mode="after")
    def _prices_known_by_the_deadline(self) -> FeaturesSpec:
        # day-ahead prices for the day before delivery are posted two days before it, well
        # ahead of the bid deadline, but the delivery day's own prices come after it
        if any(lag < 1 for lag in self.price_lag_days):
            raise ValueError(
                f"price lags {self.price_lag_days} must each be at least 1 day, since the "
                "delivery day's own prices are published after the bid deadline"
            )
        return self


class CalibrationSpec(_Strict):
    window_days: int
    recalibrate_every_days: int
    min_train_days: int


class ForecastSpec(_Strict):
    horizon_hours: int


class ModelConfig(_Strict):
    features: FeaturesSpec
    calibration: CalibrationSpec
    forecast: ForecastSpec
    seed: int


class Config(_Strict):
    battery: BatteryConfig
    market: MarketConfig
    data: DataConfig
    model: ModelConfig


def _read_mapping(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing config file {path}")
    with path.open() as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"config file {path.name} did not parse to a mapping")
    return loaded


def load_config(config_dir: Path | str = _CONFIG_DIR) -> Config:
    """Load the four YAML config files into one validated typed object."""
    config_dir = Path(config_dir)
    battery, market, data, model = (
        _read_mapping(config_dir / name) for name in _CONFIG_FILES
    )
    return Config(
        battery=BatteryConfig(**battery),
        market=MarketConfig(**market),
        data=DataConfig(**data),
        model=ModelConfig(**model),
    )
