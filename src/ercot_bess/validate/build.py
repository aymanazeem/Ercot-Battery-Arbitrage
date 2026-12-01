"""Turn the raw partitions into the clean processed tables.

The builders are functions that take a raw frame and config and return a clean frame.
Reading raw partitions and writing processed tables happen in the helper functions and in
run_build.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import Config, Regime
from ..ingest.raw_store import local_day_bounds
from .clean import (
    assign_regime,
    bid_deadline_utc,
    latest_by_deadline,
    sort_and_dedup,
    spacing_gaps,
    to_utc,
)
from .schema import (
    DA_DEMAND_FORECAST,
    DA_PRICES_SCHEMA,
    INTERVAL,
    LOAD_SCHEMA,
    NAME_TO_SCHEMA,
    PRICE,
    PUBLISH,
    REGIME,
    RT_PRICES_SCHEMA,
    SETTLEMENT_POINT,
    TEMP,
    WEATHER_SCHEMA,
    enforce_schema,
)

HOURLY = pd.Timedelta(1, "h")
QUARTER_HOURLY = pd.Timedelta(15, "min")

# the interval spacing of each processed table, used to check it covers the data window
_SPACING = {"da_prices": HOURLY, "rt_prices": QUARTER_HOURLY, "load": HOURLY, "weather": HOURLY}

# the hosted column names the clean tables are built from
_HOSTED_INTERVAL = "interval_start_utc"
_HOSTED_LOCATION = "location"
_HOSTED_PRICE = "spp"
_HOSTED_PUBLISH = "publish_time_utc"
# the hosted load forecast column for the whole system
_DEMAND_FORECAST_COLUMN = "system_total"

# ERCOT's eight weather zones, the hosted temperature columns that are averaged
_WEATHER_ZONES = [
    "coast",
    "east",
    "far_west",
    "north",
    "north_central",
    "south_central",
    "southern",
    "west",
]


def _build_prices(raw: pd.DataFrame, cfg: Config, schema: dict[str, str]) -> pd.DataFrame:
    market = cfg.market
    frame = pd.DataFrame(
        {
            INTERVAL: to_utc(raw[_HOSTED_INTERVAL]),
            SETTLEMENT_POINT: raw[_HOSTED_LOCATION].astype("string"),
            PRICE: pd.to_numeric(raw[_HOSTED_PRICE], errors="coerce"),
        }
    )
    # keep only the configured hub, so a raw layer that cached other locations does not
    # carry them into the processed tables the rest of the pipeline reads
    frame = frame[frame[SETTLEMENT_POINT] == market.market.primary_settlement_point]
    frame = sort_and_dedup(frame, [INTERVAL, SETTLEMENT_POINT])
    frame[REGIME] = assign_regime(frame[INTERVAL], market.regimes, market.market.timezone_display)
    return enforce_schema(frame, schema)


def build_da_prices(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Clean day ahead hourly settlement point prices tagged by regime."""
    return _build_prices(raw, cfg, DA_PRICES_SCHEMA)


def build_rt_prices(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Clean real time fifteen minute settlement point prices tagged by regime."""
    return _build_prices(raw, cfg, RT_PRICES_SCHEMA)


def _publish_times(raw: pd.DataFrame) -> pd.Series:
    """The raw publish time column, or all missing when a source carries none."""
    if _HOSTED_PUBLISH in raw.columns:
        return to_utc(raw[_HOSTED_PUBLISH])
    return pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")


def _known_by_deadline(frame: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    market = cfg.market.market
    return latest_by_deadline(
        frame, INTERVAL, PUBLISH, market.timezone_display, market.day_ahead_bid_deadline
    )


def build_load(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Clean hourly ERCOT system load forecast as it stood at the day-ahead bid deadline.

    ERCOT republishes its seven-day load forecast every hour. For each delivery hour this keeps
    the latest version published by the bid deadline on the day before, so the model sees only
    what a bidder could have seen. The table carries the forecast alone, since the model uses no
    realised load and a realised load series would be future data if it leaked in.
    """
    frame = pd.DataFrame(
        {
            INTERVAL: to_utc(raw[_HOSTED_INTERVAL]),
            PUBLISH: _publish_times(raw),
            DA_DEMAND_FORECAST: pd.to_numeric(raw[_DEMAND_FORECAST_COLUMN], errors="coerce"),
        }
    )
    return enforce_schema(_known_by_deadline(frame, cfg), LOAD_SCHEMA)


def _fahrenheit_to_celsius(temp_f: pd.Series) -> pd.Series:
    return (temp_f - 32.0) * 5.0 / 9.0


def build_weather(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Clean hourly ERCOT wide temperature forecast as it stood at the day-ahead bid deadline.

    ERCOT publishes weather zone temperature in fahrenheit, so it is converted to celsius.
    The zones are combined with an equal weight mean since no zone weights are configured.
    Each daily file forecasts the hours around it, so every interval appears in many files.
    Only files published by the bid deadline on the day before delivery are kept, and the most
    recent of those is used, so a later revision or the realised weather cannot leak backwards.
    """
    zones = raw[_WEATHER_ZONES].apply(pd.to_numeric, errors="coerce")
    frame = pd.DataFrame(
        {
            INTERVAL: to_utc(raw[_HOSTED_INTERVAL]),
            PUBLISH: _publish_times(raw),
            TEMP: _fahrenheit_to_celsius(zones.mean(axis=1)),
        }
    )
    return enforce_schema(_known_by_deadline(frame, cfg), WEATHER_SCHEMA)


def in_window(frame: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Keep the rows whose local delivery day falls inside the data window."""
    window = cfg.data.window
    day = frame[INTERVAL].dt.tz_convert(cfg.market.market.timezone_display).dt.date
    inside = (day >= window.data_start) & (day <= window.data_end)
    return frame[inside].reset_index(drop=True)


def check_coverage(frame: pd.DataFrame, name: str, cfg: Config) -> None:
    """Raise unless the table holds every interval of the data window, with no gaps.

    This stops a partial download from replacing a complete table.
    """
    window = cfg.data.window
    tz = cfg.market.market.timezone_display
    spacing = _SPACING[name]
    first, after_last = local_day_bounds(window.data_start, window.data_end, tz)
    expected = (first, after_last - spacing)
    found = (frame[INTERVAL].min(), frame[INTERVAL].max()) if len(frame) else (None, None)
    groups = frame.groupby(SETTLEMENT_POINT) if SETTLEMENT_POINT in frame.columns else [(name, frame)]
    gaps = sum(spacing_gaps(group[INTERVAL], spacing) for _, group in groups)
    if found != expected or gaps:
        raise ValueError(
            f"{name} runs from {found[0]} to {found[1]} with {gaps} gaps, but the data window "
            f"{window.data_start} to {window.data_end} needs {expected[0]} to {expected[1]} "
            "with none. "
            "Ingest the missing days before building; if their raw partitions already exist "
            "but are short, download them again with make ingest "
            'ARGS="--force --start <first day> --end <last day>".'
        )


def read_raw(raw_root: Path, dataset: str) -> pd.DataFrame:
    """Read every dated partition for one raw dataset into a single frame."""
    partitions = sorted((Path(raw_root) / dataset).glob("date=*/data.parquet"))
    if not partitions:
        raise FileNotFoundError(f"no raw partitions found for {dataset} under {raw_root}")
    frames = [pd.read_parquet(path) for path in partitions]
    return pd.concat(frames, ignore_index=True)


def write_processed(frame: pd.DataFrame, processed_root: Path, name: str) -> Path:
    """Write one clean table as a single parquet file and return its path."""
    path = Path(processed_root) / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def read_processed(processed_root: Path, name: str) -> pd.DataFrame:
    """Read one clean table and re-apply its schema so dtypes survive the parquet round trip."""
    path = Path(processed_root) / f"{name}.parquet"
    frame = pd.read_parquet(path)
    return enforce_schema(frame, NAME_TO_SCHEMA[name])


def _regime_map(cfg: Config) -> dict[str, Regime]:
    return {regime.name: regime for regime in cfg.market.regimes}


def _price_gaps(frame: pd.DataFrame, spacing: pd.Timedelta) -> int:
    total = 0
    for _, group in frame.groupby(SETTLEMENT_POINT):
        total += spacing_gaps(group[INTERVAL], spacing)
    return total


def _price_stats(
    frame: pd.DataFrame, spacing: pd.Timedelta, cap_attr: str, regimes: dict[str, Regime]
) -> dict:
    stats = {
        "rows": int(len(frame)),
        "gaps": _price_gaps(frame, spacing),
        "negative_share": float((frame[PRICE] < 0).mean()) if len(frame) else 0.0,
        "by_regime": {},
    }
    for name, group in frame.groupby(REGIME):
        cap = getattr(regimes[name], cap_attr)
        stats["by_regime"][str(name)] = {
            "rows": int(len(group)),
            "min_price": float(group[PRICE].min()),
            "max_price": float(group[PRICE].max()),
            "above_cap": int((group[PRICE] > cap).sum()),
        }
    return stats


def _forecast_stats(frame: pd.DataFrame, column: str, cfg: Config) -> dict:
    """Counts, gaps and range, plus how long before the bid deadline the forecasts were published."""
    market = cfg.market.market
    deadline = bid_deadline_utc(
        frame[INTERVAL], market.timezone_display, market.day_ahead_bid_deadline
    )
    hours_early = (deadline - frame[PUBLISH]).dt.total_seconds() / 3600.0
    return {
        "rows": int(len(frame)),
        "gaps": spacing_gaps(frame[INTERVAL], HOURLY),
        "min": float(frame[column].min()),
        "max": float(frame[column].max()),
        "hours_published_before_deadline": {
            "min": float(hours_early.min()),
            "max": float(hours_early.max()),
        },
    }


def quality_report(tables: dict[str, pd.DataFrame], cfg: Config) -> dict:
    """Summarise counts, gaps, negative price share, range by regime, and forecast timing."""
    regimes = _regime_map(cfg)
    return {
        "da_prices": _price_stats(
            tables["da_prices"], HOURLY, "offer_cap_da_usd_per_mwh", regimes
        ),
        "rt_prices": _price_stats(
            tables["rt_prices"], QUARTER_HOURLY, "offer_cap_rt_usd_per_mwh", regimes
        ),
        "load": _forecast_stats(tables["load"], DA_DEMAND_FORECAST, cfg),
        "weather": _forecast_stats(tables["weather"], TEMP, cfg),
    }


def write_report(report: dict, results_root: Path) -> Path:
    """Write the data quality report as json and return its path."""
    path = Path(results_root) / "data_quality.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return path


def run_build(cfg: Config, repo_root: Path, *, write: bool = True) -> dict[str, pd.DataFrame]:
    """Build the four clean tables for the data window and optionally write them with a report.

    Every table must cover the whole window before anything is written, so a partial download
    can never replace a complete table.
    """
    from ..ingest.ercot import DATASET_DA, DATASET_DEMAND, DATASET_RT
    from ..ingest.weather import DATASET as WEATHER_DATASET

    raw_root = repo_root / cfg.data.paths.raw
    processed_root = repo_root / cfg.data.paths.processed
    results_root = repo_root / cfg.data.paths.results

    built = {
        "da_prices": build_da_prices(read_raw(raw_root, DATASET_DA), cfg),
        "rt_prices": build_rt_prices(read_raw(raw_root, DATASET_RT), cfg),
        "load": build_load(read_raw(raw_root, DATASET_DEMAND), cfg),
        "weather": build_weather(read_raw(raw_root, WEATHER_DATASET), cfg),
    }
    tables = {name: in_window(frame, cfg) for name, frame in built.items()}
    for name, frame in tables.items():
        check_coverage(frame, name, cfg)
    # building the report also validates interval spacing so it runs even without a write
    report = quality_report(tables, cfg)
    if write:
        for name, frame in tables.items():
            write_processed(frame, processed_root, name)
        write_report(report, results_root)
    return tables
