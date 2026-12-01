"""ERCOT settlement point prices and the system load forecast, from gridstatus.io.

Prices are stored as settlement point prices, not raw LMP components, because ERCOT does
not publish LMP components the way other markets do. The load forecast is ERCOT's seven-day
forecast, which ERCOT republishes every hour. Only the version that stood at the day-ahead bid
deadline is downloaded, because later versions were not known to a bidder.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from ..config import Config
from .gridstatus_io import GridStatusClient, latest_before_deadline
from .raw_store import cache_range, local_day_bounds

# the dated raw layer folders, kept stable so the rest of the pipeline reads the same paths
DATASET_DA = "ercot_spp_da"
DATASET_RT = "ercot_spp_rt"
DATASET_DEMAND = "ercot_load_forecast"

# the gridstatus.io dataset ids the folders above are filled from
_HOSTED_DA = "ercot_spp_day_ahead_hourly"
_HOSTED_RT = "ercot_spp_real_time_15_min"
# ERCOT's Seven-Day Load Forecast by Forecast Zone (NP3-560-CD), released every hour
_HOSTED_DEMAND = "ercot_load_forecast_by_forecast_zone"

_LOCATION = "location"


def settlement_points(cfg: Config) -> list[str]:
    """The settlement points to collect, the primary hub from market.yaml."""
    return [cfg.market.market.primary_settlement_point]


def cache_hosted(
    dataset: str,
    hosted: str,
    cfg: Config,
    start: date,
    end: date,
    raw_root: Path,
    client: GridStatusClient | None,
    *,
    force: bool,
    now_utc: pd.Timestamp | None,
    **query_options,
) -> pd.DataFrame:
    """Cache the local days start to end of one hosted dataset in the dated raw layer."""
    client = client or GridStatusClient.from_config(cfg)
    tz = cfg.market.market.timezone_display

    def fetch_range(range_start: date, range_end: date) -> pd.DataFrame:
        first, after_last = local_day_bounds(range_start, range_end, tz)
        return client.query(hosted, first, after_last, **query_options)

    return cache_range(
        dataset, start, end, fetch_range, raw_root, tz=tz, force=force, now_utc=now_utc
    )


def fetch_da_spp(
    cfg: Config,
    start: date,
    end: date,
    raw_root: Path,
    *,
    force: bool = False,
    client: GridStatusClient | None = None,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Cache day ahead hourly settlement point prices for the configured hubs."""
    return cache_hosted(
        DATASET_DA, _HOSTED_DA, cfg, start, end, raw_root, client,
        force=force, now_utc=now_utc,
        filter_column=_LOCATION, filter_values=settlement_points(cfg),
    )


def fetch_rt_spp(
    cfg: Config,
    start: date,
    end: date,
    raw_root: Path,
    *,
    force: bool = False,
    client: GridStatusClient | None = None,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Cache real time fifteen minute settlement point prices for the configured hubs."""
    return cache_hosted(
        DATASET_RT, _HOSTED_RT, cfg, start, end, raw_root, client,
        force=force, now_utc=now_utc,
        filter_column=_LOCATION, filter_values=settlement_points(cfg),
    )


def fetch_demand_forecast(
    cfg: Config,
    start: date,
    end: date,
    raw_root: Path,
    *,
    force: bool = False,
    client: GridStatusClient | None = None,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Cache ERCOT's hourly system load forecast as it stood at the day-ahead bid deadline."""
    deadline = cfg.market.market.day_ahead_bid_deadline
    return cache_hosted(
        DATASET_DEMAND, _HOSTED_DEMAND, cfg, start, end, raw_root, client,
        force=force, now_utc=now_utc,
        publish_time=latest_before_deadline(deadline),
    )
