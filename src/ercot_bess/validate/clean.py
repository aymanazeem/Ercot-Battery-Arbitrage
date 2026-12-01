"""Cleaning helpers shared by every table builder.

These take data and config and return data. No disk or network happens here.
"""

from __future__ import annotations

from datetime import time

import pandas as pd

from ..config import Regime


def to_utc(values: pd.Series) -> pd.Series:
    """Parse a timestamp column to timezone aware UTC whatever the source timezone was."""
    return pd.to_datetime(values, utc=True)


def sort_and_dedup(frame: pd.DataFrame, keys: list[str], *, keep: str = "first") -> pd.DataFrame:
    """Sort by the keys and drop rows that repeat a key, collapsing the daylight saving repeat."""
    ordered = frame.sort_values(keys, kind="stable")
    deduped = ordered.drop_duplicates(subset=keys, keep=keep)
    return deduped.reset_index(drop=True)


def assign_regime(interval_utc: pd.Series, regimes: list[Regime], display_tz: str) -> pd.Series:
    """Label each interval with its offer cap regime using the local calendar date.

    The regime dates in market.yaml are ERCOT local effective dates, so the comparison
    happens on the local date rather than the raw UTC date.
    """
    local_dates = interval_utc.dt.tz_convert(display_tz).dt.date
    labels = pd.Series(pd.NA, index=interval_utc.index, dtype="string")
    for regime in regimes:
        mask = pd.Series(True, index=interval_utc.index)
        if regime.start is not None:
            mask &= local_dates >= regime.start
        if regime.end is not None:
            mask &= local_dates <= regime.end
        labels = labels.mask(mask, regime.name)
    if labels.isna().any():
        raise ValueError("some intervals fall outside every configured regime")
    return labels


def bid_deadline_utc(interval_utc: pd.Series, display_tz: str, deadline: time) -> pd.Series:
    """The day-ahead bid deadline for each interval's delivery day, as a UTC instant.

    Bids for a delivery day close at the deadline on the local clock of the day before, so the
    instant moves with daylight saving.
    """
    delivery_day = interval_utc.dt.tz_convert(display_tz).dt.normalize().dt.tz_localize(None)
    # positional value and unit, since keyword Timedeltas warn under numpy 2.5
    offset = pd.Timedelta(deadline.hour * 3600 + deadline.minute * 60 + deadline.second, "s")
    local = delivery_day - pd.Timedelta(1, "D") + offset
    return local.dt.tz_localize(display_tz).dt.tz_convert("UTC")


def latest_by_deadline(
    frame: pd.DataFrame, interval: str, publish: str, display_tz: str, deadline: time
) -> pd.DataFrame:
    """For each interval keep the latest row published by its day-ahead bid deadline.

    A row with no publish time cannot be shown to have been known in time, so it is dropped.
    """
    cutoff = bid_deadline_utc(frame[interval], display_tz, deadline)
    known = frame[frame[publish].notna() & (frame[publish] <= cutoff)]
    known = known.sort_values([interval, publish], kind="stable")
    return known.drop_duplicates(subset=[interval], keep="last").reset_index(drop=True)


def spacing_gaps(interval_utc: pd.Series, expected: pd.Timedelta) -> int:
    """Count grid gaps and assert the series sits on the expected interval grid.

    A gap is a step larger than the expected spacing and is allowed since real data has
    missing intervals. A step smaller than the spacing or off the grid is an error.
    """
    if len(interval_utc) < 2:
        return 0
    diffs = interval_utc.sort_values().diff().dropna().dt.total_seconds()
    step = expected.total_seconds()
    if (diffs < step).any():
        raise ValueError("found an interval closer than the expected spacing")
    if (diffs % step != 0).any():
        raise ValueError("found an interval off the expected grid")
    return int((diffs > step).sum())
