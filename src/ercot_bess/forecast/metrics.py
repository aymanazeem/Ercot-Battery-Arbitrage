"""Error metrics for the day ahead forecasts, MAE and sMAPE per hour then pooled, and how well
each forecast finds the hours a battery trades in.

Errors are measured for each hour of the day first, then pooled. A model that is weak at the
evening peak but accurate off peak then shows that weakness, instead of hiding it in a single
daily average. Every cell also carries its error relative to the naive week baseline, which
shows whether a model beats the baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.schema import DELIVERY_DATE, HOUR_OF_DAY, REGIME, SETTLEMENT_POINT
from .schema import (
    ALL_HOURS,
    CHEAPEST_FOUND,
    DEAREST_FOUND,
    MAE,
    MODEL,
    N_OBS,
    NAIVE_MODEL,
    PREDICTED,
    REALISED,
    REL_MAE,
    SMAPE,
    enforce_metrics_schema,
)

# the floor keeps sMAPE finite when a prediction and a realised price are both zero
_SMAPE_EPSILON = 1e-9

# the columns that identify a metrics cell once the hour is fixed
_CELL = [MODEL, SETTLEMENT_POINT, REGIME]

# temporary column holding the naive baseline error while the relative error is formed
_NAIVE_MAE = "_naive_mae"


def mae(predicted: np.ndarray, realised: np.ndarray) -> float:
    """Mean absolute error in dollars per MWh."""
    return float(np.mean(np.abs(predicted - realised)))


def smape(predicted: np.ndarray, realised: np.ndarray) -> float:
    """Symmetric mean absolute percentage error as a percent bounded by two hundred."""
    denominator = np.maximum(np.abs(predicted) + np.abs(realised), _SMAPE_EPSILON)
    return float(100.0 * np.mean(2.0 * np.abs(predicted - realised) / denominator))


def _aggregate(forecasts: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One metrics row per group formed by the given key columns."""
    records = []
    for values, group in forecasts.groupby(keys, sort=True):
        predicted = group[PREDICTED].to_numpy(dtype=float)
        realised = group[REALISED].to_numpy(dtype=float)
        record = dict(zip(keys, values))
        record[N_OBS] = len(group)
        record[MAE] = mae(predicted, realised)
        record[SMAPE] = smape(predicted, realised)
        records.append(record)
    return pd.DataFrame.from_records(records)


def _add_rel_mae(metrics: pd.DataFrame) -> pd.DataFrame:
    """Attach each cell error divided by the naive week error in the matching cell.

    The naive rows join to themselves and so land on exactly one, the bar every other model
    must beat. A perfect baseline gives a zero divisor, in which case the ratio is left
    undefined rather than infinite.
    """
    naive = metrics[metrics[MODEL] == NAIVE_MODEL]
    reference = naive[[SETTLEMENT_POINT, REGIME, HOUR_OF_DAY, MAE]].rename(
        columns={MAE: _NAIVE_MAE}
    )
    merged = metrics.merge(reference, on=[SETTLEMENT_POINT, REGIME, HOUR_OF_DAY], how="left")
    naive_mae = merged[_NAIVE_MAE].to_numpy(dtype=float)
    model_mae = merged[MAE].to_numpy(dtype=float)
    # divide only where the baseline error is positive, leaving a zero divisor undefined
    merged[REL_MAE] = np.divide(
        model_mae, naive_mae, out=np.full_like(model_mae, np.nan), where=naive_mae > 0.0
    )
    return merged.drop(columns=_NAIVE_MAE)


def build_metrics(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Per hour and pooled error metrics for every model in the forecasts frame.

    The pooled rows carry an hour of minus one so a single number per model is available
    alongside the per hour detail.
    """
    per_hour = _aggregate(forecasts, [*_CELL, HOUR_OF_DAY])
    pooled = _aggregate(forecasts, _CELL)
    pooled[HOUR_OF_DAY] = ALL_HOURS
    combined = pd.concat([per_hour, pooled], ignore_index=True)
    combined = _add_rel_mae(combined)
    return enforce_metrics_schema(combined)


def _picked(group: pd.DataFrame, column: str, dearest: bool, hours: int) -> pd.Series:
    """Whether each hour is among its day's dearest, or cheapest, few by the given column.

    The rows arrive sorted by hour, so a tie goes to the earlier hour on every run.
    """
    ranks = group.groupby(DELIVERY_DATE)[column].rank(method="first", ascending=not dearest)
    return ranks <= hours


def hour_picking(forecasts: pd.DataFrame, hours: int) -> pd.DataFrame:
    """How well each model finds the hours a battery trades in, per model and settlement point.

    A battery's profit depends on which hours it sells and buys in more than on the size of the
    average miss. With hours set to the battery's duration, the dearest hours found is the share
    of each day's highest real prices, that many of them, which the forecast also ranked among
    its highest, and the cheapest hours found is the same for the lowest.
    """
    ordered = forecasts.sort_values(
        [MODEL, SETTLEMENT_POINT, DELIVERY_DATE, HOUR_OF_DAY], kind="stable"
    )
    records = []
    for (model, point), group in ordered.groupby([MODEL, SETTLEMENT_POINT], sort=True):
        record = {MODEL: model, SETTLEMENT_POINT: point}
        for column, dearest in ((DEAREST_FOUND, True), (CHEAPEST_FOUND, False)):
            real = _picked(group, REALISED, dearest, hours)
            found = real & _picked(group, PREDICTED, dearest, hours)
            record[column] = float(found.sum() / real.sum())
        records.append(record)
    return pd.DataFrame.from_records(records)
