"""Integration test for the README charts, drawn from small seeded tables with no network."""

import numpy as np
import pandas as pd
import pytest

from ercot_bess.backtest.aggregate import CUMULATIVE_SHARE, DAY_SHARE, N_DAYS, USD_PER_KW_YEAR
from ercot_bess.backtest.build import (
    ANNUALISED_NAME,
    BY_MODEL_NAME,
    CONCENTRATION_NAME,
    write_backtest,
    write_summary,
)
from ercot_bess.backtest.schema import (
    CAPTURE_RATE,
    EQUIV_FULL_CYCLES,
    PROFIT,
    SCENARIO,
    SCENARIO_CEILING,
    SCENARIO_FORECAST_DRIVEN,
    enforce_backtest_schema,
)
from ercot_bess.config import load_config
from ercot_bess.dashboard.charts import write_charts
from ercot_bess.features.schema import DELIVERY_DATE, HOUR_OF_DAY
from ercot_bess.forecast.build import write_forecasts, write_metrics
from ercot_bess.forecast.schema import (
    ALL_HOURS,
    CHEAPEST_FOUND,
    DEAREST_FOUND,
    FOLD_INDEX,
    MAE,
    MODEL,
    MODEL_LEAR,
    MODEL_LIGHTGBM,
    N_OBS,
    PREDICTED,
    REALISED,
    REL_MAE,
    SMAPE,
    enforce_forecasts_schema,
    enforce_metrics_schema,
)
from ercot_bess.validate.build import write_processed
from ercot_bess.validate.schema import (
    DA_PRICES_SCHEMA,
    INTERVAL,
    PRICE,
    REGIME,
    SETTLEMENT_POINT,
    enforce_schema,
)

pytestmark = pytest.mark.dashboard

_POINT = "HB_HUBAVG"
_REGIME = "swcap5000"
_TZ = "America/Chicago"
_DAY = pd.Timestamp("2024-06-02")


def _hours(day: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(day.tz_localize(_TZ), periods=24, freq="h").tz_convert("UTC")


def _shape() -> np.ndarray:
    return 30.0 + 20.0 * np.sin(2 * np.pi * (np.arange(24) - 9) / 24)


def _seed(root) -> None:
    cfg = load_config()
    processed = root / cfg.data.paths.processed
    results = root / cfg.data.paths.results
    days = [pd.Timestamp("2024-06-01"), _DAY, pd.Timestamp("2024-06-03")]

    prices = pd.DataFrame(
        {
            INTERVAL: np.concatenate([_hours(day) for day in days]),
            SETTLEMENT_POINT: _POINT,
            PRICE: np.tile(_shape(), len(days)),
            REGIME: _REGIME,
        }
    )
    write_processed(enforce_schema(prices, DA_PRICES_SCHEMA), processed, "da_prices")

    forecast_rows = []
    for model, noise in ((MODEL_LIGHTGBM, 3.0), (MODEL_LEAR, 1.0)):
        for day in days:
            forecast_rows.append(
                pd.DataFrame(
                    {
                        DELIVERY_DATE: day,
                        HOUR_OF_DAY: range(24),
                        INTERVAL: _hours(day),
                        SETTLEMENT_POINT: _POINT,
                        REGIME: _REGIME,
                        MODEL: model,
                        PREDICTED: _shape() + noise,
                        REALISED: _shape(),
                        FOLD_INDEX: 0,
                    }
                )
            )
    write_forecasts(enforce_forecasts_schema(pd.concat(forecast_rows, ignore_index=True)), results)

    metric_rows = [
        {MODEL: model, SETTLEMENT_POINT: _POINT, REGIME: _REGIME, HOUR_OF_DAY: hour,
         N_OBS: 3, MAE: error, SMAPE: 10.0, REL_MAE: 1.0}
        for model, error in ((MODEL_LIGHTGBM, 3.0), (MODEL_LEAR, 1.0))
        for hour in [*range(24), ALL_HOURS]
    ]
    write_metrics(enforce_metrics_schema(pd.DataFrame(metric_rows)), results)

    backtest = pd.DataFrame(
        {
            DELIVERY_DATE: np.repeat(days, 2),
            SCENARIO: [SCENARIO_CEILING, SCENARIO_FORECAST_DRIVEN] * len(days),
            SETTLEMENT_POINT: _POINT,
            PROFIT: [60.0, 50.0, 40.0, 30.0, 20.0, 15.0],
            EQUIV_FULL_CYCLES: 1.0,
            CAPTURE_RATE: [np.nan, 0.83, np.nan, 0.75, np.nan, 0.75],
        }
    )
    write_backtest(enforce_backtest_schema(backtest), results)

    write_summary(
        pd.DataFrame(
            {
                SETTLEMENT_POINT: _POINT,
                MODEL: [MODEL_LEAR, MODEL_LIGHTGBM],
                N_DAYS: 3,
                USD_PER_KW_YEAR: [28.0, 25.0],
                CAPTURE_RATE: [0.93, 0.83],
                DEAREST_FOUND: [0.8, 0.6],
                CHEAPEST_FOUND: [0.6, 0.5],
            }
        ),
        results,
        BY_MODEL_NAME,
    )
    write_summary(
        pd.DataFrame(
            {
                SETTLEMENT_POINT: _POINT,
                SCENARIO: [SCENARIO_CEILING, SCENARIO_FORECAST_DRIVEN],
                N_DAYS: 3,
                USD_PER_KW_YEAR: [30.0, 25.0],
            }
        ),
        results,
        ANNUALISED_NAME,
    )
    write_summary(
        pd.DataFrame(
            {
                SCENARIO: [SCENARIO_CEILING] * 3 + [SCENARIO_FORECAST_DRIVEN] * 3,
                SETTLEMENT_POINT: _POINT,
                DAY_SHARE: [1 / 3, 2 / 3, 1.0] * 2,
                CUMULATIVE_SHARE: [0.5, 0.83, 1.0, 0.53, 0.84, 1.0],
            }
        ),
        results,
        CONCENTRATION_NAME,
    )


def test_every_readme_chart_is_drawn_from_the_tables(tmp_path):
    _seed(tmp_path)
    out = tmp_path / "images"

    paths = write_charts(load_config(), tmp_path, out)

    names = {path.name for path in paths}
    assert names == {
        "prices.png",
        "forecast_errors.png",
        "earnings_by_model.png",
        "dispatch_day.png",
        "profit_concentration.png",
    }
    for path in paths:
        # a real PNG, not an empty file
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert path.stat().st_size > 5_000
