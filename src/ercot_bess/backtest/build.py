"""Read the forecasts and prices, run the backtest, and write the results and summary tables.

The main work lives in engine and aggregate. Here the inputs are read from disk, the daily
backtest and its summaries are built, and the tables are written. Reading and writing are the
only side effects and they happen here, like the forecast module.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import BatteryConfig, Config
from ..forecast.build import read_forecasts as _read_forecasts_table
from ..forecast.metrics import hour_picking
from ..forecast.schema import MODEL, MODEL_LIGHTGBM
from ..validate.build import read_processed as _read_processed
from .aggregate import (
    N_DAYS,
    USD_PER_KW_YEAR,
    annual_summary,
    annualise_per_kw_year,
    concentration_curve,
    monthly_summary,
)
from .engine import run_backtest
from .schema import (
    CAPTURE_RATE,
    CEILING_MIN,
    EQUIV_FULL_CYCLES,
    PROFIT,
    SCENARIO,
    SCENARIO_CEILING,
    SCENARIO_FORECAST_DRIVEN,
    SETTLEMENT_POINT,
    enforce_backtest_schema,
)

BACKTEST_NAME = "backtest"
MONTHLY_NAME = "backtest_monthly"
ANNUAL_NAME = "backtest_annual"
ANNUALISED_NAME = "backtest_annualised_per_kw_year"
CONCENTRATION_NAME = "backtest_concentration"
SENSITIVITIES_NAME = "backtest_sensitivities"
BY_MODEL_NAME = "backtest_by_model"

DA_PRICES_NAME = "da_prices"

# columns of the sensitivity table, beside the settlement point, scenario, days and profit
DURATION_H = "duration_h"
CYCLES_PER_DAY_CAP = "cycles_per_day_cap"
CYCLES_PER_DAY = "cycles_per_day"

# the duration sweep, the two hour default flanked by one and four hours
_DURATIONS_H = (1.0, 2.0, 4.0)


def read_backtest_inputs(cfg: Config, repo_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the forecasts and the clean day ahead prices the backtest consumes."""
    results_root = repo_root / cfg.data.paths.results
    processed_root = repo_root / cfg.data.paths.processed
    forecasts = _read_forecasts_table(results_root)
    da_prices = _read_processed(processed_root, DA_PRICES_NAME)
    return forecasts, da_prices


def write_backtest(frame: pd.DataFrame, results_root: Path) -> Path:
    """Write the daily backtest table as a single parquet file and return its path."""
    path = Path(results_root) / f"{BACKTEST_NAME}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def read_backtest(results_root: Path) -> pd.DataFrame:
    """Read the backtest table and re-apply the schema after the parquet round trip."""
    path = Path(results_root) / f"{BACKTEST_NAME}.parquet"
    return enforce_backtest_schema(pd.read_parquet(path))


def write_summary(frame: pd.DataFrame, results_root: Path, name: str) -> Path:
    """Write one secondary summary table as parquet and return its path."""
    path = Path(results_root) / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def _concentration_both(backtest: pd.DataFrame) -> pd.DataFrame:
    """The profit concentration curve for both scenarios, each tagged by scenario."""
    frames = []
    for scenario in (SCENARIO_CEILING, SCENARIO_FORECAST_DRIVEN):
        curve = concentration_curve(backtest, scenario)
        curve.insert(0, SCENARIO, scenario)
        frames.append(curve)
    return pd.concat(frames, ignore_index=True)


def build_summaries(backtest: pd.DataFrame, battery: BatteryConfig) -> dict[str, pd.DataFrame]:
    """Monthly and annual totals, per kW annualisation, and the concentration curve."""
    annualised = pd.concat(
        [
            annualise_per_kw_year(backtest, battery, SCENARIO_CEILING),
            annualise_per_kw_year(backtest, battery, SCENARIO_FORECAST_DRIVEN),
        ],
        ignore_index=True,
    )
    return {
        MONTHLY_NAME: monthly_summary(backtest),
        ANNUAL_NAME: annual_summary(backtest),
        ANNUALISED_NAME: annualised,
        CONCENTRATION_NAME: _concentration_both(backtest),
    }


def _battery_variant(
    battery: BatteryConfig, duration_h: float, cycles_per_day_cap: float | None
) -> BatteryConfig:
    spec = battery.battery.model_copy(
        update={"duration_h": duration_h, "cycles_per_day_cap": cycles_per_day_cap}
    )
    return battery.model_copy(update={"battery": spec})


def sensitivity_summary(
    forecasts: pd.DataFrame,
    da_prices: pd.DataFrame,
    cfg: Config,
    model: str = MODEL_LIGHTGBM,
) -> pd.DataFrame:
    """Annualised profit across the duration sweep, with the configured cycle limit and without.

    This is the parameter sensitivity sweep, so the value of duration and the cost of the cycle
    limit are both visible in one table. A battery with no limit has a missing cap.
    """
    caps = list(dict.fromkeys([cfg.battery.battery.cycles_per_day_cap, None]))
    records = []
    for duration_h in _DURATIONS_H:
        for cap in caps:
            variant = _battery_variant(cfg.battery, duration_h, cap)
            variant_cfg = cfg.model_copy(update={"battery": variant})
            result = run_backtest(forecasts, da_prices, variant_cfg, model)
            cycles = result.groupby([SETTLEMENT_POINT, SCENARIO])[EQUIV_FULL_CYCLES].mean()
            for scenario in (SCENARIO_CEILING, SCENARIO_FORECAST_DRIVEN):
                per_kw = annualise_per_kw_year(result, variant, scenario)
                for _, row in per_kw.iterrows():
                    records.append(
                        {
                            SETTLEMENT_POINT: row[SETTLEMENT_POINT],
                            DURATION_H: duration_h,
                            CYCLES_PER_DAY_CAP: float("nan") if cap is None else cap,
                            SCENARIO: scenario,
                            N_DAYS: int(row[N_DAYS]),
                            USD_PER_KW_YEAR: float(row[USD_PER_KW_YEAR]),
                            CYCLES_PER_DAY: float(cycles[(row[SETTLEMENT_POINT], scenario)]),
                        }
                    )
    return pd.DataFrame.from_records(records)


def picked_hours(battery: BatteryConfig) -> int:
    """The battery's duration in whole hours, at least one: roughly how many hours a day one
    full cycle buys in and how many it sells in."""
    return max(1, round(battery.battery.duration_h))


def by_model_summary(
    forecasts: pd.DataFrame, da_prices: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    """The configured battery driven by each forecast model in turn, per kW year and capture.

    The headline operator uses one fixed model, not the backtest's best. This table shows what every
    model would have earned with the same battery, so a more accurate forecast can be seen to
    earn more, or not, without picking the headline model by its backtest result. Each row also
    carries how often the model found the day's dearest and cheapest hours, as many as the
    battery's duration, since profit turns on choosing those hours rather than on the average miss.
    """
    records = []
    for model in sorted(forecasts[MODEL].unique()):
        result = run_backtest(forecasts, da_prices, cfg, model)
        totals = result.groupby([SETTLEMENT_POINT, SCENARIO])[PROFIT].sum()
        per_kw = annualise_per_kw_year(result, cfg.battery, SCENARIO_FORECAST_DRIVEN)
        for _, row in per_kw.iterrows():
            point = row[SETTLEMENT_POINT]
            ceiling = totals[(point, SCENARIO_CEILING)]
            records.append(
                {
                    SETTLEMENT_POINT: point,
                    MODEL: model,
                    N_DAYS: int(row[N_DAYS]),
                    USD_PER_KW_YEAR: float(row[USD_PER_KW_YEAR]),
                    CAPTURE_RATE: totals[(point, SCENARIO_FORECAST_DRIVEN)] / ceiling
                    if ceiling > CEILING_MIN
                    else float("nan"),
                }
            )
    earnings = pd.DataFrame.from_records(records)
    picking = hour_picking(forecasts, hours=picked_hours(cfg.battery))
    return earnings.merge(picking, on=[SETTLEMENT_POINT, MODEL], how="left", validate="one_to_one")


def run_backtest_to_disk(
    cfg: Config,
    repo_root: Path,
    *,
    model: str = MODEL_LIGHTGBM,
    write: bool = True,
    sensitivities: bool = True,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame | None]:
    """Read the inputs, run the daily backtest and its summaries, and optionally write them.

    With sensitivities on, the duration and cycle limit sweep and the by model comparison are
    built and written too.
    """
    forecasts, da_prices = read_backtest_inputs(cfg, repo_root)
    backtest = run_backtest(forecasts, da_prices, cfg, model)
    summaries = build_summaries(backtest, cfg.battery)
    sens = sensitivity_summary(forecasts, da_prices, cfg, model) if sensitivities else None
    by_model = by_model_summary(forecasts, da_prices, cfg) if sensitivities else None
    if write:
        results_root = repo_root / cfg.data.paths.results
        write_backtest(backtest, results_root)
        for name, frame in summaries.items():
            write_summary(frame, results_root, name)
        if sens is not None:
            write_summary(sens, results_root, SENSITIVITIES_NAME)
            write_summary(by_model, results_root, BY_MODEL_NAME)
    return backtest, summaries, sens
