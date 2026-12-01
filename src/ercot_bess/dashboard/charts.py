"""Static charts for the README, drawn from the same tables the dashboard reads.

Run python -m ercot_bess.dashboard.charts to write the PNG files to the images path in
config/data.yaml. Every number a chart shows comes from the processed and results tables, never
typed in by hand; the one-day schedule is re-solved by the optimiser, as on the dashboard.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ..backtest.aggregate import CUMULATIVE_SHARE, DAY_SHARE, USD_PER_KW_YEAR
from ..backtest.build import (
    ANNUALISED_NAME,
    BY_MODEL_NAME,
    CONCENTRATION_NAME,
    read_backtest,
)
from ..backtest.schema import (
    CAPTURE_RATE,
    SCENARIO,
    SCENARIO_CEILING,
    SCENARIO_FORECAST_DRIVEN,
    SETTLEMENT_POINT,
)
from ..config import BatteryConfig, Config, load_config
from ..features.schema import DELIVERY_DATE
from ..forecast.build import read_forecasts, read_metrics
from ..forecast.schema import (
    ALL_HOURS,
    HOUR_OF_DAY,
    MAE,
    MODEL,
    MODEL_LEAR,
    MODEL_LIGHTGBM,
    MODEL_NAIVE_WEEK,
    MODEL_SEASONAL_DOW,
    PREDICTED,
)
from ..validate.build import read_processed
from ..validate.schema import INTERVAL, PRICE
from . import views

# charts.py sits at src/ercot_bess/dashboard, so the repo root is three parents up
_REPO_ROOT = Path(__file__).resolve().parents[3]

# plain names for the models and scenarios, as the README uses them
_MODEL_LABELS = {
    MODEL_LEAR: "LEAR",
    MODEL_LIGHTGBM: "LightGBM",
    MODEL_NAIVE_WEEK: "Naive (same hour a week earlier)",
    MODEL_SEASONAL_DOW: "Average for the same weekday and hour",
}
_SCENARIO_LABELS = {
    SCENARIO_CEILING: "Perfect-foresight ceiling",
    SCENARIO_FORECAST_DRIVEN: f"Forecast-driven operator ({_MODEL_LABELS[MODEL_LIGHTGBM]})",
}
_CREDIT = "Data: ERCOT prices from Grid Status (gridstatus.io)"
_DPI = 150
_RED, _BLUE, _PALE_BLUE, _GREEN, _PURPLE = "#d62728", "#1f6feb", "#8fb8f5", "#2ca02c", "#9467bd"


def _subplots(width: float, height: float, rows: int = 1, **kwargs):
    """A figure with its axes, built without pyplot so no global plotting state is touched."""
    figure = Figure(figsize=(width, height))
    return figure, figure.subplots(rows, 1, **kwargs)


def _save(figure: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.text(0.99, 0.01, _CREDIT, ha="right", va="bottom", fontsize=7, color="grey")
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=_DPI)
    return path


def prices_chart(da_prices: pd.DataFrame, point: str, tz: str, path: Path) -> Path:
    """The daily average and daily highest day-ahead price across the data window."""
    rows = da_prices[da_prices[SETTLEMENT_POINT] == point]
    day = rows[INTERVAL].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    daily = rows.groupby(day)[PRICE].agg(["mean", "max"])
    figure, axis = _subplots(9, 3.6)
    axis.plot(daily.index, daily["max"], color=_RED, linewidth=0.8, label="Highest hour of the day")
    axis.plot(daily.index, daily["mean"], color=_BLUE, linewidth=1.2, label="Daily average")
    # even up to $100 and logarithmic above it, so ordinary days and spikes both show
    axis.set_yscale("symlog", linthresh=100)
    ticks = [0, 25, 50, 100, 250, 500, 1000, 2000]
    axis.set_yticks(ticks, [f"{tick:,}" for tick in ticks])
    axis.set_ylabel("Day-ahead price, $ per MWh")
    axis.set_title("ERCOT day-ahead hub average price (scale squeezed above $100)")
    axis.legend(loc="upper right", frameon=False)
    return _save(figure, path)


def forecast_error_chart(metrics: pd.DataFrame, point: str, period: str, path: Path) -> Path:
    """Each model's mean absolute error by hour of the day over the backtest."""
    rows = metrics[(metrics[SETTLEMENT_POINT] == point) & (metrics[HOUR_OF_DAY] != ALL_HOURS)]
    figure, axis = _subplots(9, 3.6)
    for model, group in rows.groupby(MODEL, sort=True):
        ordered = group.sort_values(HOUR_OF_DAY)
        axis.plot(ordered[HOUR_OF_DAY], ordered[MAE], marker="o", markersize=3,
                  label=_MODEL_LABELS.get(model, model))
    axis.set_xlabel("Hour of the day, Texas time")
    axis.set_ylabel("Mean absolute error, $ per MWh")
    axis.set_title(f"Day-ahead forecast error by hour, {period} (lower is better)")
    axis.set_xticks(range(0, 24, 3))
    axis.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def _battery_title(battery: BatteryConfig) -> str:
    spec = battery.battery
    cap = spec.cycles_per_day_cap
    limit = "no cycle limit" if cap is None else f"{cap:g} cycle{'' if cap == 1 else 's'} a day"
    return f"{spec.duration_h:g}-hour battery, {limit}"


def earnings_chart(
    by_model: pd.DataFrame,
    annualised: pd.DataFrame,
    point: str,
    battery: BatteryConfig,
    path: Path,
) -> Path:
    """What the battery earns with each forecast, against the perfect-foresight ceiling."""
    rows = views.earnings_by_model(by_model, point)
    ceiling = annualised[
        (annualised[SETTLEMENT_POINT] == point) & (annualised[SCENARIO] == SCENARIO_CEILING)
    ][USD_PER_KW_YEAR].iloc[0]
    labels = [
        _MODEL_LABELS.get(model, model) + (" (headline)" if model == MODEL_LIGHTGBM else "")
        for model in rows[MODEL]
    ]
    figure, axis = _subplots(9, 3.6)
    colours = [_BLUE if model == MODEL_LIGHTGBM else _PALE_BLUE for model in rows[MODEL]]
    bars = axis.barh(labels, rows[USD_PER_KW_YEAR], color=colours)
    axis.axvline(ceiling, color=_RED, linestyle="--", linewidth=1)
    white_box = {"facecolor": "white", "edgecolor": "none", "pad": 1}
    for bar, capture in zip(bars, rows[CAPTURE_RATE], strict=True):
        axis.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                  f"{capture:.1%} of the ceiling", va="center", fontsize=8, bbox=white_box)
    axis.text(ceiling + 0.3, 0.04, f"ceiling ${ceiling:.2f}", color=_RED, fontsize=8,
              transform=axis.get_xaxis_transform(), bbox=white_box)
    axis.invert_yaxis()
    axis.set_xlim(0, ceiling * 1.3)
    axis.set_xlabel("Profit, $ per kW of battery per year")
    axis.set_title(f"Profit with each forecast: {_battery_title(battery)}")
    return _save(figure, path)


def dispatch_chart(
    day_rows: pd.DataFrame, battery: BatteryConfig, day: pd.Timestamp, n_days: int, path: Path
) -> Path:
    """The forecast-driven schedule for one day: prices, charging and discharging, stored energy.

    Each hour's bar and price span that hour, and the stored energy is drawn at the hour's end,
    where the optimiser measures it.
    """
    schedule = views.dispatch_day(day_rows, battery).schedule
    forecast = day_rows.sort_values(INTERVAL, kind="stable")[PREDICTED].to_numpy(dtype=float)
    hours = schedule[views.HOUR].to_numpy()
    edges = np.append(hours, hours[-1] + 1)
    spec = battery.battery
    stored = np.insert(schedule[views.SOE_MWH].to_numpy(dtype=float), 0,
                       spec.initial_soc_frac * spec.power_mw * spec.duration_h)
    figure, axes = _subplots(9, 6, rows=3, sharex=True)
    axes[0].step(edges, np.append(schedule[PRICE], schedule[PRICE].iloc[-1]), where="post",
                 color=_RED, label="Real price")
    axes[0].step(edges, np.append(forecast, forecast[-1]), where="post", color="grey",
                 linestyle="--", label=f"{_MODEL_LABELS[MODEL_LIGHTGBM]} forecast")
    axes[0].set_ylabel("Price, $/MWh")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_title(f"The battery on {day:%d %B %Y}, a middle day of {n_days} by operator profit")
    axes[1].bar(hours, schedule[views.DISCHARGE_MW], width=0.9, align="edge", color=_GREEN,
                label="Discharging")
    axes[1].bar(hours, -schedule[views.CHARGE_MW], width=0.9, align="edge", color=_BLUE,
                label="Charging")
    axes[1].axhline(0, color="grey", linewidth=0.6)
    axes[1].set_ylabel("Power, MW")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[2].plot(edges, stored, color=_PURPLE, marker="o", markersize=2)
    axes[2].set_ylabel("Stored, MWh")
    axes[2].set_xlabel("Hour of the day, Texas time")
    axes[2].set_xticks(range(0, 25, 3))
    return _save(figure, path)


def concentration_chart(concentration: pd.DataFrame, point: str, path: Path) -> Path:
    """The share of total profit earned by the best days, ranked from best to worst."""
    figure, axis = _subplots(9, 3.6)
    for scenario, label in _SCENARIO_LABELS.items():
        curve = views.concentration_curve(concentration, point, scenario)
        axis.plot(curve[DAY_SHARE] * 100.0, curve[CUMULATIVE_SHARE] * 100.0, label=label)
    axis.plot([0, 100], [0, 100], color="grey", linestyle=":", linewidth=1,
              label="If every day earned the same")
    axis.axhline(100.0, color="grey", linewidth=0.6)
    axis.set_xlabel("Share of days, best first, %")
    axis.set_ylabel("Share of total profit, %")
    axis.set_title("How much of the profit the best days carry")
    axis.legend(frameon=False, fontsize=8)
    return _save(figure, path)


def write_charts(cfg: Config, repo_root: Path, out_dir: Path) -> list[Path]:
    """Draw every README chart from the tables under repo_root and return the file paths."""
    market = cfg.market.market
    point = market.primary_settlement_point
    processed = repo_root / cfg.data.paths.processed
    results = repo_root / cfg.data.paths.results
    backtest = read_backtest(results)
    forecasts = read_forecasts(results)
    days = forecasts[DELIVERY_DATE]
    period = f"{days.min():%-d %B} to {days.max():%-d %B %Y}"
    day = views.representative_day(backtest, point)
    n_days = int(((backtest[SETTLEMENT_POINT] == point)
                  & (backtest[SCENARIO] == SCENARIO_FORECAST_DRIVEN)).sum())
    return [
        prices_chart(read_processed(processed, "da_prices"), point, market.timezone_display,
                     out_dir / "prices.png"),
        forecast_error_chart(read_metrics(results), point, period,
                             out_dir / "forecast_errors.png"),
        earnings_chart(
            pd.read_parquet(results / f"{BY_MODEL_NAME}.parquet"),
            pd.read_parquet(results / f"{ANNUALISED_NAME}.parquet"),
            point,
            cfg.battery,
            out_dir / "earnings_by_model.png",
        ),
        dispatch_chart(views.dispatch_rows_for_day(forecasts, point, day), cfg.battery, day,
                       n_days, out_dir / "dispatch_day.png"),
        concentration_chart(pd.read_parquet(results / f"{CONCENTRATION_NAME}.parquet"), point,
                            out_dir / "profit_concentration.png"),
    ]


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(prog="ercot_bess.dashboard.charts")
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / cfg.data.paths.images)
    args = parser.parse_args(argv)
    for path in write_charts(cfg, _REPO_ROOT, args.out):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
