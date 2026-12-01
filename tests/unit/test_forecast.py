"""Tests for the forecasters, the metrics, and the walk forward harness."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ercot_bess.config import Window, load_config
from ercot_bess.features.schema import (
    DAY_OF_WEEK,
    DELIVERY_DATE,
    HOLIDAY_FLAG,
    HOUR_OF_DAY,
    INTERVAL,
    MONTH,
    REGIME,
    SETTLEMENT_POINT,
    TARGET,
    matrix_columns,
    price_lag_name,
)
from ercot_bess.forecast.evaluate import (
    RegimeError,
    check_single_regime,
    evaluate,
    walk_forward_folds,
)
from ercot_bess.forecast.metrics import build_metrics, hour_picking, mae, smape
from ercot_bess.forecast.models import AsinhMedianScaler, LearPerHour, NaiveWeek, SeasonalDow
from ercot_bess.forecast.schema import (
    ALL_HOURS,
    CHEAPEST_FOUND,
    DEAREST_FOUND,
    FORECASTS_COLUMNS,
    MAE,
    METRICS_COLUMNS,
    MODEL,
    MODEL_LEAR,
    MODEL_LIGHTGBM,
    MODEL_NAIVE_WEEK,
    MODEL_SEASONAL_DOW,
    N_OBS,
    PREDICTED,
    REALISED,
    REL_MAE,
)

pytestmark = pytest.mark.forecast

_PRIMARY = "HB_HUBAVG"
_REGIME = "swcap5000"
# a Monday after the spring clock change, so every day has 24 hours and the local day of week is
# predictable from the day offset
_START_LOCAL = pd.Timestamp("2024-03-11", tz="America/Chicago")
# LEAR gives each hour 151 inputs, so it needs more than 152 days of training
_N_DAYS = 176
_MIN_TRAIN = 160


def _matrix(n_days: int = 50, seed: int = 0, noise: float = 1.5) -> pd.DataFrame:
    """A valid day ahead matrix with a weekly and daily price shape and honest lags."""
    rng = np.random.default_rng(seed)
    local = pd.date_range(_START_LOCAL, periods=n_days * 24, freq="h")
    price = (
        30.0
        + 10.0 * np.sin(2 * np.pi * local.hour / 24)
        + 3.0 * local.dayofweek
        + rng.normal(0.0, noise, len(local))
    )
    frame = pd.DataFrame(
        {
            INTERVAL: local.tz_convert("UTC"),
            DELIVERY_DATE: local.normalize().tz_localize(None),
            HOUR_OF_DAY: local.hour.astype("int64"),
            SETTLEMENT_POINT: _PRIMARY,
            REGIME: _REGIME,
            TARGET: price,
        }
    )
    for lag in (1, 2, 3, 7):
        source = frame[[DELIVERY_DATE, HOUR_OF_DAY, TARGET]].copy()
        source[DELIVERY_DATE] = source[DELIVERY_DATE] + pd.Timedelta(lag, "D")
        source = source.rename(columns={TARGET: price_lag_name(lag)})
        frame = frame.merge(source, on=[DELIVERY_DATE, HOUR_OF_DAY], how="left")
    frame[DAY_OF_WEEK] = frame[DELIVERY_DATE].dt.dayofweek.astype("int64")
    frame[MONTH] = frame[DELIVERY_DATE].dt.month.astype("int64")
    frame[HOLIDAY_FLAG] = 0
    frame["da_demand_forecast_mw"] = 40000.0 + local.hour
    frame["temp_c_ercot"] = 10.0
    frame = frame.dropna().reset_index(drop=True)
    frame = frame[matrix_columns(load_config().model)]
    frame[DELIVERY_DATE] = frame[DELIVERY_DATE].astype("datetime64[ns]")
    frame[SETTLEMENT_POINT] = frame[SETTLEMENT_POINT].astype("string")
    frame[REGIME] = frame[REGIME].astype("string")
    return frame


# the 176 day matrix starts on 18 March after the seven day lag warm up, so 25 August is the first
# day with 160 days of history before it, and 2 September is its last day
_BACKTEST = (date(2024, 8, 25), date(2024, 9, 2))


def _small_cfg(
    min_train: int = _MIN_TRAIN, window: int = 400, step: int = 1, backtest=_BACKTEST
):
    cfg = load_config()
    cfg.model.calibration.min_train_days = min_train
    cfg.model.calibration.window_days = window
    cfg.model.calibration.recalibrate_every_days = step
    cfg.data.window = Window(
        data_start=_START_LOCAL.date(),
        data_end=backtest[1],
        backtest_start=backtest[0],
        backtest_end=backtest[1],
    )
    return cfg


@pytest.fixture(scope="module")
def evaluated():
    cfg = _small_cfg()
    matrix = _matrix(n_days=_N_DAYS, seed=0)
    forecasts = evaluate(matrix, cfg)
    metrics = build_metrics(forecasts)
    return matrix, cfg, forecasts, metrics


def test_naive_week_prediction_is_exactly_the_seven_day_lag():
    cfg = load_config()
    matrix = _matrix(n_days=30, seed=2)
    preds = NaiveWeek(cfg.model).predict(matrix)
    assert np.array_equal(preds, matrix[price_lag_name(7)].to_numpy(dtype=float))


def test_seasonal_dow_predicts_the_training_weekday_hour_mean():
    cfg = load_config()
    matrix = _matrix(n_days=40, seed=1)
    train = matrix.iloc[: 24 * 30]
    test = matrix.iloc[24 * 30 :]
    preds = SeasonalDow(cfg.model).fit(train).predict(test)
    expected = [
        train[(train[DAY_OF_WEEK] == dow) & (train[HOUR_OF_DAY] == hour)][TARGET].mean()
        for dow, hour in zip(test[DAY_OF_WEEK], test[HOUR_OF_DAY])
    ]
    assert preds == pytest.approx(expected)


def test_mae_is_the_mean_absolute_error():
    predicted = np.array([2.0, 4.0, 6.0])
    realised = np.array([1.0, 2.0, 3.0])
    assert mae(predicted, realised) == pytest.approx(2.0)


def _picking_frame() -> pd.DataFrame:
    """Two days of five hours: LightGBM's forecast against the real prices, and a perfect one."""
    realised = [10.0, 50.0, 40.0, 5.0, 20.0]
    # day one finds both dearest hours but only one of the two cheapest; day two puts its peak
    # at hour 0, which really cost 10, so it finds one of the dearest and one of the cheapest
    days = {
        pd.Timestamp("2025-01-01"): [30.0, 50.0, 40.0, 5.0, 20.0],
        pd.Timestamp("2025-01-02"): [50.0, 10.0, 40.0, 5.0, 20.0],
    }
    rows = [
        {
            MODEL: model,
            SETTLEMENT_POINT: _PRIMARY,
            DELIVERY_DATE: day,
            HOUR_OF_DAY: hour,
            PREDICTED: realised[hour] if model == MODEL_LEAR else predicted[hour],
            REALISED: realised[hour],
        }
        for model in (MODEL_LIGHTGBM, MODEL_LEAR)
        for day, predicted in days.items()
        for hour in range(len(realised))
    ]
    return pd.DataFrame(rows)


def test_hour_picking_counts_the_dearest_and_cheapest_hours_the_forecast_found():
    scores = hour_picking(_picking_frame(), hours=2).set_index(MODEL)

    assert scores.loc[MODEL_LIGHTGBM, DEAREST_FOUND] == pytest.approx(3 / 4)
    assert scores.loc[MODEL_LIGHTGBM, CHEAPEST_FOUND] == pytest.approx(2 / 4)
    assert scores.loc[MODEL_LEAR, [DEAREST_FOUND, CHEAPEST_FOUND]].tolist() == [1.0, 1.0]


def test_hour_picking_scores_as_many_hours_as_asked():
    # one hour a day: day one finds the 50 and the 5, day two misses the 50 but finds the 5
    scores = hour_picking(_picking_frame(), hours=1).set_index(MODEL)

    assert scores.loc[MODEL_LIGHTGBM, DEAREST_FOUND] == pytest.approx(1 / 2)
    assert scores.loc[MODEL_LIGHTGBM, CHEAPEST_FOUND] == pytest.approx(1.0)


def test_hour_picking_breaks_ties_towards_the_earlier_hour():
    rows = [
        {
            MODEL: MODEL_LIGHTGBM,
            SETTLEMENT_POINT: _PRIMARY,
            DELIVERY_DATE: pd.Timestamp("2025-01-01"),
            HOUR_OF_DAY: hour,
            # a flat forecast ties every hour, so hours 0 and 1 count as its dearest pair
            PREDICTED: 30.0,
            REALISED: real,
        }
        for hour, real in enumerate([90.0, 80.0, 10.0, 20.0])
    ]
    # the rows arrive latest hour first, so the tie rule cannot lean on the input order
    scores = hour_picking(pd.DataFrame(rows[::-1]), hours=2).set_index(MODEL)

    assert scores.loc[MODEL_LIGHTGBM, DEAREST_FOUND] == pytest.approx(1.0)
    assert scores.loc[MODEL_LIGHTGBM, CHEAPEST_FOUND] == pytest.approx(0.0)


def test_smape_is_zero_when_exact_and_two_hundred_when_opposite():
    exact = np.array([5.0, 5.0])
    assert smape(exact, exact) == pytest.approx(0.0)
    assert smape(np.array([1.0]), np.array([-1.0])) == pytest.approx(200.0)


def test_walk_forward_folds_are_causal_and_roll_at_the_window():
    cfg = _small_cfg(min_train=10, window=5, step=1)
    days = list(pd.date_range("2024-01-01", periods=20, freq="D"))
    folds = walk_forward_folds(days, cfg.model.calibration)

    # the origin starts after the required history and steps to the last day
    assert len(folds) == 10
    assert [fold.index for fold in folds] == list(range(10))
    for fold in folds:
        assert len(fold.train_days) == 5
        assert len(fold.test_days) == 1
        # no training day reaches the day being forecast
        assert max(fold.train_days) < min(fold.test_days)


def test_walk_forward_tests_exactly_the_backtest_window():
    cfg = _small_cfg(min_train=5, window=100, step=1)
    days = list(pd.date_range("2024-01-01", periods=20, freq="D"))
    folds = walk_forward_folds(
        days, cfg.model.calibration, pd.Timestamp("2024-01-10"), pd.Timestamp("2024-01-15")
    )

    tested = [day for fold in folds for day in fold.test_days]
    assert tested == list(pd.date_range("2024-01-10", "2024-01-15", freq="D"))
    # the first forecast trains on every day before the window
    assert folds[0].train_days == days[:9]


def test_walk_forward_refuses_a_window_without_enough_history():
    cfg = _small_cfg(min_train=10, window=100, step=1)
    days = list(pd.date_range("2024-01-01", periods=20, freq="D"))
    with pytest.raises(ValueError, match="min train days"):
        walk_forward_folds(
            days, cfg.model.calibration, pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-15")
        )


def test_evaluate_forecasts_only_the_backtest_window(evaluated):
    _, _, forecasts, _ = evaluated
    days = sorted(forecasts[DELIVERY_DATE].unique())
    assert days == list(pd.date_range(*_BACKTEST, freq="D"))


def test_walk_forward_window_expands_on_short_history():
    cfg = _small_cfg(min_train=3, window=100, step=1)
    days = list(pd.date_range("2024-01-01", periods=6, freq="D"))
    folds = walk_forward_folds(days, cfg.model.calibration)
    # with the cap beyond the history the first train block is every prior day
    assert folds[0].train_days == days[:3]
    assert folds[-1].train_days == days[:5]


def test_check_single_regime_rejects_a_mixed_matrix():
    matrix = _matrix(n_days=15, seed=3)
    mixed = matrix.copy()
    mixed.loc[mixed.index[:24], REGIME] = "rtcb"
    with pytest.raises(RegimeError):
        check_single_regime(mixed)


def test_forecasts_carry_the_schema_and_every_model(evaluated):
    _, _, forecasts, _ = evaluated
    assert list(forecasts.columns) == FORECASTS_COLUMNS
    assert set(forecasts[MODEL]) == {
        MODEL_NAIVE_WEEK,
        MODEL_SEASONAL_DOW,
        MODEL_LEAR,
        MODEL_LIGHTGBM,
    }
    assert (forecasts[REGIME] == _REGIME).all()


def test_no_training_timestamp_is_later_than_its_test_fold(evaluated):
    matrix, cfg, _, _ = evaluated
    ordered = matrix.sort_values(INTERVAL, kind="stable")
    by_day = {day: group for day, group in ordered.groupby(DELIVERY_DATE, sort=True)}
    folds = walk_forward_folds(list(by_day), cfg.model.calibration)

    assert folds
    for fold in folds:
        max_train = max(by_day[day][INTERVAL].max() for day in fold.train_days)
        min_test = min(by_day[day][INTERVAL].min() for day in fold.test_days)
        assert max_train < min_test


def test_metrics_are_per_hour_then_pooled_with_the_naive_bar(evaluated):
    _, _, forecasts, metrics = evaluated
    assert list(metrics.columns) == METRICS_COLUMNS

    for model in forecasts[MODEL].unique():
        hours = set(metrics[metrics[MODEL] == model][HOUR_OF_DAY])
        # every delivery hour is scored on its own and then pooled
        assert set(range(24)) <= hours
        assert ALL_HOURS in hours

    naive_rel = metrics[metrics[MODEL] == MODEL_NAIVE_WEEK][REL_MAE].dropna()
    assert np.allclose(naive_rel, 1.0)


def test_pooled_count_is_the_sum_of_the_per_hour_counts(evaluated):
    _, _, _, metrics = evaluated
    lear = metrics[metrics[MODEL] == MODEL_LEAR]
    pooled = lear[lear[HOUR_OF_DAY] == ALL_HOURS][N_OBS].iloc[0]
    per_hour = lear[lear[HOUR_OF_DAY] != ALL_HOURS][N_OBS].sum()
    assert pooled == per_hour


def test_learned_models_have_a_lower_pooled_error_than_naive(evaluated):
    _, _, _, metrics = evaluated
    pooled = metrics[metrics[HOUR_OF_DAY] == ALL_HOURS].set_index(MODEL)[MAE]
    # the whole point of the baseline, a model worth keeping beats last week same hour
    assert pooled[MODEL_LEAR] < pooled[MODEL_NAIVE_WEEK]
    assert pooled[MODEL_LIGHTGBM] < pooled[MODEL_NAIVE_WEEK]


def test_evaluate_is_reproducible_under_the_seed():
    matrix = _matrix(n_days=_N_DAYS, seed=0)
    two_days = (date(2024, 9, 1), date(2024, 9, 2))
    first = evaluate(matrix.copy(), _small_cfg(backtest=two_days))
    second = evaluate(matrix.copy(), _small_cfg(backtest=two_days))
    pd.testing.assert_frame_equal(first, second)


def test_asinh_median_scaler_round_trips_and_damps_a_spike():
    prices = np.array([[20.0], [25.0], [30.0], [35.0], [2000.0]])
    scaler = AsinhMedianScaler().fit(prices)
    scaled = scaler.transform(prices)
    np.testing.assert_allclose(scaler.inverse(scaled), prices)
    # the spike sits 1,970 dollars above the median but only about six units out after it
    assert scaled[2, 0] == pytest.approx(0.0)
    assert scaled[4, 0] < 7.0


def test_asinh_median_scaler_leaves_a_flat_column_finite():
    flat = np.full((4, 1), 10.0)
    scaled = AsinhMedianScaler().fit(flat).transform(flat)
    assert np.all(scaled == 0.0)


def test_lear_never_sees_the_prices_of_the_day_it_forecasts():
    cfg = load_config()
    matrix = _matrix(n_days=_N_DAYS, seed=5)
    last_day = matrix[DELIVERY_DATE].max()
    train = matrix[matrix[DELIVERY_DATE] < last_day]
    test = matrix[matrix[DELIVERY_DATE] == last_day]
    model = LearPerHour(cfg.model).fit(train)
    # wildly different realised prices for the forecast day must not move the forecast
    altered = test.assign(**{TARGET: test[TARGET] * 50.0 + 1000.0})
    np.testing.assert_array_equal(model.predict(test), model.predict(altered))


def test_lear_maps_each_forecast_back_to_its_own_row():
    cfg = load_config()
    matrix = _matrix(n_days=_N_DAYS, seed=6)
    last_day = matrix[DELIVERY_DATE].max()
    model = LearPerHour(cfg.model).fit(matrix[matrix[DELIVERY_DATE] < last_day])
    test = matrix[matrix[DELIVERY_DATE] == last_day]
    shuffled = test.sample(frac=1.0, random_state=0)
    by_hour = dict(zip(test[HOUR_OF_DAY], model.predict(test)))
    expected = [by_hour[hour] for hour in shuffled[HOUR_OF_DAY]]
    np.testing.assert_allclose(model.predict(shuffled), expected)


def test_lear_lays_out_each_lag_day_across_all_24_hours():
    cfg = load_config()
    matrix = _matrix(n_days=20, seed=4)
    day = pd.Timestamp("2024-03-25")
    series, dummies, days = LearPerHour(cfg.model)._design(matrix[matrix[DELIVERY_DATE] == day])

    yesterday = matrix[matrix[DELIVERY_DATE] == day - pd.Timedelta(1, "D")].sort_values(HOUR_OF_DAY)
    # the first 24 inputs are the whole of the day before, so hour 5's model sees hour 20's price
    np.testing.assert_allclose(series[0, :24], yesterday[TARGET].to_numpy())
    # 151 inputs: 4 lag days and 2 forecasts across 24 hours, then 7 weekday dummies
    assert series.shape[1] + dummies.shape[1] == 151
    # 25 March 2024 is a Monday
    assert list(dummies[0]) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert list(days) == [day]
