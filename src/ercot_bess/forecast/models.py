"""The four day ahead price forecasters, two baselines and two learned models.

The baselines come first, because a model that cannot beat last week same hour is not useful.
The LEAR model follows the published benchmark design of one LASSO per hour of the day. The
LightGBM model is one pooled tree ensemble that takes the hour as a feature. Every model has the
same fit and predict methods, so the walk forward code treats them the same.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC

from ..config import ModelConfig
from ..features.schema import (
    DAY_OF_WEEK,
    DELIVERY_DATE,
    HOUR_OF_DAY,
    MONTH,
    TARGET,
    feature_names,
    price_lag_name,
)
from .schema import (
    MODEL_LEAR,
    MODEL_LIGHTGBM,
    MODEL_NAIVE_WEEK,
    MODEL_SEASONAL_DOW,
)

# fixed calendar categories so the design matrix is stable even when a fold misses a value
_HOUR_CATEGORIES = list(range(24))
_DOW_CATEGORIES = list(range(7))
_MONTH_CATEGORIES = list(range(1, 13))

# the naive baseline is defined as the price one week earlier, the seven day price lag
_WEEK_LAG_DAYS = 7


class ForecastModel:
    """Common interface, fit on a training frame then predict for a test frame."""

    name: str

    def fit(self, train: pd.DataFrame) -> ForecastModel:
        raise NotImplementedError

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class NaiveWeek(ForecastModel):
    """Tomorrow equals the same hour one week ago, which is exactly the seven day lag."""

    name = MODEL_NAIVE_WEEK

    def __init__(self, model: ModelConfig) -> None:
        self._column = price_lag_name(_WEEK_LAG_DAYS)
        if _WEEK_LAG_DAYS not in model.features.price_lag_days:
            raise ValueError("the naive week baseline needs the seven day price lag feature")

    def fit(self, train: pd.DataFrame) -> NaiveWeek:
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return test[self._column].to_numpy(dtype=float)


class SeasonalDow(ForecastModel):
    """Average realised price for the same weekday and hour over the training window."""

    name = MODEL_SEASONAL_DOW

    def __init__(self, model: ModelConfig) -> None:
        self._profile: pd.Series | None = None
        self._default = 0.0

    def fit(self, train: pd.DataFrame) -> SeasonalDow:
        self._profile = train.groupby([DAY_OF_WEEK, HOUR_OF_DAY])[TARGET].mean()
        self._default = float(train[TARGET].mean())
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        profile = self._profile
        pairs = zip(test[DAY_OF_WEEK].to_numpy(), test[HOUR_OF_DAY].to_numpy())
        values = [profile.get((int(dow), int(hour)), self._default) for dow, hour in pairs]
        return np.asarray(values, dtype=float)


# the 75th percentile of the standard normal, which turns a median absolute deviation into a
# standard deviation for normally distributed data
_MAD_TO_SD = 0.6745
_LARS_MAX_ITER = 2500


class AsinhMedianScaler:
    """Centre on the median, scale by the median absolute deviation, then apply asinh.

    This is the variance stabilising transformation the LEAR benchmark uses. The asinh grows
    like a logarithm for large values but is defined for negative prices, so a spike no longer
    dominates a linear fit. A column with no spread is left unscaled rather than divided by zero.
    """

    def fit(self, values: np.ndarray) -> AsinhMedianScaler:
        self._median = np.median(values, axis=0)
        mad = np.median(np.abs(values - self._median), axis=0) / _MAD_TO_SD
        self._scale = np.where(mad > 0.0, mad, 1.0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.arcsinh((values - self._median) / self._scale)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return np.sinh(values) * self._scale + self._median


class LearPerHour(ForecastModel):
    """The LEAR benchmark of Lago et al. (2021), one LASSO for each hour of the delivery day.

    Every hour's model sees the same inputs for its day: the 24 hourly prices one, two, three
    and seven days earlier, the 24 hourly values of each exogenous forecast for the delivery day,
    and seven weekday dummies. Prices and forecasts pass through the asinh median transformation.
    Each hour's penalty is picked by the Akaike information criterion with LARS, then the LASSO
    is refitted with it, as in the benchmark's reference code. The benchmark also feeds in the
    forecasts of the day before and the week before, which this version leaves out.
    """

    name = MODEL_LEAR

    def __init__(self, model: ModelConfig) -> None:
        self._series = [
            *(price_lag_name(lag) for lag in model.features.price_lag_days),
            *model.features.exogenous,
        ]
        self._by_hour: dict[int, Lasso] = {}

    def _design(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.Index]:
        """One row per delivery day: the series across its 24 hours, then the weekday dummies."""
        wide = frame.pivot(index=DELIVERY_DATE, columns=HOUR_OF_DAY, values=self._series)
        wide = wide.reindex(columns=pd.MultiIndex.from_product([self._series, _HOUR_CATEGORIES]))
        weekday = frame.groupby(DELIVERY_DATE)[DAY_OF_WEEK].first().reindex(wide.index)
        dummies = (weekday.to_numpy()[:, None] == np.array(_DOW_CATEGORIES)[None, :]).astype(float)
        return wide.to_numpy(dtype=float), dummies, wide.index

    def fit(self, train: pd.DataFrame) -> LearPerHour:
        series, dummies, days = self._design(train)
        prices = train.pivot(index=DELIVERY_DATE, columns=HOUR_OF_DAY, values=TARGET)
        prices = prices.reindex(index=days, columns=_HOUR_CATEGORIES).to_numpy(dtype=float)
        self._inputs = AsinhMedianScaler().fit(series)
        self._targets = AsinhMedianScaler().fit(prices)
        design = np.hstack([self._inputs.transform(series), dummies])
        target = self._targets.transform(prices)
        self._by_hour = {}
        with warnings.catch_warnings():
            # the refit stops at the reference code's iteration limit, often before coordinate
            # descent fully settles, and LARS warns when it drops a near duplicate input; both
            # are expected with these highly correlated hourly inputs
            for message in ("Objective did not converge", "Regressors in active set degenerate"):
                warnings.filterwarnings("ignore", message=message, category=ConvergenceWarning)
            for hour in _HOUR_CATEGORIES:
                alpha = LassoLarsIC(criterion="aic", max_iter=_LARS_MAX_ITER)
                alpha = alpha.fit(design, target[:, hour]).alpha_
                lasso = Lasso(alpha=alpha, max_iter=_LARS_MAX_ITER)
                self._by_hour[hour] = lasso.fit(design, target[:, hour])
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        series, dummies, days = self._design(test)
        design = np.hstack([self._inputs.transform(series), dummies])
        scaled = np.column_stack([self._by_hour[hour].predict(design) for hour in _HOUR_CATEGORIES])
        by_day = pd.DataFrame(self._targets.inverse(scaled), index=days, columns=_HOUR_CATEGORIES)
        rows = zip(test[DELIVERY_DATE].to_numpy(), test[HOUR_OF_DAY].to_numpy())
        return np.array([by_day.at[day, int(hour)] for day, hour in rows], dtype=float)


class LightGbmPooled(ForecastModel):
    """A single gradient boosted ensemble over all hours with the hour as a feature."""

    name = MODEL_LIGHTGBM

    def __init__(self, model: ModelConfig) -> None:
        self._features = feature_names(model)
        self._categories = {
            HOUR_OF_DAY: _HOUR_CATEGORIES,
            DAY_OF_WEEK: _DOW_CATEGORIES,
            MONTH: _MONTH_CATEGORIES,
        }
        self._seed = model.seed
        self._model = None

    def _design(self, frame: pd.DataFrame) -> pd.DataFrame:
        design = frame[self._features].copy()
        for column, categories in self._categories.items():
            design[column] = design[column].astype(pd.CategoricalDtype(categories=categories))
        return design

    def fit(self, train: pd.DataFrame) -> LightGbmPooled:
        from lightgbm import LGBMRegressor

        self._model = LGBMRegressor(
            random_state=self._seed,
            n_jobs=1,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        self._model.fit(self._design(train), train[TARGET])
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._model.predict(self._design(test)), dtype=float)


def build_models(model: ModelConfig) -> list[ForecastModel]:
    """The baselines first, then the two learned models, all sharing one interface."""
    return [NaiveWeek(model), SeasonalDow(model), LearPerHour(model), LightGbmPooled(model)]
