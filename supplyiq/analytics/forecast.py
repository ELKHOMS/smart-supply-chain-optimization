"""Per-product demand forecasting with a back-test to pick the method."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

METHODS = ("seasonal_naive", "moving_average", "holt_winters")


def _fit_predict(train: pd.Series, horizon: int, method: str) -> np.ndarray:
    if method == "seasonal_naive":
        last_week = train.iloc[-7:].to_numpy()
        return np.resize(last_week, horizon)
    if method == "moving_average":
        # 4-week level times the weekday profile of the last 8 weeks
        recent = train.iloc[-56:]
        level = recent.iloc[-28:].mean()
        prof = recent.groupby(recent.index.dayofweek).mean()
        prof = prof / prof.mean() if prof.mean() > 0 else prof * 0 + 1
        days = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
        return np.array([level * prof.get(d.dayofweek, 1.0) for d in days])
    if method == "holt_winters":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        y = train.iloc[-365:].clip(lower=0) + 1.0  # offset keeps multiplicative-free, stable for low counts
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7,
                                         initialization_method="estimated").fit()
            return np.asarray(model.forecast(horizon)) - 1.0
    raise ValueError(f"Unknown method '{method}'")


def wape(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    denom = np.abs(actual).sum()
    return float(np.abs(actual - pred).sum() / denom) if denom > 0 else float("nan")


def backtest(series: pd.Series, horizon: int = 28, methods=METHODS) -> pd.DataFrame:
    """Hold out the last `horizon` days, fit on the rest, score each method."""
    if len(series) < horizon + 56:
        raise ValueError(f"Need at least {horizon + 56} days of history, got {len(series)}.")
    train, test = series.iloc[:-horizon], series.iloc[-horizon:]
    rows = []
    for m in methods:
        pred = np.clip(_fit_predict(train, horizon, m), 0, None)
        err = test.to_numpy() - pred
        rows.append({"method": m, "wape": wape(test, pred), "mae": float(np.abs(err).mean()),
                     "bias": float(-err.mean()), "error_sd": float(err.std(ddof=1))})
    return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)


def forecast(series: pd.Series, horizon: int = 28, method: str | None = None, z: float = 1.645) -> tuple[pd.DataFrame, dict]:
    """Forecast `horizon` days. Picks the best back-tested method unless one is given.

    The 90% band is ± z × the daily error sd seen in the back-test (a simple, honest
    width; it does not model every source of uncertainty)."""
    bt = backtest(series, horizon)
    chosen = method or bt.iloc[0]["method"]
    row = bt.set_index("method").loc[chosen]
    pred = np.clip(_fit_predict(series, horizon, chosen), 0, None)
    days = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    sd = float(row["error_sd"])
    fc = pd.DataFrame({"day": days, "forecast": pred, "lower": np.clip(pred - z * sd, 0, None), "upper": pred + z * sd})
    info = {"method": chosen, "backtest_wape": float(row["wape"]), "error_sd": sd, "backtest": bt}
    return fc, info
