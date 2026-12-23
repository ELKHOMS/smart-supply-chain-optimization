"""Daily demand history built from stock movements."""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_panel(movements: pd.DataFrame, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per product and day: sales, receipts, waste, closing stock and a stockout flag.

    On a stockout day the shelf was empty at closing, so sales understate demand
    (the customers who found nothing are not recorded). Those days are flagged as
    `censored` and treated as missing when forecasting.
    """
    if movements.empty:
        return pd.DataFrame(columns=["product_id", "day", "sales", "receipts", "waste", "closing_stock", "censored"])
    mv = movements.copy()
    mv["day"] = pd.to_datetime(mv["day"])
    end = pd.Timestamp(end) if end is not None else mv["day"].max()
    out = []
    for pid, g in mv.groupby("product_id"):
        days = pd.date_range(g["day"].min(), end, freq="D")
        by_type = g.pivot_table(index="day", columns="type", values="qty", aggfunc="sum").reindex(days).fillna(0.0)
        for col in ("sale", "receipt", "waste", "adjustment"):
            if col not in by_type:
                by_type[col] = 0.0
        frame = pd.DataFrame({
            "product_id": pid,
            "day": days,
            "sales": -by_type["sale"].to_numpy() + 0.0,
            "receipts": by_type["receipt"].to_numpy(),
            "waste": -by_type["waste"].to_numpy() + 0.0,
            "closing_stock": by_type[["sale", "receipt", "waste", "adjustment"]].sum(axis=1).cumsum().to_numpy(),
        })
        frame["censored"] = frame["closing_stock"] <= 1e-9
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def demand_series(panel: pd.DataFrame, product_id: int, lookback_days: int | None = None) -> pd.Series:
    """Daily demand estimate: sales, with stockout days replaced by the average of the
    same weekday over the surrounding 8 weeks (uncensored days only)."""
    g = panel[panel["product_id"] == product_id].set_index("day").sort_index()
    if lookback_days:
        g = g.iloc[-lookback_days:]
    s = g["sales"].where(~g["censored"])
    if s.isna().any():
        dow_fill = s.groupby(s.index.dayofweek).transform(lambda x: x.rolling(9, center=True, min_periods=1).mean())
        s = s.fillna(dow_fill).fillna(s.mean()).fillna(0.0)
    s.name = "demand"
    return s.astype(float)


def weekly_cv(series: pd.Series) -> float:
    weekly = series.resample("W").sum()
    weekly = weekly.iloc[1:-1] if len(weekly) > 4 else weekly
    m = weekly.mean()
    return float(weekly.std(ddof=1) / m) if m > 0 and len(weekly) > 1 else float("nan")


def service_metrics(panel: pd.DataFrame, days: int = 365) -> pd.DataFrame:
    """Stockout days and estimated fill rate per product over the last `days`."""
    last = panel["day"].max()
    recent = panel[panel["day"] > last - pd.Timedelta(days=days)]
    rows = []
    for pid, g in recent.groupby("product_id"):
        est = demand_series(panel, pid).reindex(g["day"]).to_numpy()
        sold = g["sales"].to_numpy()
        demand = np.where(g["censored"], np.maximum(est, sold), sold)
        rows.append({
            "product_id": pid,
            "stockout_days": int(g["censored"].sum()),
            "est_fill_rate": float(sold.sum() / demand.sum()) if demand.sum() > 0 else 1.0,
        })
    return pd.DataFrame(rows)
