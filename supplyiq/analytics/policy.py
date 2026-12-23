"""Inventory policy maths: EOQ, safety stock, reorder point, ABC/XYZ."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm


def eoq(annual_demand: float, ordering_cost: float, unit_cost: float, holding_rate: float) -> float:
    """Economic order quantity: sqrt(2·D·S / H), H = unit cost × yearly holding rate."""
    h = unit_cost * holding_rate
    if annual_demand <= 0 or ordering_cost <= 0 or h <= 0:
        return 0.0
    return math.sqrt(2 * annual_demand * ordering_cost / h)


def safety_stock(service_level: float, daily_mean: float, daily_sd: float, lt_mean: float, lt_sd: float) -> float:
    """z · sqrt(LT · σd² + d² · σLT²): covers both demand and lead-time variability."""
    if not 0 < service_level < 1:
        raise ValueError("service_level must be between 0 and 1")
    z = norm.ppf(service_level)
    return float(z * math.sqrt(max(lt_mean, 0) * daily_sd**2 + daily_mean**2 * lt_sd**2))


def reorder_point(daily_mean: float, lt_mean: float, ss: float) -> float:
    return float(daily_mean * lt_mean + ss)


def round_to_moq(qty: float, moq: int) -> int:
    """Smallest multiple of the minimum order quantity that is >= qty."""
    moq = max(int(moq), 1)
    return int(math.ceil(max(qty, 0) / moq) * moq) if qty > 0 else 0


def abc_class(revenue: pd.Series, a: float = 0.80, b: float = 0.95) -> pd.Series:
    """A = items making the first 80% of revenue, B = next 15%, C = the rest."""
    r = revenue.sort_values(ascending=False)
    share = r.cumsum() / r.sum() if r.sum() > 0 else r * 0
    prev = share.shift(fill_value=0)
    cls = np.where(prev < a, "A", np.where(prev < b, "B", "C"))
    return pd.Series(cls, index=r.index).reindex(revenue.index)


def xyz_class(cv: pd.Series, x: float = 0.25, y: float = 0.5) -> pd.Series:
    """X = steady weekly demand (CV < 0.25), Y = variable, Z = erratic (CV ≥ 0.5)."""
    return pd.Series(np.where(cv < x, "X", np.where(cv < y, "Y", "Z")), index=cv.index)


def policy_for_product(
    daily_mean: float, daily_sd: float, lt_mean: float, lt_sd: float, service_level: float,
    unit_cost: float, holding_rate: float, ordering_cost: float, moq: int, shelf_life: float | None,
) -> dict:
    ss = safety_stock(service_level, daily_mean, daily_sd, lt_mean, lt_sd)
    rop = reorder_point(daily_mean, lt_mean, ss)
    q = eoq(daily_mean * 365, ordering_cost, unit_cost, holding_rate)
    capped = False
    if shelf_life and shelf_life > 0 and daily_mean > 0:
        # never order more than can be sold before it expires (keep 20% margin)
        limit = daily_mean * shelf_life * 0.8
        if q > limit:
            q, capped = limit, True
    q = max(q, daily_mean)  # at least one day of demand
    return {
        "safety_stock": ss, "reorder_point": rop, "eoq": q,
        "order_qty": round_to_moq(q, moq), "shelf_life_capped": capped,
    }
