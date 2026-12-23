"""Supplier performance from purchase-order history."""

from __future__ import annotations

import numpy as np
import pandas as pd


def lead_time_stats(po_lines: pd.DataFrame) -> pd.DataFrame:
    """Actual lead time per supplier from received orders (mean, sd, count)."""
    rec = po_lines.dropna(subset=["received_date"]).drop_duplicates("po_id")
    lt = (rec["received_date"] - rec["order_date"]).dt.days
    g = lt.groupby(rec["supplier_id"])
    return pd.DataFrame({"lt_mean": g.mean(), "lt_sd": g.std(ddof=1).fillna(0.0), "lt_orders": g.size()})


def scorecard(po_lines: pd.DataFrame, suppliers: pd.DataFrame | None = None) -> pd.DataFrame:
    """On-time rate, fill rate, lead time and a weighted score (0-100) per supplier.

    score = 40% on-time delivery + 35% fill rate + 25% lead-time consistency,
    where consistency = 1 - min(1, sd / mean of the actual lead time)."""
    rec = po_lines.dropna(subset=["received_date"])
    orders = rec.drop_duplicates("po_id").copy()
    orders["actual_lt"] = (orders["received_date"] - orders["order_date"]).dt.days
    orders["delay"] = (orders["received_date"] - orders["expected_date"]).dt.days
    orders["on_time"] = orders["delay"] <= 0
    per_order = orders.groupby("supplier_id").agg(
        orders=("po_id", "nunique"), on_time_rate=("on_time", "mean"),
        avg_delay_days=("delay", lambda d: float(np.clip(d, 0, None).mean())),
        lt_mean=("actual_lt", "mean"), lt_sd=("actual_lt", "std"),
    )
    fill = rec.groupby("supplier_id").apply(lambda g: g["received_qty"].sum() / g["qty"].sum(), include_groups=False)
    spend = rec.assign(v=rec["received_qty"] * rec["unit_cost"]).groupby("supplier_id")["v"].sum()
    sc = per_order.join(fill.rename("fill_rate")).join(spend.rename("spend"))
    sc["lt_sd"] = sc["lt_sd"].fillna(0.0)
    consistency = 1 - np.minimum(1, sc["lt_sd"] / sc["lt_mean"].replace(0, np.nan)).fillna(0)
    sc["score"] = (100 * (0.40 * sc["on_time_rate"] + 0.35 * sc["fill_rate"] + 0.25 * consistency)).round(1)
    sc["grade"] = pd.cut(sc["score"], [-1, 70, 80, 90, 101], labels=["D", "C", "B", "A"]).astype(str)
    sc = sc.reset_index()
    if suppliers is not None:
        sc = suppliers[["supplier_id", "name", "promised_lead_time_days"]].merge(sc, on="supplier_id", how="left")
    return sc.sort_values("score", ascending=False).reset_index(drop=True)
