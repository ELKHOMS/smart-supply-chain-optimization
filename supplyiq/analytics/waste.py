"""Waste, holding cost, dead and excess stock."""

from __future__ import annotations

import numpy as np
import pandas as pd


def waste_report(panel: pd.DataFrame, products: pd.DataFrame, days: int = 365) -> pd.DataFrame:
    last = panel["day"].max()
    recent = panel[panel["day"] > last - pd.Timedelta(days=days)]
    g = recent.groupby("product_id").agg(sold=("sales", "sum"), wasted=("waste", "sum"),
                                         avg_stock=("closing_stock", "mean"))
    out = products[["product_id", "sku", "name", "category", "unit_cost", "holding_cost_rate", "shelf_life_days"]].merge(
        g, left_on="product_id", right_index=True, how="left").fillna({"sold": 0, "wasted": 0, "avg_stock": 0})
    out["waste_rate"] = np.where(out["sold"] + out["wasted"] > 0, out["wasted"] / (out["sold"] + out["wasted"]), 0.0)
    out["waste_cost"] = out["wasted"] * out["unit_cost"]
    out["holding_cost"] = out["avg_stock"] * out["unit_cost"] * out["holding_cost_rate"] * days / 365
    return out.sort_values("waste_cost", ascending=False).reset_index(drop=True)


def monthly_waste(panel: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    df = panel.merge(products[["product_id", "category", "unit_cost"]], on="product_id")
    df["waste_cost"] = df["waste"] * df["unit_cost"]
    df["month"] = df["day"].dt.to_period("M").dt.to_timestamp()
    return df.groupby(["month", "category"], as_index=False)["waste_cost"].sum()


def dead_and_excess(plan: pd.DataFrame, panel: pd.DataFrame, no_sale_days: int = 60, cover_days: int = 90) -> pd.DataFrame:
    last = panel["day"].max()
    sold_recently = panel[(panel["day"] > last - pd.Timedelta(days=no_sale_days)) & (panel["sales"] > 0)]["product_id"].unique()
    df = plan[["product_id", "sku", "name", "on_hand", "days_of_cover", "stock_value"]].copy()
    df["dead_stock"] = ~df["product_id"].isin(sold_recently) & (df["on_hand"] > 0)
    df["excess"] = df["days_of_cover"] > cover_days
    return df[df["dead_stock"] | df["excess"]]
