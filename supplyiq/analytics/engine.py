"""Builds the inventory plan: forecast, policy, risk and recommendation for every product."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import demand as dm
from .forecast import forecast
from .policy import abc_class, policy_for_product, round_to_moq, xyz_class
from .suppliers import lead_time_stats


@dataclass
class Inputs:
    products: pd.DataFrame
    suppliers: pd.DataFrame
    movements: pd.DataFrame
    po_lines: pd.DataFrame


def stockout_probability(available: float, daily_mean: float, daily_sd: float, horizon_days: float) -> float:
    """P(demand over the horizon > available stock), demand ~ Normal(d·h, σ·√h)."""
    if horizon_days <= 0:
        return 0.0
    mu, sd = daily_mean * horizon_days, daily_sd * np.sqrt(horizon_days)
    if sd <= 0:
        return float(mu > available)
    return float(1 - norm.cdf(available, loc=mu, scale=sd))


def projected_stockout_date(on_hand: float, arrivals: pd.Series, fc: pd.DataFrame) -> pd.Timestamp | None:
    """First forecast day on which stock (plus expected arrivals) runs out."""
    stock = on_hand
    for day, f in zip(fc["day"], fc["forecast"], strict=True):
        stock += float(arrivals.get(day, 0.0))
        stock -= f
        if stock < 0:
            return day
    return None


def build_plan(inp: Inputs, horizon: int = 28) -> tuple[pd.DataFrame, dict[int, tuple[pd.DataFrame, dict]]]:
    panel = dm.daily_panel(inp.movements)
    as_of = panel["day"].max()
    lt = lead_time_stats(inp.po_lines)
    sup = inp.suppliers.set_index("supplier_id")
    on_hand = panel[panel["day"] == as_of].set_index("product_id")["closing_stock"]
    open_lines = inp.po_lines[inp.po_lines["status"].isin(["submitted", "partially_received"])].copy()
    open_lines["outstanding"] = open_lines["qty"] - open_lines["received_qty"]
    year = panel[panel["day"] > as_of - pd.Timedelta(days=365)]
    revenue = year.groupby("product_id")["sales"].sum() * inp.products.set_index("product_id")["unit_price"]
    abc = abc_class(revenue.fillna(0))
    service = dm.service_metrics(panel).set_index("product_id")

    rows, forecasts = [], {}
    for p in inp.products[inp.products["active"].astype(bool)].itertuples(index=False):
        series = dm.demand_series(panel, p.product_id)
        fc, info = forecast(series, horizon)
        forecasts[p.product_id] = (fc, info)
        d_mean = float(fc["forecast"].mean())
        d_sd = max(float(info["error_sd"]), 1e-6)
        promised = float(sup.loc[p.supplier_id, "promised_lead_time_days"])
        if p.supplier_id in lt.index and lt.loc[p.supplier_id, "lt_orders"] >= 3:
            lt_mean, lt_sd = float(lt.loc[p.supplier_id, "lt_mean"]), float(lt.loc[p.supplier_id, "lt_sd"])
        else:
            lt_mean, lt_sd = promised, 0.25 * promised
        shelf = None if pd.isna(p.shelf_life_days) else float(p.shelf_life_days)
        pol = policy_for_product(d_mean, d_sd, lt_mean, lt_sd, p.service_level, p.unit_cost,
                                 p.holding_cost_rate, p.ordering_cost, int(p.min_order_qty), shelf)
        oh = float(on_hand.get(p.product_id, 0.0))
        mine = open_lines[open_lines["product_id"] == p.product_id]
        oo = float(mine["outstanding"].sum())
        delay = max(lt_mean - promised, 0)
        arrivals = mine.groupby(mine["expected_date"] + pd.Timedelta(days=round(delay)))["outstanding"].sum()
        arriving_soon = float(arrivals[arrivals.index <= as_of + pd.Timedelta(days=lt_mean)].sum())
        p_out = stockout_probability(oh + arriving_soon, d_mean, d_sd, lt_mean)
        position = oh + oo
        cover = oh / d_mean if d_mean > 0 else np.inf
        if oh <= 0:
            status = "out of stock"
        elif p_out >= 0.5:
            status = "critical"
        elif position <= pol["reorder_point"]:
            status = "reorder"
        elif cover > max(90, 3 * pol["order_qty"] / max(d_mean, 1e-9)) or (shelf and cover > shelf):
            status = "excess"
        else:
            status = "ok"
        rec_qty = 0
        if position <= pol["reorder_point"]:
            need = pol["reorder_point"] - position + d_mean
            rec_qty = round_to_moq(max(pol["order_qty"], need), int(p.min_order_qty))
            if shelf:
                rec_qty = min(rec_qty, round_to_moq(d_mean * shelf * 0.8, int(p.min_order_qty)) or int(p.min_order_qty))
        so_date = projected_stockout_date(oh, arrivals, fc)
        rows.append({
            "product_id": p.product_id, "sku": p.sku, "name": p.name, "category": p.category,
            "supplier_id": p.supplier_id, "supplier": sup.loc[p.supplier_id, "name"],
            "on_hand": oh, "on_order": oo, "daily_demand": d_mean, "demand_sd": d_sd,
            "forecast_method": info["method"], "forecast_wape": info["backtest_wape"],
            "lead_time_mean": lt_mean, "lead_time_sd": lt_sd, "service_level": p.service_level,
            "safety_stock": pol["safety_stock"], "reorder_point": pol["reorder_point"],
            "eoq": pol["eoq"], "order_qty": pol["order_qty"], "shelf_life_capped": pol["shelf_life_capped"],
            "days_of_cover": cover, "stock_value": oh * p.unit_cost,
            "stockout_prob": p_out, "projected_stockout": so_date, "status": status,
            "recommended_qty": rec_qty, "recommended_value": rec_qty * p.unit_cost,
            "unit_cost": p.unit_cost, "unit_price": p.unit_price, "min_order_qty": int(p.min_order_qty),
            "abc": abc.get(p.product_id, "C"), "xyz": xyz_class(pd.Series([dm.weekly_cv(series)])).iloc[0],
            "stockout_days_365": int(service["stockout_days"].get(p.product_id, 0)),
            "est_fill_rate_365": float(service["est_fill_rate"].get(p.product_id, 1.0)),
        })
    plan = pd.DataFrame(rows)
    plan.attrs["as_of"] = as_of
    return plan, forecasts


def allocate_budget(plan: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Fit recommended orders into a budget. Highest stockout risk first, then A items,
    then margin. Lines that do not fit are cut to the largest MOQ multiple that fits."""
    recs = plan[plan["recommended_qty"] > 0].copy()
    if recs.empty:
        return recs.assign(approved_qty=0, approved_value=0.0)
    recs["margin"] = recs["unit_price"] - recs["unit_cost"]
    recs["abc_rank"] = recs["abc"].map({"A": 0, "B": 1, "C": 2})
    recs = recs.sort_values(["stockout_prob", "abc_rank", "margin"], ascending=[False, True, False])
    left, approved = float(budget), []
    for r in recs.itertuples():
        affordable = int(left // r.unit_cost)
        qty = min(r.recommended_qty, affordable - affordable % r.min_order_qty)
        approved.append(qty)
        left -= qty * r.unit_cost
    recs["approved_qty"] = approved
    recs["approved_value"] = recs["approved_qty"] * recs["unit_cost"]
    return recs.drop(columns=["abc_rank"])


def kpis(plan: pd.DataFrame, panel: pd.DataFrame, products: pd.DataFrame) -> dict:
    as_of = panel["day"].max()
    year = panel[panel["day"] > as_of - pd.Timedelta(days=365)].merge(products[["product_id", "unit_cost"]], on="product_id")
    cogs = float((year["sales"] * year["unit_cost"]).sum())
    avg_inv = float((year["closing_stock"] * year["unit_cost"]).sum() / 365)
    return {
        "as_of": as_of,
        "inventory_value": float(plan["stock_value"].sum()),
        "skus": int(len(plan)),
        "at_risk": int(plan["status"].isin(["out of stock", "critical"]).sum()),
        "to_reorder": int((plan["recommended_qty"] > 0).sum()),
        "excess": int((plan["status"] == "excess").sum()),
        "turnover": cogs / avg_inv if avg_inv > 0 else float("nan"),
        "fill_rate_365": float(np.average(plan["est_fill_rate_365"], weights=plan["daily_demand"].clip(lower=1e-6))),
    }
