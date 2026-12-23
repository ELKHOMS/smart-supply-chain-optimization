"""Replay a year of demand under two re-order policies and compare their costs.

- "current": the rule the demo company used (re-order about a month of stock, or
  1.2 × shelf life for perishables, when stock looks low).
- "optimized": reorder point with safety stock + EOQ (capped by shelf life).

Both policies see the same daily demand and draw lead times and delivery fill
rates from the same supplier history (same random seed). Parameters are computed
only from data before each day (trailing 90 days; lead times from the year
before the simulated year), so the comparison does not look ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .policy import policy_for_product, round_to_moq


def _params(policy: str, hist: np.ndarray, prod, lt_mean: float, lt_sd: float, promised: float) -> tuple[float, float]:
    d = float(hist.mean()) if len(hist) else 0.0
    sd = float(hist.std(ddof=1)) if len(hist) > 1 else 0.0
    shelf = None if pd.isna(prod.shelf_life_days) else float(prod.shelf_life_days)
    if policy == "current":
        rop = d * (promised + 3) * 1.1
        cover = 30 if shelf is None or shelf > 60 else shelf * 1.2
        return rop, round_to_moq(d * cover, int(prod.min_order_qty))
    pol = policy_for_product(d, sd, lt_mean, lt_sd, prod.service_level, prod.unit_cost, prod.holding_cost_rate,
                             prod.ordering_cost, int(prod.min_order_qty), shelf)
    return pol["reorder_point"], pol["order_qty"]


def simulate_product(demand: pd.Series, prod, lt_samples: np.ndarray, fill_samples: np.ndarray, promised: float,
                     policy: str, start: pd.Timestamp, days: int = 365, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    lt_mean = float(lt_samples.mean()) if len(lt_samples) else promised
    lt_sd = float(lt_samples.std(ddof=1)) if len(lt_samples) > 1 else 0.25 * promised
    shelf = None if pd.isna(prod.shelf_life_days) else int(prod.shelf_life_days)
    sim_days = pd.date_range(start, periods=days, freq="D")
    hist_all = demand
    d0 = float(hist_all[hist_all.index < start].iloc[-90:].mean())
    rop, q = _params(policy, hist_all[hist_all.index < start].iloc[-90:].to_numpy(), prod, lt_mean, lt_sd, promised)
    batches = [[max(rop + q / 2, d0 * 7), None if shelf is None else shelf]]  # [qty, expires_on_day_index]
    pipeline: list[tuple[int, float]] = []
    held_value = sold = lost = wasted = 0.0
    orders = 0
    for i, day in enumerate(sim_days):
        if i % 30 == 0 and i > 0:
            rop, q = _params(policy, hist_all[hist_all.index < day].iloc[-90:].to_numpy(), prod, lt_mean, lt_sd, promised)
        for arr in [a for a in pipeline if a[0] == i]:
            pipeline.remove(arr)
            batches.append([arr[1], None if shelf is None else i + shelf])
        if shelf is not None:
            for b in batches:
                if b[1] is not None and b[1] <= i and b[0] > 0:
                    wasted += b[0]
                    b[0] = 0
        want = float(demand.get(day, 0.0))
        got = 0.0
        for b in batches:
            take = min(b[0], want - got)
            b[0] -= take
            got += take
            if got >= want:
                break
        batches = [b for b in batches if b[0] > 0]
        sold += got
        lost += want - got
        stock = sum(b[0] for b in batches)
        held_value += stock * prod.unit_cost
        if stock + sum(a[1] for a in pipeline) <= rop and q > 0:
            lt = int(rng.choice(lt_samples)) if len(lt_samples) else int(promised)
            fill = float(rng.choice(fill_samples)) if len(fill_samples) else 1.0
            pipeline.append((i + max(lt, 1), np.floor(q * fill)))
            orders += 1
    margin = prod.unit_price - prod.unit_cost
    holding = held_value * prod.holding_cost_rate / 365
    return {
        "product_id": prod.product_id, "policy": policy, "demand": sold + lost, "sold": sold, "lost_units": lost,
        "fill_rate": sold / (sold + lost) if sold + lost else 1.0, "orders": orders,
        "avg_inventory_value": held_value / days, "holding_cost": holding,
        "ordering_cost": orders * prod.ordering_cost, "waste_units": wasted, "waste_cost": wasted * prod.unit_cost,
        "lost_margin": lost * margin,
    }


def compare_policies(demand_by_product: dict[int, pd.Series], products: pd.DataFrame, po_lines: pd.DataFrame,
                     suppliers: pd.DataFrame, start: pd.Timestamp, days: int = 365) -> pd.DataFrame:
    rec = po_lines.dropna(subset=["received_date"]).copy()
    rec = rec[rec["order_date"] < start]  # supplier behaviour known before the simulated year
    rec["lt"] = (rec["received_date"] - rec["order_date"]).dt.days
    rec["fill"] = rec["received_qty"] / rec["qty"]
    promised = suppliers.set_index("supplier_id")["promised_lead_time_days"]
    rows = []
    for prod in products.itertuples(index=False):
        if prod.product_id not in demand_by_product:
            continue
        r = rec[rec["supplier_id"] == prod.supplier_id]
        for pol in ("current", "optimized"):
            rows.append(simulate_product(demand_by_product[prod.product_id], prod, r["lt"].to_numpy(), r["fill"].to_numpy(),
                                         float(promised[prod.supplier_id]), pol, start, days, seed=int(prod.product_id)))
    out = pd.DataFrame(rows)
    out["total_cost"] = out[["holding_cost", "ordering_cost", "waste_cost", "lost_margin"]].sum(axis=1)
    return out


def summarize(sim: pd.DataFrame) -> pd.DataFrame:
    agg = sim.groupby("policy")[["demand", "sold", "lost_units", "orders", "avg_inventory_value", "holding_cost",
                                 "ordering_cost", "waste_units", "waste_cost", "lost_margin", "total_cost"]].sum()
    agg["fill_rate"] = agg["sold"] / agg["demand"]
    return agg.T
