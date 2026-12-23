"""SYNTHETIC demo data: a fictional grocery distributor.

Supplier and product names are invented. Demand, lead times and deliveries are
simulated with fixed random seeds so the demo is reproducible. Nothing here is
real company data, and the app labels it as synthetic everywhere.

The history is produced by simulating a simple "current" policy (re-order a
month of stock when it looks low) so the data contains realistic problems:
stockouts, late and short deliveries, overstock and expired perishables.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

START = date(2024, 1, 1)
DAYS = 731  # 2024-01-01 .. 2025-12-31

SUPPLIERS = [
    # name, country, promised lead time, real mean delay, delay sd, on-time prob, fill rate
    ("Delta Fresh Farms", "Egypt", 2, 0.3, 0.8, 0.88, 0.97),
    ("Nile Valley Dairy", "Egypt", 3, 0.8, 1.2, 0.80, 0.95),
    ("Pharaoh Beverages", "Egypt", 7, 0.5, 1.5, 0.85, 0.98),
    ("Alexandria Snacks Trading", "Egypt", 10, 2.5, 3.0, 0.62, 0.90),
    ("Giza Home Supplies", "Egypt", 14, 1.0, 2.5, 0.78, 0.96),
    ("Mediterranean Care Imports", "Greece", 21, 4.0, 5.0, 0.55, 0.88),
    ("Red Sea Packaging", "Egypt", 5, 0.2, 0.7, 0.93, 0.99),
]

CATALOG = {
    # category: (supplier index, shelf life or None, items)
    "Fresh produce": (0, 7, ["Tomatoes 1kg", "Cucumbers 1kg", "Potatoes 2kg", "Onions 2kg", "Bananas 1kg", "Oranges 2kg"]),
    "Dairy": (1, 14, ["Full-cream milk 1L", "Low-fat milk 1L", "Plain yoghurt 4-pack", "White cheese 500g", "Butter 200g", "Cream 250ml"]),
    "Beverages": (2, None, ["Mineral water 1.5L x6", "Orange juice 1L", "Cola 330ml x6", "Iced tea 1L", "Mango juice 1L", "Sparkling water 1L"]),
    "Snacks": (3, 180, ["Potato chips 150g", "Salted peanuts 200g", "Chocolate wafer 6-pack", "Date bars 12-pack", "Crackers 300g", "Mixed nuts 250g"]),
    "Household": (4, None, ["Dish soap 1L", "Laundry powder 3kg", "Glass cleaner 500ml", "Garbage bags 30", "Kitchen towels 4", "Bleach 2L"]),
    "Personal care": (5, None, ["Shampoo 400ml", "Toothpaste 125ml", "Shower gel 500ml", "Hand soap 4-pack", "Deodorant 150ml", "Razor blades 5"]),
    "Packaging": (6, None, ["Paper bags 100", "Cling film 30m", "Foil 25m", "Food boxes 50", "Plastic cups 100", "Napkins 500"]),
}

WEEKLY = np.array([1.00, 0.95, 0.95, 1.00, 1.20, 1.30, 1.10])  # Mon..Sun


@dataclass
class _Batch:
    qty: float
    expires: int | None  # day index


def generate(seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    suppliers = pd.DataFrame(
        [{"supplier_id": i + 1, "name": n, "country": c, "promised_lead_time_days": lt, "email": ""}
         for i, (n, c, lt, *_) in enumerate(SUPPLIERS)]
    )
    prods = []
    for cat, (sup_idx, shelf, items) in CATALOG.items():
        for item in items:
            pid = len(prods) + 1
            base = float(np.round(rng.lognormal(np.log(25 if cat in ("Fresh produce", "Dairy", "Beverages") else 9), 0.6), 2))
            cost = float(np.round(rng.uniform(8, 120), 2))
            margin = rng.uniform(0.18, 0.55)
            prods.append({
                "product_id": pid, "sku": f"{cat[:3].upper()}-{pid:03d}", "name": item, "category": cat,
                "unit_cost": cost, "unit_price": float(np.round(cost * (1 + margin), 2)),
                "holding_cost_rate": 0.35 if shelf and shelf <= 14 else 0.25,
                "ordering_cost": float(rng.choice([80, 120, 150, 200])),
                "min_order_qty": int(rng.choice([1, 6, 12, 24])),
                "shelf_life_days": shelf, "service_level": 0.97 if cat in ("Fresh produce", "Dairy") else 0.95,
                "supplier_id": sup_idx + 1, "active": True,
                "_base": base, "_trend": rng.normal(0.08, 0.12), "_amp": rng.uniform(0.05, 0.35), "_phase": rng.uniform(0, 365),
                "_disp": rng.uniform(4, 15),
            })
    products = pd.DataFrame(prods)

    movements, po_rows, line_rows = [], [], []
    po_id = 0
    for p in prods:
        sup = SUPPLIERS[p["supplier_id"] - 1]
        promised, delay_mu, delay_sd, on_time_p, fill_mu = sup[2], sup[3], sup[4], sup[5], sup[6]
        shelf = p["shelf_life_days"]
        t = np.arange(DAYS)
        doy = np.array([(START + timedelta(days=int(i))).timetuple().tm_yday for i in t])
        dow = np.array([(START + timedelta(days=int(i))).weekday() for i in t])
        lam = (p["_base"] * WEEKLY[dow] * (1 + p["_amp"] * np.sin(2 * np.pi * (doy - p["_phase"]) / 365))
               * (1 + p["_trend"] * t / 365))
        promo = rng.random(DAYS) < 0.015
        lam = np.where(promo, lam * 2.2, lam).clip(0.05)
        demand = rng.poisson(rng.gamma(p["_disp"], lam / p["_disp"]))

        batches = [_Batch(round(p["_base"] * 20), None if shelf is None else shelf)]
        movements.append((p["product_id"], START, "adjustment", float(batches[0].qty), "Opening balance"))
        pipeline: list[tuple[int, float, int]] = []  # (arrival day, qty, line index)
        naive_rop = p["_base"] * (promised + 3) * 1.1
        cover_days = 30 if shelf is None or shelf > 60 else shelf * 1.2
        naive_qty = max(p["min_order_qty"], int(np.ceil(p["_base"] * cover_days / p["min_order_qty"]) * p["min_order_qty"]))
        for d in range(DAYS):
            today = START + timedelta(days=d)
            for arr in [x for x in pipeline if x[0] == d]:
                pipeline.remove(arr)
                batches.append(_Batch(arr[1], None if shelf is None else d + shelf))
                movements.append((p["product_id"], today, "receipt", float(arr[1]), f"PO {line_rows[arr[2]]['po_id']}"))
            if shelf is not None:
                expired = [b for b in batches if b.expires is not None and b.expires <= d and b.qty > 0]
                for b in expired:
                    movements.append((p["product_id"], today, "waste", -float(b.qty), "Expired"))
                    b.qty = 0
                batches = [b for b in batches if b.qty > 0]
            want, sold = float(demand[d]), 0.0
            for b in batches:  # FIFO
                take = min(b.qty, want - sold)
                b.qty -= take
                sold += take
                if sold >= want:
                    break
            batches = [b for b in batches if b.qty > 0]
            if sold > 0:
                movements.append((p["product_id"], today, "sale", -sold, ""))
            if rng.random() < 0.002 and sum(b.qty for b in batches) > 5:  # damage / count correction
                lost = float(min(rng.integers(1, 5), batches[0].qty))
                batches[0].qty -= lost
                movements.append((p["product_id"], today, "waste", -lost, "Damaged"))
            position = sum(b.qty for b in batches) + sum(x[1] for x in pipeline)
            if position < naive_rop and d < DAYS - 1:
                po_id += 1
                late = rng.random() > on_time_p
                actual = promised + (max(1, round(abs(rng.normal(delay_mu + 1, delay_sd)))) if late else 0)
                fill = 1.0 if rng.random() < 0.85 else float(np.clip(rng.normal(fill_mu - 0.1, 0.08), 0.5, 0.99))
                got = float(np.floor(naive_qty * fill))
                arrival = d + int(actual)
                received = arrival < DAYS
                po_rows.append({
                    "po_id": po_id, "supplier_id": p["supplier_id"],
                    "status": "received" if received else "submitted",
                    "order_date": today, "expected_date": today + timedelta(days=promised),
                    "received_date": START + timedelta(days=arrival) if received else None,
                })
                line_rows.append({"po_id": po_id, "product_id": p["product_id"], "qty": float(naive_qty),
                                  "unit_cost": p["unit_cost"], "received_qty": got if received else 0.0})
                if received:
                    pipeline.append((arrival, got, len(line_rows) - 1))
                else:
                    pipeline.append((10**9, float(naive_qty), len(line_rows) - 1))

    mv = pd.DataFrame(movements, columns=["product_id", "day", "type", "qty", "note"])
    return {
        "suppliers": suppliers,
        "products": products.drop(columns=[c for c in products.columns if c.startswith("_")]),
        "purchase_orders": pd.DataFrame(po_rows),
        "po_lines": pd.DataFrame(line_rows),
        "stock_movements": mv,
    }
