"""Load demo or user data into the database."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import delete, insert
from sqlalchemy.orm import Session

from .db import POLine, Product, PurchaseOrder, StockMovement, Supplier

TABLE_ORDER = ["suppliers", "products", "purchase_orders", "po_lines", "stock_movements"]
REQUIRED = {
    "suppliers": ["supplier_id", "name", "promised_lead_time_days"],
    "products": ["product_id", "sku", "name", "category", "unit_cost", "unit_price", "supplier_id"],
    "purchase_orders": ["po_id", "supplier_id", "status", "order_date", "expected_date"],
    "po_lines": ["po_id", "product_id", "qty", "unit_cost"],
    "stock_movements": ["product_id", "day", "type", "qty"],
}


class ImportError_(ValueError):
    pass


def validate_frames(frames: dict[str, pd.DataFrame]) -> None:
    for name in TABLE_ORDER:
        if name not in frames:
            raise ImportError_(f"Missing table '{name}'.")
        missing = [c for c in REQUIRED[name] if c not in frames[name].columns]
        if missing:
            raise ImportError_(f"Table '{name}' is missing columns: {', '.join(missing)}")
    sup_ids = set(frames["suppliers"]["supplier_id"])
    bad = set(frames["products"]["supplier_id"]) - sup_ids
    if bad:
        raise ImportError_(f"Products refer to unknown supplier ids: {sorted(bad)[:5]}")
    prod_ids = set(frames["products"]["product_id"])
    bad = set(frames["stock_movements"]["product_id"]) - prod_ids
    if bad:
        raise ImportError_(f"Stock movements refer to unknown product ids: {sorted(bad)[:5]}")
    if (frames["products"]["unit_price"] < frames["products"]["unit_cost"]).any():
        raise ImportError_("Some products have a price below cost.")
    types = set(frames["stock_movements"]["type"]) - {"receipt", "sale", "waste", "adjustment"}
    if types:
        raise ImportError_(f"Unknown movement types: {sorted(types)}")


def _records(df: pd.DataFrame, date_cols=()) -> list[dict]:
    df = df.copy()
    for c in date_cols:
        if c in df:
            df[c] = pd.to_datetime(df[c]).dt.date
            df[c] = df[c].astype(object).where(df[c].notna(), None)
    df = df.astype(object).where(df.notna(), None)
    return df.to_dict(orient="records")


def load_frames(s: Session, frames: dict[str, pd.DataFrame], replace: bool = True) -> dict[str, int]:
    validate_frames(frames)
    if replace:
        for model in (StockMovement, POLine, PurchaseOrder, Product, Supplier):
            s.execute(delete(model))
    sup = frames["suppliers"].rename(columns={"supplier_id": "id"})
    prod = frames["products"].rename(columns={"product_id": "id"})
    pos = frames["purchase_orders"].rename(columns={"po_id": "id"})
    lines = frames["po_lines"].copy()
    lines.insert(0, "id", range(1, len(lines) + 1))
    if "received_qty" not in lines:
        lines["received_qty"] = 0.0
    mv = frames["stock_movements"].copy()
    if "note" not in mv:
        mv["note"] = ""
    keep = lambda df, model: df[[c for c in df.columns if c in model.__table__.columns]]  # noqa: E731
    s.execute(insert(Supplier), _records(keep(sup, Supplier)))
    s.execute(insert(Product), _records(keep(prod, Product)))
    if len(pos):
        s.execute(insert(PurchaseOrder), _records(keep(pos, PurchaseOrder), ("order_date", "expected_date", "received_date")))
        s.execute(insert(POLine), _records(keep(lines, POLine)))
    s.execute(insert(StockMovement), _records(keep(mv, StockMovement), ("day",)))
    s.commit()
    return {k: len(v) for k, v in frames.items()}


def read_folder(folder: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for name in TABLE_ORDER:
        path = Path(folder) / f"{name}.csv"
        if not path.exists():
            raise ImportError_(f"{path.name} not found in {folder}")
        frames[name] = pd.read_csv(path)
    return frames


def write_folder(frames: dict[str, pd.DataFrame], folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(folder / f"{name}.csv", index=False)
