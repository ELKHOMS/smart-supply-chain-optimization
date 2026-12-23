"""Business operations on the database: products, suppliers, stock and purchase orders.

All writes go through these functions so the rules live in one place
(no negative stock, valid PO status changes, receipts linked to PO lines).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .db import PO_STATUSES, POLine, Product, PurchaseOrder, StockMovement, Supplier


class BusinessRuleError(ValueError):
    """An operation that would break a business rule (shown to the user as is)."""


# ---------- suppliers and products ----------

def create_supplier(s: Session, name: str, promised_lead_time_days: int, country: str = "", email: str = "") -> Supplier:
    name = name.strip()
    if not name:
        raise BusinessRuleError("Supplier name is required.")
    if promised_lead_time_days <= 0:
        raise BusinessRuleError("Lead time must be at least 1 day.")
    if s.scalar(select(Supplier).where(Supplier.name == name)):
        raise BusinessRuleError(f"Supplier '{name}' already exists.")
    sup = Supplier(name=name, promised_lead_time_days=int(promised_lead_time_days), country=country, email=email)
    s.add(sup)
    s.commit()
    return sup


def create_product(s: Session, **fields) -> Product:
    sku = str(fields.get("sku", "")).strip().upper()
    if not sku:
        raise BusinessRuleError("SKU is required.")
    if s.scalar(select(Product).where(Product.sku == sku)):
        raise BusinessRuleError(f"SKU '{sku}' already exists.")
    if s.get(Supplier, fields.get("supplier_id")) is None:
        raise BusinessRuleError("Unknown supplier.")
    cost, price = float(fields.get("unit_cost", 0)), float(fields.get("unit_price", 0))
    if cost <= 0:
        raise BusinessRuleError("Unit cost must be positive.")
    if price < cost:
        raise BusinessRuleError("Unit price cannot be below unit cost.")
    sl = float(fields.get("service_level", 0.95))
    if not 0.5 < sl < 1:
        raise BusinessRuleError("Service level must be between 0.5 and 1 (e.g. 0.95).")
    fields = {**fields, "sku": sku, "unit_cost": cost, "unit_price": price, "service_level": sl}
    p = Product(**fields)
    s.add(p)
    s.commit()
    return p


def update_product(s: Session, product_id: int, **changes) -> Product:
    p = s.get(Product, product_id)
    if p is None:
        raise BusinessRuleError(f"Product {product_id} not found.")
    allowed = {"name", "category", "unit_cost", "unit_price", "holding_cost_rate", "ordering_cost",
               "min_order_qty", "shelf_life_days", "service_level", "supplier_id", "active"}
    bad = set(changes) - allowed
    if bad:
        raise BusinessRuleError(f"Cannot change: {', '.join(sorted(bad))}")
    for k, v in changes.items():
        setattr(p, k, v)
    if p.unit_price < p.unit_cost:
        s.rollback()
        raise BusinessRuleError("Unit price cannot be below unit cost.")
    s.commit()
    return p


# ---------- stock ----------

def on_hand(s: Session, product_id: int, as_of: date | None = None) -> float:
    stmt = select(func.coalesce(func.sum(StockMovement.qty), 0.0)).where(StockMovement.product_id == product_id)
    if as_of:
        stmt = stmt.where(StockMovement.day <= as_of)
    return float(s.scalar(stmt))


def on_hand_all(s: Session) -> pd.Series:
    rows = s.execute(select(StockMovement.product_id, func.sum(StockMovement.qty)).group_by(StockMovement.product_id)).all()
    return pd.Series({pid: float(q) for pid, q in rows}, dtype=float)


def on_order_all(s: Session) -> pd.Series:
    rows = s.execute(
        select(POLine.product_id, func.sum(POLine.qty - POLine.received_qty))
        .join(PurchaseOrder)
        .where(PurchaseOrder.status.in_(("submitted", "partially_received")))
        .group_by(POLine.product_id)
    ).all()
    return pd.Series({pid: float(q) for pid, q in rows}, dtype=float)


def record_movement(s: Session, product_id: int, day: date, type_: str, qty: float, note: str = "", commit: bool = True) -> StockMovement:
    if s.get(Product, product_id) is None:
        raise BusinessRuleError(f"Product {product_id} not found.")
    if qty == 0:
        raise BusinessRuleError("Quantity cannot be zero.")
    if type_ in ("sale", "waste") and qty > 0:
        qty = -qty  # outbound movements are stored as negative
    if type_ == "receipt" and qty < 0:
        raise BusinessRuleError("A receipt must add stock.")
    if qty < 0 and on_hand(s, product_id) + qty < -1e-9:
        raise BusinessRuleError(f"Not enough stock: on hand {on_hand(s, product_id):g}, requested {-qty:g}.")
    m = StockMovement(product_id=product_id, day=day, type=type_, qty=float(qty), note=note)
    s.add(m)
    if commit:
        s.commit()
    return m


# ---------- purchase orders ----------

def create_po(s: Session, supplier_id: int, lines: list[dict], order_date: date | None = None) -> PurchaseOrder:
    sup = s.get(Supplier, supplier_id)
    if sup is None:
        raise BusinessRuleError("Unknown supplier.")
    if not lines:
        raise BusinessRuleError("A purchase order needs at least one line.")
    order_date = order_date or date.today()
    po = PurchaseOrder(
        supplier_id=supplier_id, status="draft", order_date=order_date,
        expected_date=order_date + timedelta(days=sup.promised_lead_time_days),
    )
    seen = set()
    for ln in lines:
        p = s.get(Product, int(ln["product_id"]))
        if p is None:
            raise BusinessRuleError(f"Product {ln['product_id']} not found.")
        if p.supplier_id != supplier_id:
            raise BusinessRuleError(f"{p.sku} is not supplied by {sup.name}.")
        if p.id in seen:
            raise BusinessRuleError(f"{p.sku} appears twice on the order.")
        qty = float(ln["qty"])
        if qty <= 0:
            raise BusinessRuleError(f"Quantity for {p.sku} must be positive.")
        if qty < p.min_order_qty:
            raise BusinessRuleError(f"{p.sku}: minimum order quantity is {p.min_order_qty}.")
        seen.add(p.id)
        po.lines.append(POLine(product_id=p.id, qty=qty, unit_cost=float(ln.get("unit_cost", p.unit_cost))))
    s.add(po)
    s.commit()
    return po


_MOVES = {
    "draft": {"submitted", "cancelled"},
    "submitted": {"partially_received", "received", "cancelled"},
    "partially_received": {"partially_received", "received"},
    "received": set(),
    "cancelled": set(),
}


def _move(po: PurchaseOrder, new: str):
    if new not in PO_STATUSES:
        raise BusinessRuleError(f"Unknown status '{new}'.")
    if new not in _MOVES[po.status]:
        raise BusinessRuleError(f"Cannot change a {po.status} order to {new}.")
    po.status = new


def submit_po(s: Session, po_id: int) -> PurchaseOrder:
    po = _get_po(s, po_id)
    _move(po, "submitted")
    s.commit()
    return po


def cancel_po(s: Session, po_id: int) -> PurchaseOrder:
    po = _get_po(s, po_id)
    _move(po, "cancelled")
    s.commit()
    return po


def receive_po(s: Session, po_id: int, received: dict[int, float] | None = None, day: date | None = None) -> PurchaseOrder:
    """Receive goods. `received` maps product_id to quantity; default = everything outstanding."""
    po = _get_po(s, po_id)
    if po.status not in ("submitted", "partially_received"):
        raise BusinessRuleError(f"Only submitted orders can be received (this one is {po.status}).")
    day = day or date.today()
    if day < po.order_date:
        raise BusinessRuleError("Receipt date cannot be before the order date.")
    for ln in po.lines:
        outstanding = ln.qty - ln.received_qty
        qty = outstanding if received is None else float(received.get(ln.product_id, 0))
        if qty < 0 or qty > outstanding + 1e-9:
            raise BusinessRuleError(f"Line {ln.product.sku}: can receive between 0 and {outstanding:g}.")
        if qty > 0:
            ln.received_qty += qty
            s.add(StockMovement(product_id=ln.product_id, day=day, type="receipt", qty=qty, po_line_id=ln.id, note=f"PO {po.id}"))
    done = all(ln.received_qty >= ln.qty - 1e-9 for ln in po.lines)
    _move(po, "received" if done else "partially_received")
    po.received_date = day
    s.commit()
    return po


def close_short(s: Session, po_id: int) -> PurchaseOrder:
    """Accept a partial delivery as final (supplier will not send the rest)."""
    po = _get_po(s, po_id)
    if po.status != "partially_received":
        raise BusinessRuleError("Only partially received orders can be closed short.")
    po.status = "received"
    s.commit()
    return po


def _get_po(s: Session, po_id: int) -> PurchaseOrder:
    po = s.get(PurchaseOrder, po_id)
    if po is None:
        raise BusinessRuleError(f"Purchase order {po_id} not found.")
    return po


# ---------- frames for analytics ----------

def products_frame(s: Session) -> pd.DataFrame:
    rows = s.execute(select(Product, Supplier.name).join(Supplier)).all()
    return pd.DataFrame([
        {"product_id": p.id, "sku": p.sku, "name": p.name, "category": p.category, "unit_cost": p.unit_cost,
         "unit_price": p.unit_price, "holding_cost_rate": p.holding_cost_rate, "ordering_cost": p.ordering_cost,
         "min_order_qty": p.min_order_qty, "shelf_life_days": p.shelf_life_days, "service_level": p.service_level,
         "supplier_id": p.supplier_id, "supplier": sname, "active": p.active}
        for p, sname in rows
    ])


def movements_frame(s: Session, types: tuple[str, ...] | None = None) -> pd.DataFrame:
    stmt = select(StockMovement.product_id, StockMovement.day, StockMovement.type, StockMovement.qty)
    if types:
        stmt = stmt.where(StockMovement.type.in_(types))
    df = pd.DataFrame(s.execute(stmt).all(), columns=["product_id", "day", "type", "qty"])
    df["day"] = pd.to_datetime(df["day"])
    return df


def po_lines_frame(s: Session) -> pd.DataFrame:
    rows = s.execute(
        select(PurchaseOrder.id, PurchaseOrder.supplier_id, Supplier.name, PurchaseOrder.status, PurchaseOrder.order_date,
               PurchaseOrder.expected_date, PurchaseOrder.received_date, POLine.product_id, POLine.qty, POLine.received_qty,
               POLine.unit_cost)
        .join(Supplier).join(POLine)
    ).all()
    df = pd.DataFrame(rows, columns=["po_id", "supplier_id", "supplier", "status", "order_date", "expected_date",
                                     "received_date", "product_id", "qty", "received_qty", "unit_cost"])
    for c in ("order_date", "expected_date", "received_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def suppliers_frame(s: Session) -> pd.DataFrame:
    rows = s.execute(select(Supplier)).scalars().all()
    return pd.DataFrame([{"supplier_id": x.id, "name": x.name, "country": x.country,
                          "promised_lead_time_days": x.promised_lead_time_days, "email": x.email} for x in rows])


def load_inputs(s: Session):
    from .analytics.engine import Inputs

    return Inputs(products_frame(s), suppliers_frame(s), movements_frame(s), po_lines_frame(s))


def draft_pos_from_plan(s: Session, approved: pd.DataFrame, order_date: date, qty_col: str = "approved_qty") -> list[PurchaseOrder]:
    """Create one draft purchase order per supplier from approved recommendation lines."""
    pos = []
    for sup_id, g in approved[approved[qty_col] > 0].groupby("supplier_id"):
        lines = [{"product_id": int(r.product_id), "qty": float(getattr(r, qty_col))} for r in g.itertuples()]
        pos.append(create_po(s, int(sup_id), lines, order_date))
    return pos
