"""REST API. Run: uvicorn supplyiq.api:app --reload"""

from __future__ import annotations

from datetime import date
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import __version__
from . import services as sv
from .analytics.engine import allocate_budget, build_plan
from .analytics.suppliers import scorecard
from .config import DB_URL
from .db import PurchaseOrder, make_session_factory

app = FastAPI(title="SupplyIQ API", version=__version__)


@lru_cache(maxsize=1)
def sessions():
    return make_session_factory(DB_URL)


class SupplierIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    promised_lead_time_days: int = Field(..., ge=1, le=365)
    country: str = ""
    email: str = ""


class ProductIn(BaseModel):
    sku: str = Field(..., min_length=1, max_length=40)
    name: str = Field(..., min_length=1, max_length=160)
    category: str = Field(..., min_length=1)
    unit_cost: float = Field(..., gt=0)
    unit_price: float = Field(..., gt=0)
    supplier_id: int
    holding_cost_rate: float = Field(0.25, gt=0, lt=2)
    ordering_cost: float = Field(150.0, ge=0)
    min_order_qty: int = Field(1, ge=1)
    shelf_life_days: int | None = Field(None, ge=1)
    service_level: float = Field(0.95, gt=0.5, lt=1)


class MovementIn(BaseModel):
    product_id: int
    day: date
    type: str = Field(..., pattern="^(sale|waste|adjustment)$")
    qty: float
    note: str = ""


class POLineIn(BaseModel):
    product_id: int
    qty: float = Field(..., gt=0)


class POIn(BaseModel):
    supplier_id: int
    order_date: date | None = None
    lines: list[POLineIn] = Field(..., min_length=1)


class ReceiveIn(BaseModel):
    day: date | None = None
    quantities: dict[int, float] | None = None


def _run(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except sv.BusinessRuleError as exc:
        status = 404 if "not found" in str(exc) else 422
        raise HTTPException(status, str(exc)) from exc


def _po_out(po: PurchaseOrder) -> dict:
    return {"id": po.id, "supplier_id": po.supplier_id, "status": po.status, "order_date": po.order_date,
            "expected_date": po.expected_date, "received_date": po.received_date,
            "lines": [{"product_id": ln.product_id, "qty": ln.qty, "received_qty": ln.received_qty, "unit_cost": ln.unit_cost}
                      for ln in po.lines]}


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


@app.get("/suppliers")
def list_suppliers():
    with sessions()() as s:
        return sv.suppliers_frame(s).to_dict(orient="records")


@app.post("/suppliers", status_code=201)
def add_supplier(body: SupplierIn):
    with sessions()() as s:
        sup = _run(sv.create_supplier, s, **body.model_dump())
        return {"id": sup.id, "name": sup.name}


@app.get("/products")
def list_products(category: str | None = None):
    with sessions()() as s:
        df = sv.products_frame(s)
        if category:
            df = df[df["category"] == category]
        oh = sv.on_hand_all(s)
        df["on_hand"] = df["product_id"].map(oh).fillna(0.0)
        return df.astype(object).where(df.notna(), None).to_dict(orient="records")


@app.post("/products", status_code=201)
def add_product(body: ProductIn):
    with sessions()() as s:
        p = _run(sv.create_product, s, **body.model_dump())
        return {"id": p.id, "sku": p.sku}


@app.post("/movements", status_code=201)
def add_movement(body: MovementIn):
    with sessions()() as s:
        m = _run(sv.record_movement, s, body.product_id, body.day, body.type, body.qty, body.note)
        return {"id": m.id, "on_hand": sv.on_hand(s, body.product_id)}


@app.post("/purchase-orders", status_code=201)
def add_po(body: POIn):
    with sessions()() as s:
        po = _run(sv.create_po, s, body.supplier_id, [ln.model_dump() for ln in body.lines], body.order_date)
        return _po_out(po)


@app.post("/purchase-orders/{po_id}/submit")
def submit(po_id: int):
    with sessions()() as s:
        return _po_out(_run(sv.submit_po, s, po_id))


@app.post("/purchase-orders/{po_id}/receive")
def receive(po_id: int, body: ReceiveIn):
    with sessions()() as s:
        return _po_out(_run(sv.receive_po, s, po_id, body.quantities, body.day))


@app.post("/purchase-orders/{po_id}/cancel")
def cancel(po_id: int):
    with sessions()() as s:
        return _po_out(_run(sv.cancel_po, s, po_id))


@app.get("/analytics/suppliers")
def supplier_scores():
    with sessions()() as s:
        df = scorecard(sv.po_lines_frame(s), sv.suppliers_frame(s))
        return df.astype(object).where(df.notna(), None).to_dict(orient="records")


@app.get("/analytics/plan")
def plan(status: str | None = None, budget: float | None = Query(None, gt=0)):
    with sessions()() as s:
        p, _ = build_plan(sv.load_inputs(s))
    if status:
        p = p[p["status"] == status]
    cols = ["product_id", "sku", "name", "status", "on_hand", "on_order", "daily_demand", "safety_stock",
            "reorder_point", "order_qty", "stockout_prob", "recommended_qty", "abc", "xyz"]
    out = {"as_of": str(p.attrs.get("as_of", ""))[:10], "items": p[cols].round(3).to_dict(orient="records")}
    if budget:
        alloc = allocate_budget(p, budget)
        out["budget"] = {"budget": budget, "approved_value": float(alloc["approved_value"].sum()),
                         "lines": alloc[["sku", "recommended_qty", "approved_qty", "approved_value"]].to_dict(orient="records")}
    return out
