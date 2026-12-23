from datetime import date

import pandas as pd
import pytest
from sqlalchemy import select

from supplyiq import services as sv
from supplyiq.db import Product
from supplyiq.seed import ImportError_, load_frames, validate_frames


def test_supplier_and_product_rules(factory):
    with factory() as s:
        sup = sv.create_supplier(s, "Test Supplier", 5)
        with pytest.raises(sv.BusinessRuleError, match="already exists"):
            sv.create_supplier(s, "Test Supplier", 5)
        with pytest.raises(sv.BusinessRuleError, match="at least 1"):
            sv.create_supplier(s, "Other", 0)
        p = sv.create_product(s, sku="new-1", name="Item", category="Misc", unit_cost=10, unit_price=12, supplier_id=sup.id)
        assert p.sku == "NEW-1"
        with pytest.raises(sv.BusinessRuleError, match="below unit cost"):
            sv.create_product(s, sku="X2", name="I", category="M", unit_cost=10, unit_price=5, supplier_id=sup.id)
        with pytest.raises(sv.BusinessRuleError, match="Service level"):
            sv.create_product(s, sku="X3", name="I", category="M", unit_cost=1, unit_price=2, supplier_id=sup.id, service_level=1.5)
        with pytest.raises(sv.BusinessRuleError, match="Unknown supplier"):
            sv.create_product(s, sku="X4", name="I", category="M", unit_cost=1, unit_price=2, supplier_id=999)
        with pytest.raises(sv.BusinessRuleError, match="Cannot change"):
            sv.update_product(s, p.id, sku="HACK")
        assert sv.update_product(s, p.id, unit_price=15).unit_price == 15


def test_stock_cannot_go_negative(factory):
    with factory() as s:
        pid = s.scalars(select(Product.id)).first()
        oh = sv.on_hand(s, pid)
        with pytest.raises(sv.BusinessRuleError, match="Not enough stock"):
            sv.record_movement(s, pid, date(2026, 1, 1), "sale", oh + 1)
        sv.record_movement(s, pid, date(2026, 1, 1), "sale", 1)  # positive input is stored as outbound
        assert sv.on_hand(s, pid) == pytest.approx(oh - 1)
        with pytest.raises(sv.BusinessRuleError, match="receipt must add"):
            sv.record_movement(s, pid, date(2026, 1, 1), "receipt", -3)


def test_purchase_order_lifecycle(factory):
    with factory() as s:
        prod = s.scalars(select(Product).where(Product.min_order_qty == 1)).first() or s.scalars(select(Product)).first()
        moq = prod.min_order_qty
        before = sv.on_hand(s, prod.id)
        po = sv.create_po(s, prod.supplier_id, [{"product_id": prod.id, "qty": 10 * moq}], date(2026, 1, 2))
        assert po.status == "draft" and po.expected_date > po.order_date
        with pytest.raises(sv.BusinessRuleError, match="Only submitted"):
            sv.receive_po(s, po.id)
        sv.submit_po(s, po.id)
        assert sv.on_order_all(s).get(prod.id, 0) >= 10 * moq
        sv.receive_po(s, po.id, {prod.id: 4 * moq}, date(2026, 1, 5))
        assert po.status == "partially_received"
        with pytest.raises(sv.BusinessRuleError, match="between 0 and"):
            sv.receive_po(s, po.id, {prod.id: 100 * moq}, date(2026, 1, 6))
        sv.receive_po(s, po.id, None, date(2026, 1, 7))
        assert po.status == "received" and sv.on_hand(s, prod.id) == pytest.approx(before + 10 * moq)
        with pytest.raises(sv.BusinessRuleError, match="Cannot change"):
            sv.cancel_po(s, po.id)


def test_po_validation(factory):
    with factory() as s:
        prods = s.scalars(select(Product)).all()
        a = prods[0]
        other = next(p for p in prods if p.supplier_id != a.supplier_id)
        with pytest.raises(sv.BusinessRuleError, match="not supplied by"):
            sv.create_po(s, a.supplier_id, [{"product_id": other.id, "qty": 100}])
        with pytest.raises(sv.BusinessRuleError, match="at least one line"):
            sv.create_po(s, a.supplier_id, [])
        big = next((p for p in prods if p.min_order_qty > 1), None)
        if big:
            with pytest.raises(sv.BusinessRuleError, match="minimum order"):
                sv.create_po(s, big.supplier_id, [{"product_id": big.id, "qty": big.min_order_qty - 1}])


def test_import_validation(frames):
    bad = dict(frames)
    bad["products"] = frames["products"].assign(supplier_id=999)
    with pytest.raises(ImportError_, match="unknown supplier"):
        validate_frames(bad)
    bad = dict(frames)
    bad["stock_movements"] = frames["stock_movements"].assign(type="gift")
    with pytest.raises(ImportError_, match="Unknown movement"):
        validate_frames(bad)
    bad = {k: v for k, v in frames.items() if k != "po_lines"}
    with pytest.raises(ImportError_, match="Missing table"):
        validate_frames(bad)


def test_load_counts_and_reload(factory, frames):
    with factory() as s:
        counts = load_frames(s, frames)  # replace=True: loading twice must not duplicate
        assert counts["products"] == len(frames["products"])
        mv = sv.movements_frame(s)
        assert len(mv) == len(frames["stock_movements"])
        total = frames["stock_movements"].groupby("product_id")["qty"].sum()
        assert sv.on_hand_all(s).sort_index().round(6).equals(total.sort_index().round(6))
        assert isinstance(sv.po_lines_frame(s)["order_date"].iloc[0], pd.Timestamp)
