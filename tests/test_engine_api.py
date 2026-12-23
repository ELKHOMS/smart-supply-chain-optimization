import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from supplyiq.analytics import demand as dm
from supplyiq.analytics.engine import allocate_budget, kpis
from supplyiq.analytics.simulate import compare_policies, summarize
from supplyiq.analytics.suppliers import scorecard
from supplyiq.analytics.waste import dead_and_excess, monthly_waste, waste_report
from supplyiq.reports import to_excel_bytes


def test_plan_shape_and_rules(plan_and_inputs):
    plan, fcs, inp = plan_and_inputs
    assert len(plan) == len(inp.products)
    assert set(plan["status"]) <= {"out of stock", "critical", "reorder", "ok", "excess"}
    assert (plan["reorder_point"] >= plan["safety_stock"]).all()
    rec = plan[plan["recommended_qty"] > 0]
    assert ((rec["recommended_qty"] % rec["min_order_qty"]) == 0).all()
    # nothing is recommended when the inventory position is above the reorder point
    above = plan[plan["on_hand"] + plan["on_order"] > plan["reorder_point"]]
    assert (above["recommended_qty"] == 0).all()
    assert set(plan["abc"]) <= {"A", "B", "C"} and plan["stockout_prob"].between(0, 1).all()
    assert all(len(fc) == 28 for fc, _ in fcs.values())


def test_budget_never_exceeded(plan_and_inputs):
    plan = plan_and_inputs[0].copy()
    plan.loc[plan.index[:3], "recommended_qty"] = plan.loc[plan.index[:3], "min_order_qty"] * 50
    for budget in (0, 500, 5_000, 1e9):
        alloc = allocate_budget(plan, budget)
        assert alloc["approved_value"].sum() <= budget + 1e-6
        assert (alloc["approved_qty"] <= alloc["recommended_qty"]).all()
        assert ((alloc["approved_qty"] % alloc["min_order_qty"]) == 0).all()
    assert (allocate_budget(plan, 1e9)["approved_qty"] == allocate_budget(plan, 1e9)["recommended_qty"]).all()


def test_supplier_scorecard_known_values():
    lines = pd.DataFrame({
        "po_id": [1, 2, 3, 4], "supplier_id": [1, 1, 2, 2], "supplier": ["A", "A", "B", "B"],
        "status": ["received"] * 4,
        "order_date": pd.to_datetime(["2025-01-01"] * 4),
        "expected_date": pd.to_datetime(["2025-01-05"] * 4),
        "received_date": pd.to_datetime(["2025-01-05", "2025-01-05", "2025-01-08", "2025-01-04"]),
        "product_id": [1, 1, 2, 2], "qty": [10.0, 10, 10, 10], "received_qty": [10.0, 10, 5, 10], "unit_cost": [1.0] * 4,
    })
    sc = scorecard(lines).set_index("supplier_id")
    assert sc.loc[1, "on_time_rate"] == 1.0 and sc.loc[1, "fill_rate"] == 1.0 and sc.loc[1, "score"] == 100
    assert sc.loc[2, "on_time_rate"] == 0.5 and sc.loc[2, "fill_rate"] == 0.75
    assert sc.loc[2, "avg_delay_days"] == 1.5
    assert sc.loc[1, "grade"] == "A" and sc.loc[2, "score"] < sc.loc[1, "score"]


def test_simulation_invariants(plan_and_inputs):
    _, _, inp = plan_and_inputs
    panel = dm.daily_panel(inp.movements)
    dem = {pid: dm.demand_series(panel, pid) for pid in inp.products["product_id"]}
    start = panel["day"].max() - pd.Timedelta(days=179)
    sim = compare_policies(dem, inp.products, inp.po_lines, inp.suppliers, start, days=180)
    assert len(sim) == 2 * len(inp.products)
    assert ((sim["sold"] + sim["lost_units"]) - sim["demand"]).abs().max() < 1e-6
    both = sim.pivot(index="product_id", columns="policy", values="demand")
    assert (both["current"] - both["optimized"]).abs().max() < 1e-6  # same demand for both policies
    assert sim["fill_rate"].between(0, 1).all()
    summ = summarize(sim)
    assert {"current", "optimized"} == set(summ.columns)


def test_waste_reports(plan_and_inputs):
    plan, _, inp = plan_and_inputs
    panel = dm.daily_panel(inp.movements)
    wr = waste_report(panel, inp.products)
    assert wr["waste_rate"].between(0, 1).all()
    produce = wr[wr["category"] == "Fresh produce"]
    assert produce["wasted"].sum() > 0  # perishables expire in the demo data
    assert monthly_waste(panel, inp.products)["waste_cost"].sum() > 0
    assert set(dead_and_excess(plan, panel).columns) >= {"dead_stock", "excess"}
    k = kpis(plan, panel, inp.products)
    assert k["skus"] == len(plan) and k["turnover"] > 0
    data = to_excel_bytes({"Plan": plan, "Waste": wr})
    assert set(pd.read_excel(io.BytesIO(data), sheet_name=None)) == {"Plan", "Waste"}


@pytest.fixture()
def client(factory, monkeypatch):
    from supplyiq import api

    monkeypatch.setattr(api, "sessions", lambda: factory)
    return TestClient(api.app)


def test_api_crud_and_po_flow(client):
    assert client.get("/health").status_code == 200
    r = client.post("/suppliers", json={"name": "API Supplier", "promised_lead_time_days": 4})
    assert r.status_code == 201
    sid = r.json()["id"]
    assert client.post("/suppliers", json={"name": "API Supplier", "promised_lead_time_days": 4}).status_code == 422
    r = client.post("/products", json={"sku": "API-1", "name": "Thing", "category": "Misc", "unit_cost": 5,
                                       "unit_price": 8, "supplier_id": sid})
    assert r.status_code == 201
    pid = r.json()["id"]
    r = client.post("/purchase-orders", json={"supplier_id": sid, "order_date": "2026-01-02", "lines": [{"product_id": pid, "qty": 20}]})
    assert r.status_code == 201 and r.json()["status"] == "draft"
    po = r.json()["id"]
    assert client.post(f"/purchase-orders/{po}/submit").json()["status"] == "submitted"
    assert client.post(f"/purchase-orders/{po}/receive", json={"day": "2026-01-06"}).json()["status"] == "received"
    stock = [p for p in client.get("/products").json() if p["product_id"] == pid][0]["on_hand"]
    assert stock == 20
    assert client.post("/movements", json={"product_id": pid, "day": "2026-01-07", "type": "sale", "qty": 25}).status_code == 422
    assert client.post("/movements", json={"product_id": pid, "day": "2026-01-07", "type": "sale", "qty": 5}).json()["on_hand"] == 15
    assert client.post("/purchase-orders/9999/submit").status_code == 404
    assert client.post("/products", json={"sku": "B", "name": "x", "category": "c", "unit_cost": -1, "unit_price": 1,
                                          "supplier_id": sid}).status_code == 422


def test_api_analytics(client):
    sc = client.get("/analytics/suppliers").json()
    assert len(sc) >= 1 and "score" in sc[0]
    r = client.get("/analytics/plan", params={"budget": 1000})
    body = r.json()
    assert r.status_code == 200 and len(body["items"]) == 6 and body["budget"]["approved_value"] <= 1000


def test_cli(tmp_path, monkeypatch, frames):
    from supplyiq import cli, seed

    folder = tmp_path / "data"
    seed.write_folder(frames, folder)
    monkeypatch.setattr(cli, "DB_URL", f"sqlite:///{tmp_path / 'cli.db'}")
    assert cli.main(["init-db", "--folder", str(folder)]) == 0
    out = tmp_path / "r.xlsx"
    assert cli.main(["report", "--output", str(out)]) == 0 and out.exists()
    assert cli.main(["init-db", "--folder", str(tmp_path / "missing")]) == 1
