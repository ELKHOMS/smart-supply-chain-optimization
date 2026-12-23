import pandas as pd
import pytest

from supplyiq.db import make_session_factory
from supplyiq.seed import load_frames
from supplyiq.synthetic import generate

KEEP = [1, 2, 7, 13, 20, 33]  # produce, dairy, beverage, snack, personal care


@pytest.fixture(scope="session")
def frames():
    f = generate(seed=3)
    prods = f["products"][f["products"]["product_id"].isin(KEEP)]
    sups = f["suppliers"][f["suppliers"]["supplier_id"].isin(prods["supplier_id"])]
    lines = f["po_lines"][f["po_lines"]["product_id"].isin(KEEP)]
    pos = f["purchase_orders"][f["purchase_orders"]["po_id"].isin(lines["po_id"])]
    mv = f["stock_movements"][f["stock_movements"]["product_id"].isin(KEEP)]
    return {"suppliers": sups, "products": prods, "purchase_orders": pos, "po_lines": lines, "stock_movements": mv}


@pytest.fixture()
def factory(tmp_path, frames):
    fac = make_session_factory(f"sqlite:///{tmp_path / 't.db'}")
    with fac() as s:
        load_frames(s, frames)
    return fac


@pytest.fixture(scope="session")
def plan_and_inputs(tmp_path_factory, frames):
    from supplyiq.analytics.engine import build_plan
    from supplyiq.services import load_inputs

    fac = make_session_factory(f"sqlite:///{tmp_path_factory.mktemp('db') / 'p.db'}")
    with fac() as s:
        load_frames(s, frames)
        inp = load_inputs(s)
    plan, fcs = build_plan(inp)
    return plan, fcs, inp


def seasonal_series(days=400, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days, freq="D")
    base = 20 * np.array([1.0, 0.9, 0.9, 1.0, 1.3, 1.5, 1.1])[idx.dayofweek]
    return pd.Series(rng.poisson(base).astype(float), index=idx)
