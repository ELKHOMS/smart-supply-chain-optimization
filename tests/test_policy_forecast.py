import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from supplyiq.analytics.demand import daily_panel, demand_series, weekly_cv
from supplyiq.analytics.engine import projected_stockout_date, stockout_probability
from supplyiq.analytics.forecast import backtest, forecast, wape
from supplyiq.analytics.policy import abc_class, eoq, policy_for_product, reorder_point, round_to_moq, safety_stock, xyz_class

from .conftest import seasonal_series


def test_eoq_textbook_value():
    # D=1000/yr, S=10, H=0.5 -> sqrt(2*1000*10/0.5) = 200
    assert eoq(1000, 10, 2.0, 0.25) == pytest.approx(200)
    assert eoq(0, 10, 2, 0.25) == 0


def test_safety_stock_and_rop():
    z = norm.ppf(0.95)
    ss = safety_stock(0.95, daily_mean=10, daily_sd=3, lt_mean=4, lt_sd=1)
    assert ss == pytest.approx(z * math.sqrt(4 * 9 + 100 * 1))
    assert safety_stock(0.95, 10, 3, 4, 0) == pytest.approx(z * 3 * 2)  # constant lead time
    assert reorder_point(10, 4, ss) == pytest.approx(40 + ss)
    with pytest.raises(ValueError):
        safety_stock(1.2, 10, 3, 4, 1)


def test_round_to_moq():
    assert round_to_moq(13, 6) == 18
    assert round_to_moq(12, 6) == 12
    assert round_to_moq(0, 6) == 0
    assert round_to_moq(0.2, 1) == 1


def test_shelf_life_caps_order_quantity():
    long = policy_for_product(5, 2, 3, 1, 0.95, 2.0, 0.25, 500, 1, None)
    short = policy_for_product(5, 2, 3, 1, 0.95, 2.0, 0.25, 500, 1, shelf_life=7)
    assert long["eoq"] > 28 and not long["shelf_life_capped"]
    assert short["shelf_life_capped"] and short["eoq"] == pytest.approx(5 * 7 * 0.8)


def test_abc_and_xyz():
    rev = pd.Series({"a": 700, "b": 150, "c": 100, "d": 50})
    assert abc_class(rev).to_dict() == {"a": "A", "b": "A", "c": "B", "d": "C"}
    assert xyz_class(pd.Series([0.1, 0.3, 0.9])).tolist() == ["X", "Y", "Z"]


def test_stockout_probability():
    assert stockout_probability(100, 10, 3, 5) == pytest.approx(0.0, abs=1e-6)
    assert stockout_probability(50, 10, 3, 5) == pytest.approx(0.5)
    assert stockout_probability(0, 10, 3, 5) > 0.99
    assert stockout_probability(10, 10, 0, 0) == 0.0


def test_projected_stockout_date_counts_arrivals():
    fc = pd.DataFrame({"day": pd.date_range("2026-01-01", periods=10), "forecast": [10.0] * 10})
    assert projected_stockout_date(25, pd.Series(dtype=float), fc) == pd.Timestamp("2026-01-03")
    arrivals = pd.Series({pd.Timestamp("2026-01-03"): 100.0})
    assert projected_stockout_date(25, arrivals, fc) is None


def test_daily_panel_and_censoring():
    mv = pd.DataFrame({
        "product_id": [1, 1, 1, 1],
        "day": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-04"]),
        "type": ["adjustment", "sale", "sale", "receipt"],
        "qty": [10.0, -4.0, -6.0, 5.0],
    })
    p = daily_panel(mv)
    assert p["closing_stock"].tolist() == [6.0, 0.0, 0.0, 5.0]
    assert p["censored"].tolist() == [False, True, True, False]
    assert p["sales"].tolist() == [4.0, 6.0, 0.0, 0.0]
    s = demand_series(p, 1)
    assert not s.isna().any() and s.iloc[2] > 0  # stockout day gets an estimate, not zero


def test_wape_and_backtest_choose_seasonal_aware_method():
    assert wape([10, 10], [8, 12]) == pytest.approx(0.2)
    s = seasonal_series()
    bt = backtest(s)
    assert set(bt["method"]) == {"seasonal_naive", "moving_average", "holt_winters"}
    assert bt["wape"].is_monotonic_increasing
    assert bt.iloc[0]["wape"] < 0.35
    fc, info = forecast(s, 28)
    assert len(fc) == 28 and (fc["lower"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["upper"]).all()
    assert fc["day"].iloc[0] == s.index[-1] + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="at least"):
        backtest(s.iloc[:50])


def test_weekly_cv_low_for_steady_demand():
    s = seasonal_series()
    assert weekly_cv(s) < 0.15
    assert np.isnan(weekly_cv(pd.Series([0.0] * 30, index=pd.date_range("2025-01-01", periods=30))))
