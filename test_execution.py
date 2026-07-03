"""
test_execution.py — Pillar 5 execution-cost & capacity tests.

Unit tests pin the cost model's defining behaviours on synthetic inputs (the
square-root impact law, monotonicity in size, cost decomposition adding up).
Integration tests run the DB-backed liquidity profile and rebalance simulator
against the live warehouse, asserting structural + economic invariants (net ≤
gross, drag rises with AUM) rather than exact numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import execution as ex

DB = "hf_momentum_v9.duckdb"


# ── cost model: synthetic, no DB ─────────────────────────────────────────────

def test_cost_components_sum_to_total():
    c = ex.estimate_trade_cost(1e6, 1e8, 0.02, 6.0).iloc[0]
    assert abs((c["commission_bps"] + c["spread_cost_bps"] + c["impact_bps"])
               - c["total_bps"]) < 1e-9
    assert abs(c["total_cost"] - c["total_bps"] / 1e4 * c["trade_notional"]) < 1e-6


def test_impact_follows_square_root_law():
    m = ex.CostModel(impact_coef=0.10, impact_exponent=0.5)
    # participation = notional / ADV; impact_bps = η·σ·sqrt(part)·1e4
    c = ex.estimate_trade_cost(5e6, 2e8, 0.02, 5.0, model=m).iloc[0]
    expected = 0.10 * 0.02 * np.sqrt(5e6 / 2e8) * 1e4
    assert abs(c["impact_bps"] - expected) < 1e-6


def test_impact_is_concave_in_size():
    # Quadrupling trade size should ~double impact (sqrt), not quadruple it.
    small = ex.estimate_trade_cost(1e6, 1e8, 0.02, 5.0).iloc[0]["impact_bps"]
    big = ex.estimate_trade_cost(4e6, 1e8, 0.02, 5.0).iloc[0]["impact_bps"]
    assert abs(big / small - 2.0) < 1e-6


def test_half_spread_floor_applied():
    # Quoted spread of 1bp → half = 0.5bp, but floor is min_half_spread_bps.
    m = ex.CostModel(min_half_spread_bps=2.0)
    c = ex.estimate_trade_cost(1e3, 1e9, 0.01, 1.0, model=m).iloc[0]
    assert c["spread_cost_bps"] == 2.0


def test_participation_cap_spreads_large_order():
    m = ex.CostModel(participation_limit=0.10)
    # 50% of ADV at a 10%/day cap → 5 days.
    c = ex.estimate_trade_cost(5e7, 1e8, 0.02, 5.0, model=m).iloc[0]
    assert c["days_to_execute"] == 5.0
    # A tiny trade always clears in one day.
    c2 = ex.estimate_trade_cost(1e4, 1e8, 0.02, 5.0, model=m).iloc[0]
    assert c2["days_to_execute"] == 1.0


def test_vectorised_inputs():
    c = ex.estimate_trade_cost([1e6, 2e6], [1e8, 1e8], [0.02, 0.02], [5.0, 5.0])
    assert len(c) == 2
    assert (c["impact_bps"].diff().dropna() > 0).all()  # bigger trade costs more


def test_empty_liquidity_profile_graceful():
    out = ex.liquidity_profile(DB, [])
    assert out.empty
    assert list(out.columns)  # columns still defined


# ── DB-backed integration ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tickers():
    from data_layer import query  # shared connection — avoids DuckDB config clash
    df = query(
        "SELECT ticker, count(*) n FROM price_cache WHERE ticker LIKE '%.US' "
        "GROUP BY ticker HAVING n > 500 ORDER BY n DESC LIMIT 8")
    tks = df["ticker"].tolist()
    if len(tks) < 4:
        pytest.skip("Not enough warehouse history for execution tests")
    return tks


def test_liquidity_profile_schema_and_sanity(tickers):
    liq = ex.liquidity_profile(DB, tickers)
    assert not liq.empty
    for col in ["ticker", "price", "adv_shares", "adv_notional", "daily_vol",
                "ann_vol", "spread_bps", "n_bars"]:
        assert col in liq.columns
    assert (liq["price"] > 0).all()
    assert (liq["adv_notional"] > 0).all()
    assert (liq["spread_bps"] > 0).all()
    assert (liq["daily_vol"] >= 0).all()


def test_rebalance_cost_turnover_and_decomposition(tickers):
    w = pd.Series(np.repeat(1 / len(tickers), len(tickers)), index=tickers)
    rc = ex.rebalance_cost(DB, pd.Series(dtype=float), w, 1e7)
    assert abs(rc["turnover"] - 1.0) < 1e-9          # full build from cash
    assert rc["total_cost"] > 0
    assert rc["total_cost_bps"] > 0
    assert not rc["by_name"].empty
    assert (rc["by_name"]["total_cost"].diff().dropna() <= 1e-6).all()  # sorted desc


def test_simulate_rebalance_net_below_gross(tickers):
    w = pd.Series(np.repeat(1 / len(tickers), len(tickers)), index=tickers)
    sim = ex.simulate_rebalance(DB, w, capital=1e7, lookback_days=504)
    assert "error" not in sim
    assert sim["net_cagr"] <= sim["gross_cagr"] + 1e-12      # costs only subtract
    assert sim["cost_drag_annual"] >= -1e-12
    assert sim["n_rebalances"] >= 1
    assert len(sim["gross_equity"]) == len(sim["net_equity"])


def test_capacity_drag_rises_with_aum(tickers):
    w = pd.Series(np.repeat(1 / len(tickers), len(tickers)), index=tickers)
    cap = ex.capacity_curve(DB, w, capital_grid=[1e6, 1e7, 1e8, 1e9],
                            lookback_days=504)
    assert "error" not in cap
    curve = cap["curve"]
    assert len(curve) == 4
    # Cost drag is non-decreasing in AUM (impact grows with size).
    assert (curve["cost_drag_bps"].diff().dropna() >= -1e-9).all()
    assert cap["capacity_capital"] >= 0


def test_empty_weights_graceful(tickers):
    sim = ex.simulate_rebalance(DB, pd.Series(dtype=float))
    assert "error" in sim
