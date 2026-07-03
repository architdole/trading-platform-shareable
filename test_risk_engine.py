"""
test_risk_engine.py — Pillar 4 forward-risk analytics tests.

Unit tests pin the math on synthetic series with known properties (a Gaussian
series → CF ≈ Gaussian and cf_reliable; a known drawdown path → exact max-DD).
Integration tests run the DB-backed factor regression and stress replay against
the live warehouse, asserting structural + economic invariants.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import risk_engine as r

DB = "hf_momentum_v9.duckdb"


# ── tail risk: synthetic ─────────────────────────────────────────────────────

def test_tail_risk_on_gaussian_is_well_behaved():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.standard_normal(4000) * 0.01)
    tr = r.tail_risk(s)
    assert abs(tr["skew"]) < 0.2
    assert abs(tr["excess_kurtosis"]) < 0.5
    assert tr["cf_reliable"] is True
    t = tr["table"].set_index("confidence")
    # On a clean Gaussian, all three VaR methods roughly agree.
    for a in (0.95, 0.99):
        assert abs(t.loc[a, "gaussian_var"] - t.loc[a, "cornish_fisher_var"]) < 1e-3
        assert abs(t.loc[a, "hist_var"] - t.loc[a, "gaussian_var"]) < 3e-3
    # Higher confidence → larger VaR; ES ≥ VaR.
    assert t.loc[0.99, "hist_var"] > t.loc[0.95, "hist_var"]
    assert (tr["table"]["hist_es"] >= tr["table"]["hist_var"] - 1e-9).all()


def test_fat_tail_flags_cf_unreliable():
    rng = np.random.default_rng(1)
    s = pd.Series(rng.standard_t(3, size=3000) * 0.01)  # heavy tails
    tr = r.tail_risk(s)
    assert tr["excess_kurtosis"] > 1.0
    if tr["excess_kurtosis"] > 7.0:
        assert tr["cf_reliable"] is False


def test_tail_risk_insufficient_data():
    tr = r.tail_risk(pd.Series([0.01, -0.01, 0.0]))
    assert tr["table"].empty


# ── drawdown: synthetic ──────────────────────────────────────────────────────

def test_drawdown_known_path():
    # Up 10 days, then a clean -20% peak-to-trough day, then recovery.
    rets = [0.01] * 10 + [-0.20] + [0.02] * 30
    idx = pd.date_range("2020-01-01", periods=len(rets), freq="D")
    s = pd.Series(rets, index=idx)
    dd = r.drawdown_analytics(s)
    assert abs(dd["max_drawdown"] - (-0.20)) < 1e-9      # exactly -20%
    assert dd["peak_date"] < dd["trough_date"]
    assert 0.0 <= dd["time_underwater_pct"] <= 1.0
    assert dd["ulcer_index"] >= 0
    assert dd["calmar"] == dd["calmar"]                  # not NaN on a recovering path


def test_drawdown_insufficient_data():
    dd = r.drawdown_analytics(pd.Series([0.01, 0.02]))
    assert np.isnan(dd["max_drawdown"])


# ── DB-backed integration ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def weights():
    from data_layer import query  # shared connection — avoids DuckDB config clash
    df = query(
        "SELECT ticker, count(*) n FROM price_cache WHERE ticker LIKE '%.US' "
        "GROUP BY ticker HAVING n > 1500 ORDER BY n DESC LIMIT 8")
    tks = df["ticker"].tolist()
    if len(tks) < 4:
        pytest.skip("Not enough warehouse history for risk tests")
    return pd.Series(np.repeat(1 / len(tks), len(tks)), index=tks)


def test_portfolio_returns_shape(weights):
    pr = r.portfolio_returns(DB, weights, lookback_days=1000)
    assert not pr.empty
    assert pr.index.is_monotonic_increasing
    assert pr.abs().max() < 1.0                          # no absurd daily returns


def test_factor_exposures_market_beta_dominant(weights):
    fx = r.factor_exposures(DB, weights, lookback_days=1000)
    assert fx["n_obs"] > 100
    assert "market" in fx["factors"]
    assert 0.0 <= fx["r_squared"] <= 1.0001
    betas = fx["betas"].set_index("factor")
    # A long equity book has a strong, significant positive market beta.
    assert betas.loc["market", "beta"] > 0.5
    assert abs(betas.loc["market", "t_stat"]) > 5
    assert fx["idiosyncratic_vol_annual"] >= 0


def test_stress_test_crises_are_negative(weights):
    ss = r.stress_test(DB, weights)
    assert not ss.empty
    assert {"scenario", "port_return", "coverage", "max_drawdown"} <= set(ss.columns)
    covered = ss[ss["coverage"] > 0.5]
    # Deep large-cap names existed through these crises; the book should show a
    # loss in GFC and COVID specifically.
    for scen in ["GFC 2008", "COVID crash 2020"]:
        row = covered[covered["scenario"] == scen]
        if not row.empty:
            assert row.iloc[0]["port_return"] < 0
            assert row.iloc[0]["max_drawdown"] <= 0


def test_risk_summary_bundles_everything(weights):
    s = r.risk_summary(DB, weights, lookback_days=1000)
    assert "error" not in s
    for k in ["ann_return", "ann_vol", "sharpe", "current_vol", "vol_percentile",
              "tail", "drawdown", "factors", "stress", "returns"]:
        assert k in s
    assert 0.0 <= s["vol_percentile"] <= 1.0
    assert s["ann_vol"] > 0


def test_empty_weights_graceful():
    assert r.portfolio_returns(DB, pd.Series(dtype=float)).empty
    assert r.stress_test(DB, pd.Series(dtype=float)).empty
    assert "error" in r.risk_summary(DB, pd.Series(dtype=float))
