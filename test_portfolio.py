"""
test_portfolio.py — Portfolio construction engine tests.

Math tests use synthetic covariance (no DB). Integration tests run the DB-backed
orchestrator against the live warehouse, asserting constraint compliance and the
defining property of each optimiser (min-var has lowest vol, risk-parity has
equal risk contributions, etc).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import portfolio as p

DB = "hf_momentum_v9.duckdb"


# ── synthetic covariance fixtures ────────────────────────────────────────────

def _synthetic_cov(n=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    C = A @ A.T / n + np.eye(n) * 0.5          # PD by construction
    vols = np.linspace(0.1, 0.4, n)
    D = np.diag(vols)
    C = D @ (C / np.sqrt(np.outer(np.diag(C), np.diag(C)))) @ D  # correlation→cov
    return C


def _pct_risk(w, C):
    pv = w @ C @ w
    return w * (C @ w) / pv


# ── weighting-scheme invariants ──────────────────────────────────────────────

@pytest.mark.parametrize("fn", [
    lambda C: p.w_equal(C.shape[0]),
    lambda C: p.w_inverse_vol(C),
    lambda C: p.w_risk_parity(C),
    lambda C: p.w_min_variance(C),
    lambda C: p.w_max_sharpe(C, np.linspace(0.2, -0.1, C.shape[0])),
])
def test_weights_sum_to_one_long_only(fn):
    C = _synthetic_cov()
    w = fn(C)
    assert abs(w.sum() - 1.0) < 1e-8
    assert (w >= -1e-9).all()


def test_risk_parity_equalises_risk():
    C = _synthetic_cov(n=10, seed=3)
    w = p.w_risk_parity(C)
    pct = _pct_risk(w, C)
    assert pct.max() - pct.min() < 1e-4      # equal risk contribution
    assert (w > 1e-6).all()                  # all names retained


def test_min_variance_is_lowest_variance():
    C = _synthetic_cov(n=8, seed=5)
    w_mv = p.w_min_variance(C)
    w_eq = p.w_equal(8)
    assert (w_mv @ C @ w_mv) <= (w_eq @ C @ w_eq) + 1e-12


def test_inverse_vol_overweights_low_vol():
    C = _synthetic_cov()
    w = p.w_inverse_vol(C)
    vols = np.sqrt(np.diag(C))
    # lowest-vol asset gets more weight than highest-vol asset
    assert w[np.argmin(vols)] > w[np.argmax(vols)]


# ── constraints engine ───────────────────────────────────────────────────────

def test_cap_weights_respects_max():
    w = np.array([0.7, 0.2, 0.05, 0.05])
    capped = p.cap_weights(w, 0.25)
    assert capped.max() <= 0.25 + 1e-9
    assert abs(capped.sum() - 1.0) < 1e-9


def test_cap_weights_infeasible_falls_back_to_equal():
    w = np.array([0.5, 0.3, 0.2])
    capped = p.cap_weights(w, 0.1)           # 0.1*3 < 1 → infeasible
    assert np.allclose(capped, 1 / 3)


def test_sector_caps_respected():
    w = np.array([0.4, 0.4, 0.1, 0.1])
    sectors = ["Tech", "Tech", "Energy", "Health"]
    out = p.apply_sector_caps(w, sectors, 0.5)
    tech = out[0] + out[1]
    assert tech <= 0.5 + 1e-6
    assert abs(out.sum() - 1.0) < 1e-9


def test_drop_dust():
    w = np.array([0.5, 0.49, 0.009, 0.001])
    out = p.drop_dust(w, 0.01)
    assert out[2] == 0 and out[3] == 0
    assert abs(out.sum() - 1.0) < 1e-9


# ── covariance estimation ────────────────────────────────────────────────────

def test_ledoit_wolf_well_conditioned_when_N_gt_T():
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(rng.standard_normal((30, 50)) * 0.01)  # T=30 < N=50
    cov, shrink = p.estimate_covariance(rets, "ledoit_wolf")
    assert 0.0 <= shrink <= 1.0
    eig = np.linalg.eigvalsh(cov.values)
    assert eig.min() > 0                      # invertible despite N>T
    sample, _ = p.estimate_covariance(rets, "sample")
    # sample covariance is singular here; shrinkage fixed it
    assert np.linalg.eigvalsh(sample.values).min() < eig.min()


def test_risk_report_contributions_sum_to_vol():
    C = _synthetic_cov(n=6)
    w = p.w_risk_parity(C)
    cov_df = pd.DataFrame(C, index=[f"T{i}" for i in range(6)], columns=[f"T{i}" for i in range(6)])
    weights = pd.Series(w, index=cov_df.index)
    rep = p.risk_report(weights, cov_df)
    assert abs(rep["contributions"]["risk_contribution"].sum() - rep["port_vol_annual"]) < 1e-8
    assert abs(rep["contributions"]["pct_risk"].sum() - 1.0) < 1e-8
    assert rep["effective_n"] <= 6 + 1e-9


# ── DB-backed integration ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def scores():
    import momentum as m
    from data_layer import query  # shared connection — avoids DuckDB config clash
    df = query(
        "SELECT ticker, count(*) n FROM price_cache WHERE ticker LIKE '%.US' "
        "GROUP BY ticker HAVING n > 400 ORDER BY n DESC LIMIT 15")
    tks = df["ticker"].tolist()
    if len(tks) < 6:
        pytest.skip("Not enough warehouse history")
    rel = m.relative_momentum_ranked(DB, tks, top_n=10)
    return dict(zip(rel["ticker"], rel["score"]))


def test_construct_portfolio_respects_constraints(scores):
    res = p.construct_portfolio(DB, scores, method="risk_parity", top_n=10,
                                max_weight=0.2, min_weight=0.01, sector_cap=0.5)
    assert "error" not in res
    w = res["weights"]
    assert abs(w.sum() - 1.0) < 1e-6
    assert w.max() <= 0.2 + 1e-6
    assert (w > 0).all()
    assert res["report"]["port_vol_annual"] > 0


def test_min_variance_beats_equal_on_real_data(scores):
    mv = p.construct_portfolio(DB, scores, method="min_variance", top_n=10, max_weight=1.0)
    eq = p.construct_portfolio(DB, scores, method="equal", top_n=10, max_weight=1.0)
    assert mv["report"]["port_vol_annual"] <= eq["report"]["port_vol_annual"] + 1e-9


def test_all_methods_run_on_real_data(scores):
    for meth in p.WEIGHTING_METHODS:
        res = p.construct_portfolio(DB, scores, method=meth, top_n=8, max_weight=0.3)
        assert "error" not in res, f"{meth}: {res.get('error')}"
        assert abs(res["weights"].sum() - 1.0) < 1e-6


def test_empty_inputs_graceful():
    res = p.construct_portfolio(DB, None, tickers=[], method="equal")
    assert "error" in res
