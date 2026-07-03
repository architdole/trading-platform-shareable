"""
test_attribution.py — Pillar 6 attribution & monitoring tests.

The attribution math is mostly accounting identities, so the strongest tests are
exact invariants:
  • Buy-and-hold contributions must SUM to the portfolio return.
  • Brinson allocation + selection + interaction must EQUAL the active return.
  • A book that *is* the benchmark must have beta 1, zero tracking error, unit
    capture and zero active return.
  • A book equal to the (equal-weight) default benchmark must show zero Brinson
    active return.
Plus graceful degradation on empty / insufficient input, and a DB-backed
structural pass over the live warehouse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import attribution as a

DB = "hf_momentum_v9.duckdb"


# ── graceful degradation (no DB needed) ──────────────────────────────────────

def test_empty_weights_graceful():
    empty = pd.Series(dtype=float)
    rc = a.return_contributions(DB, empty)
    assert rc["by_name"].empty
    assert np.isnan(rc["portfolio_return"])
    assert rc["coverage"] == 0.0

    br = a.benchmark_relative(DB, empty)
    assert br["n_obs"] == 0
    assert np.isnan(br["beta"])

    ba = a.brinson_attribution(DB, empty)
    assert ba["table"].empty
    assert np.isnan(ba["active_return"])

    assert a.rolling_monitor(DB, empty).empty
    assert "error" in a.attribution_summary(DB, empty)


# ── DB-backed fixtures ───────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def multi_sector_weights():
    """A tilted, real multi-sector basket: up to 2 deep-history names per sector.

    Tilted (not equal-weight) so Brinson allocation/selection are non-trivial.
    """
    from data_layer import query  # shared connection — avoids DuckDB config clash
    df = query(
        """
        WITH hist AS (
            SELECT ticker, count(*) n FROM price_cache GROUP BY ticker HAVING n > 1200
        ),
        ranked AS (
            SELECT f.ticker, f.sector,
                   row_number() OVER (PARTITION BY f.sector ORDER BY h.n DESC) rk
            FROM ticker_fundamentals f JOIN hist h ON h.ticker = f.ticker
            WHERE f.sector IS NOT NULL AND f.sector != ''
        )
        SELECT ticker FROM ranked WHERE rk <= 2 ORDER BY ticker
        """
    )
    tks = df["ticker"].tolist()
    if len(tks) < 8:
        pytest.skip("Not enough classified deep-history names for attribution tests")
    # Descending linear tilt so weights are deliberately uneven.
    w = pd.Series(np.linspace(2.0, 1.0, len(tks)), index=tks)
    return w / w.sum()


# ── return contributions: the buy-and-hold identity ──────────────────────────

def test_contributions_sum_to_portfolio_return(multi_sector_weights):
    rc = a.return_contributions(DB, multi_sector_weights, lookback_days=252, group_by="sector")
    by = rc["by_name"]
    assert not by.empty
    # Identity: Σ contribution == portfolio_return, exactly (buy-and-hold).
    assert abs(by["contribution"].sum() - rc["portfolio_return"]) < 1e-9
    # Weights are renormalised over covered names → sum to 1.
    assert abs(by["weight"].sum() - 1.0) < 1e-9
    # contribution == weight · asset_return, row by row.
    assert np.allclose(by["contribution"], by["weight"] * by["asset_return"])
    # Sorted descending by contribution; top/bottom are consistent with that.
    assert by["contribution"].is_monotonic_decreasing
    assert rc["top"].iloc[0]["ticker"] == by.iloc[0]["ticker"]
    assert rc["bottom"].iloc[0]["ticker"] == by.iloc[-1]["ticker"]
    assert 0.0 < rc["coverage"] <= 1.0
    # Grouping conserves total contribution.
    assert abs(rc["by_group"]["contribution"].sum() - rc["portfolio_return"]) < 1e-9


# ── benchmark-relative ───────────────────────────────────────────────────────

def test_benchmark_relative_self_is_degenerate():
    """A book that holds 100% of the benchmark must track it perfectly."""
    w = pd.Series([1.0], index=[a.DEFAULT_BENCHMARK])
    br = a.benchmark_relative(DB, w, a.DEFAULT_BENCHMARK, lookback_days=504)
    if br["n_obs"] < 30:
        pytest.skip("No benchmark history in warehouse")
    assert abs(br["beta"] - 1.0) < 1e-6
    assert br["tracking_error"] < 1e-9
    assert abs(br["correlation"] - 1.0) < 1e-9
    assert abs(br["active_return_annual"]) < 1e-9
    assert abs(br["up_capture"] - 1.0) < 1e-6
    assert abs(br["down_capture"] - 1.0) < 1e-6


def test_benchmark_relative_structure(multi_sector_weights):
    br = a.benchmark_relative(DB, multi_sector_weights, a.DEFAULT_BENCHMARK, lookback_days=504)
    if br["n_obs"] < 30:
        pytest.skip("Insufficient overlapping history with benchmark")
    assert br["n_obs"] > 100
    assert -1.0001 <= br["correlation"] <= 1.0001
    assert br["tracking_error"] >= 0
    assert np.isfinite(br["beta"])
    # IR and TE are consistent: IR finite iff TE > 0.
    if br["tracking_error"] > 0:
        assert np.isfinite(br["information_ratio"])
    for k in ("port_cagr", "bench_cagr", "alpha_annual"):
        assert np.isfinite(br[k])


# ── Brinson-Fachler: the attribution identity ────────────────────────────────

def test_brinson_components_sum_to_active(multi_sector_weights):
    ba = a.brinson_attribution(DB, multi_sector_weights, lookback_days=252, group_by="sector")
    assert not ba["table"].empty
    t = ba["table"]
    # Per-row: allocation + selection + interaction == total.
    assert np.allclose(t["allocation"] + t["selection"] + t["interaction"], t["total"])
    # Aggregate identity: components sum to the active return.
    assert abs(ba["totals"]["total"] - ba["active_return"]) < 1e-9
    assert abs(ba["active_return"] - (ba["portfolio_return"] - ba["benchmark_return"])) < 1e-9
    # Multi-sector basket → more than one group.
    assert t["group"].nunique() > 1
    # Benchmark weights (equal-weight default) cover the book.
    assert abs(t["bench_weight"].sum() - 1.0) < 1e-9
    assert abs(t["port_weight"].sum() - 1.0) < 1e-9


def test_brinson_equal_weight_vs_default_is_zero():
    """Equal-weight book == equal-weight default benchmark → zero active return."""
    from data_layer import query
    tks = query(
        "SELECT ticker, count(*) n FROM price_cache WHERE ticker LIKE '%.US' "
        "GROUP BY ticker HAVING n > 1500 ORDER BY n DESC LIMIT 6"
    )["ticker"].tolist()
    if len(tks) < 3:
        pytest.skip("Not enough warehouse history")
    w = pd.Series(np.repeat(1.0 / len(tks), len(tks)), index=tks)
    ba = a.brinson_attribution(DB, w, lookback_days=252, group_by="sector")
    assert abs(ba["active_return"]) < 1e-9
    assert abs(ba["totals"]["total"]) < 1e-9


# ── rolling monitor ──────────────────────────────────────────────────────────

def test_rolling_monitor_structure(multi_sector_weights):
    rm = a.rolling_monitor(DB, multi_sector_weights, a.DEFAULT_BENCHMARK,
                           window=63, lookback_days=504)
    assert not rm.empty
    assert "rolling_sharpe" in rm.columns and "rolling_vol" in rm.columns
    assert rm.index.is_monotonic_increasing
    # Annualised vol is non-negative wherever it's defined.
    assert (rm["rolling_vol"].dropna() >= 0).all()


# ── orchestrator ─────────────────────────────────────────────────────────────

def test_attribution_summary_bundles_everything(multi_sector_weights):
    s = a.attribution_summary(DB, multi_sector_weights, a.DEFAULT_BENCHMARK,
                              lookback_days=504, group_by="sector")
    assert "error" not in s
    for k in ("contributions", "benchmark_relative", "brinson", "rolling", "n_obs"):
        assert k in s
    assert s["n_obs"] > 100
    # The bundled pieces are the real thing, not stubs.
    assert not s["contributions"]["by_name"].empty
    assert not s["brinson"]["table"].empty
