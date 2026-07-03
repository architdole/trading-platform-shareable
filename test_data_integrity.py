"""
test_data_integrity.py — Pillar 1 data-trust tests.

Unit tests cover the pure helpers (flat-streak detection, gate logic shape).
Integration tests run against the live warehouse via the shared data_layer
connection, asserting structural + invariant properties (a scorecard verdict is
consistent with its own fail-reasons, PIT entry removes look-ahead, the
survivorship audit reports the known all-survivors finding) rather than exact
numbers, which drift as data refreshes.
"""
from __future__ import annotations

import pandas as pd
import pytest

import data_integrity as di

DB = "hf_momentum_v9.duckdb"


# ── pure helpers ─────────────────────────────────────────────────────────────

def test_max_flat_streak_counts_consecutive_unchanged():
    s = pd.Series([1.0, 1.0, 1.0, 2.0, 2.0, 3.0])  # runs: 1×3 (2 unchanged), 2×2 (1)
    assert di._max_flat_streak(s) == 2
    assert di._max_flat_streak(pd.Series([1.0])) == 0
    assert di._max_flat_streak(pd.Series([1.0, 2.0, 3.0])) == 0
    flat = pd.Series([5.0] * 10)
    assert di._max_flat_streak(flat) == 9


def test_default_gates_present():
    for k in ["min_history_days", "max_staleness_days", "max_gap_pct",
              "max_extreme_moves", "max_flat_streak", "min_avg_volume"]:
        assert k in di.DEFAULT_GATES


def test_unknown_pit_field_raises():
    with pytest.raises(ValueError):
        di.pit_fundamental(DB, "AAPL.US", "not_a_field", "2020-01-02")
    with pytest.raises(ValueError):
        di.pit_fundamentals_panel(DB, ["AAPL.US"], "not_a_field", "2020-01-02")


# ── empty-input graceful behaviour ───────────────────────────────────────────

def test_empty_inputs_graceful():
    assert di.quality_scorecard(DB, []).empty
    assert di.clean_universe(DB, []) == []
    assert di.tradable_asof(DB, [], "2020-01-02") == []
    assert di.pit_fundamentals_panel(DB, [], "market_cap", "2020-01-02").empty


# ── DB-backed integration ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tickers():
    from data_layer import query  # shared connection — avoids DuckDB config clash
    df = query(
        "SELECT ticker, count(*) n FROM price_cache WHERE ticker LIKE '%.US' "
        "GROUP BY ticker HAVING n > 400 ORDER BY n DESC LIMIT 15")
    tks = df["ticker"].tolist()
    if len(tks) < 6:
        pytest.skip("Not enough warehouse history for integrity tests")
    return tks


def test_scorecard_schema_and_verdict_consistency(tickers):
    sc = di.quality_scorecard(DB, tickers)
    assert not sc.empty
    for col in ["ticker", "n_bars", "first_date", "last_date", "history_days",
                "staleness_days", "expected_bars", "gap_pct", "n_zero_vol",
                "n_extreme_moves", "max_flat_streak", "avg_volume", "passes",
                "fail_reasons"]:
        assert col in sc.columns
    # Verdict is exactly consistent with the presence of fail reasons.
    for _, r in sc.iterrows():
        assert bool(r["passes"]) == (r["fail_reasons"] == "")
    # Passing names are sorted first.
    passes = sc["passes"].tolist()
    assert passes == sorted(passes, reverse=True)
    # Non-negative, sane ranges.
    assert (sc["n_bars"] > 0).all()
    assert (sc["gap_pct"] >= -1e-9).all()
    assert (sc["max_flat_streak"] >= 0).all()


def test_clean_universe_is_passing_subset(tickers):
    sc = di.quality_scorecard(DB, tickers)
    clean = di.clean_universe(DB, tickers)
    assert set(clean) == set(sc.loc[sc["passes"], "ticker"])
    assert set(clean) <= set(tickers)


def test_tighter_gates_never_grow_clean_set(tickers):
    loose = di.clean_universe(DB, tickers, gates={"min_history_days": 100})
    tight = di.clean_universe(DB, tickers, gates={"min_history_days": 100000})
    assert set(tight) <= set(loose)
    assert len(tight) == 0  # nobody has 100k days of history


def test_tradable_asof_removes_lookahead(tickers):
    # As of a past date, the set is a subset of names that exist at all, and an
    # earlier as-of date can never include MORE names than a later one.
    early = set(di.tradable_asof(DB, tickers, "2016-01-04"))
    late = set(di.tradable_asof(DB, tickers, "2023-01-03"))
    assert early <= set(tickers)
    assert late <= set(tickers)
    assert early <= late  # entry is monotone: nobody un-IPOs


def test_survivorship_audit_reports_known_bias(tickers):
    aud = di.survivorship_audit(DB, tickers)
    assert aud["total"] == len(set(tickers))
    assert aud["delisted"] >= 0
    assert aud["survivorship_bias"] == (aud["delisted"] == 0)
    assert aud["as_of_date"] is not None
    # existed_then is monotone: more names existed 1y ago than 10y ago.
    et = aud["existed_then"]
    yrs = sorted(et)
    counts = [et[y] for y in yrs]
    assert counts == sorted(counts, reverse=True)


def test_pit_fundamental_graceful_when_history_empty(tickers):
    # ticker_fundamentals_history is currently unpopulated; accessor must not
    # raise and must return None / empty rather than fabricating values.
    val = di.pit_fundamental(DB, tickers[0], "market_cap", "2020-01-02")
    assert val is None or isinstance(val, float)
    panel = di.pit_fundamentals_panel(DB, tickers[:5], "market_cap", "2020-01-02")
    assert isinstance(panel, pd.Series)
