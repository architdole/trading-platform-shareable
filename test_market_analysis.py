"""
test_market_analysis.py — Market Analysis pillar tests.

Covers the four capabilities the pillar exposes: Macro (cross-asset risk-on/off),
Market regime (benchmark trend/vol/drawdown), Sector breadth (already covered by
the breadth functions; here we test the regime breadth snapshot), and Sentiment
(normalized news sentiment by ticker / sector / market).

The strongest tests are exact invariants and accounting identities:
  • Article-weighted market sentiment EQUALS the weighted mean of per-ticker rows.
  • Sentiment distribution counts SUM to the number of covered tickers.
  • Benchmark drawdown and "below 52-week high" are ≤ 0 by construction.
  • Composite regime labels are CONSISTENT with their score thresholds.
  • macro risk_class tags exactly partition the sleeve map.
Plus pure-helper unit tests, graceful degradation on missing data, and a
DB-backed structural pass over the live warehouse.

Per the project's DuckDB shared-connection rule, raw SQL goes through
`from data_layer import query` — never duckdb.connect(read_only=True).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import market_analysis as M

DB = "hf_momentum_v9.duckdb"


# ── pure helpers (no DB) ──────────────────────────────────────────────────────

def test_sent_label_thresholds():
    assert M._sent_label(0.99) == "Bullish"
    assert M._sent_label(M._SENT_BULL) == "Bullish"          # boundary inclusive
    assert M._sent_label(0.50) == "Neutral"
    assert M._sent_label(M._SENT_BEAR) == "Bearish"          # boundary inclusive
    assert M._sent_label(0.01) == "Bearish"
    assert M._sent_label(np.nan) == "n/a"
    assert M._sent_label(None) == "n/a"


def test_trend_label_logic():
    assert M._trend_label(100, 90, 80) == "Up"        # above both
    assert M._trend_label(70,  90, 80) == "Down"      # below both
    assert M._trend_label(85,  90, 80) == "Sideways"  # between
    assert M._trend_label(100, np.nan, 80) == "Up"    # one MA missing, above it
    assert M._trend_label(70,  np.nan, 80) == "Down"
    assert M._trend_label(100, np.nan, np.nan) == "n/a"   # no MA at all


def test_macro_sleeve_map_is_well_formed():
    keys = set(M.MACRO_SLEEVES)
    # Every risk-on / risk-off sleeve is a real sleeve.
    assert set(M._RISK_ON_SLEEVES).issubset(keys)
    assert set(M._RISK_OFF_SLEEVES).issubset(keys)
    # Risk-on and risk-off are disjoint.
    assert not (set(M._RISK_ON_SLEEVES) & set(M._RISK_OFF_SLEEVES))
    # Candidate lists are non-empty lists of "TICKER.SUFFIX" strings.
    for sleeve, cands in M.MACRO_SLEEVES.items():
        assert isinstance(cands, list) and cands
        assert all(isinstance(t, str) and "." in t for t in cands)
    # Horizons are positive integer bar counts.
    assert all(isinstance(v, int) and v > 0 for v in M.MACRO_HORIZONS.values())


# ── graceful degradation (bogus inputs over the live DB) ──────────────────────

def test_sentiment_overview_empty_graceful():
    so = M.sentiment_overview(DB, tickers=["ZZZZ.XX"], lookback_days=60)
    assert np.isnan(so["market_sentiment"])
    assert so["label"] == "n/a"
    assert so["n_tickers"] == 0
    assert so["by_ticker"].empty
    assert so["distribution"] == {"bullish": 0, "neutral": 0, "bearish": 0}
    assert so["timeseries"].empty
    assert so["asof"] is None


def test_sector_sentiment_empty_graceful():
    ss = M.sector_sentiment(DB, tickers=["ZZZZ.XX"], lookback_days=60)
    assert isinstance(ss, pd.DataFrame)
    assert ss.empty


def test_market_regime_bad_bench_graceful():
    mr = M.market_regime(DB, bench="ZZZZ.XX")
    assert mr["n_obs"] == 0
    assert mr["regime"] == "Unknown"
    assert np.isnan(mr["regime_score"])
    assert mr["breadth"] is None


def test_news_avg_polarity_empty_graceful():
    np_ = M._news_avg_polarity(DB, tickers=["ZZZZ.XX"], lookback_days=60)
    assert np_["n_articles"] == 0
    assert np.isnan(np_["avg_polarity"])


# ── DB-backed fixtures ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def breadth_universe():
    """Deep-history US names so the 200-day breadth MA actually resolves."""
    from data_layer import query  # shared connection — avoids DuckDB config clash
    df = query(
        "SELECT ticker FROM price_cache WHERE ticker LIKE '%.US' "
        "GROUP BY ticker HAVING count(*) > 800 ORDER BY ticker"
    )
    tks = df["ticker"].tolist()
    if len(tks) < 5:
        pytest.skip("Not enough deep-history US names for breadth tests")
    return tks


# ── MACRO ─────────────────────────────────────────────────────────────────────

def test_macro_overview_structure_and_bounds():
    mo = M.macro_overview(DB)
    for k in ("table", "risk_score", "regime", "stock_bond", "n_assets", "asof"):
        assert k in mo
    t = mo["table"]
    if t.empty:
        pytest.skip("No macro history in warehouse")
    assert mo["n_assets"] == len(t)
    # Score in range; regime label valid.
    assert np.isnan(mo["risk_score"]) or (-1.0001 <= mo["risk_score"] <= 1.0001)
    assert mo["regime"] in {"Risk-On", "Neutral", "Risk-Off", "Unknown"}
    # Each row is correctly tagged and shaped.
    assert set(t["risk_class"]).issubset({"Risk-On", "Risk-Off", "Neutral"})
    assert set(t["trend"]).issubset({"Up", "Down", "Sideways", "n/a"})
    for col in ("above_50dma", "above_200dma"):
        vals = t[col].dropna().unique()
        assert set(vals).issubset({0.0, 1.0})
    # Every horizon produced a return column.
    for hz in M.MACRO_HORIZONS:
        assert f"ret_{hz}" in t.columns
    # Vol is non-negative wherever defined.
    assert (t["vol_3m"].dropna() >= 0).all()
    # The risk_class tag matches the sleeve→camp mapping exactly.
    for _, r in t.iterrows():
        expect = ("Risk-On"  if r["sleeve"] in M._RISK_ON_SLEEVES  else
                  "Risk-Off" if r["sleeve"] in M._RISK_OFF_SLEEVES else "Neutral")
        assert r["risk_class"] == expect


def test_macro_regime_threshold_consistency():
    mo = M.macro_overview(DB)
    rs = mo["risk_score"]
    if np.isnan(rs):
        pytest.skip("No macro score")
    if rs > 0.20:
        assert mo["regime"] == "Risk-On"
    elif rs < -0.20:
        assert mo["regime"] == "Risk-Off"
    else:
        assert mo["regime"] == "Neutral"


# ── MARKET REGIME ─────────────────────────────────────────────────────────────

def test_market_regime_structure_and_invariants(breadth_universe):
    mr = M.market_regime(DB, bench="SPY.US", universe_tickers=breadth_universe)
    if mr["n_obs"] < 60:
        pytest.skip("No SPY history in warehouse")
    assert mr["n_obs"] > 100
    # Score bounded; label valid.
    assert -1.0001 <= mr["regime_score"] <= 1.0001
    assert mr["regime"] in {"Bullish", "Neutral", "Bearish", "Unknown"}
    assert mr["cross"] in {"Golden Cross", "Death Cross", "n/a"}
    # Level metrics are positive prices.
    assert mr["last"] > 0 and mr["dma50"] > 0
    # Drawdown and below-52w-high are ≤ 0 by construction (price ≤ peak ≤ 52w max).
    assert mr["drawdown"] <= 1e-9
    assert mr["below_52w_high"] <= 1e-9
    # Vol non-negative; percentile in the unit interval.
    assert mr["vol_21d"] >= 0
    assert np.isnan(mr["vol_pct"]) or (0.0 <= mr["vol_pct"] <= 1.0)
    # All trailing returns are finite numbers.
    for hz in ("1M", "3M", "6M", "1Y"):
        assert hz in mr["returns"]
        assert np.isfinite(mr["returns"][hz])


def test_market_regime_score_threshold_consistency():
    mr = M.market_regime(DB, bench="SPY.US")
    sc = mr["regime_score"]
    if np.isnan(sc):
        pytest.skip("No SPY score")
    if sc > 0.33:
        assert mr["regime"] == "Bullish"
    elif sc < -0.33:
        assert mr["regime"] == "Bearish"
    else:
        assert mr["regime"] == "Neutral"


def test_market_regime_breadth_in_unit_interval(breadth_universe):
    mr = M.market_regime(DB, bench="SPY.US", universe_tickers=breadth_universe)
    b = mr["breadth"]
    if b is None:
        pytest.skip("No breadth snapshot")
    for v in b.values():
        assert np.isnan(v) or (0.0 <= v <= 1.0)


# ── SENTIMENT ─────────────────────────────────────────────────────────────────

def test_sentiment_overview_db_structure():
    so = M.sentiment_overview(DB, lookback_days=90)
    if so["n_tickers"] == 0:
        pytest.skip("No sentiment data in warehouse")
    assert 0.0 <= so["market_sentiment"] <= 1.0
    assert so["label"] in {"Bullish", "Neutral", "Bearish"}
    by = so["by_ticker"]
    assert not by.empty
    assert {"ticker", "sentiment", "articles", "label"}.issubset(by.columns)
    # by_ticker is sorted descending by sentiment.
    assert by["sentiment"].is_monotonic_decreasing
    # Sentiment values are probabilities.
    assert ((by["sentiment"] >= 0) & (by["sentiment"] <= 1)).all()
    # Label thresholds line up with the values.
    for _, r in by.iterrows():
        assert r["label"] == M._sent_label(r["sentiment"])
    # top_positive / top_negative are consistent with the sort.
    assert so["top_positive"].iloc[0]["ticker"] == by.iloc[0]["ticker"]
    assert so["top_negative"].iloc[0]["ticker"] == by.iloc[-1]["ticker"]


def test_sentiment_market_value_is_article_weighted_identity():
    """market_sentiment == Σ(sentiment·articles)/Σ(articles) over per-ticker rows."""
    so = M.sentiment_overview(DB, lookback_days=90)
    by = so["by_ticker"]
    if by.empty:
        pytest.skip("No sentiment data")
    w = by["articles"].clip(lower=0)
    if w.sum() > 0:
        expected = float((by["sentiment"] * w).sum() / w.sum())
    else:
        expected = float(by["sentiment"].mean())
    assert abs(expected - so["market_sentiment"]) < 1e-9


def test_sentiment_distribution_counts_consistent():
    so = M.sentiment_overview(DB, lookback_days=90)
    by = so["by_ticker"]
    if by.empty:
        pytest.skip("No sentiment data")
    d = so["distribution"]
    assert d["bullish"] + d["neutral"] + d["bearish"] == len(by)
    assert d["bullish"] == int((by["label"] == "Bullish").sum())
    assert d["bearish"] == int((by["label"] == "Bearish").sum())


def test_sentiment_timeseries_bounded():
    so = M.sentiment_overview(DB, lookback_days=90)
    ts = so["timeseries"]
    if ts.empty:
        pytest.skip("No sentiment timeseries")
    assert ts.index.is_monotonic_increasing
    assert ((ts >= 0) & (ts <= 1)).all()


def test_sector_sentiment_db_structure():
    ss = M.sector_sentiment(DB, lookback_days=90)
    if ss.empty:
        pytest.skip("No sector-classified sentiment in warehouse")
    assert {"sector", "n_tickers", "n_articles", "sentiment", "label"}.issubset(ss.columns)
    assert ((ss["sentiment"] >= 0) & (ss["sentiment"] <= 1)).all()
    assert ss["sentiment"].is_monotonic_decreasing            # sorted desc
    assert (ss["n_tickers"] >= 1).all()
    for _, r in ss.iterrows():
        assert r["label"] == M._sent_label(r["sentiment"])


# ── DASHBOARD ─────────────────────────────────────────────────────────────────

def test_market_dashboard_bundles_everything(breadth_universe):
    dash = M.market_dashboard(DB, bench="SPY.US", universe_tickers=breadth_universe)
    for k in ("macro", "regime", "sentiment", "headline", "bench", "asof"):
        assert k in dash
    # The bundled pieces are the real thing, not stubs.
    assert not dash["macro"]["table"].empty
    assert dash["regime"]["n_obs"] > 100
    assert not dash["sentiment"]["by_ticker"].empty


def test_dashboard_headline_matches_components(breadth_universe):
    dash = M.market_dashboard(DB, bench="SPY.US", universe_tickers=breadth_universe)
    h = dash["headline"]
    # Headline is a faithful projection of the component dicts.
    assert h["macro_regime"]  == dash["macro"]["regime"]
    assert h["market_regime"] == dash["regime"]["regime"]
    assert h["sentiment"]     == dash["sentiment"]["label"]
    # Numeric headline fields equal their sources (NaN-safe).
    def _eq(a, b):
        return (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-12
    assert _eq(h["macro_risk_score"], dash["macro"]["risk_score"])
    assert _eq(h["regime_score"],     dash["regime"]["regime_score"])
    assert _eq(h["sentiment_score"],  dash["sentiment"]["market_sentiment"])
