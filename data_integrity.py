"""
data_integrity.py — The data-trust foundation (Pillar 1).

Every IC number, every backtest, every risk figure is only as honest as the data
underneath it. This module makes that honesty measurable and enforceable.

Three jobs:

1. QUALITY GATES — per-ticker scorecard (history length, missing-bar gaps, stale
   prices, zero-volume days, extreme/likely-bad moves, flat streaks) plus a
   pass/fail verdict against configurable thresholds, and `clean_universe()` to
   filter a candidate list down to names safe to trade/test on.

2. POINT-IN-TIME UNIVERSE — `tradable_asof()` returns the set of names that, AS OF
   a past date, already existed with enough history and were actively trading.
   This removes look-ahead on universe *entry* (you can't have ranked a stock in
   2018 that IPO'd in 2021). `survivorship_audit()` quantifies the opposite leak:
   whether the warehouse only contains survivors (it does — see below), which
   makes momentum IC and backtests optimistic.

3. POINT-IN-TIME FUNDAMENTALS — `pit_fundamental()` returns the value of a
   fundamental that would have been KNOWN at a date, applying a reporting lag
   (a Q4 figure isn't public until ~45 days after quarter-end). Reads
   `ticker_fundamentals_history`; degrades gracefully (None) until that table is
   populated by the daily snapshot job.

NOTE ON THIS WAREHOUSE: a survivorship_audit will report 0 delisted names —
price_cache currently holds only currently-listed tickers. That is itself the
finding: results computed on it are survivorship-biased upward. The fix is to
ingest delisted-security history (EODHD `get_exchange_symbols(..., delisted=1)` +
EOD), which this module is built to consume once present.

Read-only over price_cache / ticker_fundamentals_history. Shared connection via
market_analysis helpers.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from market_analysis import _connect, _safe_float

log = logging.getLogger(__name__)

# Default quality gates. Tunable per call.
DEFAULT_GATES = {
    "min_history_days": 252,     # require ≥ ~1 trading year of bars
    "max_staleness_days": 7,     # last bar within a week of the warehouse's latest date
    "max_gap_pct": 0.10,         # ≤ 10% of expected trading days missing
    "max_extreme_moves": 5,      # ≤ 5 daily moves beyond ±50% (likely bad ticks / unadjusted splits)
    "max_flat_streak": 15,       # ≤ 15 consecutive unchanged closes (stale feed)
    "min_avg_volume": 0.0,       # optional liquidity floor (0 = off)
}

EXTREME_MOVE = 0.50              # |daily return| above this is flagged


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _global_max_date(db_path: str) -> Optional[date]:
    c = _connect(db_path)
    try:
        row = c.execute("SELECT max(date) FROM price_cache").fetchone()
    finally:
        c.close()
    if not row or row[0] is None:
        return None
    d = row[0]
    return d if isinstance(d, date) else pd.to_datetime(d).date()


def _pull_prices(db_path: str, tickers: Sequence[str], as_of: Optional[date] = None) -> pd.DataFrame:
    """Long-format (ticker,date,adj_close,volume) for the candidate list, optionally
    truncated at `as_of` (no look-ahead)."""
    tickers = [t for t in dict.fromkeys(tickers)]
    if not tickers:
        return pd.DataFrame(columns=["ticker", "date", "adj_close", "volume"])
    c = _connect(db_path)
    try:
        ph = ",".join(["?"] * len(tickers))
        sql = (f"SELECT ticker, date, adj_close, volume FROM price_cache "
               f"WHERE ticker IN ({ph})")
        params = list(tickers)
        if as_of is not None:
            sql += " AND date <= ?"
            params.append(as_of)
        sql += " ORDER BY ticker, date"
        df = c.execute(sql, params).fetchdf()
    finally:
        c.close()
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _max_flat_streak(close: pd.Series) -> int:
    """Longest run of consecutive unchanged closes."""
    if len(close) < 2:
        return 0
    unchanged = (close.diff() == 0).values
    best = run = 0
    for u in unchanged:
        run = run + 1 if u else 0
        best = max(best, run)
    return int(best)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Quality gates + scorecard
# ─────────────────────────────────────────────────────────────────────────────

def quality_scorecard(
    db_path: str,
    tickers: Sequence[str],
    gates: Optional[dict] = None,
    as_of: Optional[date] = None,
) -> pd.DataFrame:
    """Per-ticker data-quality scorecard with a pass/fail verdict.

    Columns: ticker, n_bars, first_date, last_date, history_days, staleness_days,
    expected_bars, gap_pct, n_zero_vol, n_extreme_moves, max_flat_streak,
    avg_volume, passes (bool), fail_reasons (str).
    """
    g = {**DEFAULT_GATES, **(gates or {})}
    gmax = as_of or _global_max_date(db_path)
    df = _pull_prices(db_path, tickers, as_of=as_of)
    cols = ["ticker", "n_bars", "first_date", "last_date", "history_days",
            "staleness_days", "expected_bars", "gap_pct", "n_zero_vol",
            "n_extreme_moves", "max_flat_streak", "avg_volume", "passes", "fail_reasons"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for tk, sub in df.groupby("ticker"):
        sub = sub.sort_values("date")
        close = sub["adj_close"].astype(float)
        vol = sub["volume"].astype(float)
        first_d = sub["date"].iloc[0].date()
        last_d = sub["date"].iloc[-1].date()
        n_bars = len(sub)
        history_days = (last_d - first_d).days
        staleness = (gmax - last_d).days if gmax else np.nan
        # Expected trading days between first & last (business-day count).
        expected = int(np.busday_count(first_d, last_d)) or 1
        gap_pct = max(0.0, 1.0 - n_bars / expected)
        rets = close.pct_change()
        n_extreme = int((rets.abs() > EXTREME_MOVE).sum())
        n_zero_vol = int((vol == 0).sum())
        flat = _max_flat_streak(close)
        avg_vol = _safe_float(vol.tail(60).mean())

        reasons = []
        if n_bars < g["min_history_days"]:
            reasons.append(f"history<{g['min_history_days']}d")
        if not np.isnan(staleness) and staleness > g["max_staleness_days"]:
            reasons.append(f"stale {int(staleness)}d")
        if gap_pct > g["max_gap_pct"]:
            reasons.append(f"gaps {gap_pct:.0%}")
        if n_extreme > g["max_extreme_moves"]:
            reasons.append(f"{n_extreme} extreme moves")
        if flat > g["max_flat_streak"]:
            reasons.append(f"flat {flat}d")
        if g["min_avg_volume"] > 0 and not np.isnan(avg_vol) and avg_vol < g["min_avg_volume"]:
            reasons.append("illiquid")

        rows.append({
            "ticker": tk, "n_bars": n_bars,
            "first_date": first_d, "last_date": last_d,
            "history_days": history_days, "staleness_days": staleness,
            "expected_bars": expected, "gap_pct": gap_pct,
            "n_zero_vol": n_zero_vol, "n_extreme_moves": n_extreme,
            "max_flat_streak": flat, "avg_volume": avg_vol,
            "passes": len(reasons) == 0,
            "fail_reasons": ", ".join(reasons),
        })
    return pd.DataFrame(rows).sort_values(["passes", "ticker"], ascending=[False, True]).reset_index(drop=True)


def clean_universe(
    db_path: str,
    tickers: Sequence[str],
    gates: Optional[dict] = None,
    as_of: Optional[date] = None,
) -> list[str]:
    """Return only the tickers that pass all quality gates."""
    sc = quality_scorecard(db_path, tickers, gates=gates, as_of=as_of)
    if sc.empty:
        return []
    return sc.loc[sc["passes"], "ticker"].tolist()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Point-in-time universe + survivorship audit
# ─────────────────────────────────────────────────────────────────────────────

def tradable_asof(
    db_path: str,
    tickers: Sequence[str],
    as_of_date,
    min_history_days: int = 252,
    max_staleness_days: int = 7,
) -> list[str]:
    """Point-in-time tradable set: names that, AS OF `as_of_date`, already had
    `min_history_days` of price history and were trading within `max_staleness_days`.

    Removes look-ahead on universe *entry* (a stock that IPO'd later can't be in
    the as-of universe). Uses only data dated ≤ as_of_date.
    """
    as_of = pd.to_datetime(as_of_date).date()
    tickers = [t for t in dict.fromkeys(tickers)]
    if not tickers:
        return []
    c = _connect(db_path)
    try:
        ph = ",".join(["?"] * len(tickers))
        df = c.execute(
            f"SELECT ticker, min(date) first_d, max(date) last_d, count(*) n "
            f"FROM price_cache WHERE ticker IN ({ph}) AND date <= ? "
            f"GROUP BY ticker", [*tickers, as_of],
        ).fetchdf()
    finally:
        c.close()
    if df.empty:
        return []
    df["first_d"] = pd.to_datetime(df["first_d"]).dt.date
    df["last_d"] = pd.to_datetime(df["last_d"]).dt.date
    out = []
    for _, r in df.iterrows():
        hist_days = (as_of - r["first_d"]).days
        staleness = (as_of - r["last_d"]).days
        if hist_days >= min_history_days and staleness <= max_staleness_days:
            out.append(r["ticker"])
    return sorted(out)


def survivorship_audit(
    db_path: str,
    tickers: Optional[Sequence[str]] = None,
    horizons_years: Sequence[int] = (1, 3, 5, 10),
    delisted_threshold_days: int = 180,
) -> dict:
    """Quantify survivorship bias in the candidate set (or the whole warehouse).

    Returns:
      total                — number of names
      delisted             — names whose last bar is > threshold before the
                             warehouse's latest date (proxy for delisted/stale)
      delisted_pct
      survivorship_bias    — True when delisted == 0 (only survivors present)
      existed_then         — {years: count} of names that already had a bar on or
                             before (latest − years), i.e. genuinely existed then
      as_of_date           — warehouse latest date used as reference
    """
    gmax = _global_max_date(db_path)
    c = _connect(db_path)
    try:
        if tickers:
            tickers = [t for t in dict.fromkeys(tickers)]
            ph = ",".join(["?"] * len(tickers))
            df = c.execute(
                f"SELECT ticker, min(date) first_d, max(date) last_d "
                f"FROM price_cache WHERE ticker IN ({ph}) GROUP BY ticker", list(tickers),
            ).fetchdf()
        else:
            df = c.execute(
                "SELECT ticker, min(date) first_d, max(date) last_d "
                "FROM price_cache GROUP BY ticker"
            ).fetchdf()
    finally:
        c.close()
    if df.empty or gmax is None:
        return {"total": 0, "delisted": 0, "delisted_pct": np.nan,
                "survivorship_bias": None, "existed_then": {}, "as_of_date": gmax}

    df["first_d"] = pd.to_datetime(df["first_d"]).dt.date
    df["last_d"] = pd.to_datetime(df["last_d"]).dt.date
    total = len(df)
    staleness = df["last_d"].apply(lambda d: (gmax - d).days)
    delisted = int((staleness > delisted_threshold_days).sum())

    existed = {}
    for yb in horizons_years:
        cutoff = gmax - timedelta(days=int(yb * 365.25))
        existed[yb] = int((df["first_d"] <= cutoff).sum())

    return {
        "total": total,
        "delisted": delisted,
        "delisted_pct": delisted / total if total else np.nan,
        "survivorship_bias": delisted == 0,
        "existed_then": existed,
        "as_of_date": gmax,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Point-in-time fundamentals (reporting-lag aware)
# ─────────────────────────────────────────────────────────────────────────────

# Map a "friendly" field name to the history-table column.
_PIT_FIELDS = {
    "market_cap": "market_cap", "eps": "eps_ttm", "eps_ttm": "eps_ttm",
    "revenue": "revenue_ttm", "revenue_ttm": "revenue_ttm",
    "ebitda": "ebitda", "net_income": "net_income", "pe": "pe_ratio",
    "pe_ratio": "pe_ratio", "book_value": "book_value",
    "dividend_yield": "dividend_yield", "operating_margin": "operating_margin",
    "shares_outstanding": "shares_outstanding",
}


def pit_fundamental(
    db_path: str,
    ticker: str,
    field: str,
    as_of_date,
    lag_days: int = 45,
) -> Optional[float]:
    """Value of `field` for `ticker` as it would have been KNOWN at `as_of_date`.

    Applies a reporting lag: a snapshot dated D is only considered known at
    D + lag_days. Returns the most recent such value, or None if the history
    table is empty / has nothing knowable by then.
    """
    col = _PIT_FIELDS.get(field.lower())
    if col is None:
        raise ValueError(f"Unknown PIT field '{field}'. Known: {sorted(_PIT_FIELDS)}")
    as_of = pd.to_datetime(as_of_date).date()
    knowable_on_or_before = as_of - timedelta(days=int(lag_days))
    c = _connect(db_path)
    try:
        row = c.execute(
            f"SELECT {col} FROM ticker_fundamentals_history "
            f"WHERE ticker = ? AND date <= ? AND {col} IS NOT NULL "
            f"ORDER BY date DESC LIMIT 1", [ticker, knowable_on_or_before],
        ).fetchone()
    except Exception as e:
        log.warning("pit_fundamental query failed: %s", e)
        return None
    return _safe_float(row[0]) if row else None


def pit_fundamentals_panel(
    db_path: str,
    tickers: Sequence[str],
    field: str,
    as_of_date,
    lag_days: int = 45,
) -> pd.Series:
    """Point-in-time value of `field` for many tickers as of a date (lag-aware).
    Returns a Series indexed by ticker (NaN where unknown). Empty Series if the
    history table has no usable rows yet."""
    col = _PIT_FIELDS.get(field.lower())
    if col is None:
        raise ValueError(f"Unknown PIT field '{field}'. Known: {sorted(_PIT_FIELDS)}")
    tickers = [t for t in dict.fromkeys(tickers)]
    if not tickers:
        return pd.Series(dtype=float)
    as_of = pd.to_datetime(as_of_date).date()
    knowable = as_of - timedelta(days=int(lag_days))
    c = _connect(db_path)
    try:
        ph = ",".join(["?"] * len(tickers))
        df = c.execute(
            f"SELECT ticker, {col} AS val, date FROM ticker_fundamentals_history "
            f"WHERE ticker IN ({ph}) AND date <= ? AND {col} IS NOT NULL "
            f"ORDER BY ticker, date", [*tickers, knowable],
        ).fetchdf()
    except Exception as e:
        log.warning("pit_fundamentals_panel query failed: %s", e)
        return pd.Series(dtype=float)
    if df.empty:
        return pd.Series(dtype=float)
    # Latest knowable row per ticker.
    latest = df.groupby("ticker").tail(1).set_index("ticker")["val"]
    return latest.apply(_safe_float)
