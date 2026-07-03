"""
data_warehouse.py — Hedge-fund-style data warehouse for the platform.

Single source of truth for all market data, fundamentals, universes, and
data-quality metadata. Backtests, paper trader, and live trader all read
from here. Vendors (EODHD, yfinance) push into here via fetchers.

Tables (defined in hf_dual_momentum_pro_v8.py:_init_db):
    price_cache              — adjusted close per (ticker, date)
    ticker_fundamentals      — IPO date, delisting, sector, mcap, currency
    universes                — saved universe snapshots (e.g. Russell3000@2024-06)
    universe_members         — members of each universe
    user_settings            — persistent API keys etc.

This module is the read/write API. Callers shouldn't talk to DuckDB directly.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Catalog: what's in the warehouse
# ─────────────────────────────────────────────────────────────────────────────

def catalog(db_path: str) -> pd.DataFrame:
    """Per-ticker view: dates, source attribution, sector, fundamentals."""
    c = duckdb.connect(db_path)
    try:
        df = c.execute("""
            WITH src AS (
                SELECT ticker, MODE() WITHIN GROUP (ORDER BY source) AS predominant_source
                FROM price_cache
                WHERE source IS NOT NULL
                GROUP BY ticker
            ),
            ohlcv AS (
                SELECT ticker,
                       COUNT(open)   AS has_open,
                       COUNT(high)   AS has_high,
                       COUNT(low)    AS has_low,
                       COUNT(close)  AS has_close,
                       COUNT(volume) AS has_volume
                FROM price_cache
                GROUP BY ticker
            )
            SELECT
                p.ticker                            AS ticker,
                MIN(p.date)                         AS first_date,
                MAX(p.date)                         AS last_date,
                COUNT(*)                            AS n_bars,
                COALESCE(src.predominant_source, 'legacy') AS source,
                CASE WHEN ohlcv.has_open > 0 AND ohlcv.has_volume > 0
                     THEN 'OHLCV' ELSE 'close-only' END AS bar_shape,
                CASE WHEN f.ticker IS NOT NULL THEN 1 ELSE 0 END AS has_fundamentals,
                COALESCE(f.fundamentals_source, '-') AS fundamentals_source,
                f.name           AS name,
                f.type           AS type,
                f.sector         AS sector,
                f.industry       AS industry,
                f.country        AS country,
                f.currency       AS currency,
                f.market_cap     AS market_cap,
                f.pe_ratio       AS pe_ratio,
                f.dividend_yield AS dividend_yield,
                f.beta           AS beta,
                f.eps            AS eps,
                f.revenue_ttm    AS revenue_ttm,
                f.operating_margin AS operating_margin,
                f.first_listed   AS first_listed,
                f.delisted_date  AS delisted_date,
                f.is_delisted    AS is_delisted
            FROM price_cache p
            LEFT JOIN ticker_fundamentals f ON p.ticker = f.ticker
            LEFT JOIN src                  ON p.ticker = src.ticker
            LEFT JOIN ohlcv                ON p.ticker = ohlcv.ticker
            GROUP BY p.ticker, f.ticker, src.predominant_source,
                     ohlcv.has_open, ohlcv.has_volume, f.fundamentals_source,
                     f.name, f.type, f.sector, f.industry, f.country, f.currency,
                     f.market_cap, f.pe_ratio, f.dividend_yield, f.beta, f.eps,
                     f.revenue_ttm, f.operating_margin,
                     f.first_listed, f.delisted_date, f.is_delisted
            ORDER BY p.ticker
        """).fetchdf()
    finally:
        c.close()
    if df.empty:
        return df
    today = pd.Timestamp.now().normalize()
    df["days_stale"] = (today - pd.to_datetime(df["last_date"])).dt.days
    df["coverage_yrs"] = (
        (pd.to_datetime(df["last_date"]) - pd.to_datetime(df["first_date"])).dt.days / 365.25
    ).round(1)
    return df


def find_fundamentals_gaps(
    db_path: str,
    region_filter: Optional[str] = None,
    suffix_filter: Optional[str] = None,
    limit: Optional[int] = None,
    only_missing_mcap: bool = True,
) -> list[str]:
    """
    Return tickers in price_cache that lack fundamentals data.

    Criteria (any one triggers "needs repair"):
      - No row in ticker_fundamentals at all
      - Row exists but market_cap IS NULL (when only_missing_mcap=True)
      - Row exists but ALL of sector/industry/market_cap are NULL (when False)

    region_filter: e.g. 'India', 'United States' — uses suffix mapping
    suffix_filter: e.g. 'NSE', 'US', 'BSE' — direct suffix match
    limit: max number to return (sorted by ticker for determinism)
    """
    c = duckdb.connect(db_path)
    try:
        # Build the suffix predicate from the region (matches SUFFIX_REGION in market_analysis)
        suffix_clause = ""
        if suffix_filter:
            suffix_clause = f"AND p.ticker LIKE '%.{suffix_filter}'"
        elif region_filter:
            region_to_suffixes = {
                "India":          ["NSE", "BSE"],
                "United States":  ["US"],
                "United Kingdom": ["LSE"],
                "Germany":        ["XETRA", "F"],
                "Japan":          ["TSE"],
                "Hong Kong":      ["HK"],
                "Canada":         ["TO", "V", "NEO"],
                "Australia":      ["AU"],
            }
            suffixes = region_to_suffixes.get(region_filter, [])
            if suffixes:
                conds = " OR ".join([f"p.ticker LIKE '%.{s}'" for s in suffixes])
                suffix_clause = f"AND ({conds})"
        # Define what "blank" means
        if only_missing_mcap:
            blank_clause = "(f.ticker IS NULL OR f.market_cap IS NULL)"
        else:
            blank_clause = ("(f.ticker IS NULL OR "
                            "(f.market_cap IS NULL AND f.sector IS NULL AND f.industry IS NULL))")
        sql = f"""
            SELECT DISTINCT p.ticker
            FROM price_cache p
            LEFT JOIN ticker_fundamentals f ON p.ticker = f.ticker
            WHERE {blank_clause}
            {suffix_clause}
            ORDER BY p.ticker
            {f"LIMIT {int(limit)}" if limit else ""}
        """
        return [row[0] for row in c.execute(sql).fetchall()]
    finally:
        c.close()


def fundamentals_coverage(db_path: str) -> dict:
    """Per-source breakdown of fundamentals coverage."""
    c = duckdb.connect(db_path)
    try:
        n_tickers = c.execute("SELECT COUNT(DISTINCT ticker) FROM price_cache").fetchone()[0] or 0
        n_fund    = c.execute("SELECT COUNT(*) FROM ticker_fundamentals").fetchone()[0] or 0
        try:
            by_source = c.execute(
                "SELECT COALESCE(fundamentals_source,'(unmarked)') AS src, COUNT(*) AS n "
                "FROM ticker_fundamentals GROUP BY 1 ORDER BY 2 DESC"
            ).fetchdf()
        except Exception:
            by_source = pd.DataFrame()
    finally:
        c.close()
    return {
        "n_tickers":  int(n_tickers),
        "n_fund":     int(n_fund),
        "coverage":   float(n_fund) / float(n_tickers) if n_tickers else 0.0,
        "by_source":  by_source,
    }


def warehouse_stats(db_path: str) -> dict:
    """Summary stats: n_tickers, n_rows, on-disk MB, oldest/newest dates."""
    c = duckdb.connect(db_path)
    try:
        n_tk = c.execute("SELECT COUNT(DISTINCT ticker) FROM price_cache").fetchone()[0]
        n_rows = c.execute("SELECT COUNT(*) FROM price_cache").fetchone()[0]
        oldest, newest = c.execute(
            "SELECT MIN(date), MAX(date) FROM price_cache"
        ).fetchone()
        n_fund = c.execute("SELECT COUNT(*) FROM ticker_fundamentals").fetchone()[0]
        n_universes = c.execute("SELECT COUNT(DISTINCT universe_code) FROM universes").fetchone()[0]
    finally:
        c.close()
    size_mb = round(Path(db_path).stat().st_size / 1024 / 1024, 2) if Path(db_path).exists() else 0
    return {
        "n_tickers":      n_tk or 0,
        "n_rows":         n_rows or 0,
        "n_fundamentals": n_fund or 0,
        "n_universes":    n_universes or 0,
        "size_mb":        size_mb,
        "oldest":         oldest,
        "newest":         newest,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Data quality
# ─────────────────────────────────────────────────────────────────────────────

def detect_gaps(
    db_path: str,
    min_gap_days: int = 5,
    max_results: int = 200,
) -> pd.DataFrame:
    """Return tickers with calendar gaps > min_gap_days between consecutive
    cached bars (excluding weekends — we tolerate 3-day weekend gaps)."""
    c = duckdb.connect(db_path)
    try:
        df = c.execute("""
            WITH ordered AS (
                SELECT ticker, date,
                       LAG(date) OVER (PARTITION BY ticker ORDER BY date) AS prev_date
                FROM price_cache
            )
            SELECT ticker,
                   prev_date     AS gap_start,
                   date          AS gap_end,
                   (date - prev_date) AS gap_days
            FROM ordered
            WHERE prev_date IS NOT NULL AND (date - prev_date) > ?
            ORDER BY (date - prev_date) DESC
            LIMIT ?
        """, [min_gap_days, max_results]).fetchdf()
    finally:
        c.close()
    return df


def detect_stale(db_path: str, stale_days: int = 14) -> pd.DataFrame:
    """Tickers whose most recent cached bar is more than stale_days ago."""
    c = duckdb.connect(db_path)
    try:
        df = c.execute("""
            SELECT ticker, MAX(date) AS last_date
            FROM price_cache
            GROUP BY ticker
        """).fetchdf()
    finally:
        c.close()
    if df.empty:
        return df
    today = pd.Timestamp.now().normalize()
    df["days_stale"] = (today - pd.to_datetime(df["last_date"])).dt.days
    return df[df["days_stale"] > stale_days].sort_values("days_stale", ascending=False)


def detect_price_anomalies(
    db_path: str,
    pct_threshold: float = 0.50,
    max_results: int = 100,
) -> pd.DataFrame:
    """Single-bar percentage moves exceeding threshold (likely data errors)."""
    c = duckdb.connect(db_path)
    try:
        df = c.execute("""
            WITH px AS (
                SELECT ticker, date, adj_close,
                       LAG(adj_close) OVER (PARTITION BY ticker ORDER BY date) AS prev
                FROM price_cache
            )
            SELECT ticker, date, adj_close, prev,
                   (adj_close - prev) / prev AS pct_chg
            FROM px
            WHERE prev IS NOT NULL AND prev > 0
              AND ABS((adj_close - prev) / prev) > ?
            ORDER BY ABS((adj_close - prev) / prev) DESC
            LIMIT ?
        """, [pct_threshold, max_results]).fetchdf()
    finally:
        c.close()
    return df


def detect_nan_counts(db_path: str) -> pd.DataFrame:
    """Per-ticker NaN / zero counts in cached prices (data quality flags)."""
    c = duckdb.connect(db_path)
    try:
        df = c.execute("""
            SELECT
                ticker,
                COUNT(*) AS total_bars,
                SUM(CASE WHEN adj_close IS NULL THEN 1 ELSE 0 END) AS null_bars,
                SUM(CASE WHEN adj_close = 0 THEN 1 ELSE 0 END)     AS zero_bars
            FROM price_cache
            GROUP BY ticker
            HAVING SUM(CASE WHEN adj_close IS NULL THEN 1 ELSE 0 END) > 0
                OR SUM(CASE WHEN adj_close = 0 THEN 1 ELSE 0 END) > 0
            ORDER BY null_bars + zero_bars DESC
        """).fetchdf()
    finally:
        c.close()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Fetch — wraps universe_provider with a tighter API + progress
# ─────────────────────────────────────────────────────────────────────────────

def fetch_tickers(
    tickers: list[str],
    eodhd_key: str,
    db_path: str,
    start: str = "1995-01-01",
    progress_cb=None,
    force_refresh: bool = False,
) -> dict:
    """Fetch + cache prices for a list of tickers. Returns summary dict."""
    import universe_provider as _up
    up = _up.UniverseProvider(eodhd_key=eodhd_key, db_path=db_path)
    return up.prefetch_universe(
        tickers=tickers, start=start,
        progress_cb=progress_cb, force_refresh=force_refresh,
    )


def fetch_universe(
    universe_code: str,
    eodhd_key: str,
    db_path: str,
    start: str = "1995-01-01",
    progress_cb=None,
    fetch_prices: bool = True,
    force_refresh: bool = False,
) -> dict:
    """
    Load an index/universe (e.g. RUSSELL3000) → save members → optionally
    prefetch prices for every member.
    """
    import universe_provider as _up
    up = _up.UniverseProvider(eodhd_key=eodhd_key, db_path=db_path)
    members = up.get_universe(universe_code, force_refresh=force_refresh)
    out = {"universe_code": universe_code, "n_members": len(members), "prices": None}
    if fetch_prices and members:
        out["prices"] = up.prefetch_universe(
            members, start=start, progress_cb=progress_cb,
            force_refresh=force_refresh,
        )
    return out


def list_universe_snapshots(db_path: str) -> pd.DataFrame:
    """All saved universes from the `universes` table."""
    c = duckdb.connect(db_path)
    try:
        df = c.execute("""
            SELECT universe_id, universe_code, asof_date, n_members, source, fetched_ts
            FROM universes
            ORDER BY fetched_ts DESC
        """).fetchdf()
    finally:
        c.close()
    return df


def universe_members(db_path: str, universe_id: str) -> pd.DataFrame:
    c = duckdb.connect(db_path)
    try:
        df = c.execute("""
            SELECT ticker, weight, sector, market_cap
            FROM universe_members
            WHERE universe_id = ?
            ORDER BY market_cap DESC NULLS LAST, ticker
        """, [universe_id]).fetchdf()
    finally:
        c.close()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Export — CSV or Parquet
# ─────────────────────────────────────────────────────────────────────────────

def export_prices(
    db_path: str,
    out_dir: str,
    tickers: Optional[list[str]] = None,
    format: str = "csv_per_ticker",  # 'csv_per_ticker' | 'csv_single' | 'parquet'
) -> dict:
    """Dump cached prices to disk. Returns summary."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    c = duckdb.connect(db_path)
    try:
        if tickers:
            df = c.execute(
                "SELECT ticker, date, adj_close FROM price_cache "
                "WHERE ticker = ANY(?) ORDER BY ticker, date",
                [tickers],
            ).fetchdf()
        else:
            df = c.execute(
                "SELECT ticker, date, adj_close FROM price_cache ORDER BY ticker, date"
            ).fetchdf()
    finally:
        c.close()
    if df.empty:
        return {"n_tickers": 0, "n_rows": 0, "paths": []}

    paths = []
    if format == "csv_single":
        p = Path(out_dir) / "prices.csv"
        df.to_csv(p, index=False)
        paths.append(str(p))
    elif format == "parquet":
        p = Path(out_dir) / "prices.parquet"
        df.to_parquet(p, index=False)
        paths.append(str(p))
    else:  # csv_per_ticker
        for tk, sub in df.groupby("ticker"):
            safe = tk.replace("/", "_").replace(":", "_")
            p = Path(out_dir) / f"{safe}.csv"
            sub[["date", "adj_close"]].to_csv(p, index=False)
            paths.append(str(p))
    return {"n_tickers": df["ticker"].nunique(), "n_rows": len(df), "paths": paths, "format": format}


def export_fundamentals(db_path: str, out_path: str) -> int:
    c = duckdb.connect(db_path)
    try:
        df = c.execute("SELECT * FROM ticker_fundamentals").fetchdf()
    finally:
        c.close()
    df.to_csv(out_path, index=False)
    return len(df)
