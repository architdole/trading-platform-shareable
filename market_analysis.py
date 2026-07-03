"""
market_analysis.py — Market Analysis primitives.

Provides:
  * `screener_table(db_path, tickers)` — per-ticker row matching the user's
    Excel screener: returns, vol, RSI, fundamentals, etc.
  * `breadth_timeseries(db_path, tickers, metric, threshold)` — % of stocks
    crossing a threshold over time (e.g. % above RSI 55).
  * `sector_breadth(db_path, tickers)` — same but grouped by sector.
  * `relative_momentum(db_path, tickers, bench)` — per-ticker relative strength.

All functions are read-only over `price_cache` + `ticker_fundamentals` —
nothing here calls EODHD. Computations are in pandas/numpy.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

# Institutional pattern: single shared connection per process via data_layer.
# Falls back to ad-hoc duckdb.connect if data_layer is unavailable (test contexts).
try:
    _DATA_LAYER_OK = True
except Exception:
    _DATA_LAYER_OK = False

log = logging.getLogger(__name__)


def _connect(_db_path):
    """Reuse the data_layer shared connection when available."""
    if _DATA_LAYER_OK:
        from data_layer import get_conn
        # Return a wrapper that ignores .close() so the shared conn isn't killed
        class _Proxy:
            def __init__(self, c): self._c = c
            def execute(self, *a, **k): return self._c.execute(*a, **k)
            def cursor(self):           return self._c.cursor()
            def close(self):            pass  # NEVER close the shared connection
        return _Proxy(get_conn())
    return duckdb.connect(_db_path)



# ─────────────────────────────────────────────────────────────────────────────
# Low-level metrics (pure pandas)
# ─────────────────────────────────────────────────────────────────────────────

def rsi(s: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = s.diff()
    up = delta.clip(lower=0)
    dn = (-delta.clip(upper=0))
    up_ema = up.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    dn_ema = dn.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    rs = up_ema / dn_ema.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def pct_change_over(s: pd.Series, bars: int) -> float:
    """Return latest pct_change over `bars`, scalar."""
    if len(s) < bars + 1:
        return np.nan
    return _safe_float(s.iloc[-1] / s.iloc[-1 - bars] - 1)


def _safe_float(x) -> float:
    """Coerce any pandas/numpy scalar (including pd.NA, NaT) to float — NaN on failure."""
    try:
        if x is None:
            return np.nan
        if pd.isna(x):
            return np.nan
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# ─────────────────────────────────────────────────────────────────────────────
# Universe classification — region, mcap tier, etc.
# ─────────────────────────────────────────────────────────────────────────────

# Map EODHD suffix → region (broad)
SUFFIX_REGION = {
    "US": "United States",
    "NSE": "India", "BSE": "India",
    "LSE": "United Kingdom",
    "XETRA": "Germany", "F": "Germany",
    "PA": "France",  "AS": "Netherlands", "BR": "Belgium", "LS": "Portugal",
    "MC": "Spain", "MI": "Italy", "SW": "Switzerland", "VI": "Austria",
    "ST": "Sweden", "HE": "Finland", "OL": "Norway", "CO": "Denmark",
    "TO": "Canada",  "V": "Canada", "NEO": "Canada",
    "AU": "Australia", "TSE": "Japan", "HK": "Hong Kong",
    "SHE": "China",  "SHG": "China",
    "KO": "South Korea", "KQ": "South Korea",
    "TW": "Taiwan", "SA": "Brazil", "MX": "Mexico",
    "SI": "Singapore",
    "INDX": "Index", "FOREX": "FX", "CC": "Crypto",
}

# FX rates for converting local-currency market cap → USD before tiering.
# Approximate spot rates. For institutional-grade, refresh daily from EODHD FOREX.
FX_TO_USD = {
    "USD": 1.00, "EUR": 1.08, "GBP": 1.27, "CHF": 1.13, "JPY": 1/150.0,
    "INR": 1/83.0, "CNY": 1/7.2, "HKD": 1/7.8, "SGD": 1/1.34,
    "AUD": 0.66, "CAD": 0.74, "NZD": 0.61, "ZAR": 1/19.0, "BRL": 1/5.0,
    "MXN": 1/17.0, "KRW": 1/1330.0, "TWD": 1/32.0, "IDR": 1/15800.0,
    "THB": 1/35.0, "MYR": 1/4.7, "SEK": 1/10.5, "NOK": 1/10.6, "DKK": 1/6.9,
    "PLN": 1/4.0, "TRY": 1/30.0, "RUB": 1/90.0, "ILS": 1/3.7,
}


def _mcap_to_usd(mcap: float | None, currency: str | None) -> float:
    """Convert local-currency market cap to USD for cross-region comparison."""
    if mcap is None or pd.isna(mcap) or mcap <= 0:
        return np.nan
    fx = FX_TO_USD.get((currency or "USD").upper(), 1.0)
    return float(mcap) * fx


# Market-cap tier thresholds (USD-normalized so cross-region comparison works)
def _mcap_tier(mcap_usd: float | None) -> str:
    if mcap_usd is None or np.isnan(mcap_usd) or mcap_usd <= 0:
        return "Unknown"
    if mcap_usd >= 200_000_000_000: return "Mega ($200B+)"
    if mcap_usd >=  10_000_000_000: return "Large ($10-200B)"
    if mcap_usd >=   2_000_000_000: return "Mid ($2-10B)"
    if mcap_usd >=     300_000_000: return "Small ($300M-2B)"
    return "Micro (<$300M)"


def classify_universe(db_path: str, tickers: Optional[list[str]] = None) -> pd.DataFrame:
    """
    Return DataFrame: ticker, region, exchange, sector, industry, market_cap,
    mcap_tier, currency — useful for filtering across the Market Analysis tabs.
    """
    c = _connect(db_path)
    try:
        if tickers:
            ph = ",".join(["?"] * len(tickers))
            df = c.execute(
                f"SELECT p.ticker, "
                f"COALESCE(f.sector, '(Unknown)')   AS sector, "
                f"COALESCE(f.industry,'(Unknown)')  AS industry, "
                f"f.market_cap, f.currency, f.country "
                f"FROM (SELECT DISTINCT ticker FROM price_cache WHERE ticker IN ({ph})) p "
                f"LEFT JOIN ticker_fundamentals f ON p.ticker = f.ticker",
                tickers,
            ).fetchdf()
        else:
            df = c.execute(
                "SELECT p.ticker, "
                "COALESCE(f.sector, '(Unknown)')   AS sector, "
                "COALESCE(f.industry,'(Unknown)')  AS industry, "
                "f.market_cap, f.currency, f.country "
                "FROM (SELECT DISTINCT ticker FROM price_cache) p "
                "LEFT JOIN ticker_fundamentals f ON p.ticker = f.ticker"
            ).fetchdf()
    finally:
        c.close()
    if df.empty:
        return df
    # Region from suffix
    df["exchange"] = df["ticker"].apply(lambda s: s.rsplit(".", 1)[-1] if "." in s else "(none)")
    df["region"] = df["exchange"].map(SUFFIX_REGION).fillna(df["country"]).fillna("(Other)")
    # USD-normalized market cap → proper cross-region tier comparison
    df["market_cap_usd"] = df.apply(
        lambda r: _mcap_to_usd(r["market_cap"], r["currency"]),
        axis=1,
    )
    df["mcap_tier"] = df["market_cap_usd"].apply(_mcap_tier)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Per-ticker screener row (the Excel-like table)
# ─────────────────────────────────────────────────────────────────────────────

def screener_table(db_path: str, tickers: Optional[list[str]] = None) -> pd.DataFrame:
    """
    Build a row per ticker with columns matching the user's screener:
      close, %Weekly, %1M, %1Y, 6M_chg, %1Q, volume, industry, sector,
      20D_StdDev, market_cap, sales (revenue_ttm), EPS, ROE, ROA, ROCE-proxy,
      Monthly_RSI, 200DMA, %_above_200DMA
    """
    c = _connect(db_path)
    try:
        # Get fundamentals for the universe
        if tickers:
            ph = ",".join(["?"] * len(tickers))
            funds = c.execute(
                f"SELECT ticker, name, sector, industry, market_cap, "
                f"revenue_ttm, eps, return_on_equity, return_on_assets, beta "
                f"FROM ticker_fundamentals WHERE ticker IN ({ph})",
                tickers,
            ).fetchdf()
            price_q = (
                f"SELECT ticker, date, adj_close, close, volume FROM price_cache "
                f"WHERE ticker IN ({ph}) AND date >= CURRENT_DATE - INTERVAL '3 year' "
                f"ORDER BY ticker, date"
            )
            prices = c.execute(price_q, tickers).fetchdf()
        else:
            funds = c.execute(
                "SELECT ticker, name, sector, industry, market_cap, "
                "revenue_ttm, eps, return_on_equity, return_on_assets, beta "
                "FROM ticker_fundamentals"
            ).fetchdf()
            prices = c.execute(
                "SELECT ticker, date, adj_close, close, volume FROM price_cache "
                "WHERE date >= CURRENT_DATE - INTERVAL '3 year' "
                "ORDER BY ticker, date"
            ).fetchdf()
    finally:
        c.close()

    if prices.empty:
        return pd.DataFrame()

    prices["date"] = pd.to_datetime(prices["date"])
    rows = []
    for tk, sub in prices.groupby("ticker"):
        sub = sub.sort_values("date").set_index("date")
        close = sub["adj_close"]
        vol = sub["volume"]
        if len(close) < 25:
            continue
        f = funds[funds["ticker"] == tk]
        f_row = f.iloc[0] if not f.empty else {}

        # Returns
        last_close = _safe_float(close.iloc[-1])
        wk_ret  = pct_change_over(close, 5)
        m1_ret  = pct_change_over(close, 21)
        q1_ret  = pct_change_over(close, 63)
        m6_chg  = pct_change_over(close, 126)
        y1_ret  = pct_change_over(close, 252)

        # 20D volatility (std of daily returns × √252)
        rets = close.pct_change().tail(20)
        vol20 = _safe_float(rets.std() * np.sqrt(252)) if len(rets) > 1 else np.nan

        # RSI on daily + monthly
        daily_rsi = _safe_float(rsi(close, 14).iloc[-1]) if len(close) > 14 else np.nan
        monthly = close.resample("ME").last()
        monthly_rsi = _safe_float(rsi(monthly, 14).iloc[-1]) if len(monthly) > 14 else np.nan

        # 200DMA + % above
        dma200 = _safe_float(close.tail(200).mean()) if len(close) >= 200 else np.nan
        pct_above_200 = (
            _safe_float((last_close / dma200 - 1)) if dma200 and not np.isnan(dma200) else np.nan
        )

        # Volume (avg 20-day)
        avg_vol_20 = _safe_float(vol.tail(20).mean()) if not vol.empty else np.nan

        # Fundamentals
        mcap   = _safe_float(f_row.get("market_cap"))
        sales  = _safe_float(f_row.get("revenue_ttm"))
        eps    = _safe_float(f_row.get("eps"))
        roe    = _safe_float(f_row.get("return_on_equity"))
        roa    = _safe_float(f_row.get("return_on_assets"))
        # ROCE proxy: roa × (1 + 0.5) when no debt data — approximation
        roce_proxy = roa if not np.isnan(roa) else np.nan

        rows.append({
            "ticker":        tk,
            "name":          f_row.get("name") if f_row.get("name") is not None else "",
            "close":         round(last_close, 2),
            "weekly_pct":    wk_ret,
            "m1_pct":        m1_ret,
            "q1_pct":        q1_ret,
            "m6_change":     m6_chg,
            "y1_pct":        y1_ret,
            "avg_vol_20d":   avg_vol_20,
            "industry":      f_row.get("industry") if f_row.get("industry") is not None else "",
            "sector":        f_row.get("sector")   if f_row.get("sector")   is not None else "",
            "vol_20d":       vol20,
            "market_cap":    mcap,
            "sales_ttm":     sales,
            "eps":           eps,
            "roe":           roe,
            "roa":           roa,
            "roce_proxy":    roce_proxy,
            "daily_rsi":     daily_rsi,
            "monthly_rsi":   monthly_rsi,
            "dma_200":       dma200,
            "pct_above_200": pct_above_200,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Breadth time-series
# ─────────────────────────────────────────────────────────────────────────────

def breadth_timeseries(
    db_path: str,
    tickers: Optional[list[str]],
    metric: str = "rsi",          # 'rsi' | 'above_dma200' | 'returns'
    rsi_length: int = 14,
    rsi_threshold_up: float = 55,
    rsi_threshold_dn: float = 45,
    lookback_days: int = 252,
) -> pd.DataFrame:
    """
    Compute daily breadth metrics across a universe.
    Returns a DataFrame indexed by date with columns:
      n_universe — number of tickers with data on that date
      pct_above_threshold (if metric='rsi') — % with daily RSI > threshold_up
      pct_below_threshold (if metric='rsi') — % with daily RSI < threshold_dn
      pct_above_dma200 (if metric='above_dma200')
    """
    c = _connect(db_path)
    try:
        if tickers:
            ph = ",".join(["?"] * len(tickers))
            df = c.execute(
                f"SELECT ticker, date, adj_close FROM price_cache "
                f"WHERE ticker IN ({ph}) AND date >= CURRENT_DATE - INTERVAL '{int(lookback_days)+250} day' "
                f"ORDER BY ticker, date",
                tickers,
            ).fetchdf()
        else:
            df = c.execute(
                f"SELECT ticker, date, adj_close FROM price_cache "
                f"WHERE date >= CURRENT_DATE - INTERVAL '{int(lookback_days)+250} day' "
                f"ORDER BY ticker, date"
            ).fetchdf()
    finally:
        c.close()

    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"])
    px = df.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()

    out = pd.DataFrame(index=px.index)
    out["n_universe"] = px.notna().sum(axis=1)

    if metric == "rsi":
        rsi_panel = px.apply(lambda s: rsi(s, length=rsi_length), axis=0)
        out["pct_above_threshold"] = (rsi_panel > rsi_threshold_up).sum(axis=1) / out["n_universe"]
        out["pct_below_threshold"] = (rsi_panel < rsi_threshold_dn).sum(axis=1) / out["n_universe"]
        out["pct_neutral"] = 1 - out["pct_above_threshold"] - out["pct_below_threshold"]
    elif metric == "above_dma200":
        dma = px.rolling(200, min_periods=200).mean()
        above = (px > dma).sum(axis=1)
        out["pct_above_dma200"] = above / out["n_universe"]
    elif metric == "returns":
        # % with positive 1m return
        ret_1m = px.pct_change(21)
        out["pct_positive_1m"] = (ret_1m > 0).sum(axis=1) / out["n_universe"]
        # % with positive 3m return
        ret_3m = px.pct_change(63)
        out["pct_positive_3m"] = (ret_3m > 0).sum(axis=1) / out["n_universe"]

    # Trim to requested lookback window
    out = out.tail(lookback_days)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Sector breadth — same metrics grouped by sector
# ─────────────────────────────────────────────────────────────────────────────

def sector_breadth(
    db_path: str,
    tickers: Optional[list[str]] = None,
    rsi_length: int = 14,
    rsi_threshold_up: float = 55,
) -> pd.DataFrame:
    """One row per sector: pct of stocks above RSI threshold, above 200DMA,
    positive 1m return, positive 3m return."""
    c = _connect(db_path)
    try:
        if tickers:
            ph = ",".join(["?"] * len(tickers))
            df = c.execute(
                f"SELECT p.ticker, p.date, p.adj_close, f.sector "
                f"FROM price_cache p LEFT JOIN ticker_fundamentals f ON p.ticker=f.ticker "
                f"WHERE p.ticker IN ({ph}) AND p.date >= CURRENT_DATE - INTERVAL '1 year' "
                f"ORDER BY p.ticker, p.date", tickers,
            ).fetchdf()
        else:
            df = c.execute(
                "SELECT p.ticker, p.date, p.adj_close, f.sector "
                "FROM price_cache p LEFT JOIN ticker_fundamentals f ON p.ticker=f.ticker "
                "WHERE p.date >= CURRENT_DATE - INTERVAL '1 year' "
                "ORDER BY p.ticker, p.date"
            ).fetchdf()
    finally:
        c.close()
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])

    rows = []
    for sector, sub in df.groupby("sector"):
        if sector is None or pd.isna(sector):
            continue
        px = sub.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
        n = px.shape[1]
        if n == 0:
            continue
        last_rsi = px.apply(lambda s: rsi(s, rsi_length).iloc[-1] if len(s.dropna()) > rsi_length else np.nan, axis=0)
        last_close = px.iloc[-1]
        dma = px.rolling(200, min_periods=200).mean().iloc[-1] if len(px) >= 200 else pd.Series(np.nan, index=px.columns)
        ret_1m = px.pct_change(21).iloc[-1] if len(px) > 21 else pd.Series(np.nan, index=px.columns)
        ret_3m = px.pct_change(63).iloc[-1] if len(px) > 63 else pd.Series(np.nan, index=px.columns)
        rows.append({
            "sector": str(sector),
            "n_stocks": n,
            "pct_above_rsi_thr": _safe_float((last_rsi > rsi_threshold_up).mean()),
            "pct_above_dma200":  _safe_float((last_close > dma).mean()) if dma.notna().any() else np.nan,
            "pct_positive_1m":   _safe_float((ret_1m > 0).mean()),
            "pct_positive_3m":   _safe_float((ret_3m > 0).mean()),
            "median_rsi":        _safe_float(last_rsi.median()),
            "median_ret_1m":     _safe_float(ret_1m.median()),
            "median_ret_3m":     _safe_float(ret_3m.median()),
        })
    return pd.DataFrame(rows).sort_values("pct_above_rsi_thr", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# World-class breadth indicators (A/D, McClellan, new highs/lows, % above MAs)
# ─────────────────────────────────────────────────────────────────────────────

def _load_panel(db_path: str, tickers: Optional[list[str]], days: int) -> pd.DataFrame:
    """Load wide adj_close DataFrame for given tickers over the last `days`."""
    c = _connect(db_path)
    try:
        if tickers:
            ph = ",".join(["?"] * len(tickers))
            df = c.execute(
                f"SELECT ticker, date, adj_close FROM price_cache "
                f"WHERE ticker IN ({ph}) AND date >= CURRENT_DATE - INTERVAL '{days} day' "
                f"ORDER BY ticker, date", tickers,
            ).fetchdf()
        else:
            df = c.execute(
                f"SELECT ticker, date, adj_close FROM price_cache "
                f"WHERE date >= CURRENT_DATE - INTERVAL '{days} day' "
                f"ORDER BY ticker, date"
            ).fetchdf()
    finally:
        c.close()
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    return df.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()


def advance_decline(db_path: str, tickers: Optional[list[str]], lookback_days: int = 252) -> pd.DataFrame:
    """Returns DataFrame with: advances, declines, unchanged, ad_diff,
    cumulative_ad, ad_ratio over time."""
    px = _load_panel(db_path, tickers, days=lookback_days + 5)
    if px.empty:
        return pd.DataFrame()
    rets = px.pct_change()
    adv = (rets > 0).sum(axis=1)
    dec = (rets < 0).sum(axis=1)
    unch = (rets == 0).sum(axis=1)
    out = pd.DataFrame({
        "advances": adv, "declines": dec, "unchanged": unch,
        "ad_diff":  adv - dec,
        "ad_ratio": adv / dec.replace(0, np.nan),
    })
    out["cumulative_ad"] = out["ad_diff"].cumsum()
    return out.tail(lookback_days)


def mcclellan_oscillator(db_path: str, tickers: Optional[list[str]], lookback_days: int = 252,
                          fast: int = 19, slow: int = 39) -> pd.DataFrame:
    """McClellan Oscillator = EMA(advances−declines, 19) − EMA(advances−declines, 39).
    Above 0 = bullish breadth; below 0 = bearish breadth.
    Summation index = cumulative McClellan oscillator."""
    ad = advance_decline(db_path, tickers, lookback_days + slow + 10)
    if ad.empty:
        return pd.DataFrame()
    fast_ema = ad["ad_diff"].ewm(span=fast, adjust=False).mean()
    slow_ema = ad["ad_diff"].ewm(span=slow, adjust=False).mean()
    osc = fast_ema - slow_ema
    out = pd.DataFrame({
        "mcclellan_oscillator": osc,
        "mcclellan_summation":  osc.cumsum(),
    })
    return out.tail(lookback_days)


def new_highs_lows(db_path: str, tickers: Optional[list[str]], lookback_days: int = 252,
                    high_window: int = 252) -> pd.DataFrame:
    """% of tickers making 52-week (or `high_window`-day) highs and lows."""
    px = _load_panel(db_path, tickers, days=lookback_days + high_window + 5)
    if px.empty:
        return pd.DataFrame()
    rolling_max = px.rolling(high_window, min_periods=high_window).max()
    rolling_min = px.rolling(high_window, min_periods=high_window).min()
    new_high = (px == rolling_max)
    new_low = (px == rolling_min)
    n = px.notna().sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame({
        "n_universe":  n,
        "new_highs":   new_high.sum(axis=1),
        "new_lows":    new_low.sum(axis=1),
        "pct_new_highs": new_high.sum(axis=1) / n,
        "pct_new_lows":  new_low.sum(axis=1) / n,
        "hl_diff":     new_high.sum(axis=1) - new_low.sum(axis=1),
    })
    return out.tail(lookback_days)


def pct_above_ma(db_path: str, tickers: Optional[list[str]], lookback_days: int = 252,
                  windows: tuple = (50, 100, 200)) -> pd.DataFrame:
    """For each MA length, % of universe trading above that MA over time."""
    px = _load_panel(db_path, tickers, days=lookback_days + max(windows) + 10)
    if px.empty:
        return pd.DataFrame()
    n = px.notna().sum(axis=1).replace(0, np.nan)
    out = pd.DataFrame(index=px.index)
    out["n_universe"] = n
    for w in windows:
        ma = px.rolling(w, min_periods=w).mean()
        out[f"pct_above_{w}dma"] = (px > ma).sum(axis=1) / n
    return out.tail(lookback_days)


# ─────────────────────────────────────────────────────────────────────────────
# Sector performance by period (for ranked bar chart)
# ─────────────────────────────────────────────────────────────────────────────

PERIOD_DAYS = {"1D": 1, "1W": 5, "1M": 21, "3M": 63, "6M": 126, "YTD": None, "1Y": 252, "3Y": 756}


def sector_performance(db_path: str, tickers: Optional[list[str]] = None,
                        period: str = "1M") -> pd.DataFrame:
    """One row per sector with median + mean return over chosen period.
    Returns: sector, n_stocks, median_return, mean_return, pct_positive."""
    days = PERIOD_DAYS.get(period, 21) or 252
    if period == "YTD":
        days = (pd.Timestamp.now() - pd.Timestamp(date.today().replace(month=1, day=1))).days + 5
    cls = classify_universe(db_path, tickers)
    if cls.empty:
        return pd.DataFrame()
    px = _load_panel(db_path, list(cls["ticker"]), days=days + 10)
    if px.empty:
        return pd.DataFrame()
    if period == "YTD":
        # Returns from Jan 1 of current year
        ytd_start = pd.Timestamp(date.today().replace(month=1, day=1))
        ret = px[px.index >= ytd_start].iloc[-1] / px[px.index >= ytd_start].iloc[0] - 1
    else:
        ret = px.iloc[-1] / px.iloc[-min(len(px), days + 1)] - 1
    ret = ret.dropna()
    df = pd.DataFrame({"ticker": ret.index, "ret": ret.values}).merge(cls, on="ticker")
    out = df.groupby("sector").agg(
        n_stocks=("ticker", "count"),
        median_return=("ret", "median"),
        mean_return=("ret", "mean"),
        pct_positive=("ret", lambda r: (r > 0).mean()),
    ).reset_index().sort_values("median_return", ascending=False)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Relative momentum vs a benchmark
# ─────────────────────────────────────────────────────────────────────────────

def relative_momentum(
    db_path: str,
    tickers: list[str],
    bench: str = "SPY.US",
    lookback_bars: int = 126,
) -> pd.DataFrame:
    """For each ticker: return over `lookback_bars`, vs benchmark over same.
    Sort by 'rel_strength' (ticker_ret − bench_ret)."""
    c = _connect(db_path)
    try:
        ph = ",".join(["?"] * (len(tickers) + 1))
        df = c.execute(
            f"SELECT ticker, date, adj_close FROM price_cache "
            f"WHERE ticker IN ({ph}) AND date >= CURRENT_DATE - INTERVAL '{int(lookback_bars)+50} day' "
            f"ORDER BY ticker, date", [*tickers, bench],
        ).fetchdf()
    finally:
        c.close()
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    px = df.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()
    if bench not in px.columns:
        return pd.DataFrame()
    bench_ret = px[bench].iloc[-1] / px[bench].iloc[max(0, len(px) - lookback_bars - 1)] - 1
    rows = []
    for tk in tickers:
        if tk not in px.columns:
            continue
        s = px[tk].dropna()
        if len(s) < lookback_bars + 1:
            continue
        ret = _safe_float(s.iloc[-1] / s.iloc[-1 - lookback_bars] - 1)
        rows.append({
            "ticker":       tk,
            "return":       ret,
            "bench_return": _safe_float(bench_ret),
            "rel_strength": ret - _safe_float(bench_ret),
        })
    if not rows:
        # No tickers had enough history — return empty frame WITH expected columns
        # so the UI sort + dataframe display don't KeyError on missing columns.
        return pd.DataFrame(columns=["ticker", "return", "bench_return", "rel_strength"])
    return (pd.DataFrame(rows)
            .sort_values("rel_strength", ascending=False))


# ═════════════════════════════════════════════════════════════════════════════
# MACRO ANALYSIS — cross-asset risk-on / risk-off regime
# ═════════════════════════════════════════════════════════════════════════════
#
# A curated cross-asset map. Each *sleeve* maps a human label → an ordered list
# of candidate ETFs; the first one with usable warehouse history wins (so the
# panel degrades gracefully when the ideal proxy is a 1-bar stub). Sleeves are
# tagged risk-on / risk-off / neutral; the composite risk score contrasts the
# two camps' trailing performance and trend participation.

MACRO_HORIZONS = {"1W": 5, "1M": 21, "3M": 63, "6M": 126, "1Y": 252}

MACRO_SLEEVES: dict[str, list[str]] = {
    # ── risk-on ──────────────────────────────────────────────────────────────
    "US Large Cap":   ["SPY.US", "IVV.US", "VOO.US"],
    "US Tech":        ["QQQ.US", "XLK.US", "VGT.US"],
    "US Small Cap":   ["IWM.US", "IJR.US", "VB.US"],
    "Intl Developed": ["EFA.US", "VEU.US", "VEA.US", "IEFA.US"],
    "Emerging Mkts":  ["EEM.US", "VWO.US", "IEMG.US"],
    "High Yield":     ["HYG.US", "JNK.US"],
    # ── risk-off ─────────────────────────────────────────────────────────────
    "Agg Bonds":      ["AGG.US", "BND.US"],
    "Long Treasury":  ["TLT.US", "IEF.US", "VGLT.US"],
    "Gold":           ["GLD.US", "IAU.US"],
    "Cash (T-Bills)": ["BIL.US", "SHY.US", "SGOV.US"],
    # ── neutral / commodity (shown, but excluded from the risk score) ────────
    "Oil":            ["USO.US", "DBC.US", "XLE.US"],
    "Silver":         ["SLV.US", "SIVR.US"],
}

_RISK_ON_SLEEVES  = ["US Large Cap", "US Tech", "US Small Cap",
                     "Intl Developed", "Emerging Mkts", "High Yield"]
_RISK_OFF_SLEEVES = ["Agg Bonds", "Long Treasury", "Gold", "Cash (T-Bills)"]


def _trend_label(last: float, dma50: float, dma200: float) -> str:
    """Up if above every available MA, Down if below every one, else Sideways."""
    ups = tot = 0
    for m in (dma50, dma200):
        if m is not None and not np.isnan(m):
            tot += 1
            ups += 1 if last > m else 0
    if tot == 0:
        return "n/a"
    if ups == tot:
        return "Up"
    if ups == 0:
        return "Down"
    return "Sideways"


def macro_overview(db_path: str, lookback_days: int = 420) -> dict:
    """Cross-asset risk-on/risk-off macro snapshot.

    Returns dict:
      table       — one row per usable sleeve: ticker, trailing returns over
                    MACRO_HORIZONS, above_50dma / above_200dma (1/0/NaN),
                    vol_3m, trend, risk_class.
      risk_score  — composite in [-1, 1] (>0 risk-on, <0 risk-off).
      regime      — "Risk-On" / "Neutral" / "Risk-Off".
      stock_bond  — equity-minus-aggregate-bond 3M return (risk appetite gauge).
      n_assets, asof.
    """
    empty = {"table": pd.DataFrame(), "risk_score": np.nan, "regime": "Unknown",
             "stock_bond": np.nan, "n_assets": 0, "asof": None}
    cand: list[str] = []
    for lst in MACRO_SLEEVES.values():
        cand.extend(lst)
    cand = list(dict.fromkeys(cand))  # dedupe, preserve order

    px = _load_panel(db_path, cand, days=int(lookback_days) + 260)
    if px.empty:
        return empty

    usable = [c for c in px.columns if px[c].notna().sum() >= 60]
    if not usable:
        return empty

    # First usable candidate per sleeve.
    chosen: dict[str, str] = {}
    for sleeve, lst in MACRO_SLEEVES.items():
        for tk in lst:
            if tk in usable:
                chosen[sleeve] = tk
                break

    rows = []
    for sleeve, tk in chosen.items():
        s = px[tk].dropna()
        if s.empty:
            continue
        last   = _safe_float(s.iloc[-1])
        dma50  = _safe_float(s.tail(50).mean())  if len(s) >= 50  else np.nan
        dma200 = _safe_float(s.tail(200).mean()) if len(s) >= 200 else np.nan
        rets   = s.pct_change().tail(63)
        row = {
            "sleeve": sleeve,
            "ticker": tk,
            "above_50dma":  (1.0 if last > dma50  else 0.0) if not np.isnan(dma50)  else np.nan,
            "above_200dma": (1.0 if last > dma200 else 0.0) if not np.isnan(dma200) else np.nan,
            "vol_3m": _safe_float(rets.std() * np.sqrt(252)) if rets.notna().sum() > 5 else np.nan,
            "trend":  _trend_label(last, dma50, dma200),
            "risk_class": ("Risk-On"  if sleeve in _RISK_ON_SLEEVES  else
                           "Risk-Off" if sleeve in _RISK_OFF_SLEEVES else "Neutral"),
        }
        for hz, bars in MACRO_HORIZONS.items():
            row[f"ret_{hz}"] = pct_change_over(s, bars)
        rows.append(row)

    if not rows:
        return empty
    table = pd.DataFrame(rows)

    on  = table[table["risk_class"] == "Risk-On"]
    off = table[table["risk_class"] == "Risk-Off"]
    on_3m  = _safe_float(on["ret_3M"].mean())  if not on.empty  else np.nan
    off_3m = _safe_float(off["ret_3M"].mean()) if not off.empty else np.nan
    frac_on_above = _safe_float(on["above_200dma"].mean()) if not on.empty else np.nan

    # Composite: half perf-spread (squashed), half trend participation.
    parts, wts = [], []
    if not (np.isnan(on_3m) or np.isnan(off_3m)):
        parts.append(np.tanh(8.0 * (on_3m - off_3m))); wts.append(0.5)
    if not np.isnan(frac_on_above):
        parts.append(2.0 * frac_on_above - 1.0); wts.append(0.5)
    risk_score = (float(np.average(parts, weights=wts))
                  if parts else np.nan)
    regime = ("Risk-On"  if risk_score > 0.20 else
              "Risk-Off" if risk_score < -0.20 else
              "Neutral") if not np.isnan(risk_score) else "Unknown"

    # Stock-vs-bond 3M relative return (classic risk-appetite proxy).
    eq_3m  = _safe_float(table.loc[table["sleeve"] == "US Large Cap", "ret_3M"].mean())
    bnd_3m = _safe_float(table.loc[table["sleeve"] == "Agg Bonds",    "ret_3M"].mean())
    stock_bond = (eq_3m - bnd_3m) if not (np.isnan(eq_3m) or np.isnan(bnd_3m)) else np.nan

    return {
        "table": table,
        "risk_score": risk_score,
        "regime": regime,
        "stock_bond": stock_bond,
        "n_assets": int(len(table)),
        "asof": px.index[-1].date() if len(px.index) else None,
    }


# ═════════════════════════════════════════════════════════════════════════════
# MARKET REGIME — trend / momentum / volatility / drawdown of the benchmark
# ═════════════════════════════════════════════════════════════════════════════

def market_regime(db_path: str, bench: str = "SPY.US", lookback_days: int = 756,
                  universe_tickers: Optional[list[str]] = None) -> dict:
    """Benchmark-level market regime. Returns dict with price-vs-MA structure,
    golden/death cross, trailing returns, realized vol + percentile, drawdown,
    optional breadth snapshot, and a composite regime_score / label."""
    empty = {"bench": bench, "n_obs": 0, "regime_score": np.nan, "regime": "Unknown",
             "last": np.nan, "dma50": np.nan, "dma200": np.nan, "cross": "n/a",
             "returns": {}, "vol_21d": np.nan, "vol_63d": np.nan, "vol_pct": np.nan,
             "drawdown": np.nan, "below_52w_high": np.nan, "breadth": None, "asof": None}

    px = _load_panel(db_path, [bench], days=int(lookback_days) + 260)
    if px.empty or bench not in px.columns:
        return empty
    s = px[bench].dropna()
    if len(s) < 60:
        return empty

    last   = _safe_float(s.iloc[-1])
    dma50  = _safe_float(s.tail(50).mean())
    dma200 = _safe_float(s.tail(200).mean()) if len(s) >= 200 else np.nan
    cross  = ("Golden Cross" if dma50 > dma200 else "Death Cross") \
             if not np.isnan(dma200) else "n/a"

    returns = {hz: pct_change_over(s, bars)
               for hz, bars in {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}.items()}

    dr    = s.pct_change()
    vol21 = _safe_float(dr.tail(21).std() * np.sqrt(252)) if dr.tail(21).notna().sum() > 5 else np.nan
    vol63 = _safe_float(dr.tail(63).std() * np.sqrt(252)) if dr.tail(63).notna().sum() > 5 else np.nan
    roll_vol = dr.rolling(21).std() * np.sqrt(252)
    vol_pct  = (_safe_float((roll_vol <= vol21).mean())
                if roll_vol.notna().sum() > 30 and not np.isnan(vol21) else np.nan)

    peak = s.cummax()
    dd   = _safe_float(last / _safe_float(peak.iloc[-1]) - 1) if peak.iloc[-1] else np.nan
    hi52 = _safe_float(s.tail(252).max())
    below_52w = _safe_float(last / hi52 - 1) if hi52 else np.nan

    breadth = None
    if universe_tickers:
        # Load enough history that the 200-bar MA actually resolves: _load_panel
        # filters by *calendar* days, so a 200 trading-bar MA needs ~290 calendar
        # days of margin. Take the last VALID reading (final rows may be NaN).
        pam = pct_above_ma(db_path, universe_tickers, lookback_days=150, windows=(50, 200))
        if not pam.empty:
            def _last_valid(col: str) -> float:
                if col not in pam:
                    return np.nan
                ser = pam[col].dropna()
                return _safe_float(ser.iloc[-1]) if not ser.empty else np.nan
            breadth = {
                "pct_above_50dma":  _last_valid("pct_above_50dma"),
                "pct_above_200dma": _last_valid("pct_above_200dma"),
            }

    # Composite — average of available sub-scores, each in [-1, 1].
    sub = []
    if not np.isnan(dma200):
        sub.append(float(np.clip((last / dma200 - 1) / 0.10, -1, 1)))
    if cross != "n/a":
        sub.append(1.0 if cross == "Golden Cross" else -1.0)
    if not np.isnan(returns["3M"]):
        sub.append(float(np.clip(returns["3M"] / 0.10, -1, 1)))
    if not np.isnan(dd):
        sub.append(float(np.clip(1 + dd / 0.10, -1, 1)))
    if not np.isnan(vol21):
        sub.append(float(np.clip((0.20 - vol21) / 0.15, -1, 1)))
    regime_score = float(np.mean(sub)) if sub else np.nan
    regime = ("Bullish" if regime_score > 0.33 else
              "Bearish" if regime_score < -0.33 else
              "Neutral") if not np.isnan(regime_score) else "Unknown"

    return {
        "bench": bench, "n_obs": int(len(s)),
        "regime_score": regime_score, "regime": regime,
        "last": last, "dma50": dma50, "dma200": dma200, "cross": cross,
        "returns": returns, "vol_21d": vol21, "vol_63d": vol63, "vol_pct": vol_pct,
        "drawdown": dd, "below_52w_high": below_52w, "breadth": breadth,
        "asof": s.index[-1].date() if len(s.index) else None,
    }


# ═════════════════════════════════════════════════════════════════════════════
# SENTIMENT — normalized news sentiment by ticker / sector / market
# ═════════════════════════════════════════════════════════════════════════════

_SENT_BULL = 0.60   # normalized_sentiment ≥ this → bullish
_SENT_BEAR = 0.40   # normalized_sentiment ≤ this → bearish


def _sent_label(x: float) -> str:
    if x is None or np.isnan(x):
        return "n/a"
    if x >= _SENT_BULL:
        return "Bullish"
    if x <= _SENT_BEAR:
        return "Bearish"
    return "Neutral"


def _load_sentiment(db_path: str, tickers: Optional[list[str]],
                    lookback_days: int) -> pd.DataFrame:
    """Long frame: ticker, date, article_count, normalized_sentiment over window."""
    c = _connect(db_path)
    try:
        if tickers:
            ph = ",".join(["?"] * len(tickers))
            df = c.execute(
                f"SELECT ticker, date, article_count, normalized_sentiment "
                f"FROM ticker_sentiment "
                f"WHERE ticker IN ({ph}) AND date >= CURRENT_DATE - INTERVAL '{int(lookback_days)} day' "
                f"ORDER BY ticker, date", tickers,
            ).fetchdf()
        else:
            df = c.execute(
                f"SELECT ticker, date, article_count, normalized_sentiment "
                f"FROM ticker_sentiment "
                f"WHERE date >= CURRENT_DATE - INTERVAL '{int(lookback_days)} day' "
                f"ORDER BY ticker, date"
            ).fetchdf()
    except Exception as e:
        log.warning("sentiment load failed: %s", e)
        return pd.DataFrame()
    finally:
        c.close()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df["article_count"] = pd.to_numeric(df["article_count"], errors="coerce").fillna(0.0)
    df["normalized_sentiment"] = pd.to_numeric(df["normalized_sentiment"], errors="coerce")
    return df.dropna(subset=["normalized_sentiment"])


def _news_avg_polarity(db_path: str, tickers: Optional[list[str]],
                       lookback_days: int) -> dict:
    """Mean headline polarity from ticker_news over the window (n + mean)."""
    c = _connect(db_path)
    try:
        if tickers:
            ph = ",".join(["?"] * len(tickers))
            df = c.execute(
                f"SELECT sentiment_polarity FROM ticker_news "
                f"WHERE ticker IN ({ph}) "
                f"AND published_at >= CURRENT_DATE - INTERVAL '{int(lookback_days)} day'",
                tickers,
            ).fetchdf()
        else:
            df = c.execute(
                f"SELECT sentiment_polarity FROM ticker_news "
                f"WHERE published_at >= CURRENT_DATE - INTERVAL '{int(lookback_days)} day'"
            ).fetchdf()
    except Exception as e:
        log.warning("news polarity load failed: %s", e)
        return {"n_articles": 0, "avg_polarity": np.nan}
    finally:
        c.close()
    if df.empty:
        return {"n_articles": 0, "avg_polarity": np.nan}
    pol = pd.to_numeric(df["sentiment_polarity"], errors="coerce").dropna()
    return {"n_articles": int(len(pol)),
            "avg_polarity": _safe_float(pol.mean()) if not pol.empty else np.nan}


def sentiment_overview(db_path: str, tickers: Optional[list[str]] = None,
                       lookback_days: int = 60) -> dict:
    """Market-wide news-sentiment snapshot.

    Returns dict:
      market_sentiment — article-weighted mean of each ticker's latest reading.
      label, n_tickers, n_articles, by_ticker, distribution (bull/neutral/bear
      counts), top_positive / top_negative, timeseries (article-weighted daily
      mean), news_avg_polarity, asof.
    """
    empty = {"market_sentiment": np.nan, "label": "n/a", "n_tickers": 0,
             "n_articles": 0, "by_ticker": pd.DataFrame(),
             "distribution": {"bullish": 0, "neutral": 0, "bearish": 0},
             "top_positive": pd.DataFrame(), "top_negative": pd.DataFrame(),
             "timeseries": pd.Series(dtype=float), "news_avg_polarity": np.nan,
             "asof": None}

    df = _load_sentiment(db_path, tickers, lookback_days)
    if df.empty:
        return empty

    latest = df.sort_values("date").groupby("ticker", as_index=False).tail(1).copy()
    latest["label"] = latest["normalized_sentiment"].apply(_sent_label)
    w = latest["article_count"].clip(lower=0)
    market_sentiment = (_safe_float((latest["normalized_sentiment"] * w).sum() / w.sum())
                        if w.sum() > 0 else _safe_float(latest["normalized_sentiment"].mean()))

    by_ticker = (latest[["ticker", "date", "normalized_sentiment", "article_count", "label"]]
                 .rename(columns={"normalized_sentiment": "sentiment",
                                  "article_count": "articles"})
                 .sort_values("sentiment", ascending=False)
                 .reset_index(drop=True))

    distribution = {
        "bullish": int((by_ticker["label"] == "Bullish").sum()),
        "neutral": int((by_ticker["label"] == "Neutral").sum()),
        "bearish": int((by_ticker["label"] == "Bearish").sum()),
    }

    # Article-weighted daily mean across tickers (clean, no groupby.apply).
    g = df.copy()
    g["wsent"] = g["normalized_sentiment"] * g["article_count"]
    daily = g.groupby("date").agg(wsent=("wsent", "sum"), wsum=("article_count", "sum"))
    timeseries = (daily["wsent"] / daily["wsum"].replace(0, np.nan)).dropna()

    news = _news_avg_polarity(db_path, tickers, lookback_days)

    return {
        "market_sentiment": market_sentiment,
        "label": _sent_label(market_sentiment),
        "n_tickers": int(by_ticker["ticker"].nunique()),
        "n_articles": int(latest["article_count"].sum()),
        "by_ticker": by_ticker,
        "distribution": distribution,
        "top_positive": by_ticker.head(5).reset_index(drop=True),
        "top_negative": by_ticker.tail(5).iloc[::-1].reset_index(drop=True),
        "timeseries": timeseries,
        "news_avg_polarity": news["avg_polarity"],
        "asof": df["date"].max().date() if not df.empty else None,
    }


def sector_sentiment(db_path: str, tickers: Optional[list[str]] = None,
                     lookback_days: int = 60) -> pd.DataFrame:
    """Article-weighted news sentiment grouped by sector.
    One row per sector: n_tickers, n_articles, sentiment, label."""
    df = _load_sentiment(db_path, tickers, lookback_days)
    if df.empty:
        return pd.DataFrame()
    latest = df.sort_values("date").groupby("ticker", as_index=False).tail(1).copy()

    cls = classify_universe(db_path, list(latest["ticker"].unique()))
    if cls.empty:
        latest["sector"] = "(Unknown)"
    else:
        latest = latest.merge(cls[["ticker", "sector"]], on="ticker", how="left")
        latest["sector"] = latest["sector"].fillna("(Unknown)")

    rows = []
    for sector, grp in latest.groupby("sector"):
        w = grp["article_count"].clip(lower=0)
        sent = (_safe_float((grp["normalized_sentiment"] * w).sum() / w.sum())
                if w.sum() > 0 else _safe_float(grp["normalized_sentiment"].mean()))
        rows.append({
            "sector": str(sector),
            "n_tickers": int(grp["ticker"].nunique()),
            "n_articles": int(w.sum()),
            "sentiment": sent,
            "label": _sent_label(sent),
        })
    return pd.DataFrame(rows).sort_values("sentiment", ascending=False).reset_index(drop=True)


# ═════════════════════════════════════════════════════════════════════════════
# DASHBOARD — bundle macro + regime + sentiment into one headline read
# ═════════════════════════════════════════════════════════════════════════════

def market_dashboard(db_path: str, bench: str = "SPY.US",
                     universe_tickers: Optional[list[str]] = None,
                     lookback_days: int = 420) -> dict:
    """Orchestrator (mirrors attribution_summary): runs macro_overview,
    market_regime and sentiment_overview, plus a compact headline."""
    macro  = macro_overview(db_path, lookback_days=lookback_days)
    regime = market_regime(db_path, bench=bench,
                           lookback_days=max(int(lookback_days), 504),
                           universe_tickers=universe_tickers)
    sent   = sentiment_overview(db_path, tickers=None, lookback_days=60)

    headline = {
        "macro_regime":     macro.get("regime", "Unknown"),
        "macro_risk_score": macro.get("risk_score", np.nan),
        "market_regime":    regime.get("regime", "Unknown"),
        "regime_score":     regime.get("regime_score", np.nan),
        "sentiment":        sent.get("label", "n/a"),
        "sentiment_score":  sent.get("market_sentiment", np.nan),
    }
    return {"macro": macro, "regime": regime, "sentiment": sent,
            "headline": headline, "bench": bench,
            "asof": regime.get("asof") or macro.get("asof")}
