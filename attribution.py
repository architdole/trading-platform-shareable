"""
attribution.py — Performance attribution & monitoring (Pillar 6).

The other pillars tell you what to hold and what could go wrong. This one closes
the loop: it explains where the return actually CAME FROM and watches for the
strategy going stale.

Four jobs:

1. RETURN CONTRIBUTION — exact decomposition of the book's return into per-name
   (and per-sector) contributions. For a buy-and-hold book the identity is exact:
   portfolio_return = Σ wᵢ·Rᵢ, so each name's contribution is unambiguous. Surfaces
   the top contributors and detractors — what's actually carrying the P&L.

2. BENCHMARK-RELATIVE — active return, tracking error, information ratio, beta,
   annualised alpha, correlation, and up/down capture vs a benchmark (default SPY).
   Tells you whether you're adding value over just buying the index, and how the
   book behaves in up vs down markets.

3. BRINSON-FACHLER ATTRIBUTION — splits active return vs a benchmark into
   allocation (did you over/under-weight the right sectors?), selection (did you
   pick the right names within a sector?), and interaction. The classic
   institutional "why did we beat/miss the benchmark" table.

4. ROLLING MONITOR — rolling Sharpe, vol, beta and tracking error through time, so
   strategy decay or a regime shift shows up as a trend, not a surprise.

Pure library (no Streamlit). Read-only over price_cache via market_analysis
helpers. Reuses risk_engine.portfolio_returns for the daily series.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from market_analysis import _load_panel, classify_universe
from risk_engine import portfolio_returns

log = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
DEFAULT_BENCHMARK = "SPY.US"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Return contribution
# ─────────────────────────────────────────────────────────────────────────────

def return_contributions(
    db_path: str,
    weights: pd.Series,
    lookback_days: int = 252,
    group_by: Optional[str] = None,
) -> dict:
    """Per-name contribution to the buy-and-hold return over the window.

    Identity (buy-and-hold): portfolio_return = Σ wᵢ·Rᵢ, exact. Weights are
    renormalised over names that actually have data.

    Returns {portfolio_return, by_name (DataFrame: ticker, weight, asset_return,
    contribution), by_group (DataFrame or None), top, bottom, coverage}.
    """
    w = weights[weights.abs() > 0] if len(weights) else weights
    empty = {"portfolio_return": np.nan, "by_name": pd.DataFrame(),
             "by_group": None, "top": pd.DataFrame(), "bottom": pd.DataFrame(),
             "coverage": 0.0}
    if w.empty:
        return empty
    px = _load_panel(db_path, list(w.index), days=lookback_days)
    if px.empty:
        return empty
    avail = [t for t in w.index if t in px.columns and px[t].notna().sum() >= 2]
    if not avail:
        return empty
    coverage = float(w[avail].sum() / w.sum())
    wv = w[avail] / w[avail].sum()
    first = px[avail].apply(lambda s: s.dropna().iloc[0])
    last = px[avail].apply(lambda s: s.dropna().iloc[-1])
    asset_ret = (last / first - 1.0)
    contrib = wv * asset_ret
    by_name = pd.DataFrame({
        "ticker": avail,
        "weight": wv.values,
        "asset_return": asset_ret.values,
        "contribution": contrib.values,
    }).sort_values("contribution", ascending=False).reset_index(drop=True)
    port_ret = float(contrib.sum())

    by_group = None
    if group_by:
        cls = classify_universe(db_path, avail)
        if group_by in cls.columns:
            merged = by_name.merge(cls[["ticker", group_by]], on="ticker", how="left")
            merged[group_by] = merged[group_by].fillna("(Unknown)")
            by_group = (merged.groupby(group_by)
                        .agg(weight=("weight", "sum"),
                             contribution=("contribution", "sum"),
                             n=("ticker", "count"))
                        .reset_index()
                        .sort_values("contribution", ascending=False)
                        .reset_index(drop=True))

    return {
        "portfolio_return": port_ret,
        "by_name": by_name,
        "by_group": by_group,
        "top": by_name.head(5).reset_index(drop=True),
        "bottom": by_name.tail(5).iloc[::-1].reset_index(drop=True),
        "coverage": coverage,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Benchmark-relative metrics
# ─────────────────────────────────────────────────────────────────────────────

def _benchmark_returns(db_path: str, benchmark: str, lookback_days: int) -> pd.Series:
    px = _load_panel(db_path, [benchmark], days=lookback_days)
    if px.empty or benchmark not in px.columns:
        return pd.Series(dtype=float)
    return px[benchmark].pct_change().replace([np.inf, -np.inf], np.nan).dropna()


def benchmark_relative(
    db_path: str,
    weights: pd.Series,
    benchmark: str = DEFAULT_BENCHMARK,
    lookback_days: int = 504,
    port_rets: Optional[pd.Series] = None,
) -> dict:
    """Active-return statistics vs `benchmark`.

    Returns {benchmark, n_obs, active_return_annual, tracking_error, information_ratio,
    beta, alpha_annual, correlation, up_capture, down_capture, port_cagr, bench_cagr}.
    """
    pr = port_rets if port_rets is not None else portfolio_returns(db_path, weights, lookback_days)
    br = _benchmark_returns(db_path, benchmark, lookback_days)
    empty = {"benchmark": benchmark, "n_obs": 0, "active_return_annual": np.nan,
             "tracking_error": np.nan, "information_ratio": np.nan, "beta": np.nan,
             "alpha_annual": np.nan, "correlation": np.nan, "up_capture": np.nan,
             "down_capture": np.nan, "port_cagr": np.nan, "bench_cagr": np.nan}
    if pr.empty or br.empty:
        return empty
    df = pd.concat([pr.rename("p"), br.rename("b")], axis=1).dropna()
    if len(df) < 30:
        return empty
    p, b = df["p"].values, df["b"].values
    active = p - b
    te = float(active.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    ir = float(active.mean() / active.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) \
        if active.std(ddof=1) > 0 else np.nan
    var_b = float(np.var(b, ddof=1))
    beta = float(np.cov(p, b, ddof=1)[0, 1] / var_b) if var_b > 0 else np.nan
    alpha_annual = float((p.mean() - beta * b.mean()) * TRADING_DAYS_PER_YEAR) \
        if beta == beta else np.nan
    corr = float(np.corrcoef(p, b)[0, 1])
    n = len(df)
    yrs = n / TRADING_DAYS_PER_YEAR
    port_cagr = float((1 + p).prod() ** (1 / yrs) - 1)
    bench_cagr = float((1 + b).prod() ** (1 / yrs) - 1)

    up = b > 0
    dn = b < 0
    def _cap(mask):
        if mask.sum() < 2:
            return np.nan
        bp = (1 + p[mask]).prod() - 1
        bb = (1 + b[mask]).prod() - 1
        return float(bp / bb) if bb != 0 else np.nan

    return {
        "benchmark": benchmark, "n_obs": n,
        "active_return_annual": port_cagr - bench_cagr,
        "tracking_error": te, "information_ratio": ir,
        "beta": beta, "alpha_annual": alpha_annual, "correlation": corr,
        "up_capture": _cap(up), "down_capture": _cap(dn),
        "port_cagr": port_cagr, "bench_cagr": bench_cagr,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Brinson-Fachler sector attribution
# ─────────────────────────────────────────────────────────────────────────────

def brinson_attribution(
    db_path: str,
    weights: pd.Series,
    lookback_days: int = 252,
    benchmark_weights: Optional[pd.Series] = None,
    group_by: str = "sector",
) -> dict:
    """Brinson-Fachler decomposition of active return into allocation / selection /
    interaction by `group_by` (default sector).

    Benchmark defaults to an EQUAL-WEIGHT book over the same names (so the active
    return isolates the bets the weighting actually makes). Pass `benchmark_weights`
    to compare against a custom benchmark over the same universe.

    Returns {table (DataFrame per group), totals (dict), portfolio_return,
    benchmark_return, active_return}.
    """
    w = weights[weights.abs() > 0] if len(weights) else weights
    empty = {"table": pd.DataFrame(), "totals": {}, "portfolio_return": np.nan,
             "benchmark_return": np.nan, "active_return": np.nan}
    if w.empty:
        return empty
    names = list(w.index)
    if benchmark_weights is None:
        bw = pd.Series(1.0 / len(names), index=names)         # equal-weight benchmark
    else:
        bw = benchmark_weights.reindex(names).fillna(0.0)
        if bw.sum() <= 0:
            bw = pd.Series(1.0 / len(names), index=names)
    w = w / w.sum()
    bw = bw / bw.sum()

    px = _load_panel(db_path, names, days=lookback_days)
    if px.empty:
        return empty
    avail = [t for t in names if t in px.columns and px[t].notna().sum() >= 2]
    if not avail:
        return empty
    first = px[avail].apply(lambda s: s.dropna().iloc[0])
    last = px[avail].apply(lambda s: s.dropna().iloc[-1])
    ret = (last / first - 1.0)

    cls = classify_universe(db_path, avail)
    grp = (cls.set_index("ticker")[group_by] if group_by in cls.columns
           else pd.Series("(All)", index=avail)).reindex(avail).fillna("(Unknown)")

    # Renormalise both weight sets over available names.
    wp = w[avail] / w[avail].sum()
    wb = bw[avail] / bw[avail].sum()

    rb_total = float((wb * ret).sum())                        # benchmark total return
    rp_total = float((wp * ret).sum())                        # portfolio total return

    rows = []
    for g in sorted(grp.unique()):
        members = grp.index[grp == g]
        Wp = float(wp[members].sum())
        Wb = float(wb[members].sum())
        Rp = float((wp[members] * ret[members]).sum() / Wp) if Wp > 0 else 0.0
        Rb = float((wb[members] * ret[members]).sum() / Wb) if Wb > 0 else 0.0
        allocation = (Wp - Wb) * (Rb - rb_total)
        selection = Wb * (Rp - Rb)
        interaction = (Wp - Wb) * (Rp - Rb)
        rows.append({
            "group": g, "port_weight": Wp, "bench_weight": Wb,
            "port_return": Rp, "bench_return": Rb,
            "allocation": allocation, "selection": selection,
            "interaction": interaction, "total": allocation + selection + interaction,
        })
    table = pd.DataFrame(rows).sort_values("total", ascending=False).reset_index(drop=True)
    totals = {
        "allocation": float(table["allocation"].sum()),
        "selection": float(table["selection"].sum()),
        "interaction": float(table["interaction"].sum()),
        "total": float(table["total"].sum()),
    }
    return {
        "table": table, "totals": totals,
        "portfolio_return": rp_total, "benchmark_return": rb_total,
        "active_return": rp_total - rb_total,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Rolling monitor
# ─────────────────────────────────────────────────────────────────────────────

def rolling_monitor(
    db_path: str,
    weights: pd.Series,
    benchmark: str = DEFAULT_BENCHMARK,
    window: int = 63,
    lookback_days: int = 756,
    port_rets: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Rolling risk/return diagnostics for decay detection.

    Columns (indexed by date): rolling_sharpe, rolling_vol, rolling_beta,
    rolling_tracking_error. NaN until the first full window.
    """
    pr = port_rets if port_rets is not None else portfolio_returns(db_path, weights, lookback_days)
    if pr.empty:
        return pd.DataFrame()
    br = _benchmark_returns(db_path, benchmark, lookback_days)
    out = pd.DataFrame(index=pr.index)
    rt = np.sqrt(TRADING_DAYS_PER_YEAR)
    out["rolling_sharpe"] = (pr.rolling(window).mean() / pr.rolling(window).std()) * rt
    out["rolling_vol"] = pr.rolling(window).std() * rt
    if not br.empty:
        df = pd.concat([pr.rename("p"), br.rename("b")], axis=1).dropna()
        cov = df["p"].rolling(window).cov(df["b"])
        var = df["b"].rolling(window).var()
        out["rolling_beta"] = cov / var
        active = (df["p"] - df["b"])
        out["rolling_tracking_error"] = active.rolling(window).std() * rt
    return out.dropna(how="all")


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def attribution_summary(
    db_path: str,
    weights: pd.Series,
    benchmark: str = DEFAULT_BENCHMARK,
    lookback_days: int = 504,
    group_by: str = "sector",
) -> dict:
    """One-call bundle: contributions + benchmark-relative + Brinson + rolling.
    Returns {error} when there's no history."""
    pr = portfolio_returns(db_path, weights, lookback_days)
    if pr.empty:
        return {"error": "No return history for these weights."}
    return {
        "contributions": return_contributions(db_path, weights, lookback_days, group_by=group_by),
        "benchmark_relative": benchmark_relative(db_path, weights, benchmark, lookback_days, port_rets=pr),
        "brinson": brinson_attribution(db_path, weights, lookback_days, group_by=group_by),
        "rolling": rolling_monitor(db_path, weights, benchmark, lookback_days=lookback_days, port_rets=pr),
        "n_obs": int(len(pr)),
    }
