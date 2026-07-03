"""
execution.py — Execution-aware cost & capacity engine (Pillar 5).

A backtest that charges a flat "X bps per trade" lies in two directions at once:
it overcharges tiny, liquid trades and *under*charges large trades in thin names —
exactly the trades that kill real strategies. This module replaces the flat model
with a microstructure-grounded one and answers the question every flat model
hides: **how much capital can this strategy actually run before its own trading
destroys the edge?**

Three jobs:

1. LIQUIDITY PROFILE — per-name market microstructure from the warehouse:
   average dollar volume (ADV), daily volatility, and an estimated bid-ask spread
   (Corwin-Schultz high-low estimator when OHLC is present, else a vol-scaled
   floor). This is the raw material every cost number is built from.

2. EXECUTION COST MODEL — cost of a trade decomposed into the three real
   components:
     • commission  — linear, broker-set (bps of notional)
     • spread      — you cross half the bid-ask on every trade
     • market impact — the *non-linear* term: the square-root law
         impact_bps = η · σ_daily · sqrt( participation )            (Almgren 2005)
       where participation = trade_notional / ADV_notional. Doubling size does
       NOT double impact — it scales with √size, the single most important fact
       a flat model gets wrong. A participation cap spreads a large order over
       multiple days.

3. REBALANCE SIMULATION & CAPACITY — `simulate_rebalance()` walks a target-weight
   portfolio forward on real returns, letting weights drift and snapping them back
   on a schedule, charging realistic costs on the traded notional each time →
   gross vs net equity, turnover and cost-drag series. `capacity_curve()` sweeps
   AUM and reports where cost drag eats the strategy — the institutional
   "how big can this get" number.

Read-only over price_cache. Shared connection via market_analysis helpers.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from market_analysis import _connect, _safe_float

log = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class CostModel:
    """Execution-cost assumptions. Defaults are reasonable US-equity values."""
    commission_bps: float = 1.0       # broker commission, bps of traded notional
    min_half_spread_bps: float = 2.0  # floor on half-spread (very liquid large-caps)
    impact_coef: float = 0.10         # η in the square-root impact law
    impact_exponent: float = 0.5      # 0.5 = classic square-root (Almgren)
    participation_limit: float = 0.10  # max fraction of ADV tradable per day
    use_estimated_spread: bool = True  # use Corwin-Schultz spread when available


# ─────────────────────────────────────────────────────────────────────────────
# 1. Liquidity profile
# ─────────────────────────────────────────────────────────────────────────────

def _pull_ohlcv(db_path: str, tickers: Sequence[str], days: int) -> pd.DataFrame:
    """Long-format OHLCV for the candidate list over the last `days`.
    Falls back gracefully if high/low columns are absent."""
    tickers = [t for t in dict.fromkeys(tickers)]
    if not tickers:
        return pd.DataFrame()
    c = _connect(db_path)
    try:
        # Probe available columns once (warehouses vary).
        cols = {r[1] for r in c.execute("PRAGMA table_info('price_cache')").fetchall()}
        sel = ["ticker", "date", "adj_close", "volume"]
        for opt in ("high", "low", "close"):
            if opt in cols:
                sel.append(opt)
        ph = ",".join(["?"] * len(tickers))
        df = c.execute(
            f"SELECT {', '.join(sel)} FROM price_cache "
            f"WHERE ticker IN ({ph}) AND date >= CURRENT_DATE - INTERVAL '{days} day' "
            f"ORDER BY ticker, date", list(tickers),
        ).fetchdf()
    finally:
        c.close()
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _corwin_schultz_spread(high: pd.Series, low: pd.Series) -> float:
    """Corwin-Schultz (2012) high-low bid-ask spread estimator → fractional spread.
    Returns NaN when inputs are unusable; caller falls back to a vol-scaled floor."""
    h, l = high.astype(float), low.astype(float)
    valid = (h > 0) & (l > 0) & (h >= l)
    if valid.sum() < 3:
        return float("nan")
    h, l = h[valid], l[valid]
    beta = (np.log(h / l) ** 2)
    beta = (beta.shift(0) + beta.shift(1)).dropna()         # 2-day sum
    # gamma uses the 2-day high/low range
    h2 = pd.concat([h, h.shift(1)], axis=1).max(axis=1)
    l2 = pd.concat([l, l.shift(1)], axis=1).min(axis=1)
    gamma = (np.log(h2 / l2) ** 2).dropna()
    n = min(len(beta), len(gamma))
    if n < 1:
        return float("nan")
    beta, gamma = beta.iloc[-n:].values, gamma.iloc[-n:].values
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    alpha = np.maximum(alpha, 0.0)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))   # fractional spread
    s = float(np.nanmedian(spread))
    return s if np.isfinite(s) and s > 0 else float("nan")


def liquidity_profile(
    db_path: str,
    tickers: Sequence[str],
    lookback: int = 63,
    model: Optional[CostModel] = None,
) -> pd.DataFrame:
    """Per-name microstructure snapshot.

    Columns: ticker, price, adv_shares, adv_notional, daily_vol, ann_vol,
    spread_bps (estimated or floor), n_bars.
    """
    m = model or CostModel()
    cols = ["ticker", "price", "adv_shares", "adv_notional", "daily_vol",
            "ann_vol", "spread_bps", "n_bars"]
    # pad lookback a touch so pct_change / 2-day estimators have room
    df = _pull_ohlcv(db_path, tickers, days=int(lookback * 1.6) + 10)
    if df.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    has_hl = {"high", "low"} <= set(df.columns)
    for tk, sub in df.groupby("ticker"):
        sub = sub.sort_values("date").tail(lookback)
        if len(sub) < 5:
            continue
        close = sub["adj_close"].astype(float)
        vol = sub["volume"].astype(float)
        price = _safe_float(close.iloc[-1])
        adv_shares = _safe_float(vol.mean())
        adv_notional = adv_shares * price
        dvol = _safe_float(close.pct_change().std())
        ann_vol = dvol * np.sqrt(TRADING_DAYS_PER_YEAR)
        spread_frac = float("nan")
        if m.use_estimated_spread and has_hl:
            spread_frac = _corwin_schultz_spread(sub["high"], sub["low"])
        if not np.isfinite(spread_frac):
            # Vol-scaled floor: thinner/more-volatile names quote wider.
            spread_frac = max(m.min_half_spread_bps * 2 / 1e4, dvol * 0.10)
        rows.append({
            "ticker": tk, "price": price,
            "adv_shares": adv_shares, "adv_notional": adv_notional,
            "daily_vol": dvol, "ann_vol": ann_vol,
            "spread_bps": spread_frac * 1e4, "n_bars": len(sub),
        })
    return pd.DataFrame(rows, columns=cols).sort_values("ticker").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Execution cost model
# ─────────────────────────────────────────────────────────────────────────────

def estimate_trade_cost(
    trade_notional,
    adv_notional,
    daily_vol,
    spread_bps,
    model: Optional[CostModel] = None,
) -> pd.DataFrame:
    """Decompose the cost of trading `trade_notional` (absolute $, per name) into
    commission / spread / impact. Vectorised: scalars or equal-length arrays.

    Returns a DataFrame with, per name: trade_notional, participation,
    commission_bps, spread_cost_bps, impact_bps, total_bps, total_cost,
    days_to_execute (under the participation cap).
    """
    m = model or CostModel()
    tn = np.abs(np.atleast_1d(np.asarray(trade_notional, dtype=float)))
    adv = np.atleast_1d(np.asarray(adv_notional, dtype=float))
    dvol = np.atleast_1d(np.asarray(daily_vol, dtype=float))
    half_spread_bps = np.maximum(np.atleast_1d(np.asarray(spread_bps, dtype=float)) / 2.0,
                                 m.min_half_spread_bps)

    with np.errstate(divide="ignore", invalid="ignore"):
        participation = np.where(adv > 0, tn / adv, np.inf)
    # Square-root impact law: η · σ_daily · participation^p, expressed in bps.
    impact_bps = (m.impact_coef * dvol *
                  np.power(np.clip(participation, 0, None), m.impact_exponent) * 1e4)
    impact_bps = np.where(np.isfinite(impact_bps), impact_bps, np.nan)

    commission_bps = np.full_like(tn, m.commission_bps, dtype=float)
    spread_cost_bps = half_spread_bps
    total_bps = commission_bps + spread_cost_bps + impact_bps
    total_cost = total_bps / 1e4 * tn
    with np.errstate(divide="ignore", invalid="ignore"):
        days = np.where(adv > 0,
                        np.ceil(participation / max(m.participation_limit, 1e-9)),
                        np.nan)
        days = np.maximum(days, 1.0)

    return pd.DataFrame({
        "trade_notional": tn, "participation": participation,
        "commission_bps": commission_bps, "spread_cost_bps": spread_cost_bps,
        "impact_bps": impact_bps, "total_bps": total_bps,
        "total_cost": total_cost, "days_to_execute": days,
    })


def rebalance_cost(
    db_path: str,
    w_from: pd.Series,
    w_to: pd.Series,
    capital: float,
    lookback: int = 63,
    model: Optional[CostModel] = None,
    liq: Optional[pd.DataFrame] = None,
) -> dict:
    """Cost of moving a `capital`-dollar book from weights `w_from` to `w_to`.

    Returns {total_cost, total_cost_bps (of capital), turnover, by_name (DataFrame),
    max_days_to_execute, liquidity}. Names missing liquidity are charged a
    conservative fallback and flagged.
    """
    m = model or CostModel()
    idx = sorted(set(w_from.index) | set(w_to.index))
    wf = w_from.reindex(idx).fillna(0.0)
    wt = w_to.reindex(idx).fillna(0.0)
    dw = (wt - wf)
    turnover = float(dw.abs().sum())
    trade_notional = dw.abs() * float(capital)

    if liq is None:
        liq = liquidity_profile(db_path, idx, lookback=lookback, model=m)
    liq_i = liq.set_index("ticker") if not liq.empty else pd.DataFrame()

    adv, dvol, spr = [], [], []
    for t in idx:
        if t in liq_i.index:
            adv.append(liq_i.at[t, "adv_notional"])
            dvol.append(liq_i.at[t, "daily_vol"])
            spr.append(liq_i.at[t, "spread_bps"])
        else:  # conservative fallback for unknown names
            adv.append(np.nan); dvol.append(0.02); spr.append(20.0)

    cost = estimate_trade_cost(trade_notional.values, adv, dvol, spr, model=m)
    cost.insert(0, "ticker", idx)
    cost["weight_change"] = dw.values
    by_name = cost[cost["trade_notional"] > 0].sort_values(
        "total_cost", ascending=False).reset_index(drop=True)

    total_cost = float(np.nansum(cost["total_cost"]))
    return {
        "total_cost": total_cost,
        "total_cost_bps": (total_cost / capital * 1e4) if capital else np.nan,
        "turnover": turnover,
        "by_name": by_name,
        "max_days_to_execute": _safe_float(np.nanmax(cost["days_to_execute"]))
                                if len(cost) else np.nan,
        "liquidity": liq,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Rebalance simulation & capacity
# ─────────────────────────────────────────────────────────────────────────────

def _returns_panel(db_path: str, tickers: Sequence[str], days: int) -> pd.DataFrame:
    """Wide daily-returns frame for the tickers over the last `days`."""
    from market_analysis import _load_panel
    px = _load_panel(db_path, list(tickers), days=days)
    if px.empty:
        return pd.DataFrame()
    return px.pct_change().dropna(how="all")


def simulate_rebalance(
    db_path: str,
    weights: pd.Series,
    capital: float = 1_000_000.0,
    rebalance_freq: str = "ME",
    lookback_days: int = 504,
    model: Optional[CostModel] = None,
) -> dict:
    """Walk a fixed target-weight portfolio forward on real returns, snapping back
    to target each `rebalance_freq` and charging realistic execution costs on the
    traded notional.

    Returns {gross_equity, net_equity, gross_cagr, net_cagr, cost_drag_annual,
    total_cost, n_rebalances, avg_turnover, turnover_series, cost_series,
    cost_bps_of_capital}.
    """
    m = model or CostModel()
    cols = ["gross_equity", "net_equity"]
    w = weights[weights.abs() > 0] if len(weights) else weights
    if w.empty:
        return {"error": "No weights supplied.",
                **{c: pd.Series(dtype=float) for c in cols}}
    w = w / w.sum()
    tickers = list(w.index)
    rets = _returns_panel(db_path, tickers, days=lookback_days)
    if rets.empty:
        return {"error": "No return history for these tickers.",
                **{c: pd.Series(dtype=float) for c in cols}}
    rets = rets.reindex(columns=tickers).fillna(0.0)

    # Liquidity once up-front (assumed roughly stationary over the window).
    liq = liquidity_profile(db_path, tickers, model=m)

    target = w.reindex(tickers).fillna(0.0)
    cur = target.copy()                       # current weights (drift between rebals)
    rebal_dates = set(rets.resample(rebalance_freq).last().index)

    gross_eq, net_eq = 1.0, 1.0
    g_curve, n_curve, turn_series, cost_series = {}, {}, {}, {}
    total_cost_frac = 0.0
    n_rebal = 0

    for dt, row in rets.iterrows():
        # Apply the day's returns; weights drift with relative performance.
        port_ret = float((cur * row).sum())
        grown = cur * (1.0 + row)
        gsum = grown.sum()
        cur = grown / gsum if gsum != 0 else target.copy()
        gross_eq *= (1.0 + port_ret)
        net_ret = port_ret
        # Rebalance at period boundaries: trade back to target, pay costs.
        if dt in rebal_dates:
            dw = (target - cur)
            turnover = float(dw.abs().sum())
            book = net_eq * capital            # current $ book for sizing trades
            rc = rebalance_cost(db_path, cur, target, book, model=m, liq=liq)
            cost_frac = (rc["total_cost"] / book) if book else 0.0
            net_ret -= cost_frac
            total_cost_frac += cost_frac
            turn_series[dt] = turnover
            cost_series[dt] = cost_frac
            cur = target.copy()
            n_rebal += 1
        net_eq *= (1.0 + net_ret)
        g_curve[dt] = gross_eq
        n_curve[dt] = net_eq

    g_series = pd.Series(g_curve)
    n_series = pd.Series(n_curve)
    years = max(len(rets) / TRADING_DAYS_PER_YEAR, 1e-9)
    gross_cagr = g_series.iloc[-1] ** (1 / years) - 1
    net_cagr = n_series.iloc[-1] ** (1 / years) - 1
    turn = pd.Series(turn_series)

    return {
        "gross_equity": g_series, "net_equity": n_series,
        "gross_cagr": float(gross_cagr), "net_cagr": float(net_cagr),
        "cost_drag_annual": float(gross_cagr - net_cagr),
        "total_cost": float(total_cost_frac * capital),
        "total_cost_bps": float(total_cost_frac * 1e4),
        "n_rebalances": n_rebal,
        "avg_turnover": float(turn.mean()) if len(turn) else 0.0,
        "turnover_series": turn,
        "cost_series": pd.Series(cost_series),
    }


def capacity_curve(
    db_path: str,
    weights: pd.Series,
    capital_grid: Optional[Sequence[float]] = None,
    rebalance_freq: str = "ME",
    lookback_days: int = 504,
    model: Optional[CostModel] = None,
    drag_budget_bps: float = 200.0,
) -> dict:
    """Sweep AUM and report cost drag at each level — the strategy's capacity.

    Returns {curve (DataFrame: capital, net_cagr, cost_drag_annual,
    total_cost_bps, avg_turnover), capacity_capital (largest AUM whose annual
    drag ≤ drag_budget), gross_cagr}.
    """
    m = model or CostModel()
    grid = list(capital_grid or [1e5, 1e6, 1e7, 5e7, 1e8, 5e8, 1e9])
    rows, gross_cagr = [], np.nan
    for cap in grid:
        sim = simulate_rebalance(db_path, weights, capital=cap,
                                 rebalance_freq=rebalance_freq,
                                 lookback_days=lookback_days, model=m)
        if "error" in sim:
            return {"error": sim["error"], "curve": pd.DataFrame()}
        gross_cagr = sim["gross_cagr"]
        rows.append({
            "capital": cap, "net_cagr": sim["net_cagr"],
            "cost_drag_annual": sim["cost_drag_annual"],
            "cost_drag_bps": sim["cost_drag_annual"] * 1e4,
            "avg_turnover": sim["avg_turnover"],
        })
    curve = pd.DataFrame(rows)
    ok = curve[curve["cost_drag_bps"] <= drag_budget_bps]
    capacity = float(ok["capital"].max()) if not ok.empty else 0.0
    return {"curve": curve, "capacity_capital": capacity,
            "gross_cagr": float(gross_cagr), "drag_budget_bps": drag_budget_bps}
