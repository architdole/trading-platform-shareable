"""
selection.py — Cross-sectional swing-candidate ranking layer.

Slots into the existing GEM / dual-momentum platform as the selection stage
that sits AFTER signal generation and BEFORE position sizing:

    signals  ->  screen()  ->  ranked shortlist  ->  existing sizing/stop modules

Design principles (consistent with the rest of the platform):
  * Params is the single source of truth — selection knobs live in
    SelectionParams below; fold these fields into your existing Params dataclass.
  * Every raw feature is converted to a cross-sectional PERCENTILE before being
    weighted, so heterogeneous units (returns, ATR%, rupees of turnover) become
    comparable on a 0..1 scale and a single outlier can't dominate the blend.
  * Pure functions over a dict of per-ticker OHLCV frames; no I/O here, so it
    backtests and runs live unchanged. Wire your EODHD/yfinance loader at the
    call site.

Three integration seams (search for "SEAM"):
  1. data:    pass {ticker: OHLCV DataFrame} from your existing data layer.
  2. sectors: pass {ticker: sector} map (EODHD fundamentals or your own).
  3. sizing:  to_orders() delegates to your existing position-sizing dispatch.

Refinements grounded in the professional literature:
  * RS lookback skips the most recent week (short-term reversal); Jegadeesh-
    Titman (1993), Daniel-Moskowitz (2016).
  * Nearness-to-52-week-high as a distinct momentum signal; George-Hwang (2004).
  * Full MA stack (50 > 150 > 200, rising) as the trend gate; Minervini SEPA
    Trend Template / Weinstein Stage 2.
  * target_exposure(): portfolio-level constant-volatility targeting + a bear-
    regime gate — the momentum-crash guard. Barroso-Santa-Clara (2015),
    Daniel-Moskowitz (2016).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Config (fold into your Params dataclass)
# --------------------------------------------------------------------------- #
@dataclass
class SelectionParams:
    # capacity
    max_positions: int = 6
    sector_cap: int = 2                 # max slots per sector (anti-concentration)
    top_quantile: float = 0.25          # pre-filter: keep top 25% by composite

    # RS blend (cross-sectional). Weights need not sum to 1; normalised internally.
    # Lookbacks in trading days, weighted toward the short end for swing horizons.
    rs_lookbacks: Mapping[int, float] = field(
        default_factory=lambda: {21: 0.5, 63: 0.3, 126: 0.2}  # ~1 / 3 / 6 months
    )
    rs_skip_days: int = 5               # skip most recent week (short-term reversal)

    # composite weights (in percentile space). Tune to taste.
    w_rs: float = 0.35
    w_nearhigh: float = 0.15            # nearness to 52w high (George-Hwang anchor)
    w_proximity: float = 0.15           # closeness to rising MA (anti-chase)
    w_risk: float = 0.10                # tighter stop distance preferred
    w_liquidity: float = 0.10
    w_tightness: float = 0.15           # volatility contraction / clean base

    # feature windows
    ma_fast: int = 50
    ma_mid: int = 150
    ma_slow: int = 200
    atr_window: int = 14
    tightness_short: int = 10
    tightness_long: int = 50
    high_window: int = 252              # 52-week high lookback

    require_trend: bool = True          # hard gate: full MA stack (50>150>200), slow rising

    # portfolio-level risk overlay (momentum-crash guard) — see target_exposure()
    vol_target: float = 0.12            # annualised target vol (Barroso-Santa-Clara)
    vol_lookback: int = 63              # realised-vol window for scaling
    max_gross: float = 1.0              # cap on deployed capital fraction


# --------------------------------------------------------------------------- #
# Low-level indicators
# --------------------------------------------------------------------------- #
def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


# --------------------------------------------------------------------------- #
# Per-ticker feature extraction (scalar snapshot at the latest bar)
# --------------------------------------------------------------------------- #
def _features_for_ticker(df: pd.DataFrame, p: SelectionParams) -> dict:
    df = df.sort_index()
    close = df["close"]
    nan = {"rs_raw": np.nan, "px": np.nan, "atr": np.nan, "trend_ok": False,
           "extension_atr": np.nan, "risk_pct": np.nan, "adv": np.nan,
           "tightness": np.nan, "nearhigh": np.nan}
    if len(df) < max(p.ma_slow, p.high_window) + p.rs_skip_days + 5:
        return nan

    fast, mid, slow = _ema(close, p.ma_fast), _ema(close, p.ma_mid), _ema(close, p.ma_slow)
    atr = _atr(df, p.atr_window)
    px, a = close.iloc[-1], atr.iloc[-1]
    if not np.isfinite(a) or a == 0 or px == 0:
        return nan

    # blended cross-sectional momentum, skipping the most recent week (reversal)
    sk = p.rs_skip_days
    anchor = close.iloc[-1 - sk]
    rs, wsum = 0.0, 0.0
    for lb, w in p.rs_lookbacks.items():
        if len(close) > lb + sk:
            rs += w * (anchor / close.iloc[-1 - sk - lb] - 1.0)
            wsum += w
    rs_raw = rs / wsum if wsum else np.nan

    ret = close.pct_change()
    short_vol = ret.tail(p.tightness_short).std()
    long_vol = ret.tail(p.tightness_long).std()

    return {
        "rs_raw": rs_raw,
        "px": px,
        "atr": a,
        # full MA stack (Minervini Trend Template) with a rising long average
        "trend_ok": bool(px > fast.iloc[-1] > mid.iloc[-1] > slow.iloc[-1]
                         and slow.iloc[-1] > slow.iloc[-5]
                         and fast.iloc[-1] > fast.iloc[-5]),
        "extension_atr": (px - fast.iloc[-1]) / a,        # lower = nearer support
        "risk_pct": a / px if px > 0 else np.nan,         # lower = tighter stop
        "adv": (close * df["volume"]).rolling(63).median().iloc[-1],  # turnover
        "tightness": (short_vol / long_vol) if long_vol and long_vol > 0 else np.nan,
        "nearhigh": px / close.tail(p.high_window).max(),  # 0..1, higher = nearer 52w high
    }


# --------------------------------------------------------------------------- #
# Cross-sectional scoring + constraints
# --------------------------------------------------------------------------- #
def screen(ohlcv: Mapping[str, pd.DataFrame],     # SEAM 1: from your data layer
           sectors: Mapping[str, str],            # SEAM 2: ticker -> sector
           p: SelectionParams) -> pd.DataFrame:
    """Return the ranked shortlist (<= max_positions rows), best score first."""
    feat = pd.DataFrame({t: _features_for_ticker(df, p) for t, df in ohlcv.items()}).T
    feat = feat.dropna(subset=["rs_raw", "atr", "px", "nearhigh"])
    if p.require_trend:
        feat = feat[feat["trend_ok"]]
    if feat.empty:
        return feat

    # percentile-normalise each component to 0..1 where higher = better
    s = pd.DataFrame(index=feat.index)
    s["rs"]        = feat["rs_raw"].rank(pct=True)                         # higher better
    s["nearhigh"]  = feat["nearhigh"].rank(pct=True)                       # nearer high better
    s["proximity"] = feat["extension_atr"].rank(pct=True, ascending=False)  # closer better
    s["risk"]      = feat["risk_pct"].rank(pct=True, ascending=False)       # tighter better
    s["liquidity"] = feat["adv"].rank(pct=True)                            # higher better
    s["tightness"] = feat["tightness"].rank(pct=True, ascending=False)      # contracting better

    cols = ["rs", "nearhigh", "proximity", "risk", "liquidity", "tightness"]
    w = np.array([p.w_rs, p.w_nearhigh, p.w_proximity, p.w_risk, p.w_liquidity, p.w_tightness])
    w = w / w.sum()
    feat["score"] = (s[cols] * w).sum(axis=1, skipna=True).fillna(0.0)
    feat["sector"] = [sectors.get(t, "UNKNOWN") for t in feat.index]

    cutoff = feat["score"].quantile(1 - p.top_quantile)
    pool = feat[feat["score"] >= cutoff].sort_values("score", ascending=False)
    return _apply_constraints(pool, p)


def _apply_constraints(pool: pd.DataFrame, p: SelectionParams) -> pd.DataFrame:
    """Greedy pick by score, honouring max_positions and per-sector cap."""
    if pool.empty:
        return pool
    picks, sector_count = [], {}
    for tkr, row in pool.iterrows():
        if len(picks) >= p.max_positions:
            break
        sec = row["sector"]
        if sector_count.get(sec, 0) >= p.sector_cap:
            continue
        picks.append(tkr)
        sector_count[sec] = sector_count.get(sec, 0) + 1
    if not picks:
        return pool.iloc[0:0]   # empty DataFrame preserving schema
    return pool.loc[picks]


# --------------------------------------------------------------------------- #
# Hand-off to existing sizing  (SEAM 3)
# --------------------------------------------------------------------------- #
def to_orders(shortlist: pd.DataFrame,
              capital: float,
              p: SelectionParams,
              size_fn: Callable[[pd.Series, float, SelectionParams], dict]) -> dict:
    """Delegate to your existing position-sizing dispatch (your six methods).

    `risk_pct * px` is the per-share stop distance from the screen, which plugs
    straight into a fixed-fractional sizer:
        qty = (capital * risk_per_trade) / (risk_pct * px)
    """
    return {tkr: size_fn(row, capital, p) for tkr, row in shortlist.iterrows()}


# --------------------------------------------------------------------------- #
# Portfolio-level risk overlay — the momentum-crash guard
# --------------------------------------------------------------------------- #
def target_exposure(index_close: pd.Series, p: SelectionParams) -> float:
    """Gross-exposure scalar in [0, max_gross]. Multiply per-trade sizes by it.

    Momentum crashes cluster in sharp bear-market rebounds, when past winners
    carry large negative beta (Daniel & Moskowitz 2016) — the single biggest
    risk in a momentum book. Two defences from the literature, combined:

      * Regime gate: deploy nothing when the index is below a rising 200DMA.
      * Constant-volatility targeting (Barroso & Santa-Clara 2015): scale gross
        exposure by vol_target / realised_vol. Cutting exposure into the high-vol
        states that precede crashes roughly doubled momentum's Sharpe (0.53->0.97)
        historically. This complements the stock-level inverse-vol sizing already
        implicit in risk-based position sizing.

    Pass your benchmark series (e.g. Nifty 500). Feed the output to your existing
    regime-detection / exposure module rather than hard-coding it here.
    """
    if len(index_close) < p.ma_slow + 5:
        return 0.0
    # SMA (not EMA) — the Daniel-Moskowitz / classical 200DMA regime gate is
    # specified as a simple moving average. EMA reacts faster and exits the
    # regime later, defeating the purpose of the crash guard.
    ma = index_close.rolling(p.ma_slow, min_periods=p.ma_slow).mean()
    if not (index_close.iloc[-1] > ma.iloc[-1] and ma.iloc[-1] > ma.iloc[-5]):
        return 0.0                       # bear / no-trend regime: stand aside
    realised = index_close.pct_change().tail(p.vol_lookback).std() * np.sqrt(252)
    if not np.isfinite(realised) or realised == 0:
        return 0.0
    return float(min(p.max_gross, p.vol_target / realised))


# --------------------------------------------------------------------------- #
# Optional: breadth flag to feed your existing regime-detection module
# --------------------------------------------------------------------------- #
def breadth(ohlcv: Mapping[str, pd.DataFrame], p: SelectionParams) -> float:
    """Fraction of the universe passing the trend gate. A spike = breadth thrust
    (risk-on). Log it as a regime input rather than treating 70 signals as noise."""
    flags = [_features_for_ticker(df, p)["trend_ok"] for df in ohlcv.values()]
    return float(np.mean(flags)) if flags else 0.0
