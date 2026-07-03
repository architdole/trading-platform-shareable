"""
indicators.py — Indicator catalog for the no-code Rule Builder.

Every entry in CATALOG is callable as:
    series = indicator_fn(price_series, **kwargs)

Returns a pandas Series aligned to the input price index. NaN where the lookback
isn't yet satisfied.

Used by strategies/rule_dsl.py to compile user-defined rules from the
"Strategy Builder → Rule Builder" UI into runnable signals.

Adding a new indicator: define a function, add an entry to CATALOG with its
display name, kind (price/oscillator/level/band), params with (label, default,
min, max, step, type), and a one-line description. The UI auto-renders inputs
for every parameter.
"""
from __future__ import annotations
from typing import Callable

import numpy as np
import pandas as pd

try:
    import pandas_ta as _ta
    _TA_OK = True
except Exception:
    _ta = None
    _TA_OK = False


# ─────────────────────────────────────────────────────────────────────────────
# Indicator implementations
# ─────────────────────────────────────────────────────────────────────────────

def ind_price(s: pd.Series) -> pd.Series:
    return s.astype(float)


def ind_returns(s: pd.Series, length: int = 20) -> pd.Series:
    return s.pct_change(length)


def ind_sma(s: pd.Series, length: int = 20) -> pd.Series:
    return s.rolling(length, min_periods=length).mean()


def ind_ema(s: pd.Series, length: int = 20) -> pd.Series:
    if _TA_OK:
        return _ta.ema(s, length=length)
    return s.ewm(span=length, adjust=False, min_periods=length).mean()


def ind_rsi(s: pd.Series, length: int = 14) -> pd.Series:
    if _TA_OK:
        return _ta.rsi(s, length=length)
    delta = s.diff()
    up = delta.clip(lower=0).rolling(length).mean()
    dn = (-delta.clip(upper=0)).rolling(length).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd_df(s: pd.Series, fast: int, slow: int, signal: int):
    if _TA_OK:
        return _ta.macd(s, fast=fast, slow=slow, signal=signal)
    ef = s.ewm(span=fast, adjust=False).mean()
    es = s.ewm(span=slow, adjust=False).mean()
    line = ef - es
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig
    return pd.DataFrame({
        f"MACD_{fast}_{slow}_{signal}": line,
        f"MACDs_{fast}_{slow}_{signal}": sig,
        f"MACDh_{fast}_{slow}_{signal}": hist,
    })


def ind_macd_line(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    df = _macd_df(s, fast, slow, signal)
    col = next((c for c in df.columns if c.startswith("MACD_")), None)
    return df[col] if col else pd.Series(np.nan, index=s.index)


def ind_macd_signal(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    df = _macd_df(s, fast, slow, signal)
    col = next((c for c in df.columns if c.startswith("MACDs_")), None)
    return df[col] if col else pd.Series(np.nan, index=s.index)


def ind_macd_hist(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    df = _macd_df(s, fast, slow, signal)
    col = next((c for c in df.columns if c.startswith("MACDh_")), None)
    return df[col] if col else pd.Series(np.nan, index=s.index)


def _bb_df(s: pd.Series, length: int, std: float):
    if _TA_OK:
        return _ta.bbands(s, length=length, std=std)
    sma = s.rolling(length).mean()
    sd  = s.rolling(length).std()
    return pd.DataFrame({
        f"BBL_{length}_{std}": sma - std * sd,
        f"BBM_{length}_{std}": sma,
        f"BBU_{length}_{std}": sma + std * sd,
    })


def ind_bb_upper(s: pd.Series, length: int = 20, std: float = 2.0) -> pd.Series:
    df = _bb_df(s, length, std)
    if df is None or not hasattr(df, "columns"):
        return pd.Series(np.nan, index=s.index)
    col = next((c for c in df.columns if c.startswith("BBU_")), None)
    return df[col] if col else pd.Series(np.nan, index=s.index)


def ind_bb_mid(s: pd.Series, length: int = 20, std: float = 2.0) -> pd.Series:
    df = _bb_df(s, length, std)
    if df is None or not hasattr(df, "columns"):
        return pd.Series(np.nan, index=s.index)
    col = next((c for c in df.columns if c.startswith("BBM_")), None)
    return df[col] if col else pd.Series(np.nan, index=s.index)


def ind_bb_lower(s: pd.Series, length: int = 20, std: float = 2.0) -> pd.Series:
    df = _bb_df(s, length, std)
    if df is None or not hasattr(df, "columns"):
        return pd.Series(np.nan, index=s.index)
    col = next((c for c in df.columns if c.startswith("BBL_")), None)
    return df[col] if col else pd.Series(np.nan, index=s.index)


def ind_atr_pct(s: pd.Series, length: int = 14) -> pd.Series:
    """ATR as percentage of price — workable on close-only data."""
    ret = s.pct_change().abs()
    atr = ret.rolling(length).mean()
    return atr


def ind_high(s: pd.Series, length: int = 20) -> pd.Series:
    return s.rolling(length).max()


def ind_low(s: pd.Series, length: int = 20) -> pd.Series:
    return s.rolling(length).min()


def ind_constant(s: pd.Series, value: float = 0.0) -> pd.Series:
    return pd.Series(value, index=s.index)


# ─────────────────────────────────────────────────────────────────────────────
# Catalog — what the UI shows and how to build it
# ─────────────────────────────────────────────────────────────────────────────
# Each entry: name → {fn, label, kind, params: [(name, label, default, min, max, step, type)], desc}

CATALOG: dict[str, dict] = {
    "price":      {"fn": ind_price,      "label": "Price (Close)",        "kind": "price",
                   "params": [], "desc": "Adjusted close price."},
    "returns":    {"fn": ind_returns,    "label": "Returns over N bars",  "kind": "oscillator",
                   "params": [("length", "Lookback bars", 20, 1, 252, 1, "int")],
                   "desc": "pct_change(length)."},
    "sma":        {"fn": ind_sma,        "label": "Simple Moving Average","kind": "price",
                   "params": [("length", "Length", 20, 1, 400, 1, "int")],
                   "desc": "Rolling mean."},
    "ema":        {"fn": ind_ema,        "label": "Exponential Moving Avg","kind": "price",
                   "params": [("length", "Length", 20, 1, 400, 1, "int")],
                   "desc": "Exponential moving average."},
    "rsi":        {"fn": ind_rsi,        "label": "RSI",                  "kind": "oscillator",
                   "params": [("length", "Length", 14, 2, 100, 1, "int")],
                   "desc": "Relative Strength Index, 0..100."},
    "macd_line":  {"fn": ind_macd_line,  "label": "MACD Line",            "kind": "oscillator",
                   "params": [("fast", "Fast", 12, 2, 50, 1, "int"),
                              ("slow", "Slow", 26, 2, 200, 1, "int"),
                              ("signal", "Signal", 9, 2, 50, 1, "int")],
                   "desc": "EMA(fast) − EMA(slow)."},
    "macd_signal":{"fn": ind_macd_signal,"label": "MACD Signal",          "kind": "oscillator",
                   "params": [("fast", "Fast", 12, 2, 50, 1, "int"),
                              ("slow", "Slow", 26, 2, 200, 1, "int"),
                              ("signal", "Signal", 9, 2, 50, 1, "int")],
                   "desc": "EMA(MACD line, signal)."},
    "macd_hist":  {"fn": ind_macd_hist,  "label": "MACD Histogram",       "kind": "oscillator",
                   "params": [("fast", "Fast", 12, 2, 50, 1, "int"),
                              ("slow", "Slow", 26, 2, 200, 1, "int"),
                              ("signal", "Signal", 9, 2, 50, 1, "int")],
                   "desc": "MACD line − MACD signal."},
    "bb_upper":   {"fn": ind_bb_upper,   "label": "Bollinger Upper",      "kind": "band",
                   "params": [("length", "Length", 20, 5, 400, 1, "int"),
                              ("std", "Std Mult", 2.0, 0.5, 4.0, 0.5, "float")],
                   "desc": "Upper Bollinger Band."},
    "bb_mid":     {"fn": ind_bb_mid,     "label": "Bollinger Middle (SMA)","kind": "band",
                   "params": [("length", "Length", 20, 5, 400, 1, "int"),
                              ("std", "Std Mult", 2.0, 0.5, 4.0, 0.5, "float")],
                   "desc": "Middle band (SMA(length))."},
    "bb_lower":   {"fn": ind_bb_lower,   "label": "Bollinger Lower",      "kind": "band",
                   "params": [("length", "Length", 20, 5, 400, 1, "int"),
                              ("std", "Std Mult", 2.0, 0.5, 4.0, 0.5, "float")],
                   "desc": "Lower Bollinger Band."},
    "atr_pct":    {"fn": ind_atr_pct,    "label": "ATR % (close-only)",   "kind": "oscillator",
                   "params": [("length", "Length", 14, 2, 100, 1, "int")],
                   "desc": "Mean absolute return — proxy for ATR%."},
    "high_n":     {"fn": ind_high,       "label": "Rolling High",         "kind": "price",
                   "params": [("length", "Length", 20, 1, 400, 1, "int")],
                   "desc": "Highest close over N bars."},
    "low_n":      {"fn": ind_low,        "label": "Rolling Low",          "kind": "price",
                   "params": [("length", "Length", 20, 1, 400, 1, "int")],
                   "desc": "Lowest close over N bars."},
    "constant":   {"fn": ind_constant,   "label": "Constant",             "kind": "level",
                   "params": [("value", "Value", 0.0, -1000.0, 1000.0, 0.1, "float")],
                   "desc": "Fixed number — for thresholds like 'RSI > 70'."},
}


# ─────────────────────────────────────────────────────────────────────────────
# Timeframes — strategies can mix daily/weekly/monthly/quarterly indicators
# ─────────────────────────────────────────────────────────────────────────────

# Map UI codes → pandas resample rules. Friday close for weekly.
TIMEFRAMES = {
    "D": ("Daily",     None),       # no resample — use input series as-is
    "W": ("Weekly",    "W-FRI"),
    "M": ("Monthly",   "ME"),
    "Q": ("Quarterly", "QE"),
}


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def compute(
    price_series: pd.Series,
    indicator_id: str,
    params: dict | None = None,
    benchmark: pd.Series | None = None,
) -> pd.Series:
    """
    Evaluate an indicator on a price series, optionally on a HIGHER TIMEFRAME.

    Pass `params["timeframe"]` = "D" | "W" | "M" | "Q" to compute the indicator
    on resampled data. The result is shifted by 1 higher-freq bar (to avoid
    look-ahead bias) and forward-filled back to the input index so it can be
    compared with daily indicators directly.

    Example: `params={"length": 3, "timeframe": "W"}` for indicator='ema'
    computes a 3-week EMA — at each daily bar, you see the EMA value as of
    the *previous* weekly close.

    `benchmark` is only used by RELATIVE indicators (those whose CATALOG entry
    sets "needs_benchmark": True, e.g. 'rs_bharat'). It is resampled in lockstep
    with the price series on higher timeframes. Ignored by every other indicator.
    """
    spec = CATALOG.get(indicator_id)
    if not spec:
        raise KeyError(f"Unknown indicator: {indicator_id}. Valid: {list(CATALOG)}")
    fn: Callable = spec["fn"]
    needs_bench = bool(spec.get("needs_benchmark", False))

    p = dict(params or {})
    timeframe = p.pop("timeframe", "D")

    def _call(px: pd.Series, bench: pd.Series | None) -> pd.Series:
        return fn(px, benchmark=bench, **p) if needs_bench else fn(px, **p)

    if timeframe == "D" or timeframe not in TIMEFRAMES:
        return _call(price_series, benchmark)

    resample_rule = TIMEFRAMES[timeframe][1]
    if resample_rule is None:
        return _call(price_series, benchmark)

    # Resample, compute, shift by 1 (no look-ahead), ffill to original index
    resampled = price_series.resample(resample_rule).last().dropna()
    if len(resampled) < 2:
        return pd.Series(np.nan, index=price_series.index)
    bench_rs = (benchmark.resample(resample_rule).last().dropna()
                if (needs_bench and benchmark is not None) else None)
    result = _call(resampled, bench_rs)
    result = result.shift(1)
    return result.reindex(price_series.index, method="ffill")


# Comparison operators the UI exposes
OPS = ["greater_than", "less_than", "crosses_above", "crosses_below", "equals"]
OP_LABELS = {
    "greater_than":  ">",
    "less_than":     "<",
    "crosses_above": "crosses ↑",
    "crosses_below": "crosses ↓",
    "equals":        "=",
}


def compare(left: pd.Series, op: str, right: pd.Series) -> pd.Series:
    """Apply a comparison operator. Returns a 0/1 Series (True → 1.0)."""
    if op == "greater_than":
        return (left > right).astype(float)
    if op == "less_than":
        return (left < right).astype(float)
    if op == "equals":
        return (np.isclose(left, right)).astype(float)
    if op == "crosses_above":
        prev = (left.shift(1) <= right.shift(1))
        now = (left > right)
        return (prev & now).astype(float)
    if op == "crosses_below":
        prev = (left.shift(1) >= right.shift(1))
        now = (left < right)
        return (prev & now).astype(float)
    raise ValueError(f"Unknown op: {op}")
