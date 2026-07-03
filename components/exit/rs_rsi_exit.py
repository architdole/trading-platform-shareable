"""
exit/rs_rsi_exit.py — Exit a held name when its BharatTrader RS *and* its RSI
both weaken. Pairs naturally with entry/rs_bharat_top (buy strongest-K by RS):
ride RS leadership, sell only when the name has lost BOTH relative strength and
absolute momentum.

Exit fires for a ticker at a bar when BOTH legs are true (strict AND):
    1. RS  leg:  core._rs_bharat_score(...) < params.rs_exit_thr   (0..1 confidence)
    2. RSI leg:  RSI(close, params.rsi_period) < params.rsi_exit_thr

A name that is still an RS leader (or still has strong RSI) is held — so a
single-leg wobble doesn't shake you out. Warm-up bars (NaN on either leg) never
trigger a spurious exit.

Note: core._rs_bharat_score clips the RS score at params.rs_bharat_floor, so set
rs_exit_thr > rs_bharat_floor (default floor=0.0 leaves the full 0..1 range open).
"""
import pandas as pd

try:  # indicators is a hard dependency of the host app; import directly when possible.
    from indicators import ind_rsi as _ind_rsi
except Exception:  # pragma: no cover — fall back to the core module's bound copy
    _ind_rsi = None

META = {
    "name":        "rs_rsi_exit",
    "kind":        "exit",
    "version":     "v1",
    "description": "Exit when BharatTrader RS score < rs_exit_thr AND "
                   "RSI(rsi_period) < rsi_exit_thr (strict AND).",
    "author":      "user",
    "uses_params": ["risky_tickers", "bench_ticker", "rs_bharat_sma",
                    "rs_bharat_trend_lb", "rs_bharat_floor", "rs_exit_thr",
                    "rsi_period", "rsi_exit_thr"],
}


def exit_mask(prices_m, params, core):
    avail = [c for c in params.risky_tickers if c in prices_m.columns]
    out = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    if not avail:
        return out

    rs_thr  = float(getattr(params, "rs_exit_thr", 0.40))
    rsi_thr = float(getattr(params, "rsi_exit_thr", 50.0))
    rsi_len = int(getattr(params, "rsi_period", 14))

    # RS leg — BharatTrader 0..1 confidence per ticker (bench from params.bench_ticker).
    # If bench is missing this returns a neutral 1.0 frame → RS leg never fires.
    rs_score = core._rs_bharat_score(prices_m, params).reindex(
        index=prices_m.index, columns=avail
    )

    rsi_fn = _ind_rsi if _ind_rsi is not None else core._indicators.ind_rsi

    for col in avail:
        px = prices_m[col].astype(float)
        rsi = rsi_fn(px, length=rsi_len).reindex(prices_m.index)
        rs_leg  = (rs_score[col] < rs_thr).fillna(False)
        rsi_leg = (rsi < rsi_thr).fillna(False)
        out[col] = (rs_leg & rsi_leg).astype(float)
    return out
