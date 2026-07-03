"""
exit/ema_bb_cross_inverse.py — Exit when EMA falls back below the BB band.
Pair with entry/ema_bb_cross for a self-contained breakout/break-down strategy.
"""
import pandas as pd

META = {
    "name":        "ema_bb_cross_inverse",
    "kind":        "exit",
    "version":     "v1",
    "description": "Inverse of EMA × BB cross: exit when EMA falls below the configured band.",
    "author":      "user",
    "uses_params": ["risky_tickers", "ema_bb_ema_span", "ema_bb_period",
                    "ema_bb_std", "ema_bb_band"],
}


def exit_mask(prices_m, params, core):
    # Entry mask is 1 when EMA > band; exit mask is the inverse.
    entry = core._ema_bb_cross_mask(prices_m, params)
    out = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for col in entry.columns:
        if col in out.columns:
            out[col] = (1.0 - entry[col]).clip(lower=0.0, upper=1.0)
    return out
