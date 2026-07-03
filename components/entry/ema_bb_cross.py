"""
entry/ema_bb_cross.py — Buy when EMA(span) > Bollinger Band[band].
"""
import pandas as pd

META = {
    "name":        "ema_bb_cross",
    "kind":        "entry",
    "version":     "v1",
    "description": "EMA × Bollinger Band cross. Buy when EMA(span) > BB(period, std)[upper|mid|lower].",
    "author":      "user",
    "uses_params": ["risky_tickers", "ema_bb_ema_span", "ema_bb_period",
                    "ema_bb_std", "ema_bb_band", "top_n"],
}


def entry_mask(prices_m, params, core):
    """Return DataFrame of 0/1 per (date, ticker). Uses core._ema_bb_cross_mask."""
    mask = core._ema_bb_cross_mask(prices_m, params)
    out = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for col in mask.columns:
        if col in out.columns:
            out[col] = mask[col]
    return out
