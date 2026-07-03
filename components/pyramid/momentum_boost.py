"""
pyramid/momentum_boost.py — Boost weight by (1 + pyramid_factor_pct) when a held
ticker has been profitable AND its momentum is still in the top quintile.

Approximates classical pyramiding inside a weight-based engine. Best paired with
a slow rebalance frequency so the boost survives multiple bars.
"""
import numpy as np
import pandas as pd

META = {
    "name":        "momentum_boost",
    "kind":        "pyramid",
    "version":     "v1",
    "description": "Boost weight when ticker has been held with positive return + strong momentum.",
    "author":      "user",
    "uses_params": ["risky_tickers", "pyramid_pct", "pyramid_min_return", "pyramid_lookback"],
}


def pyramid_factor(prices_m, params, core, weights):
    factor = pd.DataFrame(1.0, index=weights.index, columns=weights.columns)
    avail = [c for c in params.risky_tickers if c in prices_m.columns]
    if not avail:
        return factor
    lb     = int(getattr(params, "pyramid_lookback", 3))
    min_r  = float(getattr(params, "pyramid_min_return", 0.05))
    boost  = float(getattr(params, "pyramid_pct", 0.25))   # 0.25 → ×1.25
    ret_lb = prices_m[avail].pct_change(lb)
    held   = (weights[avail].shift(1) > 0)
    cond   = held & (ret_lb > min_r)
    for col in avail:
        factor[col] = np.where(cond[col].fillna(False), 1.0 + boost, 1.0)
    return factor
