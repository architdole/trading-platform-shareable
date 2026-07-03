"""
strategies/ema_bb_cross.py — EMA × Bollinger Band cross strategy.

Buy when EMA(span) > Bollinger Band[band]  (upper/mid/lower)
Sell on the inverse (binary 0/1 mask per ticker per bar).

No momentum ranking — this is a pure trend-confirmation rule. All tickers whose
mask is 1 at the current bar are held equal-weight (subject to top_n cap and
optional vol-targeting), with residual to the safe leg.
"""
import numpy as np
import pandas as pd

META = {
    "name":        "ema_bb_cross",
    "version":     "v1",
    "description": (
        "Buy when EMA(span) > Bollinger Band; sell on inverse. Equal weight "
        "across tickers passing the mask (subject to top_n). Useful as a "
        "breakout / trend-confirmation alternative to dual momentum."
    ),
    "author":      "user",
    "uses_params": [
        "risky_tickers", "safe_tickers",
        "ema_bb_ema_span", "ema_bb_period", "ema_bb_std", "ema_bb_band",
        "top_n", "max_single_w",
        "use_vol_target", "vol_target", "max_leverage", "max_gross_exp", "max_pos_cap",
        "periods_per_year",
    ],
}


def signal(prices_m, params, core):
    """
    Returns target weights DataFrame aligned to prices_m.

    Uses core._ema_bb_cross_mask for the per-ticker entry mask and shares the
    vol-targeting / safe-leg logic conventions of the platform.
    """
    mask = core._ema_bb_cross_mask(prices_m, params)
    avail = [c for c in params.risky_tickers if c in mask.columns]
    if not avail:
        return pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)

    sub = mask[avail]

    # Cap concurrent positions by top_n (alphabetical tie-break)
    if params.top_n and params.top_n > 0:
        ranked = sub.rank(axis=1, ascending=False, method="first")
        in_top = (ranked <= params.top_n) & (sub > 0)
    else:
        in_top = sub > 0

    n_active = in_top.sum(axis=1).clip(lower=1)
    weights = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for col in avail:
        weights[col] = in_top[col].astype(float) / n_active
    weights = weights.clip(upper=getattr(params, "max_single_w", 1.0))

    # Vol targeting (shared convention with dual-momentum plugin)
    if getattr(params, "use_vol_target", False):
        returns = prices_m.pct_change()
        vol_window = params.periods_per_year
        ann_vol = (
            returns[avail].rolling(vol_window, min_periods=3).std()
            * np.sqrt(params.periods_per_year)
        )
        max_pos = getattr(params, "max_pos_cap", 0.5)
        for col in avail:
            if col in ann_vol.columns:
                lev = (params.vol_target / ann_vol[col].clip(lower=0.01)).clip(
                    upper=params.max_leverage
                )
                weights[col] = (weights[col] * lev).clip(upper=max_pos)
        total = weights.sum(axis=1).clip(lower=1e-9)
        over = total > params.max_gross_exp
        weights.loc[over] = weights.loc[over].div(total[over], axis=0)

    # Safe-leg sweep: residual to T-bill
    safe_budget = (1.0 - weights[avail].sum(axis=1).clip(upper=1.0)).clip(lower=0.0)
    if params.safe_tickers and params.safe_tickers[0] in weights.columns:
        weights[params.safe_tickers[0]] += safe_budget

    return weights
