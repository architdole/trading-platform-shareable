"""
entry/dual_momentum_rank.py — Rank tickers by composite momentum z-score and
flag the top-N as entry candidates. Optional absolute-momentum gate vs T-bill.
"""
import pandas as pd

META = {
    "name":        "dual_momentum_rank",
    "kind":        "entry",
    "version":     "v1",
    "description": "Rank by expanding z-score blend across lb_windows; top_n entries; "
                   "optionally gated by abs momentum (must beat safe_tickers[0]).",
    "author":      "platform",
    "uses_params": ["risky_tickers", "safe_tickers", "lb_windows", "skip_month",
                    "exec_delay", "top_n", "selection_mode"],
}


def entry_mask(prices_m, params, core):
    """Return DataFrame of 0/1 per (date, ticker). 1 = entry candidate."""
    mom = core._mom_score(prices_m, params)
    avail = [c for c in params.risky_tickers if c in mom.columns]
    if not avail:
        return pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    # Selection mode honoured here too — mirrors the monolithic plugin logic.
    mode = getattr(params, "selection_mode", "momentum_zscore")
    if mode == "rs_bharat":
        rs = core._rs_bharat_rank_signal(prices_m, params).reindex(columns=avail).fillna(0.0)
        rank = rs.rank(axis=1, ascending=False)
    elif mode == "blend":
        rs = core._rs_bharat_rank_signal(prices_m, params).reindex(columns=avail).fillna(0.0)
        r_mom = mom[avail].rank(axis=1, ascending=False)
        r_rs  = rs.rank(axis=1, ascending=False)
        rank = ((r_mom + r_rs) / 2.0).rank(axis=1, ascending=True)
    else:
        rank = mom[avail].rank(axis=1, ascending=False)
    in_top = (rank <= params.top_n).astype(float)

    # Optional absolute momentum gate (must beat T-bill momentum)
    tbill = params.safe_tickers[0] if params.safe_tickers else None
    if tbill and tbill in mom.columns:
        tbill_mom = mom[tbill]
        for col in avail:
            in_top[col] = in_top[col] * (mom[col] > tbill_mom).astype(float)

    out = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for col in avail:
        out[col] = in_top[col]
    return out
