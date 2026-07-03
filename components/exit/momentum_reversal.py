"""
exit/momentum_reversal.py — Exit when ticker's momentum z-score drops below a
configurable percentile of the universe. Useful as a confirmation-based exit
when paired with a slow-reacting entry.
"""
import pandas as pd

META = {
    "name":        "momentum_reversal",
    "kind":        "exit",
    "version":     "v1",
    "description": "Exit when ticker's composite momentum rank drops below "
                   "exit_rank_threshold (default: rank > top_n * 1.5).",
    "author":      "user",
    "uses_params": ["risky_tickers", "top_n", "lb_windows"],
}


def exit_mask(prices_m, params, core):
    mom = core._mom_score(prices_m, params)
    avail = [c for c in params.risky_tickers if c in mom.columns]
    if not avail:
        return pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    rank = mom[avail].rank(axis=1, ascending=False)
    thresh = max(1.0, params.top_n * 1.5)
    out = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for col in avail:
        out[col] = (rank[col] > thresh).astype(float)
    return out
