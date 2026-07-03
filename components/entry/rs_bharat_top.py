"""
entry/rs_bharat_top.py — Buy top-N tickers by BharatTrader RS slope vs bench.
"""
import pandas as pd

META = {
    "name":        "rs_bharat_top",
    "kind":        "entry",
    "version":     "v1",
    "description": "Rank by BharatTrader-style RS slope (arctan) vs bench_ticker; top_n entries. "
                   "Optional RS-confidence floor.",
    "author":      "user",
    "uses_params": ["risky_tickers", "bench_ticker", "top_n",
                    "rs_bharat_sma", "rs_bharat_trend_lb", "rs_bharat_floor"],
}


def entry_mask(prices_m, params, core):
    rs = core._rs_bharat_rank_signal(prices_m, params)
    avail = [c for c in params.risky_tickers if c in rs.columns]
    if not avail:
        return pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    rank = rs[avail].rank(axis=1, ascending=False)
    in_top = (rank <= params.top_n).astype(float)
    # Confidence floor — drop entries with bearish RS unless floor > 0
    conf = core._rs_bharat_score(prices_m, params).reindex(columns=avail).fillna(0.0)
    floor = getattr(params, "rs_bharat_floor", 0.0)
    in_top = in_top * (conf > floor).astype(float)
    out = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for col in avail:
        out[col] = in_top[col]
    return out
