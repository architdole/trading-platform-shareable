"""
strategies/example_signal.py — Minimal example strategy plugin.

Demonstrates the plugin API. Replace the body of `signal()` with your own
signal generation logic.

This example implements a trivial equal-weight buy-and-hold of the risky
tickers passed in via Params — useful as a smoke test only. It does NOT read
any signal-tuning parameter (no lookback, no lookback windows, no RSI, etc.);
your real implementation should read from `params` as needed.

Signature contract:
    signal(prices_m, params, core) -> pd.DataFrame
      prices_m : monthly-resampled panel of adjusted-close prices
                 (index=dates, columns=tickers)
      params   : Params dataclass instance
      core     : host module — exposes shared helpers you may need
                 (e.g. `core._build_weights`, `core._ta`).
      returns  : target weights DataFrame aligned to prices_m
                 (columns=tickers, values in [0, 1], each row should sum ≤ 1
                 for a long-only fully-invested equal-weight strategy)
"""
from __future__ import annotations
import pandas as pd

META = {
    "name":        "example_signal",
    "version":     "v1",
    "description": (
        "Equal-weight buy-and-hold of Params.risky_tickers. Placeholder plugin "
        "shipped with the stripped repo — replace signal() with your own logic."
    ),
    "author":      "example",
    "uses_params": ["risky_tickers"],
}


def signal(prices_m, params, core):
    """Return equal-weight buy-and-hold target weights."""
    tks = [t for t in params.risky_tickers if t in prices_m.columns]
    if not tks:
        return pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)

    n = len(tks)
    w = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for tk in tks:
        # Simple presence-of-price mask; go to 1/n on the first bar where
        # a price is available for the ticker, stay there after.
        first_valid = prices_m[tk].first_valid_index()
        if first_valid is None:
            continue
        w.loc[w.index >= first_valid, tk] = 1.0 / n

    return w
