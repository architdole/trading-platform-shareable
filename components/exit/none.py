"""
exit/none.py — No explicit exit rule. Positions exit when the entry mask
falls (next rebalance) or when the stop component fires. Choose this when
the strategy is pure mean-reversion-of-entry: hold until entry condition flips.
"""
import pandas as pd

META = {
    "name":        "none",
    "kind":        "exit",
    "version":     "v1",
    "description": "No explicit exit signal. Relies on entry-mask flip + stop component.",
    "author":      "platform",
    "uses_params": [],
}


def exit_mask(prices_m, params, core):
    return pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
