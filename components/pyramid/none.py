"""pyramid/none.py — No pyramiding. Returns multiplier = 1.0 everywhere."""
import pandas as pd

META = {
    "name":        "none",
    "kind":        "pyramid",
    "version":     "v1",
    "description": "No pyramiding.",
    "author":      "platform",
    "uses_params": [],
}


def pyramid_factor(prices_m, params, core, weights):
    return pd.DataFrame(1.0, index=weights.index, columns=weights.columns)
