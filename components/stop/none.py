"""stop/none.py — No stops. Return weights unchanged."""

META = {
    "name":        "none",
    "kind":        "stop",
    "version":     "v1",
    "description": "No stop loss.",
    "author":      "platform",
    "uses_params": [],
}


def stop_apply(weights, prices_m, params, core):
    return weights
