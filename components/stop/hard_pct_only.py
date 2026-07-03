"""
stop/hard_pct_only.py — Single-style hard percent stop (no trailing, no ATR).
Force-overrides Params.stop_type='Hard % Stop' so the platform's stops
module applies only hard stops regardless of sidebar settings.
"""
from dataclasses import replace

META = {
    "name":        "hard_pct_only",
    "kind":        "stop",
    "version":     "v1",
    "description": "Hard % stop only. Forces stop_type='Hard % Stop' before delegating.",
    "author":      "user",
    "uses_params": ["hard_stop_pct", "stop_cooldown"],
}


def stop_apply(weights, prices_m, params, core):
    try:
        p2 = replace(params, stop_type="Hard % Stop", use_profit_target=False)
    except Exception:
        p2 = params
    return core._apply_stops_single_pass(weights, prices_m, p2)
