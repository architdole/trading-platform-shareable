"""stop/trailing_pct_only.py — Trailing % stop only."""
from dataclasses import replace

META = {
    "name":        "trailing_pct_only",
    "kind":        "stop",
    "version":     "v1",
    "description": "Trailing % stop only. Forces stop_type='Trailing % Stop' before delegating.",
    "author":      "user",
    "uses_params": ["trail_pct", "stop_cooldown"],
}


def stop_apply(weights, prices_m, params, core):
    try:
        p2 = replace(params, stop_type="Trailing % Stop", use_profit_target=False)
    except Exception:
        p2 = params
    return core._apply_stops_single_pass(weights, prices_m, p2)
