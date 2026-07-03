"""
stop/platform_default.py — Delegates to the platform's well-tested
_apply_stops_single_pass, which supports stop_type ∈ {Hard %, Trailing %,
ATR, Trailing ATR} plus profit targets and cooldown re-entry blocking.

Honours every existing stop-related Params field (stop_type, hard_stop_pct,
trail_pct, use_profit_target, profit_target_pct, profit_r_mult, stop_cooldown).
"""

META = {
    "name":        "platform_default",
    "kind":        "stop",
    "version":     "v1",
    "description": "Hard / Trailing / ATR / Trailing ATR + profit target + cooldown — "
                   "the platform's canonical stop module.",
    "author":      "platform",
    "uses_params": ["stop_type", "hard_stop_pct", "trail_pct",
                    "use_profit_target", "profit_target_pct", "profit_r_mult",
                    "stop_cooldown"],
}


def stop_apply(weights, prices_m, params, core):
    return core._apply_stops_single_pass(weights, prices_m, params)
