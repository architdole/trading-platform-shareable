"""reentry/immediate.py — Allow immediate re-entry on the bar after a stop."""

META = {
    "name":        "immediate",
    "kind":        "reentry",
    "version":     "v1",
    "description": "Allow re-entry the next bar after a stop (cooldown = 0).",
    "author":      "user",
    "uses_params": [],
}


def reentry_cooldown(prices_m, params, core):
    return 0
