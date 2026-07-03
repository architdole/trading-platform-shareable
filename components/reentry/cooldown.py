"""
reentry/cooldown.py — Block re-entry for N bars after a stop fires. The actual
gating happens inside the stop component (via Params.stop_cooldown); this
component reads stop_cooldown and is the metadata anchor for the recipe.
"""

META = {
    "name":        "cooldown",
    "kind":        "reentry",
    "version":     "v1",
    "description": "Block re-entry for stop_cooldown bars after a stop fires.",
    "author":      "platform",
    "uses_params": ["stop_cooldown"],
}


def reentry_cooldown(prices_m, params, core):
    """Return the configured cooldown in bars."""
    return int(getattr(params, "stop_cooldown", 1))
