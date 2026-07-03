"""
strategies/composed.py — Recipe-driven composed strategy.

Resolves params.recipe (a dict of component IDs by kind) at run time and runs
the components in sequence to produce target weights. Stops are applied by the
recipe's stop component, REPLACING the platform's _apply_stops_single_pass for
this strategy (the host detects type='composed' and skips the default stops
post-process).

Pipeline:
   1. entry component        → entry_mask (per-bar, per-ticker 0/1)
   2. apply top_n cap         → equal-weight base
   3. exit component          → zero out where exit_mask = 1
   4. pyramid component       → multiply weights
   5. vol-target + gross cap  → shared sizing logic
   6. safe-leg sweep          → residual to T-bill
   7. (host) stop component   → applied in run_scenario as post-process
"""
import numpy as np
import pandas as pd
from dataclasses import replace

META = {
    "name":        "composed",
    "version":     "v1",
    "description": "Recipe-driven strategy. Mix and match entry/exit/pyramid/stop/reentry components.",
    "author":      "platform",
    "uses_params": [
        "risky_tickers", "safe_tickers", "bench_ticker",
        "top_n", "max_single_w", "max_pos_cap",
        "use_vol_target", "vol_target", "max_leverage",
        "max_gross_exp", "periods_per_year",
        "use_bond_alt",
        "recipe_json",   # the (entry, exit, pyramid, stop, reentry) recipe
    ],
}


def _resolve_recipe(params):
    """Read params.recipe (dict). Falls back to component_loader.default_recipe()
    for missing keys AND for keys whose value is empty/None — so a recipe like
    {"entry": ""} doesn't propagate as a KeyError downstream."""
    import component_loader as cl
    import json as _json
    recipe = getattr(params, "recipe", None)
    if recipe is None and getattr(params, "recipe_json", ""):
        try:
            recipe = _json.loads(params.recipe_json)
        except Exception:
            recipe = None
    if not isinstance(recipe, dict):
        recipe = {}
    defaults = cl.default_recipe()
    for k, v in defaults.items():
        if not recipe.get(k):   # missing key OR empty/None value
            recipe[k] = v
    return recipe


def _load_or_default(kind: str, name: str):
    """Resolve a component by name, falling back to the kind's default on miss.
    Tolerates malformed recipes (typos, removed components, empty names)."""
    import component_loader as cl
    try:
        return cl.load(kind, name)
    except KeyError:
        defaults = cl.default_recipe()
        return cl.load(kind, defaults[kind])


def signal(prices_m, params, core):
    recipe = _resolve_recipe(params)

    # If reentry component differs from cooldown, override stop_cooldown for stops.
    try:
        reentry_fn = _load_or_default("reentry", recipe.get("reentry", "cooldown"))
        cooldown_bars = int(reentry_fn(prices_m, params, core))
        params = replace(params, stop_cooldown=cooldown_bars)
    except Exception:
        pass  # keep existing stop_cooldown

    # 1. ENTRY mask
    entry_fn = _load_or_default("entry", recipe.get("entry", "dual_momentum_rank"))
    entry = entry_fn(prices_m, params, core)
    avail = [c for c in params.risky_tickers if c in entry.columns]
    if not avail:
        return pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)

    # 2. Top-N cap on entry candidates → equal weight
    sub = entry[avail]
    if params.top_n and params.top_n > 0:
        ranked = sub.rank(axis=1, ascending=False, method="first")
        in_top = (ranked <= params.top_n) & (sub > 0)
    else:
        in_top = sub > 0
    n_active = in_top.sum(axis=1).clip(lower=1)
    weights = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for col in avail:
        weights[col] = in_top[col].astype(float) / n_active
    weights = weights.clip(upper=getattr(params, "max_single_w", 1.0))

    # 3. EXIT mask
    exit_fn = _load_or_default("exit", recipe.get("exit", "none"))
    em = exit_fn(prices_m, params, core)
    for col in avail:
        if col in em.columns:
            weights[col] = weights[col] * (1.0 - em[col].clip(0, 1).fillna(0.0))

    # 4. PYRAMID factor (multiplier ≥1)
    pyr_fn = _load_or_default("pyramid", recipe.get("pyramid", "none"))
    pf = pyr_fn(prices_m, params, core, weights)
    for col in avail:
        if col in pf.columns:
            weights[col] = weights[col] * pf[col].fillna(1.0)
    weights = weights.clip(upper=getattr(params, "max_single_w", 1.0))

    # 5. Vol targeting + gross-exposure cap (shared convention)
    if getattr(params, "use_vol_target", False):
        returns = prices_m.pct_change()
        vol_window = params.periods_per_year
        ann_vol = (
            returns[avail].rolling(vol_window, min_periods=3).std()
            * np.sqrt(params.periods_per_year)
        )
        max_pos = getattr(params, "max_pos_cap", 0.5)
        for col in avail:
            if col in ann_vol.columns:
                lev = (params.vol_target / ann_vol[col].clip(lower=0.01)).clip(
                    upper=params.max_leverage
                )
                weights[col] = (weights[col] * lev).clip(upper=max_pos)
        total = weights.sum(axis=1).clip(lower=1e-9)
        over = total > params.max_gross_exp
        weights.loc[over] = weights.loc[over].div(total[over], axis=0)

    # 6. Safe leg
    safe_budget = (1.0 - weights[avail].sum(axis=1).clip(upper=1.0)).clip(lower=0.0)
    if params.safe_tickers and params.safe_tickers[0] in weights.columns:
        weights[params.safe_tickers[0]] += safe_budget

    return weights
