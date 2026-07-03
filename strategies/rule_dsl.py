"""
strategies/rule_dsl.py — No-code Rule Builder strategy plugin.

Reads `params.rule_json` and compiles it into per-ticker entry/exit masks.

Rule JSON shape:
{
  "entry": {
    "logic": "and",                     # how to combine conditions: and|or
    "conditions": [
      {
        "left":  {"indicator": "ema",      "params": {"length": 3}},
        "op":    "greater_than",          # see indicators.OPS
        "right": {"indicator": "bb_upper", "params": {"length": 50, "std": 1.0}}
      },
      ...
    ]
  },
  "exit": { ... same shape ... }
}

Each condition is evaluated per-ticker. Conditions inside `conditions` are
reduced by `logic`. Empty rule = always-true entry / never exit.

Sizing: equal-weight across tickers passing entry mask (subject to top_n).
Vol target + safe leg honoured as in composed.py.
"""
import json
import numpy as np
import pandas as pd

import indicators as _ind

META = {
    "name":        "rule_dsl",
    "version":     "v1",
    "description": "No-code Rule Builder. Reads rule_json from Params; "
                   "compiles indicator-based entry/exit conditions into a signal.",
    "author":      "platform",
    "uses_params": [
        "risky_tickers", "safe_tickers", "rule_json",
        "top_n", "max_single_w", "max_pos_cap",
        "use_vol_target", "vol_target", "max_leverage",
        "max_gross_exp", "periods_per_year",
    ],
}


def _eval_side(price_series: pd.Series, side_spec: dict,
               benchmark: pd.Series | None = None) -> pd.Series:
    """Evaluate one side ('entry' or 'exit') into a per-bar 0/1 Series.

    `benchmark` is forwarded to relative indicators (e.g. 'rs_bharat'); plain
    indicators ignore it.
    """
    if not isinstance(side_spec, dict):
        return pd.Series(0.0, index=price_series.index)
    conds = side_spec.get("conditions") or []
    if not conds:
        return pd.Series(0.0, index=price_series.index)
    logic = (side_spec.get("logic") or "and").lower()
    masks = []
    for c in conds:
        try:
            L = _ind.compute(
                price_series,
                c["left"]["indicator"],
                c["left"].get("params") or {},
                benchmark=benchmark,
            )
            R = _ind.compute(
                price_series,
                c["right"]["indicator"],
                c["right"].get("params") or {},
                benchmark=benchmark,
            )
            m = _ind.compare(L, c.get("op", "greater_than"), R)
            masks.append(m.fillna(0.0))
        except Exception:
            # Malformed condition: contribute 0 (no effect under AND/OR fallback).
            masks.append(pd.Series(0.0, index=price_series.index))
    if not masks:
        return pd.Series(0.0, index=price_series.index)
    df = pd.concat(masks, axis=1).fillna(0.0)
    if logic == "or":
        combined = (df.sum(axis=1) > 0).astype(float)
    else:  # and
        combined = (df.sum(axis=1) >= len(masks)).astype(float)
    return combined


def _parse_rule(params) -> dict:
    raw = getattr(params, "rule_json", "") or ""
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception:
        return {}


def signal(prices_m, params, core):
    rule = _parse_rule(params)
    entry_spec = rule.get("entry") or {}
    exit_spec  = rule.get("exit")  or {}

    avail = [c for c in params.risky_tickers if c in prices_m.columns]
    if not avail:
        return pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)

    # Benchmark series for relative indicators (rs_bharat). Strategy-level
    # benchmark — same field the dual-momentum engine uses. None if absent.
    _bench_tk = getattr(params, "bench_ticker", "") or ""
    benchmark_series = (prices_m[_bench_tk].astype(float)
                        if _bench_tk in prices_m.columns else None)

    # Per-ticker entry / exit masks
    entry_masks: dict[str, pd.Series] = {}
    exit_masks:  dict[str, pd.Series] = {}
    for tk in avail:
        s = prices_m[tk].astype(float)
        entry_masks[tk] = _eval_side(s, entry_spec, benchmark_series).reindex(prices_m.index, fill_value=0.0)
        exit_masks[tk]  = _eval_side(s, exit_spec, benchmark_series).reindex(prices_m.index, fill_value=0.0)

    entry = pd.DataFrame(entry_masks)
    exit_ = pd.DataFrame(exit_masks)

    # Sizing: top-N equal weight (alphabetical tie-break)
    if params.top_n and params.top_n > 0:
        ranked = entry.rank(axis=1, ascending=False, method="first")
        in_top = (ranked <= params.top_n) & (entry > 0)
    else:
        in_top = entry > 0

    n_active = in_top.sum(axis=1).clip(lower=1)
    weights = pd.DataFrame(0.0, index=prices_m.index, columns=prices_m.columns)
    for col in avail:
        weights[col] = in_top[col].astype(float) / n_active

    # Apply exit mask: zero out positions where exit condition fires
    for col in avail:
        weights[col] = weights[col] * (1.0 - exit_[col].clip(0, 1).fillna(0.0))

    weights = weights.clip(upper=getattr(params, "max_single_w", 1.0))

    # Vol targeting (shared convention)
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

    # Safe leg
    safe_budget = (1.0 - weights[avail].sum(axis=1).clip(upper=1.0)).clip(lower=0.0)
    if params.safe_tickers and params.safe_tickers[0] in weights.columns:
        weights[params.safe_tickers[0]] += safe_budget

    return weights
