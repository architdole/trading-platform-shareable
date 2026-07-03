#!/usr/bin/env python3
"""
sweep.py — Parameter sweep harness for strategy configs.

Usage:
    # Sweep top_n across [1, 3, 5, 10]
    python sweep.py configs/bb_breakout_v3.yaml --vary top_n=1,3,5,10

    # Sweep two parameters (grid: 4 × 3 = 12 backtests)
    python sweep.py configs/bb_breakout_v3.yaml \\
        --vary top_n=1,3,5,10 \\
        --vary vol_target=0.10,0.15,0.20

    # Sweep with custom output dir
    python sweep.py configs/foo.yaml --vary top_n=1,5,10 --out sweep_results.csv

Results table:
    config_id, child_id, params_json, cagr, sharpe, max_dd, calmar, vol, n_trades

Each child run is also persisted in DuckDB (via the existing save_backtest path)
so you can compare in the Trade Journal UI.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

import config_manager as cm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


class _HeadlessST:
    """Minimal no-op stand-in for the `streamlit` module.

    The platform is a single-file Streamlit script: the entire UI executes at
    import time. We truncate that UI body (see `_load_core_headless`) so only
    pure engine definitions are exec'd, but a few top-level `st.*` calls
    (set_page_config / title / markdown) still sit above the cut. This stub
    absorbs them — every attribute is itself and every call returns itself —
    so they become harmless no-ops. It is deliberately NOT a full Streamlit
    emulation; it only has to survive that handful of calls.
    """

    def __call__(self, *a, **k):
        return self

    def __getattr__(self, _):
        return self

    def __getitem__(self, _):
        return self

    def __setitem__(self, *a):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# Anchor the truncation: everything ABOVE this banner in the platform source is
# pure engine (Params, indicators, metrics, load_prices, run_scenario);
# everything BELOW is top-level Streamlit UI that cannot run headless.
_UI_BOUNDARY_MARKER = "# SESSION STATE"

# Friendly CSV column -> run_scenario metric key. run_scenario emits CAPITALISED
# keys (CAGR/Sharpe/MaxDD/Calmar/AnnVol/Sortino); the sweep table exposes
# lower_snake columns. Reading the metrics with lower-case keys (as the original
# code did) silently produced an all-zero results table — keep this mapping the
# single source of truth.
_METRIC_COLUMNS = {
    "cagr":    "CAGR",
    "sharpe":  "Sharpe",
    "max_dd":  "MaxDD",
    "calmar":  "Calmar",
    "vol_ann": "AnnVol",
    "sortino": "Sortino",
}


def _load_core_headless():
    """Load the platform's run_scenario + Params + load_prices headlessly.

    Strategy: rather than token-mangling `st` across ~5,000 lines of UI (which
    silently corrupted control flow — e.g. `if k not in st.session_state` became
    `if k not in None`), we slice the source at the SESSION STATE banner and exec
    only the engine half, with a no-op `st` stub for the few top-level calls that
    remain above the cut.
    """
    import re
    import sys
    import types
    src_path = Path(__file__).resolve().parent / "hf_dual_momentum_pro_v8.py"
    src = src_path.read_text()

    # 1. Truncate the UI body. Keep only the pure-definition half of the file.
    cut = src.find(_UI_BOUNDARY_MARKER)
    if cut == -1:
        raise RuntimeError(
            f"headless loader: UI boundary {_UI_BOUNDARY_MARKER!r} not found — "
            "the platform layout changed; re-point the truncation marker."
        )
    src = src[:cut]

    # 2. Strip @st.cache_data / @st.cache_resource decorators. Must consume the
    #    decorator's own leading indentation, else a nested `    @st.cache_data`
    #    collapses onto the following `    def foo():` and corrupts its block.
    src = re.sub(r"^[ \t]*@st\.cache_(?:data|resource)\b[^\n]*\n", "", src,
                 flags=re.MULTILINE)

    # 3. Replace `import streamlit as st` with the no-op stub. The handful of
    #    surviving top-level st.* calls (set_page_config/title/markdown) become
    #    harmless. No `from streamlit import …` lines exist in the kept half.
    src = re.sub(r"^import\s+streamlit\s+as\s+st\b.*$",
                 "st = _HeadlessST()", src, flags=re.MULTILINE)

    mod = types.ModuleType("hf_core")
    mod.__dict__["_HeadlessST"] = _HeadlessST
    sys.modules["hf_core"] = mod
    # Compile/exec loudly. The previous silent `except Exception: pass` hid an
    # IndentationError from the decorator strip and left `mod` without Params/
    # run_scenario — surfacing later as a baffling AttributeError at call time.
    code = compile(src, str(src_path), "exec")
    exec(code, mod.__dict__)
    missing = [n for n in ("Params", "run_scenario", "load_prices")
               if not hasattr(mod, n)]
    if missing:
        raise RuntimeError(f"headless core load incomplete: missing {missing}")
    return mod


def _parse_vary(vary_strs: list[str]) -> dict[str, list]:
    """Parse --vary arguments: 'param=v1,v2,v3' → {'param': [v1, v2, v3]}"""
    out = {}
    for v in vary_strs:
        if "=" not in v:
            raise ValueError(f"Bad --vary syntax: {v!r} (expected key=v1,v2,...)")
        key, vals = v.split("=", 1)
        parsed = []
        for x in vals.split(","):
            x = x.strip()
            # Try int → float → str
            for caster in (int, float, str):
                try:
                    parsed.append(caster(x))
                    break
                except ValueError:
                    continue
        out[key.strip()] = parsed
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Strategy parameter sweep")
    ap.add_argument("config", help="Path or ID of base YAML config")
    ap.add_argument(
        "--vary", action="append", default=[],
        help="param=v1,v2,v3 — repeat for multiple axes (forms a grid)",
    )
    ap.add_argument("--out", default="sweep_results.csv", help="Output CSV path")
    ap.add_argument("--persist-children", action="store_true",
                    help="Also write each child config to configs/sweeps/ as YAML")
    args = ap.parse_args()

    if not args.vary:
        ap.error("Need at least one --vary axis")

    base = cm.load_config(args.config)
    vary = _parse_vary(args.vary)
    children = cm.expand_sweep(base, vary)
    log.info("Sweep: base=%s — %d child configs across %s",
             base.get("id"), len(children), list(vary.keys()))

    core = _load_core_headless()
    Params = getattr(core, "Params")
    run_scenario = getattr(core, "run_scenario")
    load_prices = getattr(core, "load_prices")

    # Need prices once. Pull from cache (no API key needed if cached).
    risky = base["params"].get("risky_tickers", [])
    safe  = base["params"].get("safe_tickers", [])
    bench = base["params"].get("bench_ticker", "SPY.US")
    bench_in = base["params"].get("bench_ticker_india", "NSEI.INDX")
    all_tks = list({*risky, *safe, bench, bench_in})
    start = base["params"].get("start_date", "1995-01-01")
    log.info("Loading prices for %d tickers from cache (or EODHD/yfinance)…",
             len(all_tks))
    prices_raw = load_prices(all_tks, str(start), "")
    if prices_raw.empty:
        log.error("No price data loaded — abort.")
        return 1
    freq = base["params"].get("freq", "ME")
    prices_m = prices_raw.resample(freq).last().ffill()

    rows = []
    for i, child in enumerate(children, 1):
        p = cm.params_to_dataclass(child["params"], Params)
        try:
            res = run_scenario(p, prices_m)
            m = res.get("metrics", {})
            row = {
                "child_id":  child["id"],
                "parent_id": child.get("parent_id"),
                "strategy":  child.get("strategy"),
                **{out: float(m.get(key, 0.0)) for out, key in _METRIC_COLUMNS.items()},
                "n_trades":  int(m.get("Trades", 0)),
                "params":    json.dumps(child["params"], default=str),
            }
            rows.append(row)
            log.info("[%d/%d] %s  →  Sharpe %.2f  MaxDD %.2f%%  CAGR %.2f%%",
                     i, len(children), child["id"],
                     row["sharpe"], row["max_dd"] * 100.0, row["cagr"] * 100.0)
            if args.persist_children:
                cm.save_config(
                    child["id"], child["strategy"], child["params"],
                    notes=f"sweep child of {child.get('parent_id')}",
                    sweeps=True, parent_id=child.get("parent_id"),
                )
        except Exception as e:
            log.exception("[%d/%d] %s FAILED: %s", i, len(children), child["id"], e)

    df = pd.DataFrame(rows)
    if "sharpe" in df.columns:                       # empty if every child failed
        df = df.sort_values("sharpe", ascending=False)
    df.to_csv(args.out, index=False)
    log.info("Wrote %d results → %s", len(df), args.out)
    if len(df) and "sharpe" in df.columns:
        log.info("Top 5 by Sharpe:")
        log.info("\n%s", df.head(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
