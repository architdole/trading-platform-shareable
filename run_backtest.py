#!/usr/bin/env python3
"""
run_backtest.py — Focused CLI for India/US momentum backtests.

Bypasses the Streamlit UI. Reads a YAML config, runs one backtest or a param sweep.

Examples:
    # Single backtest
    python3 run_backtest.py configs/india_us_bharat_momentum.yaml

    # Parameter sweep (grid search)
    python3 run_backtest.py configs/india_us_bharat_momentum.yaml \\
        --vary top_n=2,3,4 \\
        --vary rs_bharat_sma=30,50,70 \\
        --vary ta_weight=0.4,0.6,0.8

    # Sweep EMA/RSI knobs
    python3 run_backtest.py configs/india_us_bharat_momentum.yaml \\
        --vary ema_fast=10,21,34 --vary rsi_low=35,40,45
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent


def _fetch_india_tickers(min_bars: int = 60) -> list[str]:
    """All .NSE tickers in the app DuckDB cache with enough history."""
    from data_layer import open_db
    conn = open_db(read_only=True)
    try:
        df = conn.execute(
            """
            SELECT ticker
            FROM price_cache
            WHERE ticker LIKE '%.NSE'
            GROUP BY ticker
            HAVING COUNT(*) >= ?
            ORDER BY ticker
            """,
            [min_bars],
        ).fetchdf()
        return df["ticker"].tolist()
    finally:
        conn.close()


def _bulk_load_prices(tickers: list[str], start: str) -> "pd.DataFrame":
    """One-shot cache read for large universes (avoids 1,600+ per-ticker queries)."""
    import pandas as pd
    from data_layer import open_db

    conn = open_db(read_only=True)
    try:
        df = conn.execute(
            """
            SELECT ticker, date, adj_close
            FROM price_cache
            WHERE ticker IN (SELECT UNNEST(?::VARCHAR[]))
              AND date >= ?::DATE
            ORDER BY date
            """,
            [tickers, start],
        ).fetchdf()
    finally:
        conn.close()
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot(index="date", columns="ticker", values="adj_close")
    wide.index = pd.to_datetime(wide.index)
    return wide.sort_index().ffill()


def _python() -> str:
    """Prefer the same Python that runs Streamlit (3.12 with deps)."""
    for candidate in (
        "/opt/homebrew/Cellar/python@3.12/3.12.13_2/Frameworks/Python.framework/"
        "Versions/3.12/Resources/Python.app/Contents/MacOS/Python",
        sys.executable,
    ):
        if Path(candidate).exists():
            return candidate
    return sys.executable


def main() -> int:
    ap = argparse.ArgumentParser(description="Run momentum backtest or param sweep")
    ap.add_argument("config", help="YAML config path or ID under configs/")
    ap.add_argument("--vary", action="append", default=[], help="param=v1,v2,v3 (repeat)")
    ap.add_argument("--out", default="backtest_results.csv", help="CSV output for sweeps")
    ap.add_argument(
        "--india-all",
        action="store_true",
        help="Load every .NSE ticker from DuckDB cache into risky_tickers",
    )
    args = ap.parse_args()

    py = _python()
    sweep = _ROOT / "sweep.py"

    if args.vary:
        cmd = [py, str(sweep), args.config]
        for v in args.vary:
            cmd.extend(["--vary", v])
        cmd.extend(["--out", args.out])
        log.info("Running param sweep: %s", " ".join(cmd))
        return subprocess.call(cmd, cwd=str(_ROOT))

    # Single run: delegate to sweep with a dummy axis (no-op grid of 1)
    import config_manager as cm
    from sweep import _load_core_headless, _METRIC_COLUMNS

    base = cm.load_config(args.config)
    core = _load_core_headless()
    Params = core.Params
    run_scenario = core.run_scenario
    load_prices = core.load_prices

    params = dict(base["params"])
    if args.india_all:
        risky = _fetch_india_tickers()
        params["risky_tickers"] = risky
        params["bench_ticker"] = params.get("bench_ticker", "NSEI.INDX")
        params["bench_ticker_india"] = params.get("bench_ticker_india", "NSEI.INDX")
        params["use_regional_bench"] = True
        log.info("Loaded %d India (.NSE) tickers from app cache", len(risky))
    else:
        risky = params.get("risky_tickers", [])
    safe = params.get("safe_tickers", [])
    benches = [params.get("bench_ticker", "SPY.US"), params.get("bench_ticker_india", "NSEI.INDX")]
    all_tks = list({*risky, *safe, *benches})
    start = params.get("start_date", "2010-01-01")
    freq = params.get("freq", "ME")

    log.info("Loading %d tickers from cache (read-only, Streamlit-safe)…", len(all_tks))
    if args.india_all and len(risky) > 100:
        prices_raw = _bulk_load_prices(all_tks, str(start))
    else:
        prices_raw = load_prices(all_tks, str(start), "")
    if prices_raw.empty:
        log.error("No price data — check tickers in config and DuckDB cache.")
        return 1

    missing = [t for t in all_tks if t not in prices_raw.columns]
    if missing:
        log.warning("Missing from cache: %s", ", ".join(missing))

    prices_m = prices_raw.resample(freq).last().ffill()
    p = cm.params_to_dataclass(params, Params)

    log.info(
        "Backtest: %s | %d risky | selection=%s | Bharat RS=%s | EMA=%s RSI=%s | top_n=%s",
        base.get("id"),
        len(risky),
        params.get("selection_mode"),
        params.get("use_rs_bharat"),
        params.get("use_ema"),
        params.get("use_rsi"),
        params.get("top_n"),
    )

    res = run_scenario(p, prices_m)
    m = res.get("metrics", {})
    print("\n" + "=" * 60)
    print(f"  BACKTEST: {base.get('id')}")
    print("=" * 60)
    for label, key in [
        ("CAGR", "CAGR"), ("Sharpe", "Sharpe"), ("Max Drawdown", "MaxDD"),
        ("Calmar", "Calmar"), ("Ann Vol", "AnnVol"), ("Sortino", "Sortino"),
        ("Trades", "Trades"),
    ]:
        val = m.get(key, "—")
        if isinstance(val, float) and key in ("CAGR", "MaxDD", "AnnVol"):
            print(f"  {label:16s} {val * 100:8.2f}%")
        elif isinstance(val, float):
            print(f"  {label:16s} {val:8.3f}")
        else:
            print(f"  {label:16s} {val}")
    print("=" * 60)

    row = {out: float(m.get(key, 0.0)) for out, key in _METRIC_COLUMNS.items()}
    row["n_trades"] = int(m.get("Trades", 0))
    row["params"] = json.dumps(params, default=str)
    out_path = Path(args.out)
    if out_path.suffix == ".csv":
        import pandas as pd
        pd.DataFrame([row]).to_csv(out_path, index=False)
        log.info("Wrote %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())