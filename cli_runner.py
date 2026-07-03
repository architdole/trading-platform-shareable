"""
cli_runner.py — Standalone CLI for HF Dual Momentum Pro v9.

Runs backtests and paper-trading ticks without the Streamlit UI.

Usage:
    # Single backtest, print metrics
    python cli_runner.py backtest

    # Backtest with custom tickers and date range
    python cli_runner.py backtest --tickers SPY.US,QQQ.US,EEM.US --start 2015-01-01

    # One paper-trading tick (signal → paper orders)
    python cli_runner.py tick

    # Continuous paper-trading loop (Ctrl-C to stop)
    python cli_runner.py loop --interval 3600

    # Show trade journal from DB
    python cli_runner.py journal

    # Show backtest history from DB
    python cli_runner.py history
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
import types
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

from live_broker import PaperBroker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Headless import of the platform core (no Streamlit)
# ---------------------------------------------------------------------------
class _HeadlessST:
    """Minimal no-op stand-in for the `streamlit` module.

    The platform is a single-file Streamlit script whose entire UI executes at
    import time. `_load_core` truncates that UI body so only pure engine
    definitions are exec'd; a few top-level st.* calls (set_page_config / title /
    markdown) still sit above the cut. This stub absorbs them — every attribute
    is itself and every call returns itself — so they no-op. It is deliberately
    NOT a full Streamlit emulation; it only has to survive that handful of calls.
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


# Everything ABOVE this banner in the platform source is pure engine (Params,
# indicators, metrics, load_prices, run_scenario, paper-trade helpers);
# everything BELOW is top-level Streamlit UI that cannot run headless.
_UI_BOUNDARY_MARKER = "# SESSION STATE"


def _load_core(src_path: Optional[str] = None) -> types.ModuleType:
    """Load the pure-Python core from hf_dual_momentum_pro_v8.py, bypassing Streamlit.

    The previous loader mangled `st` token-by-token across the whole file, which
    silently corrupted control flow (`if k not in st.session_state` → `…not in
    None`) and indentation (the cache-decorator strip), then swallowed the
    resulting error in a bare `except` — leaving a module with NONE of the core
    functions (0/16) that surfaced later as baffling AttributeErrors.

    Instead: slice the source at the SESSION STATE banner (keeping only the
    engine half) and exec it with a no-op `st` stub, loudly.
    """
    if src_path is None:
        here = os.path.dirname(os.path.abspath(__file__))
        src_path = os.path.join(here, "hf_dual_momentum_pro_v8.py")

    with open(src_path) as f:
        src = f.read()

    # 1. Truncate the UI body — keep only the pure-definition half of the file.
    cut = src.find(_UI_BOUNDARY_MARKER)
    if cut == -1:
        raise RuntimeError(
            f"cli_runner: UI boundary {_UI_BOUNDARY_MARKER!r} not found — "
            "the platform layout changed; re-point the truncation marker."
        )
    src = src[:cut]

    # 2. Strip @st.cache_data / @st.cache_resource decorators. Indent-aware: it
    #    must consume the decorator's own leading whitespace, else a nested
    #    `    @st.cache_data` collapses onto the next `    def` and breaks it.
    src = re.sub(r"^[ \t]*@st\.cache_(?:data|resource)\b[^\n]*\n", "", src,
                 flags=re.MULTILINE)

    # 3. Swap the streamlit import for the no-op stub; the few surviving
    #    top-level st.* calls (set_page_config/title/markdown) become harmless.
    src = re.sub(r"^import\s+streamlit\s+as\s+st\b.*$",
                 "st = _HeadlessST()", src, flags=re.MULTILINE)

    mod = types.ModuleType("hf_core")
    mod.__dict__["_HeadlessST"] = _HeadlessST
    # run_scenario resolves the engine module via `sys.modules[__name__]` (to
    # pass `core` to the signal fn); register under the exec'd module name so
    # that lookup succeeds.
    sys.modules["hf_core"] = mod
    code = compile(src, src_path, "exec")
    exec(code, mod.__dict__)
    missing = [n for n in ("Params", "run_scenario", "load_prices")
               if not hasattr(mod, n)]
    if missing:
        raise RuntimeError(f"headless core load incomplete: missing {missing}")
    return mod


_CORE: Optional[types.ModuleType] = None


def core() -> types.ModuleType:
    global _CORE
    if _CORE is None:
        _CORE = _load_core()
    return _CORE


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load_prices(tickers: list[str], start: str, eodhd_key: str = "") -> pd.DataFrame:
    """Load prices via EODHD → yfinance fallback, with DuckDB cache."""
    c = core()
    conn = duckdb.connect(c.DB_PATH)
    c._init_db(conn)
    conn.close()
    # Re-use the platform loader directly
    return c.load_prices.__wrapped__(tickers, start, eodhd_key) if hasattr(c.load_prices, "__wrapped__") \
           else _load_prices_direct(tickers, start, eodhd_key)


def _load_prices_direct(tickers: list[str], start: str, eodhd_key: str = "") -> pd.DataFrame:
    """Bypass the @st.cache_data wrapper for headless use."""
    c = core()
    conn = duckdb.connect(c.DB_PATH)
    c._init_db(conn)
    today = pd.Timestamp.now().normalize()
    series = []

    for tk in tickers:
        try:
            cached = conn.execute(
                "SELECT date, adj_close FROM price_cache WHERE ticker=? ORDER BY date", (tk,)
            ).fetchdf()
        except Exception:
            cached = pd.DataFrame()

        cache_is_fresh = False
        if not cached.empty:
            latest = pd.to_datetime(cached["date"]).max()
            cache_is_fresh = (today - latest).days <= 7

        if cache_is_fresh:
            s = cached.set_index("date")["adj_close"].rename(tk)
            s.index = pd.to_datetime(s.index)
            series.append(s)
            log.debug("Cache hit: %s", tk)
            continue

        log.info("Fetching %s …", tk)
        raw = c._eodhd(tk, eodhd_key, start) if eodhd_key else c._yf(tk, start)
        if raw.empty:
            if not cached.empty:
                s = cached.set_index("date")["adj_close"].rename(tk)
                s.index = pd.to_datetime(s.index)
                series.append(s)
            continue

        ins = raw.reset_index()
        ins.columns = ["date", "adj_close"]
        ins["ticker"] = tk
        ins["date"] = ins["date"].dt.date
        try:
            conn.execute(
                "INSERT OR REPLACE INTO price_cache(ticker, date, adj_close) "
                "SELECT ticker, date::DATE, adj_close FROM ins"
            )
        except Exception as e:
            log.warning("DB write %s: %s", tk, e)
        series.append(raw)

    conn.close()
    return pd.concat(series, axis=1).sort_index() if series else pd.DataFrame()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_backtest(args: argparse.Namespace) -> None:
    c = core()
    tickers  = [t.strip().upper() for t in args.tickers.split(",")]
    safe     = [t.strip().upper() for t in args.safe.split(",")]
    all_tks  = list(dict.fromkeys(tickers + safe + [args.bench]))

    log.info("Loading prices for %s tickers from %s …", len(all_tks), args.start)
    prices_raw = _load_prices_direct(all_tks, args.start, args.eodhd_key or "")
    if prices_raw.empty:
        log.error("No price data returned. Check tickers / API key.")
        sys.exit(1)

    freq = "ME" if args.freq == "monthly" else "QE"
    ppy  = 12 if args.freq == "monthly" else 4
    prices_m = prices_raw.resample(freq).last().ffill()
    log.info("Loaded %d periods", len(prices_m))

    p = c.Params(
        risky_tickers=tickers,
        safe_tickers=safe,
        bench_ticker=args.bench,
        start_date=args.start,
        freq=freq,
        periods_per_year=ppy,
        initial_capital=float(args.capital),
        lb_windows=[int(x) for x in args.lb.split(",")],
        top_n=args.topn,
        tc_pct=args.tc / 100,
        use_vol_target=True,
        vol_target=args.vol_target / 100,
        use_regime=True,
        use_crash=True,
    )

    errs, warns = c.validate_params(p, n_history=len(prices_m))
    for w in warns:
        log.warning(w)
    if errs:
        for e in errs:
            log.error(e)
        sys.exit(1)

    log.info("Running backtest …")
    result = c.run_scenario(p, prices_m)

    met  = result["metrics"]
    fmt  = c._fmt(met)
    log.info("─" * 50)
    log.info("BACKTEST RESULTS")
    log.info("─" * 50)
    for k, v in fmt.items():
        log.info("  %-18s %s", k, v)

    flags = c.realism_audit(met, c.compute_trade_stats(result["equity"], p))
    if flags:
        log.warning("⚠️  Realism audit flags:")
        for f in flags:
            log.warning("   %s", f)
    else:
        log.info("✅ Realism audit: metrics within institutional norms.")

    if args.output:
        result["equity"].to_csv(args.output)
        log.info("Equity curve saved → %s", args.output)


def cmd_tick(args: argparse.Namespace) -> None:
    """One signal → paper orders tick."""
    c = core()

    tickers = [t.strip().upper() for t in args.tickers.split(",")]
    safe    = [t.strip().upper() for t in args.safe.split(",")]
    all_tks = list(dict.fromkeys(tickers + safe + [args.bench]))

    log.info("Tick: loading prices for %s", all_tks)
    prices_raw = _load_prices_direct(all_tks, args.start, args.eodhd_key or "")
    if prices_raw.empty:
        log.error("No data.")
        return

    freq = "ME" if args.freq == "monthly" else "QE"
    ppy  = 12 if args.freq == "monthly" else 4
    prices_m = prices_raw.resample(freq).last().ffill()

    p = c.Params(
        risky_tickers=tickers, safe_tickers=safe, bench_ticker=args.bench,
        start_date=args.start, freq=freq, periods_per_year=ppy,
        initial_capital=float(args.capital),
        lb_windows=[int(x) for x in args.lb.split(",")],
        top_n=args.topn, tc_pct=args.tc / 100,
    )

    mom  = c._mom_score(prices_m, p)
    hold = c._build_weights(prices_m, mom, p)
    hold = c._apply_stops_single_pass(hold, prices_m, p)

    latest_weights = hold.iloc[-1]
    log.info("─" * 40)
    log.info("TARGET WEIGHTS (as of %s)", hold.index[-1].date())
    log.info("─" * 40)

    broker = PaperBroker(
        initial_cash=float(args.capital),
        tc_pct=args.tc / 100,
        slippage_pct=args.slippage / 100,
    )
    broker.load_state()

    for tk, w in latest_weights[latest_weights > 0.001].items():
        last_px = float(prices_m[tk].iloc[-1]) if tk in prices_m.columns else None
        if last_px:
            target_value = w * broker.equity(prices_m.iloc[-1].to_dict())
            qty = target_value / last_px
            broker.target_position(tk, qty, last_px)
            log.info("  %-20s  weight=%6.2f%%  qty=%.3f  px=%.2f", tk, w * 100, qty, last_px)

    for tk in [t for t in broker.positions if t not in latest_weights.index or latest_weights[t] < 0.001]:
        last_px = float(prices_m[tk].iloc[-1]) if tk in prices_m.columns else None
        if last_px:
            broker.target_position(tk, 0, last_px)
            log.info("  %-20s  EXIT", tk)

    broker.save_state()
    last_prices = {}
    for tk in broker.positions:
        if tk in prices_m.columns:
            v = prices_m[tk].iloc[-1]
            if np.isfinite(v):
                last_prices[tk] = float(v)
    log.info("Cash: $%.2f | Equity: $%.2f", broker.cash, broker.equity(last_prices))


def cmd_loop(args: argparse.Namespace) -> None:
    log.info("Starting paper-trading loop (interval=%ds). Ctrl-C to stop.", args.interval)
    while True:
        try:
            cmd_tick(args)
        except Exception:
            log.exception("Tick error")
        log.info("Sleeping %d seconds …", args.interval)
        time.sleep(args.interval)


def cmd_journal(args: argparse.Namespace) -> None:
    c = core()
    conn = duckdb.connect(c.DB_PATH)
    c._init_db(conn)
    trades = c.load_trades(conn, args.run_id or None)
    if trades.empty:
        log.info("No trades in DB.")
    else:
        print(trades.to_string(index=False))
    conn.close()


def cmd_history(args: argparse.Namespace) -> None:
    c = core()
    conn = duckdb.connect(c.DB_PATH)
    c._init_db(conn)
    hist = c.load_backtest_history(conn)
    if hist.empty:
        log.info("No backtest history in DB.")
    else:
        print(hist.to_string(index=False))
    conn.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tickers",    default="SPY.US,QQQ.US,EEM.US,VEU.US,GLD.US")
    p.add_argument("--safe",       default="BIL.US,AGG.US")
    p.add_argument("--bench",      default="SPY.US")
    p.add_argument("--start",      default="2010-01-01")
    p.add_argument("--freq",       default="monthly", choices=["monthly","quarterly"])
    p.add_argument("--topn",       type=int,   default=1)
    p.add_argument("--lb",         default="3,6,9,12")
    p.add_argument("--capital",    type=float, default=1_000_000)
    p.add_argument("--tc",         type=float, default=0.1, help="Transaction cost %%")
    p.add_argument("--slippage",   type=float, default=0.05, help="Slippage per side %%")
    p.add_argument("--vol-target", type=float, default=15.0, dest="vol_target", help="Vol target %%")
    p.add_argument("--eodhd-key",  default="", dest="eodhd_key")


def main() -> int:
    parser = argparse.ArgumentParser(description="HF Dual Momentum v9 — CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    bt = sub.add_parser("backtest", help="Run a full backtest")
    _add_common(bt)
    bt.add_argument("--output", default="", help="Save equity curve to CSV path")

    tk = sub.add_parser("tick", help="One live/paper tick")
    _add_common(tk)

    lp = sub.add_parser("loop", help="Continuous paper-trading loop")
    _add_common(lp)
    lp.add_argument("--interval", type=int, default=3600, help="Seconds between ticks")

    jn = sub.add_parser("journal", help="Show trade journal")
    jn.add_argument("--run-id", default="", dest="run_id")

    sub.add_parser("history", help="Show backtest history")

    args = parser.parse_args()
    {
        "backtest": cmd_backtest,
        "tick":     cmd_tick,
        "loop":     cmd_loop,
        "journal":  cmd_journal,
        "history":  cmd_history,
    }[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
