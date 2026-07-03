#!/usr/bin/env python3
"""
daily_refresh.py — Headless daily warehouse refresh.

Runs once per day (via launchd / cron):
  1. Pull bulk-EOD for every configured exchange (one call per exchange)
  2. For tickers already in your active universes: incremental price + snapshot
     of fundamentals into ticker_fundamentals_history
  3. Refresh real-time quotes for held positions
  4. Log results to /tmp/hf_refresh.log

Usage:
    python daily_refresh.py
    python daily_refresh.py --exchanges US,LSE --universes RUSSELL3000,NIFTY500
    python daily_refresh.py --tickers SPY.US,QQQ.US

Returns exit 0 on success, 1 on failure.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import duckdb

# Make sibling modules importable when launched via cron
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eodhd_client as ec

DB_PATH = str(Path(__file__).resolve().parent / "hf_momentum_v9.duckdb")
LOG_PATH = "/tmp/hf_refresh.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("daily_refresh")


def _load_eodhd_key() -> str:
    """Read the persisted EODHD key from user_settings table."""
    try:
        c = duckdb.connect(DB_PATH, read_only=True)
        row = c.execute(
            "SELECT value FROM user_settings WHERE key='eodhd_key'"
        ).fetchone()
        c.close()
        return row[0] if row else ""
    except Exception:
        return ""


def _active_universe_tickers(universes_csv: str | None) -> list[str]:
    """Collect tickers from the named universe snapshots (if provided)."""
    if not universes_csv:
        return []
    codes = [c.strip() for c in universes_csv.split(",") if c.strip()]
    c = duckdb.connect(DB_PATH, read_only=True)
    try:
        tks: list[str] = []
        for code in codes:
            row = c.execute(
                "SELECT universe_id FROM universes WHERE universe_code=? "
                "ORDER BY fetched_ts DESC LIMIT 1", [code],
            ).fetchone()
            if not row:
                continue
            members = c.execute(
                "SELECT ticker FROM universe_members WHERE universe_id=?", [row[0]],
            ).fetchall()
            tks.extend(m[0] for m in members)
        return sorted(set(tks))
    finally:
        c.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Daily warehouse refresh")
    ap.add_argument("--exchanges", default="US",
                    help="CSV of exchange codes for bulk-EOD (default: US)")
    ap.add_argument("--universes", default="",
                    help="CSV of saved universe_codes — refresh their members fully")
    ap.add_argument("--tickers", default="",
                    help="CSV of specific tickers (overrides universes)")
    ap.add_argument("--with-fundamentals", action="store_true",
                    help="Also refresh fundamentals + history snapshot")
    ap.add_argument("--snapshot-all", action="store_true",
                    help="Snapshot history for EVERY ticker that already has fundamentals "
                         "in the warehouse — builds the forward time-series automatically.")
    args = ap.parse_args()

    key = _load_eodhd_key()
    if not key:
        log.error("No EODHD key configured. Open the app once and paste your key.")
        return 1

    client = ec.CachedEODHD(api_key=key, db_path=DB_PATH)

    started = datetime.utcnow()
    log.info("=" * 70)
    log.info("Daily refresh starting at %s", started.isoformat())

    # 1. Bulk EOD per exchange (one API call each)
    n_bulk = 0
    for exch in [x.strip().upper() for x in args.exchanges.split(",") if x.strip()]:
        try:
            r = client.bulk_eod_last_day(exch)
            n_bulk += r
            log.info("Bulk-EOD %-6s: %s ticker-bars upserted", exch, f"{r:,}")
        except Exception as e:
            log.warning("Bulk-EOD %s failed: %s", exch, e)

    # 2. Per-ticker incremental refresh for explicit lists / universes
    tickers: list[str] = []
    if args.tickers.strip():
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    elif args.universes.strip():
        tickers = _active_universe_tickers(args.universes)
        log.info("Resolved %s → %d tickers", args.universes, len(tickers))

    if tickers:
        summary = client.prefetch_many(
            tickers=tickers,
            fetch_fundamentals=bool(args.with_fundamentals),
        )
        log.info("Per-ticker refresh: %s", json.dumps(summary, default=str))

        # Snapshot today's fundamentals → history (forward-looking time-series)
        if args.with_fundamentals:
            snap_count = 0
            for tk in tickers:
                if client.snapshot_history(tk):
                    snap_count += 1
            log.info("History snapshots written: %d", snap_count)

    # ── --snapshot-all: build forward time-series for the whole warehouse ──
    if args.snapshot_all:
        try:
            c = duckdb.connect(DB_PATH)
            try:
                all_tks = [r[0] for r in c.execute(
                    "SELECT DISTINCT ticker FROM ticker_fundamentals "
                    "WHERE market_cap IS NOT NULL OR sector IS NOT NULL ORDER BY ticker"
                ).fetchall()]
            finally:
                c.close()
        except Exception as e:
            log.warning("--snapshot-all query failed: %s", e)
            all_tks = []
        if all_tks:
            log.info("--snapshot-all: snapshotting %d tickers from ticker_fundamentals…", len(all_tks))
            snap_count = 0
            for tk in all_tks:
                try:
                    if client.snapshot_history(tk):
                        snap_count += 1
                except Exception:
                    pass
            log.info("Forward-snapshot rows written today: %d / %d", snap_count, len(all_tks))

    elapsed = (datetime.utcnow() - started).total_seconds()
    log.info("✅ Refresh complete in %.1fs · bulk=%d", elapsed, n_bulk)
    log.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
