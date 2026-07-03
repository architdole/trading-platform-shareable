"""
data_layer.py — Institutional-grade data access abstraction.

THE PROBLEM IT SOLVES
─────────────────────
DuckDB allows only ONE write connection per file at a time, and all
connections within a process must share the same config. The previous
code opened ad-hoc connections all over the place, leading to:
  - Lock conflicts between Streamlit + daily_refresh
  - "Can't open with different config" errors
  - Stale Python module caches not picking up file changes

THE PATTERN
───────────
A single shared connection per Streamlit session, cached via
`st.cache_resource`. All DB access goes through `get_conn()` or the
convenience helpers `query()` and `execute()`. Reads and writes use the
same connection, so locking is impossible within a session.

MIGRATION TO POSTGRES
─────────────────────
When you outgrow DuckDB, the only file that needs changing is this one.
Replace `duckdb.connect(...)` with `psycopg.connect(...)` and update the
query helpers to use proper parameterized SQL. Every caller stays the
same — they don't know which backend is underneath.

USAGE
─────
    from data_layer import query, execute, get_conn

    # Read
    df = query("SELECT * FROM price_cache WHERE ticker=?", ["SPY.US"])

    # Write
    execute("INSERT INTO universes VALUES (?, ?, ?)", [uid, code, n])

    # Manual transaction
    with get_conn() as conn:
        conn.execute("BEGIN")
        conn.execute("INSERT ...")
        conn.execute("UPDATE ...")
        conn.execute("COMMIT")
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

import duckdb
import pandas as pd

log = logging.getLogger(__name__)

DB_PATH = str(Path(__file__).resolve().parent / "hf_momentum_v9.duckdb")

# Thread-safe singleton connection (one per process)
_lock = threading.RLock()
_conn: Optional[duckdb.DuckDBPyConnection] = None


def _snapshot_db_path() -> str:
    """Copy the on-disk DB (+ WAL) to a temp file for lock-free reads."""
    fd, snap = tempfile.mkstemp(suffix=".duckdb", prefix="hf_momentum_snap_")
    os.close(fd)
    shutil.copy2(DB_PATH, snap)
    wal = DB_PATH + ".wal"
    if os.path.exists(wal):
        shutil.copy2(wal, snap + ".wal")
    return snap


def open_db(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """
    Open DuckDB, snapshotting to a temp copy when the live file is write-locked
    (e.g. Streamlit holds the singleton). CLI backtests can run in parallel.
    """
    if not read_only:
        return duckdb.connect(DB_PATH)
    try:
        return duckdb.connect(DB_PATH, read_only=True)
    except Exception:
        snap = _snapshot_db_path()
        return duckdb.connect(snap, read_only=True)


def _new_connection() -> duckdb.DuckDBPyConnection:
    """Create a fresh read-write connection. Used only by `get_conn`."""
    conn = duckdb.connect(DB_PATH)
    # Tune for analytics workload: memory limits + thread count.
    # These match what a moderate-sized institutional setup would use.
    try:
        conn.execute("PRAGMA threads=4")
        conn.execute("PRAGMA memory_limit='4GB'")
    except Exception:
        pass
    return conn


def get_conn() -> duckdb.DuckDBPyConnection:
    """
    Return the singleton DuckDB connection for this process.

    Inside Streamlit, this is wrapped by st.cache_resource so the same
    connection is reused across reruns within a session. Outside Streamlit
    (CLI scripts, tests), it falls back to a process-level singleton.

    Thread-safe via RLock — re-entrant so the same thread can nest calls.
    """
    # Try Streamlit's resource cache first (so the connection survives reruns)
    try:
        import streamlit as st
        if hasattr(st, "cache_resource"):
            return _get_conn_streamlit()
    except Exception:
        pass

    # Fallback: module-level singleton (CLI / tests / daily_refresh)
    global _conn
    with _lock:
        if _conn is None:
            _conn = _new_connection()
        return _conn


# Streamlit's cache_resource decorator can't be used at module load time without
# Streamlit, so we wrap it conditionally.
try:
    import streamlit as st
    if hasattr(st, "cache_resource"):
        @st.cache_resource(show_spinner=False)
        def _get_conn_streamlit() -> duckdb.DuckDBPyConnection:
            return _new_connection()
except Exception:
    def _get_conn_streamlit() -> duckdb.DuckDBPyConnection:
        return _new_connection()


def query(sql: str, params: Optional[list] = None) -> pd.DataFrame:
    """Read query → DataFrame. Single shared connection."""
    with _lock:
        return get_conn().execute(sql, params or []).fetchdf()


def execute(sql: str, params: Optional[list] = None) -> None:
    """Write query (INSERT/UPDATE/DELETE/CREATE). Single shared connection."""
    with _lock:
        get_conn().execute(sql, params or [])


def executemany(sql: str, rows: list) -> None:
    """Bulk write — fast path for many rows."""
    with _lock:
        get_conn().executemany(sql, rows)


def reset_connection() -> None:
    """
    Force-close the singleton connection. Use this when:
      * A schema migration just happened and you want a fresh handle
      * The connection is in a bad state
      * Tests want a clean fixture
    """
    global _conn
    with _lock:
        try:
            if _conn is not None:
                _conn.close()
        except Exception:
            pass
        _conn = None
    # Also clear Streamlit's cache_resource if available
    try:
        import streamlit as st
        if hasattr(st, "cache_resource") and hasattr(_get_conn_streamlit, "clear"):
            _get_conn_streamlit.clear()
    except Exception:
        pass


def reload_module(name: str) -> bool:
    """
    Hot-reload a Python module by name. Use in dev to pick up code changes
    without restarting the whole app. NEVER ship this enabled in production —
    in prod, modules are immutable artifacts of the container build.

    Returns True if the module was reloaded, False otherwise.
    """
    import importlib
    if name not in sys.modules:
        return False
    try:
        importlib.reload(sys.modules[name])
        log.info("Hot-reloaded module: %s", name)
        return True
    except Exception as e:
        log.exception("Failed to reload %s: %s", name, e)
        return False


def reload_all_project_modules() -> dict[str, bool]:
    """Hot-reload every project module (best-effort)."""
    project_modules = [
        "data_layer",
        "data_warehouse",
        "market_analysis",
        "eodhd_client",
        "universe_provider",
        "indicators",
        "config_manager",
        "strategy_loader",
        "component_loader",
    ]
    results = {}
    for m in project_modules:
        results[m] = reload_module(m)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Health check — call from a debug page or healthz endpoint
# ─────────────────────────────────────────────────────────────────────────────

def health() -> dict[str, Any]:
    """Return diagnostic info about the data layer state."""
    out: dict[str, Any] = {"db_path": DB_PATH}
    try:
        n_tickers = query("SELECT COUNT(DISTINCT ticker) AS n FROM price_cache")["n"].iloc[0]
        n_rows = query("SELECT COUNT(*) AS n FROM price_cache")["n"].iloc[0]
        out["n_tickers"] = int(n_tickers)
        out["n_price_rows"] = int(n_rows)
        out["status"] = "ok"
    except Exception as e:
        out["status"] = "error"
        out["error"] = str(e)
    # File size on disk
    try:
        out["db_size_mb"] = round(Path(DB_PATH).stat().st_size / 1024 / 1024, 2)
    except Exception:
        pass
    return out
