"""
paper_trader.py — Full paper trading orchestrator.

Architecture
============
                ┌──────────────────────────────────────────────┐
                │               PaperTrader                    │
                │                                              │
  prices ──►  _run_signals()  ──►  _compute_targets()          │
                │                       │                      │
                │                 target_weights               │
                │                       │                      │
                │               PaperBroker.target_position()  │
                │                       │                      │
                │               _record_snapshot()  ──► DuckDB │
                └──────────────────────────────────────────────┘

DuckDB tables (in hf_momentum_v9.duckdb)
  pt_snapshots  — one row per tick: full portfolio state (cash, positions, equity)
  pt_orders     — every paper fill with entry/exit tracking and realised P&L
  pt_equity     — lightweight equity timeseries (ts + value) for curve plotting

Usage
=====
  # Standalone runner
  python paper_trader.py run                        # one tick
  python paper_trader.py run --loop --interval 3600 # continuous loop
  python paper_trader.py status                     # print portfolio
  python paper_trader.py history                    # print order log
  python paper_trader.py reset                      # wipe state (!)

  # As Streamlit tab — called from hf_dual_momentum_pro_v8.py:
  from paper_trader import render_paper_trading_tab
  with tab_paper:
      render_paper_trading_tab(BASE, prices_m, eodhd_key)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import duckdb
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Shared DB path — same file as the main platform
DB_PATH = os.environ.get("HF_DB_PATH", "hf_momentum_v9.duckdb")

# ─────────────────────────────────────────────────────────────────────────────
# DB schema
# ─────────────────────────────────────────────────────────────────────────────

def _init_pt_tables(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pt_snapshots (
            snap_id     TEXT PRIMARY KEY,
            ts          TIMESTAMP,
            strategy_id TEXT,
            cash        DOUBLE,
            equity      DOUBLE,
            n_positions INTEGER,
            positions_json TEXT,
            weights_json   TEXT,
            prices_json    TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pt_orders (
            order_id      TEXT PRIMARY KEY,
            snap_id       TEXT,
            strategy_id   TEXT,
            ts            TIMESTAMP,
            ticker        TEXT,
            side          TEXT,
            qty           DOUBLE,
            price         DOUBLE,
            notional      DOUBLE,
            -- round-trip tracking
            entry_snap_id TEXT,
            entry_price   DOUBLE,
            entry_ts      TIMESTAMP,
            realised_pnl  DOUBLE,
            realised_ret  DOUBLE,
            is_exit       BOOLEAN
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pt_equity (
            ts          TIMESTAMP,
            strategy_id TEXT,
            equity      DOUBLE,
            cash        DOUBLE,
            PRIMARY KEY (ts, strategy_id)
        )
    """)


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PTPosition:
    ticker:       str
    qty:          float
    avg_price:    float
    last_price:   float
    mkt_value:    float
    unrealised_pnl: float
    unrealised_ret: float
    weight:       float         # fraction of total equity
    entry_snap_id: str = ""
    entry_ts:     str = ""


@dataclass
class PTOrder:
    order_id:     str
    snap_id:      str
    strategy_id:  str
    ts:           datetime
    ticker:       str
    side:         str
    qty:          float
    price:        float
    notional:     float
    is_exit:      bool = False
    realised_pnl: float = 0.0
    realised_ret: float = 0.0
    entry_price:  float = 0.0
    entry_ts:     Optional[datetime] = None
    entry_snap_id: str = ""


@dataclass
class PortfolioState:
    ts:           datetime
    strategy_id:  str
    cash:         float
    equity:       float
    positions:    list[PTPosition] = field(default_factory=list)

    @property
    def n_positions(self) -> int:
        return len([p for p in self.positions if p.qty > 1e-6])

    @property
    def invested_pct(self) -> float:
        return (self.equity - self.cash) / self.equity if self.equity else 0.0

    @property
    def total_unrealised_pnl(self) -> float:
        return sum(p.unrealised_pnl for p in self.positions)


# ─────────────────────────────────────────────────────────────────────────────
# Core orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class PaperTrader:
    """
    Orchestrates the full paper trading loop:
      load prices → run signals → compute target weights →
      submit paper orders → record snapshot + equity point → persist to DB.

    All state is in DuckDB — the trader is stateless between ticks.
    """

    def __init__(
        self,
        strategy_id: str = "default",
        initial_cash: float = 1_000_000.0,
        db_path: str = DB_PATH,
        tc_pct: float = 0.001,
        slippage_pct: float = 0.0005,   # half-spread simulation
    ):
        self.strategy_id   = strategy_id
        self.initial_cash  = initial_cash
        self.db_path       = db_path
        self.tc_pct        = tc_pct
        self.slippage_pct  = slippage_pct

        # Lazy-load core to avoid Streamlit import at module level
        self._core = None

        # In-memory state (rebuilt from DB on each tick)
        self._cash: float = initial_cash
        self._positions: dict[str, PTPosition] = {}
        self._entry_snaps: dict[str, dict] = {}   # ticker → {snap_id, price, ts}

    # ── DB ──────────────────────────────────────────────────────────────────

    def _conn(self) -> duckdb.DuckDBPyConnection:
        conn = duckdb.connect(self.db_path)
        _init_pt_tables(conn)
        return conn

    def _load_state_from_db(self) -> None:
        """Restore cash, positions, and entry records from the latest DB snapshot."""
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT cash, positions_json, prices_json FROM pt_snapshots "
                "WHERE strategy_id=? ORDER BY ts DESC LIMIT 1",
                [self.strategy_id],
            ).fetchone()
            if row is None:
                self._cash = self.initial_cash
                self._positions = {}
                return
            cash, pos_json, px_json = row
            self._cash = float(cash)
            positions_raw = json.loads(pos_json or "{}")
            prices_raw    = json.loads(px_json  or "{}")
            self._positions = {}
            # Build positions first, then compute equity once outside the loop
            for tk, p in positions_raw.items():
                if not isinstance(p, dict) or "qty" not in p or "avg_price" not in p:
                    log.warning("Skipping malformed position entry for %s", tk)
                    continue
                qty = float(p["qty"])
                avg_px = float(p["avg_price"]) if p["avg_price"] else 0.0
                last_px = float(prices_raw.get(tk, avg_px))
                self._positions[tk] = PTPosition(
                    ticker=tk,
                    qty=qty,
                    avg_price=avg_px,
                    last_price=last_px,
                    mkt_value=qty * last_px,
                    unrealised_pnl=(last_px - avg_px) * qty,
                    unrealised_ret=(last_px / avg_px - 1) if avg_px else 0.0,
                    weight=0.0,  # filled in after equity is known
                    entry_snap_id=p.get("entry_snap_id", ""),
                    entry_ts=p.get("entry_ts", ""),
                )
            # Compute equity once and back-fill weights consistently
            eq = self._cash + sum(
                pos.mkt_value for pos in self._positions.values()
            )
            for pos in self._positions.values():
                pos.weight = pos.mkt_value / eq if eq else 0.0

            # Reload entry records — only for tickers actually held now,
            # picking the MOST RECENT entry per ticker.
            held = list(self._positions.keys())
            self._entry_snaps = {}
            if held:
                placeholders = ",".join(["?"] * len(held))
                entries = conn.execute(
                    f"SELECT ticker, entry_snap_id, entry_price, entry_ts, ts "
                    f"FROM pt_orders "
                    f"WHERE strategy_id=? AND is_exit=false "
                    f"AND ticker IN ({placeholders}) "
                    f"ORDER BY ts DESC",
                    [self.strategy_id] + held,
                ).fetchdf()
                for _, r in entries.iterrows():
                    if r["ticker"] not in self._entry_snaps:
                        self._entry_snaps[r["ticker"]] = {
                            "snap_id": r["entry_snap_id"],
                            "price":   float(r["entry_price"]),
                            "ts":      r["entry_ts"],
                        }
        except Exception as e:
            log.warning("Could not load state from DB: %s — starting fresh.", e)
            self._cash = self.initial_cash
            self._positions = {}
        finally:
            conn.close()

    # ── Signal generation ───────────────────────────────────────────────────

    def _get_core(self):
        if self._core is None:
            # Lazy import — avoids circular dep and Streamlit at module level
            try:
                import types, re
                here = os.path.dirname(os.path.abspath(__file__))
                src_path = os.path.join(here, "hf_dual_momentum_pro_v8.py")
                with open(src_path) as f:
                    src = f.read()
                src = re.sub(r"^import\s+streamlit\s+as\s+st\b.*$", "st=None", src, flags=re.MULTILINE)
                src = re.sub(r"^from\s+streamlit\b.*$", "", src, flags=re.MULTILINE)
                src = re.sub(r"@st\.cache_data[^\n]*\n", "", src)
                # Replace st.xxx(...) calls — handle nested parens with a repeat pass
                for _ in range(3):
                    src = re.sub(r"st\.\w+\([^()]*\)", "None", src)
                src = re.sub(r"\bst\.\w+\b", "None", src)
                src = re.sub(r"^st\.set_page_config[^\n]*$", "", src, flags=re.MULTILINE)
                src = re.sub(r"^st\.title[^\n]*$", "", src, flags=re.MULTILINE)
                src = re.sub(r"^st\.markdown[^\n]*$", "", src, flags=re.MULTILINE)
                src = re.sub(r"DARK\s*=\s*[^\n]*$", 'DARK="plotly_dark"', src, flags=re.MULTILINE)
                mod = types.ModuleType("hf_core")
                try:
                    exec(compile(src, src_path, "exec"), mod.__dict__)
                except Exception:
                    pass
                self._core = mod
            except Exception as e:
                log.error("Could not load core: %s", e)
                raise
        return self._core

    def _compute_target_weights(
        self,
        prices_m: pd.DataFrame,
        params,
    ) -> pd.Series:
        """
        Dispatch to the params.plugin_name strategy plugin → compute target weights.
        Falls back to dual_momentum if the named plugin isn't found. Stops are
        applied as a shared post-processing step regardless of plugin.
        """
        c = self._get_core()
        import strategy_loader as _sl
        plugin_name = getattr(params, "plugin_name", "dual_momentum")
        try:
            signal_fn = _sl.load_signal(plugin_name)
        except KeyError:
            signal_fn = _sl.load_signal("dual_momentum")
        wts = signal_fn(prices_m, params, c)
        wts = c._apply_stops_single_pass(wts, prices_m, params)
        return wts.iloc[-1]   # latest row = today's target

    # ── Fill simulation ─────────────────────────────────────────────────────

    def _fill_price(self, last_price: float, side: str) -> float:
        """Apply half-spread slippage to simulate realistic fills."""
        slip = self.slippage_pct * last_price
        return last_price + slip if side == "buy" else last_price - slip

    def _apply_tc(self, notional: float) -> float:
        return notional * self.tc_pct

    # ── Main tick ───────────────────────────────────────────────────────────

    def run_tick(
        self,
        prices_m: pd.DataFrame,
        params,
        dry_run: bool = False,
    ) -> PortfolioState:
        """
        Execute one paper trading tick:
          1. Restore state from DB
          2. Compute target weights from strategy
          3. Diff vs current positions → generate paper orders
          4. Record snapshot + equity point to DB
          5. Return PortfolioState

        dry_run=True computes targets and returns state without persisting anything.
        """
        self._load_state_from_db()

        target_weights = self._compute_target_weights(prices_m, params)
        # NaN-safe last_prices: drop NaN entries so downstream `.get(...)` falls
        # back to avg_price only for truly missing tickers (not stale-NaN ones).
        raw_last = prices_m.iloc[-1].to_dict()
        last_prices = {k: float(v) for k, v in raw_last.items()
                       if v is not None and pd.notna(v) and float(v) > 0}
        stale_held = [tk for tk in self._positions if tk not in last_prices]
        if stale_held:
            log.warning("Stale prices for held tickers: %s — using avg_price as proxy.",
                        stale_held)

        # Current equity for position sizing
        equity = self._cash + sum(
            pos.qty * last_prices.get(tk, pos.avg_price)
            for tk, pos in self._positions.items()
        )

        now      = datetime.now(timezone.utc)
        snap_id  = hashlib.md5(f"{self.strategy_id}|{now.isoformat()}".encode()).hexdigest()[:16]
        orders: list[PTOrder] = []

        # ── Generate orders: exits first, then entries ──────────────────
        # Exits first (frees cash for buys)
        for tk in list(self._positions.keys()):
            target_w  = float(target_weights.get(tk, 0.0))
            current   = self._positions[tk]
            # Skip held tickers with stale prices — we can't fairly mark or
            # exit them this tick. Wait for fresh data rather than dumping
            # at cost basis (which would silently realise no P&L).
            if tk not in last_prices:
                continue
            target_qty = (target_w * equity) / last_prices[tk]
            delta = target_qty - current.qty
            if delta < -1e-4:  # need to sell
                sell_qty  = min(abs(delta), current.qty)
                fill_px   = self._fill_price(last_prices.get(tk, current.avg_price), "sell")
                notional  = sell_qty * fill_px
                tc        = self._apply_tc(notional)

                entry_info = self._entry_snaps.get(tk, {})
                # P&L is realised against the actual cost basis (avg_price),
                # not the latest entry snap price — entry snap can lag if the
                # position was sized up across multiple ticks.
                cost_basis = current.avg_price
                ret        = (fill_px / cost_basis - 1) if cost_basis else 0.0
                pnl        = (fill_px - cost_basis) * sell_qty - tc

                o = PTOrder(
                    order_id=hashlib.md5(f"{snap_id}|{tk}|sell".encode()).hexdigest()[:16],
                    snap_id=snap_id, strategy_id=self.strategy_id,
                    ts=now, ticker=tk, side="sell", qty=sell_qty,
                    price=fill_px, notional=notional, is_exit=True,
                    realised_pnl=pnl, realised_ret=ret,
                    entry_price=cost_basis,
                    entry_ts=entry_info.get("ts"),
                    entry_snap_id=entry_info.get("snap_id", ""),
                )
                orders.append(o)
                if not dry_run:
                    self._cash  += notional - tc
                    new_qty = current.qty - sell_qty
                    if new_qty < 1e-6:
                        self._positions.pop(tk, None)
                        self._entry_snaps.pop(tk, None)
                    else:
                        self._positions[tk] = PTPosition(
                            ticker=tk, qty=new_qty, avg_price=current.avg_price,
                            last_price=fill_px,
                            mkt_value=new_qty * fill_px,
                            unrealised_pnl=(fill_px - current.avg_price) * new_qty,
                            unrealised_ret=(fill_px / current.avg_price - 1) if current.avg_price else 0.0,
                            weight=0.0,
                        )

        # Re-compute equity after exits
        equity = self._cash + sum(
            pos.qty * last_prices.get(tk, pos.avg_price)
            for tk, pos in self._positions.items()
        )

        # Entries / size-ups
        for tk, target_w in target_weights.items():
            if target_w < 0.001 or tk not in last_prices or last_prices[tk] <= 0:
                continue
            current     = self._positions.get(tk)
            current_qty = current.qty if current else 0.0
            target_qty  = (target_w * equity) / last_prices[tk]
            delta       = target_qty - current_qty
            if delta < 1e-4:
                continue

            fill_px  = self._fill_price(last_prices[tk], "buy")
            notional = delta * fill_px
            tc       = self._apply_tc(notional)

            if notional + tc > self._cash:
                # Scale down to available cash
                affordable  = max(0.0, self._cash / (fill_px * (1 + self.tc_pct)))
                if affordable < 1e-4:
                    continue
                delta    = affordable
                notional = delta * fill_px
                tc       = self._apply_tc(notional)

            o = PTOrder(
                order_id=hashlib.md5(f"{snap_id}|{tk}|buy".encode()).hexdigest()[:16],
                snap_id=snap_id, strategy_id=self.strategy_id,
                ts=now, ticker=tk, side="buy", qty=delta,
                price=fill_px, notional=notional, is_exit=False,
                entry_price=fill_px, entry_ts=now,
            )
            orders.append(o)
            if not dry_run:
                self._cash -= notional + tc
                new_qty   = current_qty + delta
                if new_qty < 1e-6:
                    self._positions.pop(tk, None)
                    self._entry_snaps.pop(tk, None)
                    continue
                avg_price = (
                    ((current.avg_price * current_qty) + notional) / new_qty
                    if current and current_qty > 0 else fill_px
                )
                self._positions[tk] = PTPosition(
                    ticker=tk, qty=new_qty, avg_price=avg_price,
                    last_price=fill_px,
                    mkt_value=new_qty * fill_px,
                    unrealised_pnl=(fill_px - avg_price) * new_qty,
                    unrealised_ret=0.0,
                    weight=target_w,
                    entry_snap_id=snap_id,
                    entry_ts=now.isoformat(),
                )
                self._entry_snaps[tk] = {
                    "snap_id": snap_id,
                    "price":   fill_px,
                    "ts":      now,
                }

        # ── Final portfolio state ────────────────────────────────────────
        equity = self._cash + sum(
            pos.qty * last_prices.get(tk, pos.avg_price)
            for tk, pos in self._positions.items()
        )

        positions_out: list[PTPosition] = []
        for tk, pos in self._positions.items():
            lp   = last_prices.get(tk, pos.avg_price)
            mv   = pos.qty * lp
            unr  = (lp - pos.avg_price) * pos.qty
            positions_out.append(PTPosition(
                ticker=tk, qty=pos.qty, avg_price=pos.avg_price,
                last_price=lp, mkt_value=mv, unrealised_pnl=unr,
                unrealised_ret=(lp / pos.avg_price - 1) if pos.avg_price else 0.0,
                weight=mv / equity if equity else 0.0,
                entry_snap_id=pos.entry_snap_id,
                entry_ts=pos.entry_ts,
            ))

        state = PortfolioState(
            ts=now, strategy_id=self.strategy_id,
            cash=self._cash, equity=equity,
            positions=positions_out,
        )

        if not dry_run:
            self._persist(snap_id, state, orders, last_prices)

        return state

    # ── Persistence ─────────────────────────────────────────────────────────

    def _persist(
        self,
        snap_id: str,
        state: PortfolioState,
        orders: list[PTOrder],
        prices: dict[str, float],
    ) -> None:
        conn = self._conn()
        try:
            pos_dict = {
                p.ticker: {
                    "qty":           p.qty,
                    "avg_price":     p.avg_price,
                    "entry_snap_id": p.entry_snap_id,
                    "entry_ts":      p.entry_ts,
                }
                for p in state.positions
            }
            wt_dict = {p.ticker: p.weight for p in state.positions}

            conn.execute("""
                INSERT OR REPLACE INTO pt_snapshots
                (snap_id, ts, strategy_id, cash, equity, n_positions,
                 positions_json, weights_json, prices_json)
                VALUES (?,?,?,?,?,?,?,?,?)
            """, [
                snap_id, state.ts, state.strategy_id, state.cash, state.equity,
                state.n_positions,
                json.dumps(pos_dict), json.dumps(wt_dict),
                json.dumps({k: float(v) for k, v in prices.items() if k in pos_dict}),
            ])

            conn.execute("""
                INSERT OR REPLACE INTO pt_equity (ts, strategy_id, equity, cash)
                VALUES (?,?,?,?)
            """, [state.ts, state.strategy_id, state.equity, state.cash])

            for o in orders:
                conn.execute("""
                    INSERT OR REPLACE INTO pt_orders
                    (order_id, snap_id, strategy_id, ts, ticker, side, qty, price,
                     notional, entry_snap_id, entry_price, entry_ts,
                     realised_pnl, realised_ret, is_exit)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, [
                    o.order_id, o.snap_id, o.strategy_id, o.ts, o.ticker,
                    o.side, o.qty, o.price, o.notional,
                    (snap_id if not o.is_exit else o.entry_snap_id),
                    o.entry_price, o.entry_ts,
                    o.realised_pnl, o.realised_ret, o.is_exit,
                ])

            log.info(
                "[%s] snap=%s equity=$%.2f cash=$%.2f positions=%d orders=%d",
                self.strategy_id, snap_id, state.equity, state.cash,
                state.n_positions, len(orders),
            )
        finally:
            conn.close()

    # ── Queries ─────────────────────────────────────────────────────────────

    def get_equity_curve(self) -> pd.Series:
        conn = self._conn()
        try:
            df = conn.execute(
                "SELECT ts, equity FROM pt_equity WHERE strategy_id=? ORDER BY ts",
                [self.strategy_id],
            ).fetchdf()
            if df.empty:
                return pd.Series(dtype=float, name="equity")
            df["ts"] = pd.to_datetime(df["ts"])
            return df.set_index("ts")["equity"].rename("equity")
        finally:
            conn.close()

    def get_order_history(self, limit: int = 500) -> pd.DataFrame:
        conn = self._conn()
        try:
            df = conn.execute(
                "SELECT * FROM pt_orders WHERE strategy_id=? ORDER BY ts DESC LIMIT ?",
                [self.strategy_id, limit],
            ).fetchdf()
            return df
        finally:
            conn.close()

    def get_snapshots(self, limit: int = 100) -> pd.DataFrame:
        conn = self._conn()
        try:
            df = conn.execute(
                "SELECT snap_id, ts, cash, equity, n_positions FROM pt_snapshots "
                "WHERE strategy_id=? ORDER BY ts DESC LIMIT ?",
                [self.strategy_id, limit],
            ).fetchdf()
            return df
        finally:
            conn.close()

    def get_performance_metrics(self) -> dict[str, Any]:
        """Compute live performance stats from the equity curve in DB."""
        eq = self.get_equity_curve()
        if len(eq) < 3:
            return {}

        ret = eq.pct_change().dropna()
        # Annualisation factor: estimate from timestamp spacing
        if len(ret) > 1:
            avg_gap_days = (eq.index[-1] - eq.index[0]).days / max(len(eq) - 1, 1)
            ann_factor = 365 / max(avg_gap_days, 1)
        else:
            ann_factor = 252

        cagr    = (eq.iloc[-1] / eq.iloc[0]) ** (ann_factor / max(len(eq), 1)) - 1
        std     = float(ret.std()) * np.sqrt(ann_factor)
        sharpe  = float(ret.mean()) / float(ret.std()) * np.sqrt(ann_factor) if ret.std() > 0 else 0.0
        neg     = ret[ret < 0]
        sortino = float(ret.mean()) / float(neg.std()) * np.sqrt(ann_factor) if len(neg) > 1 and neg.std() > 0 else 0.0
        maxdd   = float(((eq / eq.cummax()) - 1).min())
        calmar  = cagr / abs(maxdd) if maxdd != 0 else 0.0
        total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1)

        # Trade stats from order log
        orders = self.get_order_history()
        exits  = orders[orders["is_exit"] == True] if not orders.empty and "is_exit" in orders.columns else pd.DataFrame()
        n_exits    = len(exits)
        win_rate   = float((exits["realised_ret"] > 0).mean()) if n_exits > 0 else 0.0
        avg_win    = float(exits.loc[exits["realised_ret"] > 0, "realised_ret"].mean()) if (exits["realised_ret"] > 0).any() else 0.0
        avg_loss   = float(exits.loc[exits["realised_ret"] <= 0, "realised_ret"].mean()) if (exits["realised_ret"] <= 0).any() else 0.0
        total_pnl  = float(exits["realised_pnl"].sum()) if n_exits > 0 else 0.0

        return {
            "Total Return":    total_ret,
            "CAGR":            cagr,
            "Sharpe":          sharpe,
            "Sortino":         sortino,
            "Max Drawdown":    maxdd,
            "Calmar":          calmar,
            "Ann Vol":         std,
            "Trades (exits)":  n_exits,
            "Win Rate":        win_rate,
            "Avg Win":         avg_win,
            "Avg Loss":        avg_loss,
            "Total Realised P&L": total_pnl,
            "Equity":          float(eq.iloc[-1]),
            "Start Equity":    float(eq.iloc[0]),
            "Ticks Recorded":  len(eq),
        }

    def reset(self) -> None:
        """Wipe all paper trading state for this strategy_id. Irreversible."""
        conn = self._conn()
        conn.execute("DELETE FROM pt_snapshots WHERE strategy_id=?", [self.strategy_id])
        conn.execute("DELETE FROM pt_orders    WHERE strategy_id=?", [self.strategy_id])
        conn.execute("DELETE FROM pt_equity    WHERE strategy_id=?", [self.strategy_id])
        conn.close()
        self._cash = self.initial_cash
        self._positions = {}
        self._entry_snaps = {}
        log.warning("Paper trading state RESET for strategy_id=%s", self.strategy_id)


# ─────────────────────────────────────────────────────────────────────────────
# Streamlit tab renderer
# ─────────────────────────────────────────────────────────────────────────────

def render_paper_trading_tab(params, prices_m: pd.DataFrame, eodhd_key: str = "") -> None:
    """
    Render the 📄 Paper Trading tab.

    Strategy-registry model: the user picks a *saved* strategy snapshot from DuckDB.
    The chosen Params become immutable for this tab — no sliders that can silently
    fork the strategy mid-session. `params` (BASE sidebar) is used only as a
    fallback when no strategies are saved yet.

    Overrides are kept minimal and operational:
      - initial cash, transaction cost, slippage   (sizing model)
      - max gross exposure cap                      (risk override)
      - 🛑 PAUSE switch                              (kill switch)
    """
    import streamlit as st
    import plotly.graph_objects as go
    import duckdb as _dd

    DARK = "plotly_dark"
    DB_PATH = "hf_momentum_v9.duckdb"

    st.subheader("📄 Paper Trading Dashboard")
    st.caption(
        "Simulated fills at last price + slippage. All state persisted to DuckDB. "
        "**The strategy params are locked** — to change them, save a new strategy "
        "from the Backtest tab and pick it here."
    )

    # ── Strategy picker (loads immutable Params from DB) ────────────────────
    try:
        _pconn = _dd.connect(DB_PATH)
        strat_rows = _pconn.execute(
            "SELECT strategy_id, name, version, config_hash, notes, created_ts "
            "FROM strategies ORDER BY name ASC, version DESC"
        ).fetchdf()
        _pconn.close()
    except Exception:
        strat_rows = pd.DataFrame()

    st.markdown("### 🎯 Strategy")
    locked_params = None
    chosen_label  = "Sidebar (fallback)"

    if strat_rows.empty:
        st.warning(
            "No saved strategies yet. Using the live sidebar Params as a fallback. "
            "Go to the **Backtest tab** → run a backtest → **💾 Promote to Strategy** "
            "to save a versioned, locked snapshot."
        )
        locked_params = params
    else:
        # Build human-readable labels: "name vN — first 8 chars of hash"
        strat_rows["label"] = strat_rows.apply(
            lambda r: f"{r['name']} v{int(r['version'])}  ·  {str(r['config_hash'])[:8]}", axis=1
        )
        labels = ["Sidebar (fallback — unlocked)"] + strat_rows["label"].tolist()
        sel = st.selectbox(
            "Active strategy",
            labels,
            index=1 if len(labels) > 1 else 0,
            help="Picks an immutable Params snapshot. The sidebar fallback is "
                 "available for ad-hoc tests but is NOT recommended for live runs.",
        )
        if sel == labels[0]:
            locked_params = params
            chosen_label  = "Sidebar (UNLOCKED — drift risk)"
            st.warning("⚠️ Sidebar mode — sidebar Params can change mid-session. Not recommended.")
        else:
            _row = strat_rows.iloc[labels.index(sel) - 1]
            try:
                _lconn = _dd.connect(DB_PATH)
                _r = _lconn.execute(
                    "SELECT params_json, notes FROM strategies WHERE strategy_id=?",
                    [_row["strategy_id"]],
                ).fetchone()
                _lconn.close()
                if _r:
                    import json as _json_pt
                    d = _json_pt.loads(_r[0])
                    # Use the same dict_to_p loader from the core module to
                    # rebuild a Params object filtered to valid fields.
                    core = PaperTrader(strategy_id="__noop__")._get_core()
                    locked_params = core.dict_to_p(d) if hasattr(core, "dict_to_p") else params
                    chosen_label  = sel
                    with st.expander(f"📋 Locked Params · {chosen_label}", expanded=False):
                        if _row.get("notes"):
                            st.caption(f"📝 {_row['notes']}")
                        st.json(d, expanded=False)
                else:
                    locked_params = params
            except Exception as _e:
                st.error(f"Failed to load strategy: {_e}")
                locked_params = params

    # ── Operational overrides (do NOT mutate the strategy) ──────────────────
    st.markdown("### ⚙️ Operational Overrides")
    st.caption("These do not modify the locked strategy. They affect this session's sizing/risk only.")
    col_l, col_r, col_k = st.columns([2, 2, 1])
    with col_l:
        strategy_id  = st.text_input(
            "Run ID (state namespace)",
            value=chosen_label.split("  ·")[0].replace(" ", "_") if "Sidebar" not in chosen_label else "default",
            help="Separates portfolios — different IDs have independent cash/positions.",
        )
        initial_cash = st.number_input(
            "Initial Paper Cash ($)", value=1_000_000, step=50_000, min_value=10_000
        )
    with col_r:
        tc_pct       = st.slider("Transaction Cost %", 0.0, 0.5, 0.1, step=0.05) / 100
        slippage_pct = st.slider("Slippage %", 0.0, 0.2, 0.05, step=0.01) / 100
        max_gross_override = st.slider(
            "Max Gross Exposure % (override)", 0, 200, 100, step=5,
            help="Soft cap applied AFTER target weights are computed. 100 = full deploy.",
        ) / 100
    with col_k:
        st.write("")
        st.write("")
        paused = st.toggle("🛑 PAUSE", value=False,
                           help="When on: skip all order generation this tick (kill switch).")

    trader = PaperTrader(
        strategy_id=strategy_id,
        initial_cash=float(initial_cash),
        tc_pct=tc_pct,
        slippage_pct=slippage_pct,
    )

    # ── Action buttons ───────────────────────────────────────────────────────
    b1, b2, b3 = st.columns(3)
    run_tick  = b1.button(
        "▶️ Run Tick (paper fill)", type="primary", use_container_width=True,
        disabled=paused,
    )
    dry_run   = b2.button("👁️ Preview Targets (no fill)", use_container_width=True)
    do_reset  = b3.button("🗑️ Reset State", use_container_width=True, type="secondary")

    if paused:
        st.error("🛑 PAUSED — order generation disabled. Toggle off to resume.")

    if do_reset:
        trader.reset()
        st.warning(f"Paper trading state reset for run_id='{strategy_id}'.")

    state = None
    if run_tick or dry_run:
        if prices_m.empty:
            st.error("No price data loaded.")
        else:
            # Apply gross-exposure override transparently by temporarily editing
            # a copy of locked_params — we never touch the original DB record.
            from dataclasses import replace as _dc_replace
            try:
                effective_params = _dc_replace(locked_params, max_gross_exp=float(max_gross_override))
            except Exception:
                effective_params = locked_params
            with st.spinner("Computing signals…"):
                state = trader.run_tick(prices_m, effective_params, dry_run=dry_run)
            if dry_run:
                st.info("Preview only — no fills recorded.")

    # ── Portfolio summary ────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 📊 Current Portfolio")

    # Load latest state from DB (or use freshly computed state)
    if state is None:
        trader._load_state_from_db()
        prices_now = prices_m.iloc[-1].to_dict()
        equity = trader._cash + sum(
            p.qty * prices_now.get(tk, p.avg_price)
            for tk, p in trader._positions.items()
        )
        positions_list = []
        for tk, pos in trader._positions.items():
            lp  = prices_now.get(tk, pos.avg_price)
            mv  = pos.qty * lp
            unr = (lp - pos.avg_price) * pos.qty
            positions_list.append(PTPosition(
                ticker=tk, qty=pos.qty, avg_price=pos.avg_price, last_price=lp,
                mkt_value=mv, unrealised_pnl=unr,
                unrealised_ret=(lp / pos.avg_price - 1) if pos.avg_price else 0.0,
                weight=mv / equity if equity else 0.0,
            ))
        state = PortfolioState(
            ts=datetime.now(timezone.utc),
            strategy_id=strategy_id,
            cash=trader._cash,
            equity=equity,
            positions=positions_list,
        )

    # Headline metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Equity",     f"${state.equity:,.0f}")
    m2.metric("Cash",       f"${state.cash:,.0f}")
    m3.metric("Invested",   f"{state.invested_pct:.1%}")
    m4.metric("Positions",  state.n_positions)
    m5.metric("Unrealised", f"${state.total_unrealised_pnl:,.0f}")

    # Positions table
    if state.positions:
        pos_df = pd.DataFrame([
            {
                "Ticker":        p.ticker,
                "Qty":           f"{p.qty:.4f}",
                "Avg Price":     f"${p.avg_price:.2f}",
                "Last Price":    f"${p.last_price:.2f}",
                "Mkt Value":     f"${p.mkt_value:,.0f}",
                "Unrealised P&L": f"${p.unrealised_pnl:,.0f}",
                "Ret":           f"{p.unrealised_ret:.2%}",
                "Weight":        f"{p.weight:.1%}",
            }
            for p in state.positions
        ])
        st.dataframe(pos_df, use_container_width=True)

        # Weight bar chart
        weights = {p.ticker: p.weight for p in state.positions if p.qty > 1e-6}
        if weights:
            fig_w = go.Figure(go.Bar(
                x=list(weights.keys()),
                y=[v * 100 for v in weights.values()],
                marker_color="#00c9a7",
            ))
            fig_w.update_layout(template=DARK, height=220,
                                title="Position Weights %", yaxis_title="%")
            st.plotly_chart(fig_w, use_container_width=True)
    else:
        st.info("No open positions. Run a tick to generate signals and paper fills.")

    # ── Equity curve ─────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 📈 Paper Equity Curve")
    eq_curve = trader.get_equity_curve()
    if len(eq_curve) >= 2:
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(
            x=eq_curve.index, y=eq_curve.values,
            mode="lines+markers", line=dict(color="#00c9a7", width=2),
            marker=dict(size=4), name="Paper Equity",
        ))
        # Peak (running maximum) overlay
        fig_eq.add_trace(go.Scatter(
            x=eq_curve.index, y=eq_curve.cummax(),
            mode="lines", line=dict(color="#888", dash="dot", width=1),
            name="Peak", opacity=0.5,
        ))
        fig_eq.update_layout(template=DARK, height=320, title="Paper Account Equity")
        st.plotly_chart(fig_eq, use_container_width=True)

        # Underwater chart
        dd_pct = (eq_curve / eq_curve.cummax() - 1) * 100
        fig_uw = go.Figure(go.Bar(
            x=dd_pct.index, y=dd_pct.values,
            marker_color="#ff6b6b", name="Drawdown %",
        ))
        fig_uw.update_layout(template=DARK, height=200,
                              title="Drawdown %", yaxis_title="%")
        st.plotly_chart(fig_uw, use_container_width=True)
    else:
        st.info("Not enough equity snapshots yet — run at least 2 ticks.")

    # ── Performance metrics ───────────────────────────────────────────────────
    perf = trader.get_performance_metrics()
    if perf:
        st.divider()
        st.markdown("### 🏆 Performance Summary")
        pct_keys = {"Total Return", "CAGR", "Max Drawdown", "Ann Vol", "Win Rate", "Avg Win", "Avg Loss"}
        usd_keys = {"Equity", "Start Equity", "Total Realised P&L"}
        cols = st.columns(4)
        for i, (k, v) in enumerate(perf.items()):
            if k in pct_keys:
                cols[i % 4].metric(k, f"{v:.2%}")
            elif k in usd_keys:
                cols[i % 4].metric(k, f"${v:,.0f}")
            elif isinstance(v, float):
                cols[i % 4].metric(k, f"{v:.2f}")
            else:
                cols[i % 4].metric(k, str(v))

    # ── Order blotter ─────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 📋 Order Blotter")
    orders_df = trader.get_order_history(limit=200)
    if orders_df.empty:
        st.info("No orders yet.")
    else:
        disp = orders_df[["ts","ticker","side","qty","price","notional",
                           "is_exit","realised_pnl","realised_ret"]].copy()
        for col in ["realised_pnl"]:
            if col in disp.columns:
                disp[col] = disp[col].map(lambda v: f"${v:,.0f}" if isinstance(v, float) else v)
        for col in ["realised_ret"]:
            if col in disp.columns:
                disp[col] = disp[col].map(lambda v: f"{v:.2%}" if isinstance(v, float) else v)
        for col in ["notional", "price"]:
            if col in disp.columns:
                disp[col] = disp[col].map(lambda v: f"${v:,.2f}" if isinstance(v, float) else v)
        st.dataframe(disp, use_container_width=True)
        st.download_button(
            "⬇️ Download Orders CSV",
            orders_df.to_csv(index=False),
            "paper_orders.csv", "text/csv",
        )

    # ── Snapshot history ──────────────────────────────────────────────────────
    with st.expander("🗃️ Snapshot History"):
        snaps = trader.get_snapshots(limit=50)
        if snaps.empty:
            st.info("No snapshots.")
        else:
            st.dataframe(snaps, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone CLI
# ─────────────────────────────────────────────────────────────────────────────

def _load_prices_headless(tickers: list[str], start: str, eodhd_key: str = "") -> pd.DataFrame:
    """Load prices without Streamlit using the platform's data layer."""
    import re, types
    here = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.join(here, "hf_dual_momentum_pro_v8.py")
    with open(src_path) as f:
        src = f.read()
    src = re.sub(r"^import streamlit.*$", "st=None", src, flags=re.MULTILINE)
    src = re.sub(r"^from streamlit.*$", "", src, flags=re.MULTILINE)
    src = re.sub(r"@st\.cache_data.*\n", "", src)
    src = re.sub(r"st\.\w+\(.*\)", "None", src)
    src = re.sub(r"st\.\w+\b", "None", src)
    src = re.sub(r"^st\.set_page_config.*$", "", src, flags=re.MULTILINE)
    src = re.sub(r"^st\.title.*$", "", src, flags=re.MULTILINE)
    src = re.sub(r"^st\.markdown.*$", "", src, flags=re.MULTILINE)
    src = re.sub(r"DARK\s*=\s*.*$", 'DARK="plotly_dark"', src, flags=re.MULTILINE)
    mod = types.ModuleType("hf_core_pt")
    try:
        exec(compile(src, src_path, "exec"), mod.__dict__)
    except Exception:
        pass

    today = pd.Timestamp.now().normalize()
    conn = duckdb.connect(DB_PATH)
    mod._init_db(conn)
    series = []
    for tk in tickers:
        try:
            cached = conn.execute(
                "SELECT date, adj_close FROM price_cache WHERE ticker=? ORDER BY date", (tk,)
            ).fetchdf()
        except Exception:
            cached = pd.DataFrame()
        cache_fresh = not cached.empty and (today - pd.to_datetime(cached["date"]).max()).days <= 7
        if cache_fresh:
            s = cached.set_index("date")["adj_close"].rename(tk)
            s.index = pd.to_datetime(s.index)
            series.append(s)
            continue
        log.info("Fetching %s …", tk)
        raw = mod._eodhd(tk, eodhd_key, start) if eodhd_key else mod._yf(tk, start)
        if raw.empty:
            if not cached.empty:
                s = cached.set_index("date")["adj_close"].rename(tk)
                s.index = pd.to_datetime(s.index)
                series.append(s)
            continue
        ins = raw.reset_index(); ins.columns = ["date", "adj_close"]
        ins["ticker"] = tk; ins["date"] = ins["date"].dt.date
        try:
            conn.execute(
                "INSERT OR REPLACE INTO price_cache(ticker, date, adj_close) "
                "SELECT ticker, date::DATE, adj_close FROM ins"
            )
        except Exception:
            pass
        series.append(raw)
    conn.close()
    return pd.concat(series, axis=1).sort_index() if series else pd.DataFrame()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Paper Trader — HF Dual Momentum v9")
    parser.add_argument("cmd", choices=["run", "status", "history", "reset"],
                        help="run=execute tick, status=print portfolio, "
                             "history=print orders, reset=wipe state")
    parser.add_argument("--tickers",     default="SPY.US,QQQ.US,EEM.US,VEU.US,GLD.US")
    parser.add_argument("--safe",        default="BIL.US,AGG.US")
    parser.add_argument("--bench",       default="SPY.US")
    parser.add_argument("--start",       default="2015-01-01")
    parser.add_argument("--freq",        default="monthly", choices=["monthly","quarterly"])
    parser.add_argument("--topn",        type=int,   default=1)
    parser.add_argument("--lb",          default="3,6,9,12")
    parser.add_argument("--capital",     type=float, default=1_000_000)
    parser.add_argument("--tc",          type=float, default=0.1,  help="TC %%")
    parser.add_argument("--slippage",    type=float, default=0.05, help="Slippage %%")
    parser.add_argument("--strategy-id", default="default", dest="strategy_id")
    parser.add_argument("--eodhd-key",   default="", dest="eodhd_key")
    parser.add_argument("--loop",        action="store_true")
    parser.add_argument("--interval",    type=int, default=3600, help="Loop interval seconds")
    parser.add_argument("--dry-run",     action="store_true", dest="dry_run")
    args = parser.parse_args()

    trader = PaperTrader(
        strategy_id=args.strategy_id,
        initial_cash=args.capital,
        tc_pct=args.tc / 100,
        slippage_pct=args.slippage / 100,
    )

    if args.cmd == "reset":
        confirm = input(f"Reset ALL paper state for strategy_id='{args.strategy_id}'? [yes/N]: ")
        if confirm.lower() == "yes":
            trader.reset()
            print("Done.")
        else:
            print("Aborted.")
        return 0

    if args.cmd == "status":
        trader._load_state_from_db()
        prices = _load_prices_headless(
            [t.strip().upper() for t in (args.tickers + "," + args.safe).split(",")],
            args.start, args.eodhd_key,
        )
        if not prices.empty:
            px = prices.iloc[-1].to_dict()
        else:
            px = {}
        eq = trader._cash + sum(
            p.qty * px.get(tk, p.avg_price) for tk, p in trader._positions.items()
        )
        print(f"\nStrategy: {args.strategy_id}")
        print(f"Equity:   ${eq:>14,.2f}")
        print(f"Cash:     ${trader._cash:>14,.2f}")
        print("\nPositions:")
        for tk, pos in trader._positions.items():
            lp  = px.get(tk, pos.avg_price)
            unr = (lp - pos.avg_price) * pos.qty
            print(f"  {tk:<20} qty={pos.qty:.4f}  avg=${pos.avg_price:.2f}"
                  f"  last=${lp:.2f}  unreal=${unr:+,.0f}")
        perf = trader.get_performance_metrics()
        if perf:
            print("\nPerformance:")
            for k, v in perf.items():
                if isinstance(v, float):
                    print(f"  {k:<30} {v:.4f}")
                else:
                    print(f"  {k:<30} {v}")
        return 0

    if args.cmd == "history":
        orders = trader.get_order_history()
        if orders.empty:
            print("No orders recorded.")
        else:
            print(orders.to_string(index=False))
        return 0

    # cmd == "run"
    import re, types
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "hf_dual_momentum_pro_v8.py")) as f:
        src = f.read()
    src = re.sub(r"^import streamlit.*$", "st=None", src, flags=re.MULTILINE)
    src = re.sub(r"^from streamlit.*$", "", src, flags=re.MULTILINE)
    src = re.sub(r"@st\.cache_data.*\n", "", src)
    src = re.sub(r"st\.\w+\(.*\)", "None", src)
    src = re.sub(r"st\.\w+\b", "None", src)
    src = re.sub(r"^st\.set_page_config.*$", "", src, flags=re.MULTILINE)
    src = re.sub(r"^st\.title.*$", "", src, flags=re.MULTILINE)
    src = re.sub(r"^st\.markdown.*$", "", src, flags=re.MULTILINE)
    src = re.sub(r"DARK\s*=\s*.*$", 'DARK="plotly_dark"', src, flags=re.MULTILINE)
    core_mod = types.ModuleType("hf_core_pt2")
    try:
        exec(compile(src, "hf_core", "exec"), core_mod.__dict__)
    except Exception:
        pass

    tickers = [t.strip().upper() for t in args.tickers.split(",")]
    safe    = [t.strip().upper() for t in args.safe.split(",")]
    all_tks = list(dict.fromkeys(tickers + safe + [args.bench]))
    freq    = "ME" if args.freq == "monthly" else "QE"
    ppy     = 12 if args.freq == "monthly" else 4

    params = core_mod.Params(
        risky_tickers=tickers, safe_tickers=safe, bench_ticker=args.bench,
        start_date=args.start, freq=freq, periods_per_year=ppy,
        initial_capital=args.capital,
        lb_windows=[int(x) for x in args.lb.split(",")],
        top_n=args.topn, tc_pct=args.tc / 100,
    )
    trader._core = core_mod

    def _do_tick():
        prices_raw = _load_prices_headless(all_tks, args.start, args.eodhd_key)
        if prices_raw.empty:
            log.error("No price data. Check tickers / API key.")
            return
        prices_m = prices_raw.resample(freq).last().ffill()
        state = trader.run_tick(prices_m, params, dry_run=args.dry_run)
        print(f"\n[{state.ts.strftime('%Y-%m-%d %H:%M:%S')} UTC]  "
              f"strategy={state.strategy_id}  equity=${state.equity:,.2f}  "
              f"cash=${state.cash:,.2f}  positions={state.n_positions}")
        for p in state.positions:
            print(f"  {p.ticker:<20} qty={p.qty:.4f}  weight={p.weight:.1%}"
                  f"  unreal=${p.unrealised_pnl:+,.0f}")

    if args.loop:
        log.info("Paper trading loop started (interval=%ds). Ctrl-C to stop.", args.interval)
        while True:
            try:
                _do_tick()
            except Exception:
                log.exception("Tick error")
            time.sleep(args.interval)
    else:
        _do_tick()

    return 0


if __name__ == "__main__":
    sys.exit(main())
