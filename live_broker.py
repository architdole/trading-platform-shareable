"""
live_broker.py — Paper broker and live Alpaca broker stub.

PaperBroker:   Simulates fills at last price; persists state to JSON.
AlpacaBroker:  Live/paper Alpaca orders (requires alpaca-trade-api or alpaca-py).
BrokerFactory: Returns the right broker from env/config.

Usage from cli_runner.py:
    from live_broker import BrokerFactory
    broker = BrokerFactory.create(mode="paper", initial_cash=1_000_000)
    broker.target_position("SPY.US", qty=10, last_price=450.0)

Alpaca env vars (paper mode):
    ALPACA_KEY_ID, ALPACA_SECRET_KEY
    ALPACA_BASE_URL = "https://paper-api.alpaca.markets"  # paper
    ALPACA_BASE_URL = "https://api.alpaca.markets"        # live
"""
from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict, fields
from datetime import datetime, timezone
from typing import Any, Optional

log = logging.getLogger(__name__)

STATE_FILE = "paper_broker_state.json"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

@dataclass
class Order:
    ticker:     str
    side:       str        # "buy" | "sell"
    qty:        float
    price:      float
    ts:         str        # ISO datetime UTC
    order_id:   str = ""
    status:     str = "filled"
    reason:     str = ""
    realised_pnl: float = 0.0
    tc:         float = 0.0


@dataclass
class Position:
    ticker:    str
    qty:       float
    avg_price: float
    cost_basis: float = 0.0


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BrokerClient(ABC):
    @abstractmethod
    def target_position(self, ticker: str, qty: float, last_price: float) -> Optional[Order]:
        """Adjust to target quantity; generate buy/sell if needed."""

    @abstractmethod
    def get_positions(self) -> dict[str, Position]:
        """Return current positions {ticker: Position}."""

    @abstractmethod
    def equity(self, prices: dict[str, float]) -> float:
        """Mark-to-market equity = cash + sum(qty * price)."""


# ---------------------------------------------------------------------------
# Paper broker
# ---------------------------------------------------------------------------

class PaperBroker(BrokerClient):
    """
    Simulated broker — fills instantly at last_price with no slippage.
    State persisted to a JSON file so ticks across separate process runs
    see a consistent portfolio.
    """

    def __init__(
        self,
        initial_cash: float = 1_000_000.0,
        state_file: str = STATE_FILE,
        tc_pct: float = 0.0005,
        slippage_pct: float = 0.0005,
    ):
        self.initial_cash  = initial_cash
        self.cash: float   = initial_cash
        self.state_file    = state_file
        self.tc_pct        = tc_pct
        self.slippage_pct  = slippage_pct
        self.positions: dict[str, Position] = {}
        self.order_log: list[Order] = []

    # -- Persistence --------------------------------------------------------

    def save_state(self) -> None:
        state = {
            "cash":       self.cash,
            "positions":  {k: asdict(v) for k, v in self.positions.items()},
            "order_log":  [asdict(o) for o in self.order_log[-500:]],  # keep last 500
            "saved_ts":   datetime.now(timezone.utc).isoformat(),
        }
        with open(self.state_file, "w") as f:
            json.dump(state, f, indent=2)
        log.debug("State saved → %s", self.state_file)

    def load_state(self) -> None:
        if not os.path.exists(self.state_file):
            log.info("No state file found — starting fresh.")
            return
        try:
            with open(self.state_file) as f:
                state = json.load(f)
            self.cash = float(state.get("cash", self.initial_cash))
            _pos_fields = {f.name for f in fields(Position)}
            _ord_fields = {f.name for f in fields(Order)}
            self.positions = {
                k: Position(**{kk: vv for kk, vv in v.items() if kk in _pos_fields})
                for k, v in state.get("positions", {}).items()
            }
            self.order_log = [
                Order(**{kk: vv for kk, vv in o.items() if kk in _ord_fields})
                for o in state.get("order_log", [])
            ]
            log.info("State loaded from %s (cash=%.2f, %d positions)",
                     self.state_file, self.cash, len(self.positions))
        except Exception as e:
            log.warning("Could not load state: %s — starting fresh.", e)

    # -- BrokerClient interface ---------------------------------------------

    def target_position(self, ticker: str, qty: float, last_price: float) -> Optional[Order]:
        current = self.positions.get(ticker)
        current_qty = current.qty if current else 0.0
        delta = qty - current_qty
        if abs(delta) < 1e-6:
            return None
        if last_price <= 0:
            return None

        side = "buy" if delta > 0 else "sell"
        abs_delta = abs(delta)
        # Half-spread slippage: buys lift, sells hit
        fill_px = (
            last_price * (1 + self.slippage_pct) if side == "buy"
            else last_price * (1 - self.slippage_pct)
        )
        notional      = abs_delta * fill_px
        realised_pnl  = 0.0

        if side == "buy":
            # Cash needed = notional + transaction cost
            cash_needed = notional * (1 + self.tc_pct)
            if cash_needed > self.cash:
                # Scale down to what we can afford including tc
                abs_delta = max(0.0, self.cash / (fill_px * (1 + self.tc_pct)))
                if abs_delta < 1e-6:
                    log.warning("Insufficient cash for %s buy — skipping.", ticker)
                    return None
                notional    = abs_delta * fill_px
                cash_needed = notional * (1 + self.tc_pct)
            tc           = notional * self.tc_pct
            self.cash   -= (notional + tc)
            new_qty      = current_qty + abs_delta
            # Cost basis uses the raw last_price (mid), not the slipped fill_px.
            # The slippage delta has already been realised as a cash outflow on
            # this fill; baking it into avg_price would double-charge on exit.
            cost_add     = abs_delta * last_price
            avg_px       = (
                ((current.avg_price * current_qty) + cost_add) / new_qty
                if new_qty > 0 else last_price
            )
            self.positions[ticker] = Position(
                ticker=ticker, qty=new_qty, avg_price=avg_px, cost_basis=avg_px * new_qty
            )
        else:
            sell_qty = min(abs_delta, current_qty)
            if sell_qty < 1e-6:
                return None
            notional      = sell_qty * fill_px
            tc            = notional * self.tc_pct
            cost_basis    = (current.avg_price if current else fill_px) * sell_qty
            realised_pnl  = (notional - cost_basis) - tc
            self.cash    += (notional - tc)
            new_qty       = current_qty - sell_qty
            if new_qty < 1e-6:
                self.positions.pop(ticker, None)
            else:
                self.positions[ticker] = Position(
                    ticker=ticker, qty=new_qty,
                    avg_price=current.avg_price if current else fill_px,
                    cost_basis=(current.avg_price if current else fill_px) * new_qty,
                )
            abs_delta = sell_qty

        order = Order(
            ticker=ticker, side=side, qty=abs_delta,
            price=fill_px, ts=datetime.now(timezone.utc).isoformat(),
            realised_pnl=realised_pnl, tc=tc,
        )
        self.order_log.append(order)
        log.info("PAPER %s %s qty=%.4f @ %.4f tc=%.2f pnl=%.2f",
                 side.upper(), ticker, abs_delta, fill_px, tc, realised_pnl)
        return order

    def get_positions(self) -> dict[str, Position]:
        return dict(self.positions)

    def equity(self, prices: dict[str, float]) -> float:
        pos_value = sum(
            pos.qty * prices.get(tk, pos.avg_price)
            for tk, pos in self.positions.items()
        )
        return self.cash + pos_value

    def portfolio_summary(self, prices: dict[str, float]) -> dict[str, Any]:
        eq = self.equity(prices)
        rows = []
        for tk, pos in self.positions.items():
            px = prices.get(tk, pos.avg_price)
            mkt_val = pos.qty * px
            unreal  = (px - pos.avg_price) * pos.qty
            rows.append({
                "ticker":       tk,
                "qty":          pos.qty,
                "avg_price":    pos.avg_price,
                "last_price":   px,
                "mkt_value":    mkt_val,
                "unrealised_pnl": unreal,
                "weight":       mkt_val / eq if eq else 0.0,
            })
        return {"equity": eq, "cash": self.cash, "positions": rows}


# ---------------------------------------------------------------------------
# Alpaca broker stub
# ---------------------------------------------------------------------------

class AlpacaBroker(BrokerClient):
    """
    Live / paper-api Alpaca broker.

    Requires:  pip install alpaca-py
    Env vars:
        ALPACA_KEY_ID
        ALPACA_SECRET_KEY
        ALPACA_BASE_URL   (defaults to paper endpoint)
    """

    PAPER_URL = "https://paper-api.alpaca.markets"
    LIVE_URL  = "https://api.alpaca.markets"

    def __init__(self, key_id: str = "", secret_key: str = "", paper: bool = True):
        self._key    = key_id    or os.getenv("ALPACA_KEY_ID", "")
        self._secret = secret_key or os.getenv("ALPACA_SECRET_KEY", "")
        self._url    = self.PAPER_URL if paper else self.LIVE_URL
        if not self._key or not self._secret:
            raise ValueError(
                "Alpaca credentials missing. "
                "Set ALPACA_KEY_ID and ALPACA_SECRET_KEY environment variables."
            )
        try:
            from alpaca.trading.client import TradingClient
            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce
            self._client = TradingClient(self._key, self._secret, paper=paper)
            self._OrderReq    = MarketOrderRequest
            self._OrderSide   = OrderSide
            self._TimeInForce = TimeInForce
            log.info("Alpaca broker connected (%s)", "PAPER" if paper else "LIVE")
        except ImportError:
            raise ImportError("pip install alpaca-py to use AlpacaBroker.")

    def _ticker_to_alpaca(self, ticker: str) -> str:
        """Convert EODHD-style ticker (SPY.US) to Alpaca symbol (SPY)."""
        return ticker.split(".")[0]

    def target_position(self, ticker: str, qty: float, last_price: float) -> Optional[Order]:
        symbol = self._ticker_to_alpaca(ticker)
        try:
            # Get current held qty from Alpaca
            try:
                pos = self._client.get_open_position(symbol)
                current_qty = float(pos.qty)
            except Exception:
                current_qty = 0.0

            delta = qty - current_qty
            if abs(delta) < 0.001:
                return None

            side  = self._OrderSide.BUY if delta > 0 else self._OrderSide.SELL
            abs_d = abs(delta)
            req   = self._OrderReq(
                symbol=symbol,
                qty=abs_d,
                side=side,
                time_in_force=self._TimeInForce.DAY,
            )
            resp = self._client.submit_order(req)
            log.info("Alpaca %s %s qty=%.4f — order id=%s", side, symbol, abs_d, resp.id)
            side_str = side.value if hasattr(side, "value") else str(side)
            return Order(
                ticker=ticker, side=side_str, qty=abs_d,
                price=last_price, ts=datetime.now(timezone.utc).isoformat(),
                order_id=str(resp.id), status="submitted",
            )
        except Exception as e:
            log.error("Alpaca order failed for %s: %s", ticker, e)
            return None

    def get_positions(self) -> dict[str, Position]:
        try:
            positions = self._client.get_all_positions()
            return {
                p.symbol: Position(
                    ticker=p.symbol,
                    qty=float(p.qty),
                    avg_price=float(p.avg_entry_price),
                    cost_basis=float(p.cost_basis),
                )
                for p in positions
            }
        except Exception as e:
            log.error("get_positions failed: %s", e)
            return {}

    def equity(self, prices: dict[str, float]) -> float:
        try:
            acct = self._client.get_account()
            return float(acct.equity)
        except Exception:
            return 0.0


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class BrokerFactory:
    @staticmethod
    def create(
        mode: str = "paper",
        initial_cash: float = 1_000_000.0,
        alpaca_key: str = "",
        alpaca_secret: str = "",
        state_file: str = STATE_FILE,
    ) -> BrokerClient:
        """
        mode: "paper"  → PaperBroker (no real orders, JSON state)
              "alpaca-paper" → AlpacaBroker(paper=True)
              "alpaca-live"  → AlpacaBroker(paper=False)  ← real money!
        """
        if mode == "paper":
            return PaperBroker(initial_cash=initial_cash, state_file=state_file)
        elif mode == "alpaca-paper":
            return AlpacaBroker(alpaca_key, alpaca_secret, paper=True)
        elif mode == "alpaca-live":
            log.warning("LIVE TRADING MODE — real money at risk!")
            return AlpacaBroker(alpaca_key, alpaca_secret, paper=False)
        else:
            raise ValueError(f"Unknown broker mode: {mode!r}. Use 'paper', 'alpaca-paper', or 'alpaca-live'.")
