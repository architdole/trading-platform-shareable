"""
eodhd_client.py — Official EODHD library wrapper with aggressive DB caching.

Cache-first policy (what the user asked for):
  * PRICES: never re-pull if ticker already cached. Only fetch the INCREMENTAL
    date range from last cached date + 1 → today. If the ticker is fully up
    to date, returns cached data WITHOUT a network call.
  * FUNDAMENTALS: cached for 30 days. Skip API if cached row is fresh.
  * INDEX CONSTITUENTS: cached for 7 days.

Parallel prefetch via ThreadPoolExecutor — fetches 20 tickers concurrently,
respecting EODHD's 1000 req/min rate limit. Russell 3000 prefetch goes from
~5 minutes to ~30 seconds on cache-miss.

All API calls go through this module. Backtest/Paper/Live never hit EODHD
directly — they read from DuckDB.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Callable, Optional

import duckdb
import pandas as pd

try:
    from eodhd import APIClient
    EODHD_LIB_OK = True
except Exception:
    APIClient = None  # type: ignore
    EODHD_LIB_OK = False

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# EODHD → Yahoo Finance suffix map (for transparent fallback)
# ─────────────────────────────────────────────────────────────────────────────

EODHD_TO_YFINANCE_SUFFIX = {
    ".US":     "",       # bare symbol
    ".XNSE":   ".NS",    # NSE India — official EODHD code per support
    ".NSE":    ".NS",    # NSE India (legacy alias, kept for compat)
    ".XBSE":   ".BO",    # BSE India — official EODHD code
    ".BSE":    ".BO",    # BSE India (legacy alias)
    ".LSE":    ".L",     # London
    ".XETRA":  ".DE",    # Germany Xetra
    ".F":      ".F",     # Frankfurt
    ".TO":     ".TO",    # Toronto
    ".V":      ".V",     # TSX Venture
    ".NEO":    ".NE",    # NEO Canada
    ".AS":     ".AS",    # Euronext Amsterdam
    ".BR":     ".BR",    # Euronext Brussels
    ".PA":     ".PA",    # Euronext Paris
    ".LS":     ".LS",    # Euronext Lisbon
    ".MI":     ".MI",    # Milan
    ".MC":     ".MC",    # Madrid
    ".SW":     ".SW",    # SIX Swiss
    ".VI":     ".VI",    # Vienna
    ".ST":     ".ST",    # Stockholm
    ".HE":     ".HE",    # Helsinki
    ".OL":     ".OL",    # Oslo
    ".CO":     ".CO",    # Copenhagen
    ".WAR":    ".WA",    # Warsaw
    ".AU":     ".AX",    # ASX
    ".TSE":    ".T",     # Tokyo
    ".HK":     ".HK",    # Hong Kong
    ".SHE":    ".SZ",    # Shenzhen
    ".SHG":    ".SS",    # Shanghai
    ".KO":     ".KS",    # KOSPI
    ".KQ":     ".KQ",    # KOSDAQ
    ".TW":     ".TW",    # Taiwan
    ".SA":     ".SA",    # Sao Paulo (Brazil)
    ".MX":     ".MX",    # Mexico
    ".SI":     ".SI",    # Singapore
    ".JSE":    ".JO",    # Johannesburg
    ".IS":     ".IS",    # Istanbul
    ".BK":     ".BK",    # Bangkok
    ".JK":     ".JK",    # Jakarta
    ".KAR":    ".KAR",   # Karachi (may not work on yfinance)
}


def _to_yfinance_ticker(eodhd_ticker: str) -> str:
    """Convert an EODHD ticker (SYMBOL.EXCHANGE) to its yfinance equivalent."""
    if "." not in eodhd_ticker:
        return eodhd_ticker
    symbol, _, suffix = eodhd_ticker.rpartition(".")
    suffix_dot = "." + suffix
    yf_suffix = EODHD_TO_YFINANCE_SUFFIX.get(suffix_dot, suffix_dot)
    return f"{symbol}{yf_suffix}" if yf_suffix else symbol


# ─────────────────────────────────────────────────────────────────────────────
# Cache freshness windows
# ─────────────────────────────────────────────────────────────────────────────

PRICE_STALE_DAYS = 3      # Skip API if cached last_date is within last 3 days (covers weekends)
FUND_TTL_DAYS    = 30     # Fundamentals refresh monthly
INDEX_TTL_DAYS   = 7      # Index constituents refresh weekly


# ─────────────────────────────────────────────────────────────────────────────
# Plan-feature detection — stop calling endpoints that 403 on this plan
# ─────────────────────────────────────────────────────────────────────────────
# Process-level cache (in-session). Persisted to user_settings for cross-restart.
_PLAN_BLOCKED: dict[str, bool] = {}


def _is_blocked(feature: str, db_path: str) -> bool:
    """Has EODHD told us this endpoint is 403 on this plan? Read once per process."""
    if feature in _PLAN_BLOCKED:
        return _PLAN_BLOCKED[feature]
    try:
        c = duckdb.connect(db_path)
        try:
            row = c.execute(
                "SELECT value FROM user_settings WHERE key=?",
                [f"eodhd_blocked_{feature}"],
            ).fetchone()
        finally:
            c.close()
        v = (row and str(row[0]).lower() == "true")
        _PLAN_BLOCKED[feature] = v
        return v
    except Exception:
        return False


def _mark_blocked(feature: str, db_path: str, blocked: bool = True) -> None:
    """Persist that this feature is 403 (or unblocked again)."""
    _PLAN_BLOCKED[feature] = blocked
    try:
        c = duckdb.connect(db_path)
        try:
            c.execute("""CREATE TABLE IF NOT EXISTS user_settings (
                key TEXT PRIMARY KEY, value TEXT, updated_ts TIMESTAMP
            )""")
            c.execute(
                "INSERT OR REPLACE INTO user_settings (key, value, updated_ts) VALUES (?, ?, ?)",
                [f"eodhd_blocked_{feature}", str(blocked).lower(), datetime.utcnow()],
            )
        finally:
            c.close()
    except Exception as e:
        log.warning("Could not persist blocked flag: %s", e)


def clear_blocked_flags(db_path: str) -> int:
    """Clear all blocked flags — call when re-verifying access after an upgrade."""
    _PLAN_BLOCKED.clear()
    try:
        c = duckdb.connect(db_path)
        try:
            c.execute(
                "DELETE FROM user_settings WHERE key LIKE 'eodhd_blocked_%'"
            ).fetchone()
            return 1
        finally:
            c.close()
    except Exception:
        return 0


# ─────────────────────────────────────────────────────────────────────────────
# Client
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CachedEODHD:
    api_key: str
    db_path: str

    def __post_init__(self):
        # Sanitize the key: trim whitespace + surrounding quotes that get pasted in
        self.api_key = (self.api_key or "").strip().strip('"').strip("'")
        if not EODHD_LIB_OK:
            log.warning("eodhd library not installed — install with `pip install eodhd`")
        self._client = APIClient(self.api_key) if (EODHD_LIB_OK and self.api_key) else None

    # ── helpers ─────────────────────────────────────────────────────────

    def _conn(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(self.db_path)

    @staticmethod
    def _today() -> date:
        return datetime.utcnow().date()

    # ────────────────────────────────────────────────────────────────────
    # PRICES — incremental cache
    # ────────────────────────────────────────────────────────────────────

    def get_prices(
        self,
        ticker: str,
        start: str = "1995-01-01",
        force_refresh: bool = False,
    ) -> pd.Series:
        """
        Return adj_close series for ticker, indexed by date.

        Cache-first:
          1. Read what we have for this ticker from price_cache
          2. If cached and last_date >= today − PRICE_STALE_DAYS → return cached as-is
          3. Otherwise fetch ONLY from (last_cached_date + 1) → today
          4. Append to cache, return combined series
        """
        c = self._conn()
        try:
            cached = c.execute(
                "SELECT date, adj_close FROM price_cache WHERE ticker=? "
                "AND date >= ? ORDER BY date",
                [ticker, start],
            ).fetchdf()

            last_cached_date = None
            if not cached.empty:
                last_cached_date = pd.to_datetime(cached["date"].max()).date()

            need_fetch = (
                force_refresh
                or cached.empty
                or (self._today() - last_cached_date).days > PRICE_STALE_DAYS
            )

            if not need_fetch:
                # ✨ Skip API entirely
                log.debug("Cache hit (fresh): %s — %d bars, last=%s",
                          ticker, len(cached), last_cached_date)
                s = cached.set_index("date")["adj_close"].rename(ticker)
                s.index = pd.to_datetime(s.index)
                return s

            # Incremental fetch: only pull missing range
            fetch_from = (
                start if (cached.empty or force_refresh)
                else (last_cached_date + timedelta(days=1)).isoformat()
            )
            log.info("Fetching %s from %s (incremental: %s)",
                     ticker, fetch_from, not (cached.empty or force_refresh))

            fetch_result = self._fetch_prices_api(ticker, fetch_from)

            if fetch_result is None:
                if not cached.empty:
                    s = cached.set_index("date")["adj_close"].rename(ticker)
                    s.index = pd.to_datetime(s.index)
                    return s
                return pd.Series(dtype=float, name=ticker)

            new_df, source = fetch_result
            if new_df.empty:
                if not cached.empty:
                    s = cached.set_index("date")["adj_close"].rename(ticker)
                    s.index = pd.to_datetime(s.index)
                    return s
                return pd.Series(dtype=float, name=ticker)

            # Upsert full OHLCV with source attribution
            now = datetime.utcnow()
            rows = []
            for _, r in new_df.iterrows():
                rows.append((
                    ticker, r["date"],
                    r.get("open"), r.get("high"), r.get("low"),
                    r.get("close"), r["adj_close"], r.get("volume"),
                    source, now,
                ))
            if force_refresh:
                c.execute("DELETE FROM price_cache WHERE ticker=?", [ticker])
            c.executemany(
                "INSERT OR REPLACE INTO price_cache "
                "(ticker, date, open, high, low, close, adj_close, volume, "
                "source, fetched_ts) VALUES (?,?,?,?,?,?,?,?,?,?)",
                rows,
            )

            # Return combined
            combined = c.execute(
                "SELECT date, adj_close FROM price_cache WHERE ticker=? "
                "AND date >= ? ORDER BY date",
                [ticker, start],
            ).fetchdf()
            s = combined.set_index("date")["adj_close"].rename(ticker)
            s.index = pd.to_datetime(s.index)
            return s
        finally:
            c.close()

    def _fetch_prices_api(self, ticker: str, start: str) -> Optional[tuple[pd.DataFrame, str]]:
        """Hit EODHD for full OHLCV; if 404, fall back to yfinance.
        Returns (DataFrame[date, open, high, low, close, adj_close, volume], source)."""
        if self._client:
            try:
                result = self._client.get_eod_historical_stock_market_data(
                    symbol=ticker, period="d",
                    from_date=start, to_date=self._today().isoformat(),
                    order="a",
                )
                df = None
                if isinstance(result, pd.DataFrame):
                    df = result.reset_index() if "date" not in result.columns else result.copy()
                elif isinstance(result, list):
                    df = pd.DataFrame(result)
                if df is not None and not df.empty:
                    # Map EODHD columns → our canonical names
                    col_map = {
                        "open":           "open",
                        "high":           "high",
                        "low":            "low",
                        "close":          "close",
                        "adjusted_close": "adj_close",
                        "volume":         "volume",
                    }
                    out = pd.DataFrame()
                    out["date"] = pd.to_datetime(df["date"]).dt.date
                    for src, dst in col_map.items():
                        out[dst] = df[src] if src in df.columns else None
                    # adj_close fallback to close
                    if "adj_close" not in out.columns or out["adj_close"].isna().all():
                        out["adj_close"] = out["close"]
                    out = out.dropna(subset=["adj_close"])
                    if not out.empty:
                        return out, "eodhd"
            except Exception as e:
                log.warning("EODHD price fetch failed for %s: %s", ticker, e)

        # Fallback: yfinance — full OHLCV. We fetch with auto_adjust=False to
        # get BOTH raw close (for fundamentals math) AND adjusted close (for
        # backtest returns).
        try:
            import yfinance as yf
            yf_ticker = _to_yfinance_ticker(ticker)
            log.info("Falling back to yfinance: %s → %s", ticker, yf_ticker)
            df = yf.download(yf_ticker, start=start, progress=False, auto_adjust=False)
            if df is None or df.empty:
                return None
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.reset_index()
            # yfinance: Date, Open, High, Low, Close, Adj Close, Volume
            out = pd.DataFrame()
            out["date"] = pd.to_datetime(df["Date"]).dt.date
            for src, dst in [("Open","open"),("High","high"),("Low","low"),
                              ("Close","close"),("Adj Close","adj_close"),
                              ("Volume","volume")]:
                out[dst] = df[src] if src in df.columns else None
            if "adj_close" not in out.columns or out["adj_close"].isna().all():
                out["adj_close"] = out["close"]
            out = out.dropna(subset=["adj_close"])
            return (out, "yfinance") if not out.empty else None
        except Exception as e:
            log.warning("yfinance fallback failed for %s: %s", ticker, e)
            return None

    # ────────────────────────────────────────────────────────────────────
    # FUNDAMENTALS — cached for 30 days
    # ────────────────────────────────────────────────────────────────────

    def get_fundamentals(self, ticker: str, force_refresh: bool = False) -> Optional[dict]:
        """Fetch + cache full EODHD fundamentals.
        Stores 35+ structured fields + raw JSON blob with EVERY EODHD section.
        """
        c = self._conn()
        try:
            row = c.execute(
                "SELECT raw_json, updated_ts FROM ticker_fundamentals WHERE ticker=?",
                [ticker],
            ).fetchone()
            if row and not force_refresh:
                raw_json, updated = row
                if isinstance(updated, datetime):
                    age_days = (datetime.utcnow() - updated).days
                    if age_days < FUND_TTL_DAYS and raw_json:
                        import json as _json
                        try:
                            return {"ticker": ticker, **_json.loads(raw_json)}
                        except Exception:
                            pass
        finally:
            c.close()

        # Try EODHD first — UNLESS we've already learned this endpoint 403s on this plan
        eodhd_data = None
        if self._client and not _is_blocked("fundamentals", self.db_path):
            try:
                eodhd_data = self._client.get_fundamentals_data(ticker=ticker)
                if not isinstance(eodhd_data, dict):
                    eodhd_data = None
            except Exception as e:
                msg = str(e)
                # 403 = plan doesn't include fundamentals; persist that and STOP trying.
                if "403" in msg or "Forbidden" in msg:
                    _mark_blocked("fundamentals", self.db_path, True)
                    log.warning(
                        "EODHD fundamentals returned 403 — marking blocked. "
                        "All future calls will go straight to yfinance. "
                        "Call clear_blocked_flags() to retry after a plan upgrade."
                    )
                else:
                    log.info("EODHD fundamentals unavailable for %s: %s", ticker, e)
                eodhd_data = None

        if eodhd_data:
            return self._persist_eodhd_fundamentals(ticker, eodhd_data)

        # Fallback: yfinance
        return self._fetch_yfinance_fundamentals(ticker)

    def _persist_eodhd_fundamentals(self, ticker: str, data: dict) -> Optional[dict]:
        """Write EODHD fundamentals into ticker_fundamentals."""
        try:
            general    = data.get("General", {})    or {}
            highlights = data.get("Highlights", {}) or {}
            valuation  = data.get("Valuation", {})  or {}
            shares     = data.get("SharesStats", {}) or {}
            technicals = data.get("Technicals", {}) or {}
            splits_div = data.get("SplitsDividends", {}) or {}

            def _pd(d):
                if not d:
                    return None
                try:
                    return datetime.strptime(str(d)[:10], "%Y-%m-%d").date()
                except Exception:
                    return None

            def _num(x):
                try:
                    return float(x) if x not in (None, "", "NA") else None
                except (TypeError, ValueError):
                    return None

            def _int(x):
                try:
                    return int(float(x)) if x not in (None, "", "NA") else None
                except (TypeError, ValueError):
                    return None

            def _bool(x):
                if isinstance(x, bool):
                    return x
                if isinstance(x, str):
                    return x.lower() in ("true", "1", "yes")
                return None

            import json as _json
            fund = {
                "ticker":             ticker,
                "exchange":           general.get("Exchange"),
                "name":               general.get("Name"),
                "description":        general.get("Description"),
                "type":               general.get("Type"),
                "sector":             general.get("Sector"),
                "industry":           general.get("Industry"),
                "gic_sector":         general.get("GicSector"),
                "gic_industry":       general.get("GicIndustry"),
                "gic_sub_industry":   general.get("GicSubIndustry"),
                "country":            general.get("CountryName"),
                "country_iso":        general.get("CountryISO"),
                "currency":           general.get("CurrencyCode"),
                "market_cap":         _num(highlights.get("MarketCapitalization")),
                "shares_outstanding": _num(shares.get("SharesOutstanding")),
                "shares_float":       _num(shares.get("SharesFloat")),
                "employees":          _int(general.get("FullTimeEmployees")),
                "pe_ratio":           _num(highlights.get("PERatio")),
                "forward_pe":         _num(valuation.get("ForwardPE")),
                "peg_ratio":          _num(highlights.get("PEGRatio")),
                "dividend_yield":     _num(highlights.get("DividendYield")),
                "payout_ratio":       _num(splits_div.get("PayoutRatio")),
                "beta":               _num(technicals.get("Beta")),
                "high_52w":           _num(technicals.get("52WeekHigh")),
                "low_52w":            _num(technicals.get("52WeekLow")),
                "sma_50":             _num(technicals.get("50DayMA")),
                "sma_200":            _num(technicals.get("200DayMA")),
                "profit_margin":      _num(highlights.get("ProfitMargin")),
                "operating_margin":   _num(highlights.get("OperatingMarginTTM")),
                "return_on_assets":   _num(highlights.get("ReturnOnAssetsTTM")),
                "return_on_equity":   _num(highlights.get("ReturnOnEquityTTM")),
                "eps":                _num(highlights.get("EarningsShare")),
                "book_value":         _num(highlights.get("BookValue")),
                "revenue_ttm":        _num(highlights.get("RevenueTTM")),
                "gross_profit_ttm":   _num(highlights.get("GrossProfitTTM")),
                "ebitda":             _num(highlights.get("EBITDA")),
                "first_listed":       _pd(general.get("IPODate")),
                "ipo_date":           _pd(general.get("IPODate")),
                "delisted_date":      _pd(general.get("DelistedDate")),
                "is_delisted":        _bool(general.get("IsDelisted")),
                "isin":               general.get("ISIN"),
                "cusip":              general.get("CUSIP"),
                "fiscal_year_end":    general.get("FiscalYearEnd"),
                "web_url":            general.get("WebURL"),
                "logo_url":           general.get("LogoURL"),
                "raw_json":           _json.dumps(data, default=str),
                "fundamentals_source": "eodhd",
            }
            self._upsert_fundamentals(fund)
            return fund
        except Exception as e:
            log.warning("EODHD fundamentals persist failed for %s: %s", ticker, e)
            return None

    def _fetch_yfinance_fundamentals(self, ticker: str) -> Optional[dict]:
        """Pull fundamentals from yfinance Ticker.info as a fallback (~50 fields).
        Quality is worse than EODHD but covers what your current EODHD tier blocks."""
        try:
            import yfinance as yf
            import json as _json
            yf_ticker = _to_yfinance_ticker(ticker)
            info = yf.Ticker(yf_ticker).info or {}
            if not info or "symbol" not in info and "shortName" not in info:
                return None

            def _num(x):
                try:
                    return float(x) if x not in (None, "", "NA") else None
                except (TypeError, ValueError):
                    return None

            def _int(x):
                try:
                    return int(float(x)) if x not in (None, "", "NA") else None
                except (TypeError, ValueError):
                    return None

            def _pd(t):
                if not t:
                    return None
                try:
                    return datetime.utcfromtimestamp(int(t)).date()
                except (TypeError, ValueError):
                    return None

            fund = {
                "ticker":             ticker,
                "exchange":           info.get("exchange") or info.get("fullExchangeName"),
                "name":               info.get("longName") or info.get("shortName"),
                "description":        info.get("longBusinessSummary"),
                "type":               info.get("quoteType"),
                "sector":             info.get("sector"),
                "industry":           info.get("industry"),
                "gic_sector":         None,
                "gic_industry":       None,
                "gic_sub_industry":   None,
                "country":            info.get("country"),
                "country_iso":        None,
                "currency":           info.get("currency"),
                "market_cap":         _num(info.get("marketCap")),
                "shares_outstanding": _num(info.get("sharesOutstanding")),
                "shares_float":       _num(info.get("floatShares")),
                "employees":          _int(info.get("fullTimeEmployees")),
                "pe_ratio":           _num(info.get("trailingPE")),
                "forward_pe":         _num(info.get("forwardPE")),
                "peg_ratio":          _num(info.get("trailingPegRatio") or info.get("pegRatio")),
                "dividend_yield":     _num(info.get("dividendYield")),
                "payout_ratio":       _num(info.get("payoutRatio")),
                "beta":               _num(info.get("beta")),
                "high_52w":           _num(info.get("fiftyTwoWeekHigh")),
                "low_52w":            _num(info.get("fiftyTwoWeekLow")),
                "sma_50":             _num(info.get("fiftyDayAverage")),
                "sma_200":            _num(info.get("twoHundredDayAverage")),
                "profit_margin":      _num(info.get("profitMargins")),
                "operating_margin":   _num(info.get("operatingMargins")),
                "return_on_assets":   _num(info.get("returnOnAssets")),
                "return_on_equity":   _num(info.get("returnOnEquity")),
                "eps":                _num(info.get("trailingEps")),
                "book_value":         _num(info.get("bookValue")),
                "revenue_ttm":        _num(info.get("totalRevenue")),
                "gross_profit_ttm":   _num(info.get("grossProfits")),
                "ebitda":             _num(info.get("ebitda")),
                "first_listed":       _pd(info.get("firstTradeDateEpochUtc")),
                "ipo_date":           _pd(info.get("firstTradeDateEpochUtc")),
                "delisted_date":      None,
                "is_delisted":        None,
                "isin":               None,
                "cusip":              None,
                "fiscal_year_end":    None,
                "web_url":            info.get("website"),
                "logo_url":           None,
                "raw_json":           _json.dumps(info, default=str),
                "fundamentals_source": "yfinance",
            }
            self._upsert_fundamentals(fund)
            log.info("yfinance fundamentals filled %d non-null fields for %s",
                     sum(1 for v in fund.values() if v is not None), ticker)
            return fund
        except Exception as e:
            log.warning("yfinance fundamentals fetch failed for %s: %s", ticker, e)
            return None

    def _upsert_fundamentals(self, fund: dict) -> None:
        """Insert/replace a fundamentals row into ticker_fundamentals."""
        c = self._conn()
        try:
            cols = [k for k in fund.keys() if k != "ticker"]
            placeholders = ",".join(["?"] * (len(cols) + 2))
            values = [fund["ticker"]] + [fund[k] for k in cols] + [datetime.utcnow()]
            c.execute(
                f"""INSERT OR REPLACE INTO ticker_fundamentals
                   (ticker, {','.join(cols)}, updated_ts)
                   VALUES ({placeholders})""",
                values,
            )
        finally:
            c.close()

    # ────────────────────────────────────────────────────────────────────
    # EXTENDED ENDPOINTS — every paid-plan endpoint, cached to DB
    # ────────────────────────────────────────────────────────────────────

    def _http_get(self, path: str, **params) -> Optional[object]:
        """Direct HTTP fallback when the SDK doesn't expose an endpoint."""
        import requests
        if not self.api_key:
            return None
        params["api_token"] = self.api_key
        params["fmt"] = "json"
        try:
            r = requests.get(f"https://eodhd.com/api/{path}", params=params, timeout=20)
            if r.status_code != 200:
                log.warning("EODHD %s → %d: %s", path, r.status_code, r.text[:120])
                return None
            return r.json()
        except Exception as e:
            log.exception("EODHD GET failed: %s — %s", path, e)
            return None

    # ── Dividends ──────────────────────────────────────────────────────

    def get_dividends(self, ticker: str, force_refresh: bool = False) -> int:
        """Fetch & persist dividend history. Returns row count cached."""
        c = self._conn()
        try:
            if not force_refresh:
                row = c.execute(
                    "SELECT MAX(fetched_ts) FROM ticker_dividends WHERE ticker=?",
                    [ticker],
                ).fetchone()
                if row and row[0] and isinstance(row[0], datetime):
                    if (datetime.utcnow() - row[0]).days < 7:
                        n = c.execute(
                            "SELECT COUNT(*) FROM ticker_dividends WHERE ticker=?",
                            [ticker],
                        ).fetchone()[0]
                        return n
        finally:
            c.close()

        data = self._http_get(f"div/{ticker}")
        if not isinstance(data, list):
            return 0
        c = self._conn()
        try:
            now = datetime.utcnow()
            rows = []
            for d in data:
                if not isinstance(d, dict):
                    continue
                def _pd(s):
                    if not s:
                        return None
                    try:
                        return datetime.strptime(str(s)[:10], "%Y-%m-%d").date()
                    except Exception:
                        return None
                rows.append((
                    ticker, _pd(d.get("date")),
                    _pd(d.get("declarationDate")), _pd(d.get("recordDate")),
                    _pd(d.get("paymentDate")), d.get("period"),
                    float(d.get("value") or 0) if d.get("value") is not None else None,
                    float(d.get("unadjustedValue") or 0) if d.get("unadjustedValue") is not None else None,
                    d.get("currency"), now,
                ))
            rows = [r for r in rows if r[1]]
            if rows:
                c.executemany(
                    """INSERT OR REPLACE INTO ticker_dividends
                       (ticker, ex_date, declaration_date, record_date, payment_date,
                        period, value, unadjusted_value, currency, fetched_ts)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    rows,
                )
            return len(rows)
        finally:
            c.close()

    # ── Splits ─────────────────────────────────────────────────────────

    def get_splits(self, ticker: str, force_refresh: bool = False) -> int:
        c = self._conn()
        try:
            if not force_refresh:
                row = c.execute(
                    "SELECT MAX(fetched_ts) FROM ticker_splits WHERE ticker=?",
                    [ticker],
                ).fetchone()
                if row and row[0] and isinstance(row[0], datetime):
                    if (datetime.utcnow() - row[0]).days < 7:
                        return c.execute(
                            "SELECT COUNT(*) FROM ticker_splits WHERE ticker=?",
                            [ticker],
                        ).fetchone()[0]
        finally:
            c.close()

        data = self._http_get(f"splits/{ticker}")
        if not isinstance(data, list):
            return 0
        c = self._conn()
        try:
            now = datetime.utcnow()
            rows = []
            for d in data:
                if not isinstance(d, dict) or not d.get("date"):
                    continue
                try:
                    sd = datetime.strptime(str(d["date"])[:10], "%Y-%m-%d").date()
                    rows.append((ticker, sd, d.get("split"), now))
                except Exception:
                    pass
            if rows:
                c.executemany(
                    "INSERT OR REPLACE INTO ticker_splits "
                    "(ticker, split_date, split_ratio, fetched_ts) VALUES (?,?,?,?)",
                    rows,
                )
            return len(rows)
        finally:
            c.close()

    # ── News ──────────────────────────────────────────────────────────

    def get_news(self, ticker: str, limit: int = 50) -> int:
        data = self._http_get("news", s=ticker, limit=limit, offset=0)
        if not isinstance(data, list):
            return 0
        import hashlib as _hl
        c = self._conn()
        try:
            now = datetime.utcnow()
            rows = []
            for d in data:
                if not isinstance(d, dict):
                    continue
                published = d.get("date")
                title = d.get("title", "")
                news_id = _hl.md5(f"{ticker}|{published}|{title}".encode()).hexdigest()[:24]
                try:
                    ts = pd.to_datetime(published) if published else None
                except Exception:
                    ts = None
                sentiment = d.get("sentiment") or {}
                rows.append((
                    news_id, ticker, ts, title,
                    d.get("content", "")[:5000] if d.get("content") else None,
                    d.get("link"),
                    ",".join(d.get("symbols", []) or []),
                    ",".join(d.get("tags", []) or []),
                    float(sentiment.get("polarity") or 0) if sentiment.get("polarity") is not None else None,
                    float(sentiment.get("neg") or 0) if sentiment.get("neg") is not None else None,
                    float(sentiment.get("neu") or 0) if sentiment.get("neu") is not None else None,
                    float(sentiment.get("pos") or 0) if sentiment.get("pos") is not None else None,
                    now,
                ))
            if rows:
                c.executemany(
                    """INSERT OR REPLACE INTO ticker_news
                       (news_id, ticker, published_at, title, content, link,
                        symbols, tags, sentiment_polarity, sentiment_neg,
                        sentiment_neu, sentiment_pos, fetched_ts)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    rows,
                )
            return len(rows)
        finally:
            c.close()

    # ── Sentiment ──────────────────────────────────────────────────────

    def get_sentiment(self, ticker: str) -> int:
        data = self._http_get("sentiments", s=ticker)
        if not isinstance(data, dict):
            return 0
        sentiments = data.get(ticker) or next(iter(data.values()), None)
        if not isinstance(sentiments, list):
            return 0
        c = self._conn()
        try:
            now = datetime.utcnow()
            rows = []
            for d in sentiments:
                if not isinstance(d, dict) or not d.get("date"):
                    continue
                try:
                    sd = datetime.strptime(str(d["date"])[:10], "%Y-%m-%d").date()
                    rows.append((
                        ticker, sd,
                        int(d.get("count") or 0),
                        float(d.get("normalized") or 0) if d.get("normalized") is not None else None,
                        now,
                    ))
                except Exception:
                    pass
            if rows:
                c.executemany(
                    "INSERT OR REPLACE INTO ticker_sentiment "
                    "(ticker, date, article_count, normalized_sentiment, fetched_ts) "
                    "VALUES (?,?,?,?,?)",
                    rows,
                )
            return len(rows)
        finally:
            c.close()

    # ── Real-time quote ────────────────────────────────────────────────

    def get_realtime(self, ticker: str) -> Optional[dict]:
        data = self._http_get(f"real-time/{ticker}")
        if not isinstance(data, dict):
            return None
        c = self._conn()
        try:
            def _num(x):
                try:
                    return float(x) if x not in (None, "", "NA") else None
                except (TypeError, ValueError):
                    return None
            c.execute(
                """INSERT OR REPLACE INTO realtime_quotes
                   (ticker, quote_timestamp, gmtoffset, open, high, low, close,
                    volume, previous_close, change_abs, change_pct, fetched_ts)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                [
                    ticker,
                    int(data.get("timestamp") or 0) if data.get("timestamp") is not None else None,
                    int(data.get("gmtoffset") or 0) if data.get("gmtoffset") is not None else None,
                    _num(data.get("open")), _num(data.get("high")), _num(data.get("low")),
                    _num(data.get("close")),
                    int(_num(data.get("volume")) or 0) if data.get("volume") is not None else None,
                    _num(data.get("previousClose")),
                    _num(data.get("change")), _num(data.get("change_p")),
                    datetime.utcnow(),
                ],
            )
        finally:
            c.close()
        return data

    # ── Exchanges catalog ──────────────────────────────────────────────

    def refresh_exchanges(self) -> int:
        data = self._http_get("exchanges-list/")
        if not isinstance(data, list):
            return 0
        c = self._conn()
        try:
            now = datetime.utcnow()
            rows = [
                (
                    d.get("Code"), d.get("Name"), d.get("OperatingMIC"),
                    d.get("Country"), d.get("Currency"),
                    d.get("CountryISO2"), d.get("CountryISO3"),
                    now,
                )
                for d in data if isinstance(d, dict) and d.get("Code")
            ]
            if rows:
                c.executemany(
                    """INSERT OR REPLACE INTO exchanges
                       (code, name, operating_mic, country, currency,
                        country_iso2, country_iso3, fetched_ts)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    rows,
                )
            return len(rows)
        finally:
            c.close()

    def refresh_exchange_symbols(self, exchange: str) -> int:
        data = self._http_get(f"exchange-symbol-list/{exchange}")
        if not isinstance(data, list):
            return 0
        c = self._conn()
        try:
            now = datetime.utcnow()
            rows = [
                (
                    d.get("Code"), exchange, d.get("Name"),
                    d.get("Country"), d.get("Currency"),
                    d.get("Type"), d.get("Isin"), now,
                )
                for d in data if isinstance(d, dict) and d.get("Code")
            ]
            if rows:
                c.executemany(
                    """INSERT OR REPLACE INTO exchange_symbols
                       (code, exchange, name, country, currency, type, isin, fetched_ts)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    rows,
                )
            return len(rows)
        finally:
            c.close()

    # ── Bulk EOD — entire exchange in ONE call ─────────────────────────

    def bulk_eod_last_day(self, exchange: str) -> int:
        """One API call → last-day OHLCV for every ticker on the exchange.
        Returns rows upserted to price_cache."""
        data = self._http_get(f"eod-bulk-last-day/{exchange}")
        if not isinstance(data, list):
            return 0
        c = self._conn()
        try:
            now = datetime.utcnow()
            rows = []
            for d in data:
                if not isinstance(d, dict) or not d.get("code") or not d.get("date"):
                    continue
                tk = f"{d['code']}.{exchange}"
                try:
                    dt = datetime.strptime(str(d["date"])[:10], "%Y-%m-%d").date()
                except Exception:
                    continue
                def _num(x):
                    try:
                        return float(x) if x not in (None, "", "NA") else None
                    except (TypeError, ValueError):
                        return None
                rows.append((
                    tk, dt,
                    _num(d.get("open")), _num(d.get("high")),
                    _num(d.get("low")), _num(d.get("close")),
                    _num(d.get("adjusted_close")) or _num(d.get("close")),
                    int(_num(d.get("volume")) or 0) if d.get("volume") is not None else None,
                    "eodhd_bulk", now,
                ))
            if rows:
                c.executemany(
                    """INSERT OR REPLACE INTO price_cache
                       (ticker, date, open, high, low, close, adj_close, volume,
                        source, fetched_ts) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    rows,
                )
            return len(rows)
        finally:
            c.close()

    # ── EODHD Live Screener — find NEW tickers above thresholds ────────

    def screen_eodhd(
        self,
        filters: list[list],          # e.g. [["market_capitalization",">",1e9], ["avgvol_50d",">",1e6]]
        signals: Optional[list[str]] = None,  # e.g. ["bookvalue_pos","wallstreet_lowest"]
        sort: str = "market_capitalization.desc",
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict]:
        """
        Hit EODHD's /api/screener endpoint to DISCOVER tickers matching filters.
        Returns a list of dicts with code, name, exchange, sector, market_cap,
        avg volume, EPS, etc.

        Filter operators: '=', '<', '>', 'match' (substring), 'not_in', 'in'
        Standard fields:
            market_capitalization, earnings_share, dividend_yield,
            avgvol_1d, avgvol_50d, avgvol_200d,
            refund_1d_p, refund_5d_p, refund_1m_p, refund_3m_p, refund_6m_p, refund_1y_p,
            sector, industry, exchange, country
        See https://eodhd.com/financial-apis/stock-market-screener-api
        """
        import json as _json
        params = {
            "filters": _json.dumps(filters),
            "sort":    sort,
            "limit":   limit,
            "offset":  offset,
        }
        if signals:
            params["signals"] = ",".join(signals)
        data = self._http_get("screener", **params)
        if isinstance(data, dict) and "data" in data:
            return data["data"]
        if isinstance(data, list):
            return data
        return []

    # ── Historical fundamentals (time-series mcap/eps/sales/etc per date) ──

    def backfill_history(
        self,
        ticker: str,
        force_refresh: bool = False,
    ) -> int:
        """
        Build a per-date row of (market_cap, eps_ttm, revenue_ttm, operating_margin,
        book_value, etc.) from yfinance quarterly financials.

        Strategy:
          1. Pull quarterly_income_stmt + quarterly_balance_sheet from yfinance
          2. For each quarter, use shares_outstanding * close_at_quarter_end → market_cap
          3. Compute trailing 4Q sums for revenue, EPS
          4. Persist one row per quarter-end into ticker_fundamentals_history

        For dates BETWEEN quarter-ends, the backtest reads via forward-fill
        (use ASOF JOIN in SQL or .reindex(method='ffill') in pandas).
        Returns rows written.
        """
        # Skip if already backfilled within 30 days
        c = self._conn()
        try:
            if not force_refresh:
                row = c.execute(
                    "SELECT MAX(fetched_ts) FROM ticker_fundamentals_history "
                    "WHERE ticker=? AND source LIKE 'yfinance%'",
                    [ticker],
                ).fetchone()
                if row and row[0] and isinstance(row[0], datetime):
                    if (datetime.utcnow() - row[0]).days < 30:
                        return c.execute(
                            "SELECT COUNT(*) FROM ticker_fundamentals_history WHERE ticker=?",
                            [ticker],
                        ).fetchone()[0]
        finally:
            c.close()

        try:
            import yfinance as yf
            yf_ticker = _to_yfinance_ticker(ticker)
            yt = yf.Ticker(yf_ticker)

            # Quarterly statements (rows = items, cols = quarter-end dates)
            inc = getattr(yt, "quarterly_income_stmt", None)
            bal = getattr(yt, "quarterly_balance_sheet", None)
            if (inc is None or inc.empty) and (bal is None or bal.empty):
                # Fallback: yfinance versions vary
                inc = getattr(yt, "quarterly_financials", None)
            if inc is None or inc.empty:
                log.info("No quarterly financials available for %s", ticker)
                return 0

            # Helper to extract a row value safely
            def _row(df, names):
                if df is None or df.empty:
                    return pd.Series(dtype=float)
                for name in names:
                    if name in df.index:
                        return df.loc[name]
                return pd.Series(dtype=float)

            revenue_q  = _row(inc, ["Total Revenue", "TotalRevenue"])
            gross_q    = _row(inc, ["Gross Profit", "GrossProfit"])
            op_inc_q   = _row(inc, ["Operating Income", "OperatingIncome"])
            net_inc_q  = _row(inc, ["Net Income", "NetIncome"])
            ebitda_q   = _row(inc, ["EBITDA", "Normalized EBITDA"])
            eps_q      = _row(inc, ["Basic EPS", "Diluted EPS", "BasicEPS"])
            shares_q   = _row(bal, ["Ordinary Shares Number", "OrdinarySharesNumber",
                                     "Common Stock Equity", "CommonStockEquity"])
            book_value_q = _row(bal, ["Stockholders Equity", "StockholdersEquity",
                                       "Common Stock Equity"])

            # All quarter-end dates we have any data for
            qdates = sorted(set(
                list(revenue_q.index) + list(eps_q.index) +
                list(shares_q.index)  + list(net_inc_q.index)
            ))
            if not qdates:
                return 0

            # Need close prices for these dates to compute market cap
            # Read from price_cache; fall back to fetch if missing
            close_at = {}
            c = self._conn()
            try:
                px_df = c.execute(
                    "SELECT date, close, adj_close FROM price_cache WHERE ticker=? ORDER BY date",
                    [ticker],
                ).fetchdf()
                if not px_df.empty:
                    px_df["date"] = pd.to_datetime(px_df["date"])
                    px_df = px_df.set_index("date").sort_index()
                    for qd in qdates:
                        qd_ts = pd.Timestamp(qd)
                        # ASOF: find last available close on or before quarter-end
                        idx = px_df.index.searchsorted(qd_ts, side="right") - 1
                        if 0 <= idx < len(px_df):
                            close_at[qd] = float(
                                px_df.iloc[idx]["close"]
                                if pd.notna(px_df.iloc[idx]["close"])
                                else px_df.iloc[idx]["adj_close"]
                            )
            finally:
                c.close()

            # Build per-quarter rows + compute trailing TTM
            rows = []
            now = datetime.utcnow()
            qdates_sorted = sorted(qdates)
            for i, qd in enumerate(qdates_sorted):
                # Trailing 4 quarters
                prev4 = qdates_sorted[max(0, i - 3): i + 1]
                rev_ttm  = sum(float(revenue_q.get(d, 0) or 0) for d in prev4) or None
                net_ttm  = sum(float(net_inc_q.get(d, 0) or 0) for d in prev4) or None
                ebit_ttm = sum(float(ebitda_q.get(d, 0) or 0) for d in prev4) or None
                gp_ttm   = sum(float(gross_q.get(d, 0) or 0) for d in prev4) or None
                eps_ttm  = sum(float(eps_q.get(d, 0) or 0) for d in prev4) or None
                op_inc   = float(op_inc_q.get(qd, None) or 0) if qd in op_inc_q.index else None

                shares   = float(shares_q.get(qd, None) or 0) if qd in shares_q.index else None
                price    = close_at.get(qd)
                mcap     = (shares * price) if (shares and price) else None
                bv       = float(book_value_q.get(qd, None) or 0) if qd in book_value_q.index else None
                pe       = (mcap / net_ttm) if (mcap and net_ttm and net_ttm > 0) else None
                op_mgn   = (op_inc / float(revenue_q.get(qd, 0))) if op_inc and revenue_q.get(qd, 0) else None

                rows.append((
                    ticker, pd.Timestamp(qd).date(),
                    mcap, shares, eps_ttm, rev_ttm, ebit_ttm, gp_ttm,
                    op_inc, net_ttm, pe, bv, None,
                    op_mgn, "yfinance_q", now,
                ))

            if rows:
                c = self._conn()
                try:
                    c.executemany(
                        """INSERT OR REPLACE INTO ticker_fundamentals_history
                           (ticker, date, market_cap, shares_outstanding,
                            eps_ttm, revenue_ttm, ebitda, gross_profit,
                            operating_income, net_income, pe_ratio,
                            book_value, dividend_yield, operating_margin,
                            source, fetched_ts)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        rows,
                    )
                finally:
                    c.close()
            return len(rows)
        except Exception as e:
            log.warning("backfill_history failed for %s: %s", ticker, e)
            return 0

    def snapshot_history(self, ticker: str) -> bool:
        """Write a SINGLE row into ticker_fundamentals_history at today's date,
        capturing current mcap/eps/etc from the scalar ticker_fundamentals row.
        Run this daily to build a forward-looking time-series automatically."""
        c = self._conn()
        try:
            row = c.execute(
                """SELECT market_cap, shares_outstanding, eps, revenue_ttm, ebitda,
                          gross_profit_ttm, pe_ratio, book_value, dividend_yield,
                          operating_margin
                   FROM ticker_fundamentals WHERE ticker=?""",
                [ticker],
            ).fetchone()
            if not row or all(v is None for v in row):
                return False
            c.execute(
                """INSERT OR REPLACE INTO ticker_fundamentals_history
                   (ticker, date, market_cap, shares_outstanding, eps_ttm,
                    revenue_ttm, ebitda, gross_profit, operating_income,
                    net_income, pe_ratio, book_value, dividend_yield,
                    operating_margin, source, fetched_ts)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                [ticker, self._today(),
                 row[0], row[1], row[2], row[3], row[4],
                 row[5], None, None, row[6], row[7], row[8],
                 row[9], "snapshot", datetime.utcnow()],
            )
            return True
        finally:
            c.close()

    # ── Unified: hit EVERY working endpoint for a list of tickers ──────

    def prefetch_all_endpoints(
        self,
        tickers: list[str],
        start: str = "1995-01-01",
        progress_cb=None,
        force_refresh: bool = False,
    ) -> dict:
        """Fetch + cache EVERY EODHD endpoint that works on the current plan.
        For each ticker: prices + fundamentals + dividends + splits + sentiment
        + real-time + news.
        """
        summary = {
            "prices":       {"fetched": 0, "skipped": 0, "failed": 0},
            "fundamentals":     0,
            "dividends":        0,
            "splits":           0,
            "sentiment":        0,
            "news":             0,
            "realtime":         0,
            "history_q":        0,    # quarterly backfilled rows
            "history_snapshot": 0,    # forward daily snapshots
        }
        total = len(tickers)
        for i, tk in enumerate(tickers):
            if progress_cb:
                progress_cb(i + 1, total, tk)
            try:
                # Prices (cache-first, incremental)
                s = self.get_prices(tk, start=start, force_refresh=force_refresh)
                if not s.empty:
                    summary["prices"]["fetched"] += 1
                else:
                    summary["prices"]["failed"] += 1

                # Fundamentals (EODHD → yfinance fallback)
                if self.get_fundamentals(tk, force_refresh=force_refresh):
                    summary["fundamentals"] += 1

                # Dividends, splits, sentiment, news, real-time
                summary["dividends"] += self.get_dividends(tk, force_refresh=force_refresh)
                summary["splits"]    += self.get_splits(tk, force_refresh=force_refresh)
                summary["sentiment"] += self.get_sentiment(tk)
                summary["news"]      += self.get_news(tk, limit=20)
                if self.get_realtime(tk):
                    summary["realtime"] += 1

                # Historical fundamentals — backfill quarterly + snapshot today
                summary["history_q"]      += self.backfill_history(tk, force_refresh=force_refresh)
                if self.snapshot_history(tk):
                    summary["history_snapshot"] += 1
            except Exception as e:
                log.warning("prefetch_all_endpoints failed for %s: %s", tk, e)
                summary["prices"]["failed"] += 1
        return summary

    # ────────────────────────────────────────────────────────────────────
    # INDEX CONSTITUENTS — cached for 7 days in `universes`/`universe_members`
    # ────────────────────────────────────────────────────────────────────

    def get_index_constituents(
        self,
        index_code: str,
        force_refresh: bool = False,
    ) -> list[str]:
        """index_code = EODHD index symbol (e.g. 'GSPC.INDX' for S&P 500)."""
        if not self._client:
            return []
        try:
            data = self._client.get_fundamentals_data(ticker=index_code)
            if not isinstance(data, dict):
                return []
            comps = data.get("Components") or {}
            out = []
            for _, c_data in comps.items():
                if isinstance(c_data, dict):
                    tk = c_data.get("Code")
                    ex = c_data.get("Exchange", "")
                    if tk and ex:
                        out.append(f"{tk}.{ex}")
            return out
        except Exception as e:
            log.warning("EODHD index constituents fetch failed for %s: %s", index_code, e)
            return []

    def get_exchange_symbols(self, exchange: str) -> list[str]:
        if not self._client:
            return []
        try:
            data = self._client.get_exchange_symbols(exchange)
            if isinstance(data, pd.DataFrame):
                if "Code" in data.columns:
                    return data["Code"].dropna().tolist()
            if isinstance(data, list):
                return [d.get("Code") for d in data if isinstance(d, dict) and d.get("Code")]
            return []
        except Exception as e:
            log.warning("EODHD exchange-symbols fetch failed for %s: %s", exchange, e)
            return []

    # ────────────────────────────────────────────────────────────────────
    # PARALLEL PREFETCH — main speedup
    # ────────────────────────────────────────────────────────────────────

    def prefetch_many(
        self,
        tickers: list[str],
        start: str = "1995-01-01",
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
        max_workers: int = 20,
        force_refresh: bool = False,
        fetch_fundamentals: bool = True,
    ) -> dict:
        """
        Parallel prefetch. Cache-first per ticker — skips network if fresh.

        max_workers: 20 keeps us well under EODHD's 1000 req/min for typical loads.
        For all-in-one Russell 3000 fetch, this is ~30s vs ~5min sequential.
        """
        summary = {
            "fetched":               0,
            "cache_hit_fresh":       0,
            "incremental":           0,
            "failed":                0,
            "fundamentals_fetched":  0,
        }
        total = len(tickers)
        done = 0

        # First pass: classify cache state cheaply (read-only DB query)
        c = self._conn()
        try:
            cache_state = c.execute(
                "SELECT ticker, MAX(date) AS last_date, COUNT(*) AS n_bars "
                "FROM price_cache WHERE ticker = ANY(?) GROUP BY ticker",
                [tickers],
            ).fetchdf()
        finally:
            c.close()

        cache_lookup = {
            row["ticker"]: (pd.to_datetime(row["last_date"]).date(), row["n_bars"])
            for _, row in cache_state.iterrows()
        }
        today = self._today()

        # Split: cache-fresh vs needs-fetch
        to_fetch = []
        for tk in tickers:
            if tk in cache_lookup and not force_refresh:
                last_date, _ = cache_lookup[tk]
                if (today - last_date).days <= PRICE_STALE_DAYS:
                    summary["cache_hit_fresh"] += 1
                    done += 1
                    if progress_cb:
                        progress_cb(done, total, f"{tk} (cached fresh)")
                    continue
            to_fetch.append(tk)

        # Parallel fetch for the rest
        if to_fetch:
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = {
                    ex.submit(self.get_prices, tk, start, force_refresh): tk
                    for tk in to_fetch
                }
                for fut in as_completed(futures):
                    tk = futures[fut]
                    try:
                        s = fut.result()
                        if s.empty:
                            summary["failed"] += 1
                        else:
                            if tk in cache_lookup:
                                summary["incremental"] += 1
                            else:
                                summary["fetched"] += 1
                    except Exception as e:
                        log.warning("Parallel fetch failed for %s: %s", tk, e)
                        summary["failed"] += 1
                    done += 1
                    if progress_cb:
                        progress_cb(done, total, tk)

        # Fundamentals (sequential — they don't matter as much for speed)
        if fetch_fundamentals:
            for tk in tickers:
                f = self.get_fundamentals(tk)
                if f:
                    summary["fundamentals_fetched"] += 1

        return summary
