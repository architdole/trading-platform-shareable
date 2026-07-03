"""
universe_provider.py — Point-in-time universe construction across global markets.

Fetches index constituents and top-by-market-cap lists from EODHD, caches them in
DuckDB, and exposes a clean API to the strategy layer:

    from universe_provider import UniverseProvider
    up = UniverseProvider(eodhd_key=..., db_path="hf_momentum_v9.duckdb")
    tickers = up.get_universe("SP500")               # current S&P 500
    tickers = up.get_universe("RUSSELL3000")          # Russell 3000
    tickers = up.get_universe("NIFTY500")             # current Nifty 500
    tickers = up.get_top_n_by_mcap(exchange="NSE", n=1000)  # Top 1000 India

DB tables:
    universes
        universe_id   TEXT PRIMARY KEY  (e.g. "SP500@2024-01-01")
        universe_code TEXT              (e.g. "SP500")
        asof_date     DATE
        n_members     INTEGER
        source        TEXT              ("eodhd_index", "eodhd_mcap_top_n")
        fetched_ts    TIMESTAMP

    universe_members
        universe_id   TEXT
        ticker        TEXT
        weight        DOUBLE            (NULL for equal-weight)
        sector        TEXT
        market_cap    DOUBLE
        PRIMARY KEY (universe_id, ticker)

    ticker_fundamentals
        ticker        TEXT PRIMARY KEY
        exchange      TEXT
        name          TEXT
        sector        TEXT
        industry      TEXT
        market_cap    DOUBLE
        currency      TEXT
        country       TEXT
        first_listed  DATE
        delisted_date DATE
        updated_ts    TIMESTAMP

Caching policy: 7 days for index constituents (they don't change often), 1 day for
top-N market-cap lists (mcap rankings shift with prices).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

import duckdb
import pandas as pd
import requests

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Index registry — maps friendly names to EODHD index codes.
# EODHD format: <SYMBOL>.INDX  e.g. "GSPC.INDX" for S&P 500.
# ─────────────────────────────────────────────────────────────────────────────

INDEX_REGISTRY: dict[str, dict] = {
    # United States
    "SP500":         {"code": "GSPC.INDX",  "label": "S&P 500",            "region": "US"},
    "SP100":         {"code": "OEX.INDX",   "label": "S&P 100",            "region": "US"},
    "NASDAQ100":     {"code": "NDX.INDX",   "label": "Nasdaq 100",         "region": "US"},
    "NASDAQ_COMP":   {"code": "IXIC.INDX",  "label": "Nasdaq Composite",   "region": "US"},
    "DOW30":         {"code": "DJI.INDX",   "label": "Dow Jones 30",       "region": "US"},
    "RUSSELL1000":   {"code": "RUI.INDX",   "label": "Russell 1000",       "region": "US"},
    "RUSSELL2000":   {"code": "RUT.INDX",   "label": "Russell 2000",       "region": "US"},
    "RUSSELL3000":   {"code": "RUA.INDX",   "label": "Russell 3000",       "region": "US"},

    # India
    "NIFTY50":       {"code": "NSEI.INDX",  "label": "Nifty 50",           "region": "India"},
    "NIFTY100":      {"code": "NIFTY100.INDX", "label": "Nifty 100",       "region": "India"},
    "NIFTY200":      {"code": "NIFTY200.INDX", "label": "Nifty 200",       "region": "India"},
    "NIFTY500":      {"code": "NIFTY500.INDX", "label": "Nifty 500",       "region": "India"},
    "BSE_SENSEX":    {"code": "SENSEX.INDX","label": "BSE Sensex 30",      "region": "India"},
    "BSE100":        {"code": "BSE100.INDX","label": "BSE 100",            "region": "India"},
    "BSE500":        {"code": "BSE500.INDX","label": "BSE 500",            "region": "India"},

    # Sectoral (India)
    "NIFTY_BANK":    {"code": "NSEBANK.INDX","label": "Nifty Bank",        "region": "India"},
    "NIFTY_IT":      {"code": "CNXIT.INDX", "label": "Nifty IT",           "region": "India"},
    "NIFTY_PHARMA":  {"code": "CNXPHARMA.INDX","label": "Nifty Pharma",    "region": "India"},
    "NIFTY_FMCG":    {"code": "CNXFMCG.INDX","label": "Nifty FMCG",        "region": "India"},
    "NIFTY_AUTO":    {"code": "CNXAUTO.INDX","label": "Nifty Auto",        "region": "India"},

    # United Kingdom
    "FTSE100":       {"code": "FTSE.INDX",  "label": "FTSE 100",           "region": "UK"},
    "FTSE250":       {"code": "MCX.INDX",   "label": "FTSE 250",           "region": "UK"},

    # Europe
    "DAX":           {"code": "GDAXI.INDX", "label": "DAX (Germany)",      "region": "Europe"},
    "CAC40":         {"code": "FCHI.INDX",  "label": "CAC 40 (France)",    "region": "Europe"},
    "STOXX50":       {"code": "STOXX50E.INDX","label": "Euro STOXX 50",    "region": "Europe"},

    # Asia-Pacific
    "NIKKEI225":     {"code": "N225.INDX",  "label": "Nikkei 225",         "region": "Japan"},
    "HSI":           {"code": "HSI.INDX",   "label": "Hang Seng",          "region": "Hong Kong"},
    "ASX200":        {"code": "AXJO.INDX",  "label": "ASX 200",            "region": "Australia"},
    "KOSPI":         {"code": "KS11.INDX",  "label": "KOSPI",              "region": "Korea"},

    # Synthetic — built locally, not fetched.
    # EODHD official suffix for NSE India is `.NSE` (XNSE is the ISO MIC code, NOT the API path).
    "TOP_1000_INDIA_MCAP": {"code": "__TOP_N__", "label": "Top 1000 India by Market Cap",
                            "region": "India", "synthetic": True, "n": 1000, "exchange": "NSE"},
    "TOP_500_US_MCAP":     {"code": "__TOP_N__", "label": "Top 500 US by Market Cap",
                            "region": "US",    "synthetic": True, "n": 500,  "exchange": "US"},
}


def list_indices(region: Optional[str] = None) -> list[dict]:
    """Return [{code, label, region}, ...] — filtered to region if given."""
    out = []
    for code, meta in INDEX_REGISTRY.items():
        if region and meta.get("region") != region:
            continue
        out.append({"universe_code": code, **meta})
    return out


def regions() -> list[str]:
    return sorted({m["region"] for m in INDEX_REGISTRY.values()})


# ─────────────────────────────────────────────────────────────────────────────
# DB schema init
# ─────────────────────────────────────────────────────────────────────────────

def init_universe_tables(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS universes (
        universe_id   TEXT PRIMARY KEY,
        universe_code TEXT,
        asof_date     DATE,
        n_members     INTEGER,
        source        TEXT,
        fetched_ts    TIMESTAMP
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS universe_members (
        universe_id   TEXT,
        ticker        TEXT,
        weight        DOUBLE,
        sector        TEXT,
        market_cap    DOUBLE,
        PRIMARY KEY (universe_id, ticker)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS ticker_fundamentals (
        ticker             TEXT PRIMARY KEY,
        exchange           TEXT,
        name               TEXT,
        description        TEXT,
        type               TEXT,
        sector             TEXT,
        industry           TEXT,
        gic_sector         TEXT,
        gic_industry       TEXT,
        gic_sub_industry   TEXT,
        country            TEXT,
        country_iso        TEXT,
        currency           TEXT,
        market_cap         DOUBLE,
        shares_outstanding DOUBLE,
        shares_float       DOUBLE,
        employees          INTEGER,
        pe_ratio           DOUBLE,
        forward_pe         DOUBLE,
        peg_ratio          DOUBLE,
        dividend_yield     DOUBLE,
        payout_ratio       DOUBLE,
        beta               DOUBLE,
        high_52w           DOUBLE,
        low_52w            DOUBLE,
        sma_50             DOUBLE,
        sma_200            DOUBLE,
        profit_margin      DOUBLE,
        operating_margin   DOUBLE,
        return_on_assets   DOUBLE,
        return_on_equity   DOUBLE,
        eps                DOUBLE,
        book_value         DOUBLE,
        revenue_ttm        DOUBLE,
        gross_profit_ttm   DOUBLE,
        ebitda             DOUBLE,
        first_listed       DATE,
        ipo_date           DATE,
        delisted_date      DATE,
        is_delisted        BOOLEAN,
        isin               TEXT,
        cusip              TEXT,
        fiscal_year_end    TEXT,
        web_url            TEXT,
        logo_url           TEXT,
        raw_json           TEXT,
        updated_ts         TIMESTAMP
    )""")
    # Migrate older databases
    for ddl in (
        "ALTER TABLE ticker_fundamentals ADD COLUMN description TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN type TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN gic_sector TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN gic_industry TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN gic_sub_industry TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN country_iso TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN shares_outstanding DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN shares_float DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN employees INTEGER",
        "ALTER TABLE ticker_fundamentals ADD COLUMN pe_ratio DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN forward_pe DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN peg_ratio DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN dividend_yield DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN payout_ratio DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN beta DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN high_52w DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN low_52w DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN sma_50 DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN sma_200 DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN profit_margin DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN operating_margin DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN return_on_assets DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN return_on_equity DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN eps DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN book_value DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN revenue_ttm DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN gross_profit_ttm DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN ebitda DOUBLE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN ipo_date DATE",
        "ALTER TABLE ticker_fundamentals ADD COLUMN is_delisted BOOLEAN",
        "ALTER TABLE ticker_fundamentals ADD COLUMN isin TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN cusip TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN fiscal_year_end TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN web_url TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN logo_url TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN raw_json TEXT",
        "ALTER TABLE ticker_fundamentals ADD COLUMN fundamentals_source TEXT",
    ):
        try:
            conn.execute(ddl)
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# EODHD client
# ─────────────────────────────────────────────────────────────────────────────

_BASE = "https://eodhd.com/api"


# ─────────────────────────────────────────────────────────────────────────────
# Free fallback for index constituents — Wikipedia + iShares ETF holdings.
# Used when EODHD's fundamentals endpoint 403s (the standard EOD-only plan).
# ─────────────────────────────────────────────────────────────────────────────

# Wikipedia tables: (URL, table_index, ticker_column, eodhd_suffix)
_WIKI_INDEX_SOURCES: dict[str, dict] = {
    "SP500": {
        "url":     "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "table":   0, "col": "Symbol", "suffix": "US",
    },
    "NASDAQ100": {
        "url":     "https://en.wikipedia.org/wiki/Nasdaq-100",
        "table":   4, "col": "Symbol", "suffix": "US",  # table index varies; we try several
    },
    "DOW30": {
        "url":     "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average",
        "table":   2, "col": "Symbol", "suffix": "US",
    },
    "NIFTY50": {
        "url":     "https://en.wikipedia.org/wiki/NIFTY_50",
        "table":   2, "col": "Symbol", "suffix": "NSE",
    },
    "FTSE100": {
        "url":     "https://en.wikipedia.org/wiki/FTSE_100_Index",
        "table":   4, "col": "Ticker", "suffix": "LSE",
    },
    "DAX": {
        "url":     "https://en.wikipedia.org/wiki/DAX",
        "table":   4, "col": "Ticker", "suffix": "XETRA",
    },
}

# stockanalysis.com ETF holdings pages — clean HTML tables, no bot block.
# Russell family + others go via their tracking iShares ETF.
_STOCKANALYSIS_ETF_SOURCES: dict[str, str] = {
    "RUSSELL1000": "https://stockanalysis.com/etf/iwb/holdings/",
    "RUSSELL2000": "https://stockanalysis.com/etf/iwm/holdings/",
    "RUSSELL3000": "https://stockanalysis.com/etf/iwv/holdings/",
    "MIDCAP400":   "https://stockanalysis.com/etf/ijh/holdings/",   # iShares S&P MidCap 400
    "SMALLCAP600": "https://stockanalysis.com/etf/ijr/holdings/",
}

# stockanalysis.com index-list pages
_STOCKANALYSIS_INDEX_SOURCES: dict[str, str] = {
    "SP500":     "https://stockanalysis.com/list/sp-500-stocks/",
    "NASDAQ100": "https://stockanalysis.com/list/nasdaq-100-stocks/",
}


def _free_constituents_fallback(universe_code: str) -> list[tuple]:
    """Try Wikipedia first, then iShares holdings CSV.
    Returns list of (ticker, weight, sector, market_cap)."""
    # Wikipedia path
    wiki = _WIKI_INDEX_SOURCES.get(universe_code)
    if wiki:
        try:
            tables = pd.read_html(wiki["url"], storage_options={"User-Agent": "Mozilla/5.0"})
            # Try the specified table first, fall back to scanning if column name not found
            candidates = [wiki["table"]] + [i for i in range(len(tables)) if i != wiki["table"]]
            for tidx in candidates:
                if tidx >= len(tables):
                    continue
                df = tables[tidx]
                # Find a column that looks like the ticker col
                ticker_col = None
                for c in df.columns:
                    name = str(c).strip().lower()
                    if name in ("symbol", "ticker", "code", "stock symbol"):
                        ticker_col = c
                        break
                if not ticker_col:
                    continue
                tickers = df[ticker_col].dropna().astype(str).str.strip().tolist()
                if len(tickers) < 10:
                    continue
                # Normalize and append the EODHD suffix
                out = []
                sector_col = next((c for c in df.columns
                                    if str(c).strip().lower() in ("sector", "gics sector", "industry")), None)
                for i, tk in enumerate(tickers):
                    if not tk or tk.lower() in ("nan", "none"):
                        continue
                    # NSE Wikipedia listings sometimes have a trailing space or note
                    tk = tk.split(" ")[0].replace(".", "-")
                    sym = f"{tk}.{wiki['suffix']}"
                    sector = ""
                    if sector_col is not None:
                        try:
                            sector = str(df[sector_col].iloc[i])
                        except Exception:
                            pass
                    out.append((sym, None, sector, None))
                if out:
                    log.info("Wikipedia fallback: %s → %d tickers", universe_code, len(out))
                    return out
        except Exception as e:
            log.warning("Wikipedia fallback failed for %s: %s", universe_code, e)

    # stockanalysis.com path — ETF holdings or list pages
    sa_url = (_STOCKANALYSIS_ETF_SOURCES.get(universe_code) or
              _STOCKANALYSIS_INDEX_SOURCES.get(universe_code))
    if sa_url:
        try:
            tables = pd.read_html(sa_url, storage_options={"User-Agent": "Mozilla/5.0"})
            for df in tables:
                # Find ticker column — stockanalysis uses "Symbol"
                tk_col = next((c for c in df.columns
                               if str(c).strip().lower() in ("symbol","ticker")), None)
                if not tk_col:
                    continue
                # Find sector column if present
                sec_col = next((c for c in df.columns
                                 if str(c).strip().lower() in
                                 ("sector","gics sector","industry")), None)
                out = []
                for _, row in df.iterrows():
                    tk = str(row[tk_col]).strip()
                    if not tk or tk.lower() in ("nan","-","—","cash") or "*" in tk:
                        continue
                    out.append((
                        f"{tk}.US",
                        None,
                        str(row[sec_col]).strip() if sec_col else "",
                        None,
                    ))
                if len(out) >= 20:
                    log.info("stockanalysis.com fallback: %s → %d tickers",
                             universe_code, len(out))
                    return out
        except Exception as e:
            log.warning("stockanalysis fallback failed for %s: %s", universe_code, e)

    return []


def _eodhd_get(path: str, api_key: str, **params) -> dict | list | None:
    if not api_key:
        raise RuntimeError("EODHD API key not configured.")
    params["api_token"] = api_key
    params["fmt"] = "json"
    url = f"{_BASE}/{path}"
    try:
        r = requests.get(url, params=params, timeout=20)
        if r.status_code != 200:
            log.warning("EODHD %s → %d: %s", path, r.status_code, r.text[:200])
            return None
        return r.json()
    except Exception as e:
        log.exception("EODHD request failed for %s: %s", path, e)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Provider
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class UniverseProvider:
    eodhd_key: str = ""
    db_path:   str = "hf_momentum_v9.duckdb"
    # Freshness windows
    index_ttl_days:  int = 7
    mcap_ttl_days:   int = 1

    def _conn(self) -> duckdb.DuckDBPyConnection:
        c = duckdb.connect(self.db_path)
        init_universe_tables(c)
        return c

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def get_universe(self, code: str, force_refresh: bool = False) -> list[str]:
        """Return the ticker list for a registered universe. Cache-aware."""
        if code not in INDEX_REGISTRY:
            raise KeyError(f"Unknown universe {code!r}. Valid: {sorted(INDEX_REGISTRY)}")
        meta = INDEX_REGISTRY[code]
        # Synthetic universes (top-N by mcap)
        if meta.get("synthetic"):
            return self.get_top_n_by_mcap(
                exchange=meta["exchange"], n=meta["n"],
                code=code, force_refresh=force_refresh,
            )
        return self._get_index_constituents(code, meta["code"], force_refresh)

    def get_top_n_by_mcap(
        self,
        exchange: str,
        n: int,
        code: Optional[str] = None,
        force_refresh: bool = False,
    ) -> list[str]:
        """Return top-N tickers by market cap for a given exchange (e.g. 'NSE', 'US')."""
        code = code or f"TOP_{n}_{exchange}_MCAP"
        cached = self._read_cache(code, self.mcap_ttl_days) if not force_refresh else None
        if cached is not None:
            return cached
        log.info("Fetching all symbols for exchange=%s …", exchange)
        symbols = self._fetch_exchange_symbols(exchange)
        if not symbols:
            log.warning("No symbols for exchange=%s — falling back to stale cache.", exchange)
            return self._read_cache(code, ttl_days=10_000) or []
        log.info("Got %d symbols. Fetching fundamentals (this may take a while)…", len(symbols))
        rows = []
        for i, sym in enumerate(symbols):
            tk = f"{sym}.{exchange}"
            f = self._fetch_fundamentals(tk)
            if f and f.get("market_cap"):
                rows.append((tk, f["market_cap"], f.get("sector", "")))
            if (i + 1) % 100 == 0:
                log.info("  fundamentals fetched: %d / %d", i + 1, len(symbols))
            time.sleep(0.05)  # gentle rate-limit
        rows.sort(key=lambda r: r[1] or 0, reverse=True)
        top = rows[:n]
        self._write_cache(
            code=code,
            members=[(t, None, sec, mcap) for t, mcap, sec in top],
            source="eodhd_mcap_top_n",
        )
        return [t for t, _, _ in top]

    # ─────────────────────────────────────────────────────────────────────
    # Internals
    # ─────────────────────────────────────────────────────────────────────

    def _get_index_constituents(
        self,
        code: str,
        eodhd_code: str,
        force_refresh: bool = False,
    ) -> list[str]:
        cached = self._read_cache(code, self.index_ttl_days) if not force_refresh else None
        if cached is not None:
            return cached
        log.info("Fetching index constituents for %s (%s) …", code, eodhd_code)
        # 1) Try EODHD fundamentals endpoint
        data = _eodhd_get(f"fundamentals/{eodhd_code}", self.eodhd_key)
        if data and isinstance(data, dict):
            comps = data.get("Components") or {}
            if comps:
                members = []
                for _, c in comps.items():
                    if isinstance(c, dict):
                        tk = c.get("Code")
                        ex = c.get("Exchange", "")
                        if tk and ex:
                            members.append((f"{tk}.{ex}", None, c.get("Sector", ""), None))
                if members:
                    self._write_cache(code=code, members=members, source="eodhd_index")
                    return [m[0] for m in members]

        # 2) Fallback: Wikipedia / iShares — free, doesn't need fundamentals add-on
        log.info("EODHD constituents unavailable for %s — trying free fallbacks", code)
        members = _free_constituents_fallback(code)
        if members:
            self._write_cache(code=code, members=members, source="wiki_ishares")
            log.info("Got %d members for %s from free fallback", len(members), code)
            return [m[0] for m in members]

        log.warning("All sources failed for %s — using stale cache if any.", eodhd_code)
        return self._read_cache(code, ttl_days=10_000) or []

    def _fetch_exchange_symbols(self, exchange: str) -> list[str]:
        data = _eodhd_get(f"exchange-symbol-list/{exchange}", self.eodhd_key)
        if not data:
            return []
        if isinstance(data, list):
            return [d.get("Code") for d in data if isinstance(d, dict) and d.get("Code")]
        return []

    def _fetch_fundamentals(self, ticker: str) -> Optional[dict]:
        data = _eodhd_get(f"fundamentals/{ticker}", self.eodhd_key)
        if not data:
            return None
        general = data.get("General", {}) or {}
        highlights = data.get("Highlights", {}) or {}

        def _parse_date(d):
            if not d:
                return None
            try:
                return datetime.strptime(str(d)[:10], "%Y-%m-%d").date()
            except Exception:
                return None

        return {
            "ticker":        ticker,
            "name":          general.get("Name"),
            "exchange":      general.get("Exchange"),
            "sector":        general.get("Sector"),
            "industry":      general.get("Industry"),
            "market_cap":    highlights.get("MarketCapitalization"),
            "currency":      general.get("CurrencyCode"),
            "country":       general.get("CountryName"),
            "first_listed":  _parse_date(general.get("IPODate")),
            "delisted_date": _parse_date(general.get("DelistedDate")),
        }

    def save_fundamentals(self, fund: dict) -> None:
        """Persist a fundamentals row to ticker_fundamentals."""
        c = self._conn()
        try:
            c.execute(
                """INSERT OR REPLACE INTO ticker_fundamentals
                   (ticker, exchange, name, sector, industry, market_cap,
                    currency, country, first_listed, delisted_date, updated_ts)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                [fund.get("ticker"), fund.get("exchange"), fund.get("name"),
                 fund.get("sector"), fund.get("industry"), fund.get("market_cap"),
                 fund.get("currency"), fund.get("country"),
                 fund.get("first_listed"), fund.get("delisted_date"),
                 datetime.utcnow()],
            )
        finally:
            c.close()

    def get_listing_info(self, ticker: str) -> dict:
        """Return cached fundamentals row for a ticker (or empty dict)."""
        c = self._conn()
        try:
            row = c.execute(
                "SELECT ticker, exchange, name, sector, industry, market_cap, "
                "currency, country, first_listed, delisted_date "
                "FROM ticker_fundamentals WHERE ticker=?",
                [ticker],
            ).fetchone()
            if not row:
                return {}
            keys = ["ticker","exchange","name","sector","industry","market_cap",
                    "currency","country","first_listed","delisted_date"]
            return dict(zip(keys, row))
        finally:
            c.close()

    # ─────────────────────────────────────────────────────────────────────
    # Bulk price prefetch — pulls all tickers in a universe and caches
    # in DuckDB price_cache. PIT correct: also fills first_listed /
    # delisted_date in ticker_fundamentals.
    # ─────────────────────────────────────────────────────────────────────

    def prefetch_universe(
        self,
        tickers: list[str],
        start: str = "1995-01-01",
        progress_cb=None,
        force_refresh: bool = False,
        rate_sleep: float = 0.0,   # ignored — parallel client handles rate-limiting
    ) -> dict:
        """
        Cache-first parallel prefetch via the official EODHD library.
        Skips tickers that already exist in price_cache and are fresh
        (last_date >= today − 1 day). Only fetches incremental ranges
        for stale tickers; full history for new tickers.

        Returns summary dict.
        """
        import eodhd_client as _ec
        client = _ec.CachedEODHD(api_key=self.eodhd_key, db_path=self.db_path)
        summary = client.prefetch_many(
            tickers=tickers,
            start=start,
            progress_cb=progress_cb,
            force_refresh=force_refresh,
            fetch_fundamentals=True,
        )
        # Map to legacy key names for back-compat
        return {
            "fetched":              summary.get("fetched", 0) + summary.get("incremental", 0),
            "skipped_cached":       summary.get("cache_hit_fresh", 0),
            "failed":               summary.get("failed", 0),
            "listing_dates_filled": summary.get("fundamentals_fetched", 0),
            "_detailed":            summary,
        }

    # ─────────────────────────────────────────────────────────────────────
    # PIT-aware loader: returns a wide DataFrame of adj_close, with NaN
    # before each ticker's first_listed and after its delisted_date.
    # ─────────────────────────────────────────────────────────────────────

    def load_prices_pit(
        self,
        tickers: list[str],
        start: str = "1995-01-01",
    ) -> pd.DataFrame:
        """
        Pulls cached prices for each ticker from DuckDB, applies PIT mask
        (NaN before first_listed and after delisted_date), returns a wide
        DataFrame indexed by date with one column per ticker.
        """
        c = self._conn()
        try:
            series = {}
            listing = {}
            # Pre-load all listing info in one query
            fund_df = c.execute(
                "SELECT ticker, first_listed, delisted_date FROM ticker_fundamentals "
                "WHERE ticker = ANY(?)", [tickers]
            ).fetchdf()
            for _, row in fund_df.iterrows():
                listing[row["ticker"]] = (
                    pd.to_datetime(row["first_listed"]) if pd.notna(row["first_listed"]) else None,
                    pd.to_datetime(row["delisted_date"]) if pd.notna(row["delisted_date"]) else None,
                )

            for tk in tickers:
                px = c.execute(
                    "SELECT date, adj_close FROM price_cache WHERE ticker=? "
                    "AND date >= ? ORDER BY date",
                    [tk, start],
                ).fetchdf()
                if px.empty:
                    continue
                s = px.set_index("date")["adj_close"].rename(tk)
                s.index = pd.to_datetime(s.index)
                # Apply PIT mask
                first_listed, delisted = listing.get(tk, (None, None))
                if first_listed is not None:
                    s = s.where(s.index >= first_listed)
                if delisted is not None:
                    s = s.where(s.index <= delisted)
                series[tk] = s
            if not series:
                return pd.DataFrame()
            return pd.concat(series, axis=1).sort_index()
        finally:
            c.close()

    # ─────────────────────────────────────────────────────────────────────
    # CSV export — dump price_cache to per-ticker CSVs (for portability)
    # ─────────────────────────────────────────────────────────────────────

    def export_to_csv(
        self,
        out_dir: str = "exports",
        tickers: Optional[list[str]] = None,
        single_file: bool = False,
    ) -> dict:
        """
        Export cached prices to CSV(s).
        - single_file=True → one combined `prices.csv` (long format)
        - single_file=False → per-ticker files in out_dir/
        Returns {n_tickers, n_rows, paths}.
        """
        import os
        os.makedirs(out_dir, exist_ok=True)
        c = self._conn()
        try:
            if tickers:
                df = c.execute(
                    "SELECT ticker, date, adj_close FROM price_cache "
                    "WHERE ticker = ANY(?) ORDER BY ticker, date",
                    [tickers],
                ).fetchdf()
            else:
                df = c.execute(
                    "SELECT ticker, date, adj_close FROM price_cache ORDER BY ticker, date"
                ).fetchdf()
        finally:
            c.close()
        if df.empty:
            return {"n_tickers": 0, "n_rows": 0, "paths": []}

        paths = []
        if single_file:
            p = os.path.join(out_dir, "prices.csv")
            df.to_csv(p, index=False)
            paths.append(p)
        else:
            for tk, sub in df.groupby("ticker"):
                safe = tk.replace("/", "_").replace(":", "_")
                p = os.path.join(out_dir, f"{safe}.csv")
                sub[["date", "adj_close"]].to_csv(p, index=False)
                paths.append(p)
        return {"n_tickers": df["ticker"].nunique(), "n_rows": len(df), "paths": paths}

    # ─── Cache I/O ─────────────────────────────────────────────────────

    def _universe_id(self, code: str) -> str:
        return f"{code}@{date.today().isoformat()}"

    def _read_cache(self, code: str, ttl_days: int) -> Optional[list[str]]:
        c = self._conn()
        try:
            row = c.execute(
                "SELECT universe_id, fetched_ts FROM universes "
                "WHERE universe_code=? ORDER BY fetched_ts DESC LIMIT 1",
                [code],
            ).fetchone()
            if not row:
                return None
            uid, fetched_ts = row
            if isinstance(fetched_ts, datetime):
                age = (datetime.utcnow() - fetched_ts).days
            else:
                age = 0
            if age > ttl_days:
                return None
            members = c.execute(
                "SELECT ticker FROM universe_members WHERE universe_id=? "
                "ORDER BY weight DESC NULLS LAST, market_cap DESC NULLS LAST, ticker",
                [uid],
            ).fetchall()
            return [m[0] for m in members]
        finally:
            c.close()

    def _write_cache(
        self,
        code: str,
        members: list[tuple],   # (ticker, weight, sector, market_cap)
        source: str,
    ) -> None:
        c = self._conn()
        try:
            uid = self._universe_id(code)
            c.execute("DELETE FROM universe_members WHERE universe_id=?", [uid])
            c.execute("DELETE FROM universes WHERE universe_id=?", [uid])
            c.execute(
                "INSERT INTO universes (universe_id, universe_code, asof_date, "
                "n_members, source, fetched_ts) VALUES (?,?,?,?,?,?)",
                [uid, code, date.today(), len(members), source, datetime.utcnow()],
            )
            for tk, w, sec, mcap in members:
                c.execute(
                    "INSERT INTO universe_members (universe_id, ticker, weight, "
                    "sector, market_cap) VALUES (?,?,?,?,?)",
                    [uid, tk, w, sec, mcap],
                )
        finally:
            c.close()
