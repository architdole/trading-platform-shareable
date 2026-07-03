"""
Automated Investment Engine
===========================
Production-ready dual momentum backtesting and scenario simulation platform.

v8 fixes (from review):
  • Expanding-window z-score normalisation (no look-ahead bias in momentum scores)
  • Expanding quantile for regime volatility threshold (no future data leak)
  • Single-pass stop mechanism with configurable cooldown (replaces flawed two-pass)
  • Per-position TA and crash protection modes (vs blanket primary-only)
  • Vectorised region/class concentration caps
  • DuckDB cache freshness check (7-day staleness threshold)
  • Expanded scenario editor (24+ configurable fields)

v8 additions:
  • Data Quality Diagnostics tab (gap detection, stale prices, survivorship flags)
  • Walk-Forward Optimization tab (restored, IS/OOS with editable grids)
  • Turnover & Cost Impact tab (gross vs net equity, cost drag, holding period)
  • 14 total tabs across strategy, analysis, and simulation

Run:  streamlit run hf_dual_momentum_pro_v8.py
"""

import warnings; warnings.filterwarnings("ignore")
import streamlit as st
import duckdb, itertools, json
try:
    from paper_trader import render_paper_trading_tab as _render_paper_tab
    _PAPER_TAB_OK = True
except Exception:
    _PAPER_TAB_OK = False
import pandas as pd, numpy as np
from dataclasses import dataclass, field, asdict, fields
from datetime import date
from typing import Optional, List, Dict, Any, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys as _sys
import strategy_loader
import component_loader
import indicators as _indicators
import universe_provider as _up
import config_manager as _cm
try:
    import pandas_ta as ta
    TA_OK = True
except Exception:
    ta = None   # type: ignore
    TA_OK = False

try:
    import vectorbt as vbt; VBT_OK = True
except Exception:
    VBT_OK = False

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Automated Investment Engine",
    layout="wide",
    page_icon="📈",
    initial_sidebar_state="auto",  # User can collapse it freely
)
st.title("📊 Automated Investment Engine")
st.markdown(
    "**Universe Registry · Scenario Engine · Goal Seek · Pareto Optimiser · "
    "Retrospective Ranking · Full Risk Suite**  \n"
    "*v8 — All look-ahead biases resolved, single-pass stops, per-position TA/crash*"
)
DARK = "plotly_dark"
DB_PATH = "hf_momentum_v9.duckdb"

# ══════════════════════════════════════════════════════════════════════════════
# TICKER REGISTRY
# ══════════════════════════════════════════════════════════════════════════════
REGISTRY = pd.DataFrame([
    {"ticker":"SPY.US",      "name":"S&P 500 ETF",           "region":"US",     "asset_class":"Equity",       "sub_class":"Large Cap",      "currency":"USD","exchange":"NYSE"},
    {"ticker":"QQQ.US",      "name":"Nasdaq 100 ETF",         "region":"US",     "asset_class":"Equity",       "sub_class":"Tech/Growth",    "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"IWM.US",      "name":"Russell 2000 ETF",       "region":"US",     "asset_class":"Equity",       "sub_class":"Small Cap",      "currency":"USD","exchange":"NYSE"},
    {"ticker":"IWD.US",      "name":"Russell 1000 Value",     "region":"US",     "asset_class":"Equity",       "sub_class":"Value",          "currency":"USD","exchange":"NYSE"},
    {"ticker":"IWF.US",      "name":"Russell 1000 Growth",    "region":"US",     "asset_class":"Equity",       "sub_class":"Growth",         "currency":"USD","exchange":"NYSE"},
    {"ticker":"XLF.US",      "name":"Financial Sector ETF",   "region":"US",     "asset_class":"Equity",       "sub_class":"Financials",     "currency":"USD","exchange":"NYSE"},
    {"ticker":"XLE.US",      "name":"Energy Sector ETF",      "region":"US",     "asset_class":"Equity",       "sub_class":"Energy",         "currency":"USD","exchange":"NYSE"},
    {"ticker":"XLK.US",      "name":"Technology Sector ETF",  "region":"US",     "asset_class":"Equity",       "sub_class":"Technology",     "currency":"USD","exchange":"NYSE"},
    {"ticker":"XLV.US",      "name":"Health Care ETF",        "region":"US",     "asset_class":"Equity",       "sub_class":"Healthcare",     "currency":"USD","exchange":"NYSE"},
    {"ticker":"XLP.US",      "name":"Consumer Staples ETF",   "region":"US",     "asset_class":"Equity",       "sub_class":"Defensives",     "currency":"USD","exchange":"NYSE"},
    {"ticker":"VEU.US",      "name":"All World ex-US ETF",    "region":"Global", "asset_class":"Equity",       "sub_class":"International",  "currency":"USD","exchange":"NYSE"},
    {"ticker":"EFA.US",      "name":"MSCI EAFE ETF",          "region":"Europe", "asset_class":"Equity",       "sub_class":"DM ex-US",       "currency":"USD","exchange":"NYSE"},
    {"ticker":"EWG.US",      "name":"Germany ETF",            "region":"Europe", "asset_class":"Equity",       "sub_class":"Single Country", "currency":"USD","exchange":"NYSE"},
    {"ticker":"EWU.US",      "name":"UK ETF",                 "region":"Europe", "asset_class":"Equity",       "sub_class":"Single Country", "currency":"USD","exchange":"NYSE"},
    {"ticker":"EWJ.US",      "name":"Japan ETF",              "region":"Asia",   "asset_class":"Equity",       "sub_class":"Single Country", "currency":"USD","exchange":"NYSE"},
    {"ticker":"EWA.US",      "name":"Australia ETF",          "region":"Asia",   "asset_class":"Equity",       "sub_class":"Single Country", "currency":"USD","exchange":"NYSE"},
    {"ticker":"EEM.US",      "name":"MSCI EM ETF",            "region":"EM",     "asset_class":"Equity",       "sub_class":"Broad EM",       "currency":"USD","exchange":"NYSE"},
    {"ticker":"VWO.US",      "name":"Vanguard EM ETF",        "region":"EM",     "asset_class":"Equity",       "sub_class":"Broad EM",       "currency":"USD","exchange":"NYSE"},
    {"ticker":"FXI.US",      "name":"China Large Cap ETF",    "region":"EM",     "asset_class":"Equity",       "sub_class":"China",          "currency":"USD","exchange":"NYSE"},
    {"ticker":"EWZ.US",      "name":"Brazil ETF",             "region":"EM",     "asset_class":"Equity",       "sub_class":"LatAm",          "currency":"USD","exchange":"NYSE"},
    {"ticker":"INDA.US",     "name":"India ETF",              "region":"India",  "asset_class":"Equity",       "sub_class":"Broad India",    "currency":"USD","exchange":"NYSE"},
    {"ticker":"NSEI.INDX",   "name":"Nifty 50 Index",         "region":"India",  "asset_class":"Equity",       "sub_class":"Large Cap",      "currency":"INR","exchange":"NSE"},
    {"ticker":"BSESN.INDX",  "name":"BSE Sensex",             "region":"India",  "asset_class":"Equity",       "sub_class":"Large Cap",      "currency":"INR","exchange":"BSE"},
    {"ticker":"RELIANCE.NSE","name":"Reliance Industries",    "region":"India",  "asset_class":"Equity",       "sub_class":"Large Cap",      "currency":"INR","exchange":"NSE"},
    {"ticker":"INFY.NSE",    "name":"Infosys",                "region":"India",  "asset_class":"Equity",       "sub_class":"Technology",     "currency":"INR","exchange":"NSE"},
    {"ticker":"TCS.NSE",     "name":"TCS",                    "region":"India",  "asset_class":"Equity",       "sub_class":"Technology",     "currency":"INR","exchange":"NSE"},
    {"ticker":"HDFCBANK.NSE","name":"HDFC Bank",              "region":"India",  "asset_class":"Equity",       "sub_class":"Financials",     "currency":"INR","exchange":"NSE"},
    {"ticker":"BIL.US",      "name":"T-Bill ETF (1-3mo)",     "region":"US",     "asset_class":"Fixed Income", "sub_class":"T-Bill",         "currency":"USD","exchange":"NYSE"},
    {"ticker":"SHY.US",      "name":"1-3yr Treasury ETF",     "region":"US",     "asset_class":"Fixed Income", "sub_class":"Short Term",     "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"IEF.US",      "name":"7-10yr Treasury ETF",    "region":"US",     "asset_class":"Fixed Income", "sub_class":"Intermediate",   "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"TLT.US",      "name":"20+yr Treasury ETF",     "region":"US",     "asset_class":"Fixed Income", "sub_class":"Long Term",      "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"AGG.US",      "name":"US Aggregate Bond ETF",  "region":"US",     "asset_class":"Fixed Income", "sub_class":"Aggregate",      "currency":"USD","exchange":"NYSE"},
    {"ticker":"LQD.US",      "name":"IG Corporate Bond ETF",  "region":"US",     "asset_class":"Fixed Income", "sub_class":"Investment Grade","currency":"USD","exchange":"NYSE"},
    {"ticker":"HYG.US",      "name":"High Yield Bond ETF",    "region":"US",     "asset_class":"Fixed Income", "sub_class":"High Yield",     "currency":"USD","exchange":"NYSE"},
    {"ticker":"EMB.US",      "name":"EM Bond ETF",            "region":"EM",     "asset_class":"Fixed Income", "sub_class":"EM Sovereign",   "currency":"USD","exchange":"NYSE"},
    {"ticker":"BNDX.US",     "name":"Intl Bond ex-US ETF",    "region":"Global", "asset_class":"Fixed Income", "sub_class":"International",  "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"GLD.US",      "name":"Gold ETF",               "region":"Global", "asset_class":"Commodity",    "sub_class":"Precious Metal", "currency":"USD","exchange":"NYSE"},
    {"ticker":"SLV.US",      "name":"Silver ETF",             "region":"Global", "asset_class":"Commodity",    "sub_class":"Precious Metal", "currency":"USD","exchange":"NYSE"},
    {"ticker":"USO.US",      "name":"Oil ETF (WTI)",          "region":"Global", "asset_class":"Commodity",    "sub_class":"Energy",         "currency":"USD","exchange":"NYSE"},
    {"ticker":"DBA.US",      "name":"Agriculture ETF",        "region":"Global", "asset_class":"Commodity",    "sub_class":"Agriculture",    "currency":"USD","exchange":"NYSE"},
    {"ticker":"PDBC.US",     "name":"Commodity Diversified",  "region":"Global", "asset_class":"Commodity",    "sub_class":"Broad",          "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"VNQ.US",      "name":"US REIT ETF",            "region":"US",     "asset_class":"REIT",         "sub_class":"Broad US",       "currency":"USD","exchange":"NYSE"},
    {"ticker":"VNQI.US",     "name":"Intl REIT ETF",          "region":"Global", "asset_class":"REIT",         "sub_class":"International",  "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"IBIT.US",     "name":"Bitcoin ETF",            "region":"Global", "asset_class":"Crypto",       "sub_class":"Bitcoin",        "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"ETHA.US",     "name":"Ethereum ETF",           "region":"Global", "asset_class":"Crypto",       "sub_class":"Ethereum",       "currency":"USD","exchange":"NASDAQ"},
    {"ticker":"GSPC.INDX",   "name":"S&P 500 Index",          "region":"US",     "asset_class":"Equity",       "sub_class":"Index",          "currency":"USD","exchange":"INDEX"},
    {"ticker":"DJI.INDX",    "name":"Dow Jones Index",        "region":"US",     "asset_class":"Equity",       "sub_class":"Index",          "currency":"USD","exchange":"INDEX"},
    {"ticker":"IXIC.INDX",   "name":"Nasdaq Composite",       "region":"US",     "asset_class":"Equity",       "sub_class":"Index",          "currency":"USD","exchange":"INDEX"},
])

ALL_REGIONS       = sorted(REGISTRY["region"].unique().tolist())
ALL_ASSET_CLASSES = sorted(REGISTRY["asset_class"].unique().tolist())

# FIX #14: module-level lookup dicts computed once, not inside run_scenario
T2R: Dict[str, str] = {row.ticker: row.region       for row in REGISTRY.itertuples()}
T2C: Dict[str, str] = {row.ticker: row.asset_class  for row in REGISTRY.itertuples()}

# ══════════════════════════════════════════════════════════════════════════════
# PARAMS DATACLASS
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class Params:
    risky_tickers:     List[str]  = field(default_factory=lambda: ["SPY.US","VEU.US","EEM.US"])
    safe_tickers:      List[str]  = field(default_factory=lambda: ["BIL.US","AGG.US"])
    bench_ticker:      str        = "SPY.US"
    bench_ticker_india: str      = "NSEI.INDX"   # Bharat RS bench for .NSE/.BSE names
    use_regional_bench: bool     = True          # India vs Nifty, US vs bench_ticker
    start_date:        str        = "1995-01-01"
    freq:              str        = "ME"
    periods_per_year:  int        = 12
    initial_capital:   float      = 1_000_000.0
    universe_regions:  List[str]  = field(default_factory=lambda: ["US","Global","EM"])
    universe_classes:  List[str]  = field(default_factory=lambda: ["Equity"])
    max_region_conc:   float      = 1.0
    max_class_conc:    float      = 1.0
    lb_windows:        List[int]  = field(default_factory=lambda: [3,6,9,12])
    skip_month:        bool       = False
    exec_delay:        int        = 1
    top_n:             int        = 1
    min_positions:     int        = 1
    weight_scheme:     str        = "Equal Weight"
    max_single_w:      float      = 1.0
    min_single_w:      float      = 0.0
    max_concentration: float      = 1.0
    sizing_method:     str        = "Target Weight"
    risk_pct:          float      = 0.01
    atr_period:        int        = 14
    atr_mult:          float      = 2.0
    kelly_frac:        float      = 0.5
    kelly_win_rate:    float      = 0.55
    kelly_rr:          float      = 1.5
    vol_target:        float      = 0.15
    max_leverage:      float      = 2.0
    use_vol_target:    bool       = True
    max_pos_cap:       float      = 1.0
    stop_type:         str        = "None"
    hard_stop_pct:     float      = 0.15
    trail_pct:         float      = 0.10
    atr_mult_stop:     float      = 2.0
    trail_atr_mult:    float      = 3.0
    use_profit_target: bool       = False
    profit_target_pct: float      = 0.30
    profit_r_mult:     float      = 2.0
    use_time_stop:     bool       = False
    time_stop_n:       int        = 12
    tc_pct:            float      = 0.001
    max_gross_exp:     float      = 1.0
    use_heat:          bool       = True
    heat_limit:        float      = 0.10
    use_monthly_ll:    bool       = False
    monthly_ll:        float      = 0.05
    use_annual_ll:     bool       = False
    annual_ll:         float      = 0.20
    use_dd_breaker:    bool       = False
    dd_threshold:      float      = 0.20
    ta_weight:         float      = 0.5
    use_ema:           bool       = True
    ema_fast:          int        = 21
    ema_slow:          int        = 50
    use_rsi:           bool       = True
    rsi_period:        int        = 14
    rsi_low:           float      = 30.0
    rsi_high:          float      = 70.0
    use_rmi:           bool       = True
    rmi_mom:           int        = 10
    rmi_len:           int        = 14
    rmi_thresh:        float      = 40.0
    # Bollinger Bands TA gate
    use_bb:            bool       = False
    bb_period:         int        = 20
    bb_std:            float      = 2.0
    # MACD TA gate
    use_macd:          bool       = False
    macd_fast:         int        = 12
    macd_slow:         int        = 26
    macd_signal:       int        = 9
    # BharatTrader-style "Relative Strength of a Stock" — gate AND/OR selection signal.
    # Gate role: multiplies weights by a 0..1 RS confidence per ticker (in _build_weights).
    # Selection role: ranks tickers by RS for top-N pick (set selection_mode below).
    # RS + RSI exit (see components/exit/rs_rsi_exit.py): exit a held name when its
    # BharatTrader RS confidence score < rs_exit_thr AND RSI(rsi_period) < rsi_exit_thr.
    # Strict AND. Keep rs_exit_thr > rs_bharat_floor, else the floored score never
    # crosses the threshold and the RS leg can't fire.

    # selection_mode controls how top_n is picked in _build_weights step 1:
    #   "momentum_zscore" — current expanding-window z-score blend across lb_windows (default)
    #   "roc"             — rank by simple mean rate-of-change across lb_windows
    #   "sharpe"          — rank by risk-adjusted momentum (mean/vol) across lb_windows
    #   "rs_bharat"       — rank by BharatTrader RS score vs bench_ticker
    #   "blend"           — average of the momentum_zscore and rs_bharat ranks

    # EMA-vs-Bollinger-Band cross entry/exit filter.
    # Buy mask: when EMA(span) > BB band selected (upper/mid/lower).
    # Exit mask: inverse (EMA crosses back below). Acts as a per-ticker
    # 0/1 multiplier in _build_weights step 3c, AFTER TA scoring.
    use_ema_bb_cross:   bool       = False
    ema_bb_ema_span:    int        = 3        # "3-week EMA" on the backtest's bar frequency
    ema_bb_period:      int        = 50       # BB period (e.g. 50 on weekly)
    ema_bb_std:         float      = 1.0      # BB std multiplier
    ema_bb_band:        str        = "upper"  # which band: "upper" | "mid" | "lower"

    # Strategy plugin selector — name of the file in strategies/ to run.
    # See strategy_loader.discover() and the strategies/ folder.
    plugin_name:        str        = "dual_momentum"

    # Composer recipe — only meaningful when plugin_name == "composed".
    # Maps {kind → component_name}. Defaults populated by component_loader.
    recipe_json:        str        = ""

    # No-code Rule Builder JSON — only meaningful when plugin_name == "rule_dsl".
    # Shape: {"entry":{"logic":"and","conditions":[{"left":...,"op":...,"right":...}]},
    #          "exit":{...}}. See strategies/rule_dsl.py.
    rule_json:          str        = ""

    # Pyramid component knobs (read by components/pyramid/momentum_boost.py).
    pyramid_pct:        float      = 0.25     # +25% weight when pyramid condition fires
    pyramid_min_return: float      = 0.05     # 5% trailing return required
    pyramid_lookback:   int        = 3        # bars to measure trailing return
    use_regime:        bool       = True
    regime_sma:        int        = 10
    regime_vol_lb:     int        = 12
    regime_vol_pct:    float      = 70.0
    use_crash:         bool       = True
    crash_lb:          int        = 3
    crash_thr:         float      = -0.15
    crash_scale:       float      = 0.5
    use_bond_alt:      bool       = True
    rf_annual:         float      = 0.045
    var_pct:           float      = 5.0
    # Stop re-entry cooldown (periods to wait after a stop fires before re-entering)
    stop_cooldown:     int        = 1
    # TA mode: "primary" = TA on risky_tickers[0] gates all; "per_position" = each ticker gets own TA
    ta_mode:           str        = "primary"
    # Crash mode: "primary" = crash on risky_tickers[0] gates all; "per_position" = per ticker
    crash_mode:        str        = "primary"
    # Reproducibility: RNG seed for Monte Carlo and any stochastic step
    seed:              int        = 42


VALID_PARAM_FIELDS = {f.name for f in fields(Params)}


def params_from(d: dict) -> Params:
    """Construct Params from a dict, silently dropping any unknown keys."""
    return Params(**{k: v for k, v in d.items() if k in VALID_PARAM_FIELDS})


def p_to_dict(p: Params) -> dict: return asdict(p)
def dict_to_p(d: dict) -> Params: return params_from(d)


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG VALIDATION & REPRODUCIBILITY
# ══════════════════════════════════════════════════════════════════════════════
def validate_params(p: Params, n_history: Optional[int] = None) -> Tuple[List[str], List[str]]:
    """
    Validate a Params configuration before running a backtest.

    Returns (errors, warnings):
      - errors:   configurations that will produce wrong/meaningless results — block the run
      - warnings: configurations that are unusual but runnable — surface to user

    Institutional practice: fail loudly on nonsensical configs rather than
    silently producing garbage output.
    """
    errors: List[str] = []
    warnings: List[str] = []

    # Hard errors — these break the logic
    if not p.risky_tickers:
        errors.append("Risky universe is empty — at least one risky ticker required.")
    if not p.safe_tickers:
        errors.append("Safe universe is empty — at least one safe asset required.")
    if p.top_n < 1:
        errors.append(f"top_n must be ≥ 1 (got {p.top_n}).")
    if p.min_positions > p.top_n:
        errors.append(f"min_positions ({p.min_positions}) cannot exceed top_n ({p.top_n}).")
    # top_n > universe size: not a hard error — the rank logic naturally caps.
    # We let it through so backtests with small universes still run.
    if not p.lb_windows or any(lb < 1 for lb in p.lb_windows):
        errors.append("lb_windows must contain at least one positive integer.")
    if p.exec_delay < 0:
        errors.append(f"exec_delay must be ≥ 0 (got {p.exec_delay}); negative implies look-ahead.")
    if p.periods_per_year < 1:
        errors.append(f"periods_per_year must be ≥ 1 (got {p.periods_per_year}).")
    if p.max_single_w <= 0 or p.max_single_w > 1.0:
        errors.append(f"max_single_w must be in (0, 1] (got {p.max_single_w}).")
    if p.min_single_w < 0 or p.min_single_w >= p.max_single_w:
        errors.append(f"min_single_w ({p.min_single_w}) must be in [0, max_single_w).")

    # History sufficiency
    if n_history is not None:
        max_lb = max(p.lb_windows) if p.lb_windows else 0
        warmup = max_lb + p.exec_delay + (1 if p.skip_month else 0)
        if n_history <= warmup:
            errors.append(
                f"Insufficient history: {n_history} periods ≤ warm-up requirement "
                f"({warmup} = max lookback {max_lb} + exec_delay {p.exec_delay}"
                f"{' + skip-month' if p.skip_month else ''})."
            )
        elif n_history < warmup + p.periods_per_year:
            warnings.append(
                f"Only {n_history} periods of history; {warmup} consumed by warm-up "
                f"leaves <1yr of live signal. Results will be noisy."
            )

    # Soft warnings — unusual but legal
    if p.exec_delay == 0:
        warnings.append("exec_delay=0 executes on the signal bar's own close — mild look-ahead risk.")
    if p.tc_pct == 0:
        warnings.append("Transaction cost is 0% — net results will overstate realised performance.")
    if p.max_leverage > 2.5:
        warnings.append(f"max_leverage {p.max_leverage}× is aggressive for a momentum book.")
    if p.vol_target > 0.25:
        warnings.append(f"vol_target {p.vol_target:.0%} is high — implies large leverage in calm regimes.")
    if p.stop_type != "None" and p.stop_cooldown == 0:
        warnings.append("Stops enabled with 0-period cooldown — positions can re-enter immediately after a stop.")
    if p.use_profit_target and p.profit_target_pct < 0.05:
        warnings.append(f"Profit target {p.profit_target_pct:.0%} is very tight — expect high turnover.")

    return errors, warnings


def config_hash(p: Params, data_fingerprint: str = "") -> str:
    """
    Deterministic hash of a Params config (+ optional data fingerprint).
    Two runs with the same hash should produce identical results — the basis
    for reproducibility and result caching.
    """
    import hashlib
    payload = json.dumps(asdict(p), sort_keys=True, default=str) + "|" + data_fingerprint
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def data_fingerprint(prices: pd.DataFrame) -> str:
    """Fingerprint a price matrix: shape + date range + column set + last-value checksum."""
    import hashlib
    if prices.empty:
        return "empty"
    cols = ",".join(sorted(prices.columns))
    span = f"{prices.index[0].date()}_{prices.index[-1].date()}_{len(prices)}"
    checksum = float(np.nansum(prices.tail(5).values))
    raw = f"{cols}|{span}|{checksum:.4f}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


# ══════════════════════════════════════════════════════════════════════════════
# TRADE-LEVEL STATISTICS (institutional reporting)
# ══════════════════════════════════════════════════════════════════════════════
def compute_trade_stats(equity: pd.Series, p: Params) -> dict:
    """
    Per-period (treating each rebalance period as a 'trade') statistics in the
    style of institutional performance dashboards.

    Returns: win_rate, profit_factor, payoff_ratio, expectancy, avg_win,
    avg_loss, best_period, worst_period, max_win_streak, max_loss_streak,
    recovery_factor, plus a realism flag.
    """
    rets = equity.pct_change().dropna()
    pnl  = equity.diff().dropna()
    if len(rets) < 2:
        return {}

    wins   = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    n_win  = len(wins)
    n_loss = len(losses)
    n_tot  = n_win + n_loss

    win_rate      = n_win / n_tot if n_tot else 0.0
    gross_win     = float(wins.sum())
    gross_loss    = float(abs(losses.sum()))
    profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")
    avg_win       = float(wins.mean()) if n_win else 0.0
    avg_loss      = float(losses.mean()) if n_loss else 0.0
    payoff_ratio  = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")
    expectancy    = win_rate * avg_win + (1 - win_rate) * avg_loss

    # Streaks
    signs = np.sign(pnl.values)
    max_win_streak = max_loss_streak = cur_w = cur_l = 0
    for s in signs:
        if s > 0:
            cur_w += 1; cur_l = 0
            max_win_streak = max(max_win_streak, cur_w)
        elif s < 0:
            cur_l += 1; cur_w = 0
            max_loss_streak = max(max_loss_streak, cur_l)

    total_pnl = float(equity.iloc[-1] - equity.iloc[0])
    max_dd_abs = float((equity.cummax() - equity).max())
    recovery_factor = total_pnl / max_dd_abs if max_dd_abs > 0 else float("inf")

    return dict(
        win_rate=win_rate,
        profit_factor=profit_factor,
        payoff_ratio=payoff_ratio,
        expectancy=expectancy,
        avg_win=avg_win,
        avg_loss=avg_loss,
        best_period=float(pnl.max()),
        worst_period=float(pnl.min()),
        max_win_streak=int(max_win_streak),
        max_loss_streak=int(max_loss_streak),
        recovery_factor=recovery_factor,
        n_periods=int(n_tot),
    )


def realism_audit(metrics: dict, trade_stats: dict) -> List[str]:
    """
    Flag backtest results that are statistically implausible — the signature of
    look-ahead bias, unrealistic fills, or overfitting.

    Inspired by the failure pattern where a backtest shows Sharpe ~9, near-100%
    win days, and a monotonic equity curve — none of which survive live trading.
    Returns a list of human-readable red flags (empty = looks plausible).
    """
    flags: List[str] = []
    sharpe = metrics.get("Sharpe", 0)
    sortino = metrics.get("Sortino", 0)
    calmar = metrics.get("Calmar", 0)
    cagr   = metrics.get("CAGR", 0)
    maxdd  = abs(metrics.get("MaxDD", 0))

    if sharpe > 3.5:
        flags.append(f"Sharpe {sharpe:.2f} exceeds 3.5 — top quant funds run ~2. Suspect look-ahead bias or unrealistic fills.")
    if sortino > 6:
        flags.append(f"Sortino {sortino:.2f} is implausibly high — check for forward-looking data leaks.")
    if calmar > 10:
        flags.append(f"Calmar {calmar:.2f} (>10) implies almost no drawdown vs return — verify execution timing.")
    if maxdd < 0.02 and cagr > 0.15:
        flags.append(f"Max drawdown {maxdd:.1%} with {cagr:.1%} CAGR — a near-monotonic curve is the classic look-ahead fingerprint.")
    if trade_stats:
        wr = trade_stats.get("win_rate", 0)
        pf = trade_stats.get("profit_factor", 0)
        if wr > 0.5 and pf > 4 and pf != float("inf"):
            flags.append(f"Win rate {wr:.0%} with profit factor {pf:.1f} — this win/payoff combination is rarely sustainable out-of-sample.")
        if wr >= 0.98:
            flags.append(f"Win rate {wr:.0%} — near-perfect hit rates almost always indicate leakage, not edge.")
    return flags


# ══════════════════════════════════════════════════════════════════════════════
# DATA LAYER
# ══════════════════════════════════════════════════════════════════════════════
def _init_db(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS price_cache (
        ticker     TEXT,
        date       DATE,
        open       DOUBLE,
        high       DOUBLE,
        low        DOUBLE,
        close      DOUBLE,
        adj_close  DOUBLE,
        volume     BIGINT,
        source     TEXT,
        fetched_ts TIMESTAMP,
        PRIMARY KEY(ticker, date))""")
    # Migrate older databases
    for ddl in (
        "ALTER TABLE price_cache ADD COLUMN source TEXT",
        "ALTER TABLE price_cache ADD COLUMN fetched_ts TIMESTAMP",
        "ALTER TABLE price_cache ADD COLUMN open DOUBLE",
        "ALTER TABLE price_cache ADD COLUMN high DOUBLE",
        "ALTER TABLE price_cache ADD COLUMN low DOUBLE",
        "ALTER TABLE price_cache ADD COLUMN close DOUBLE",
        "ALTER TABLE price_cache ADD COLUMN volume BIGINT",
    ):
        try:
            conn.execute(ddl)
        except Exception:
            pass
    # Also init/migrate the universe-side tables (ticker_fundamentals etc.)
    try:
        import universe_provider as _up_mod
        _up_mod.init_universe_tables(conn)
    except Exception:
        pass

    # ═════════ Extended EODHD endpoint tables ═════════════════════════
    # Every paid-plan endpoint gets its own table. Cache-first writes.
    conn.execute("""CREATE TABLE IF NOT EXISTS ticker_dividends (
        ticker TEXT,
        ex_date DATE,
        declaration_date DATE,
        record_date DATE,
        payment_date DATE,
        period TEXT,
        value DOUBLE,
        unadjusted_value DOUBLE,
        currency TEXT,
        fetched_ts TIMESTAMP,
        PRIMARY KEY (ticker, ex_date)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS ticker_splits (
        ticker TEXT,
        split_date DATE,
        split_ratio TEXT,
        fetched_ts TIMESTAMP,
        PRIMARY KEY (ticker, split_date)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS ticker_news (
        news_id TEXT PRIMARY KEY,
        ticker TEXT,
        published_at TIMESTAMP,
        title TEXT,
        content TEXT,
        link TEXT,
        symbols TEXT,
        tags TEXT,
        sentiment_polarity DOUBLE,
        sentiment_neg DOUBLE,
        sentiment_neu DOUBLE,
        sentiment_pos DOUBLE,
        fetched_ts TIMESTAMP
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS ticker_sentiment (
        ticker TEXT,
        date DATE,
        article_count INTEGER,
        normalized_sentiment DOUBLE,
        fetched_ts TIMESTAMP,
        PRIMARY KEY (ticker, date)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS realtime_quotes (
        ticker TEXT PRIMARY KEY,
        quote_timestamp BIGINT,
        gmtoffset INTEGER,
        open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
        volume BIGINT,
        previous_close DOUBLE,
        change_abs DOUBLE,
        change_pct DOUBLE,
        fetched_ts TIMESTAMP
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS exchanges (
        code TEXT PRIMARY KEY,
        name TEXT,
        operating_mic TEXT,
        country TEXT,
        currency TEXT,
        country_iso2 TEXT,
        country_iso3 TEXT,
        fetched_ts TIMESTAMP
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS exchange_symbols (
        code TEXT,
        exchange TEXT,
        name TEXT,
        country TEXT,
        currency TEXT,
        type TEXT,
        isin TEXT,
        fetched_ts TIMESTAMP,
        PRIMARY KEY (code, exchange)
    )""")
    # Time-series fundamentals — per-(ticker, date) market cap, EPS, sales etc.
    # Critical for PIT backtests: using TODAY's mcap to test 2015 is look-ahead.
    # Backfilled from yfinance quarterly_financials + reconstructed from price ×
    # historical shares_outstanding. Going forward: snapshotted on every fetch.
    conn.execute("""CREATE TABLE IF NOT EXISTS ticker_fundamentals_history (
        ticker             TEXT,
        date               DATE,
        market_cap         DOUBLE,
        shares_outstanding DOUBLE,
        eps_ttm            DOUBLE,
        revenue_ttm        DOUBLE,
        ebitda             DOUBLE,
        gross_profit       DOUBLE,
        operating_income   DOUBLE,
        net_income         DOUBLE,
        pe_ratio           DOUBLE,
        book_value         DOUBLE,
        dividend_yield     DOUBLE,
        operating_margin   DOUBLE,
        source             TEXT,    -- 'yfinance_q' | 'eodhd_q' | 'snapshot'
        fetched_ts         TIMESTAMP,
        PRIMARY KEY (ticker, date)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS backtests (
        run_id      TEXT PRIMARY KEY,
        run_ts      TIMESTAMP,
        config_hash TEXT,
        params_json TEXT,
        metrics_json TEXT,
        tickers     TEXT,
        start_date  TEXT,
        end_date    TEXT,
        n_periods   INTEGER,
        cagr        DOUBLE,
        sharpe      DOUBLE,
        max_dd      DOUBLE
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS equity_curves (
        run_id TEXT,
        date   DATE,
        equity DOUBLE,
        PRIMARY KEY(run_id, date)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS trades (
        trade_id    TEXT PRIMARY KEY,
        run_id      TEXT,
        ticker      TEXT,
        entry_date  DATE,
        exit_date   DATE,
        entry_price DOUBLE,
        exit_price  DOUBLE,
        weight_entry DOUBLE,
        weight_exit  DOUBLE,
        ret         DOUBLE,
        pnl         DOUBLE,
        reason      TEXT,
        created_ts  TIMESTAMP
    )""")
    # Strategy registry — named, versioned (plugin, Params, recipe) snapshots.
    # Promoted from Backtest tab → consumed by Paper Trading / Live tabs as
    # an *immutable* config. Prevents accidental param drift mid-session.
    conn.execute("""CREATE TABLE IF NOT EXISTS strategies (
        strategy_id  TEXT PRIMARY KEY,
        display_id   TEXT,
        name         TEXT,
        version      INTEGER,
        type         TEXT,          -- 'monolithic' | 'composed'
        plugin_name  TEXT,          -- which strategies/*.py to run
        recipe_json  TEXT,          -- for composed: {entry,exit,pyramid,stop,reentry}
        stage        TEXT,          -- 'research' | 'paper' | 'live' | 'archived'
        params_json  TEXT,
        config_hash  TEXT,
        tags         TEXT,          -- CSV
        notes        TEXT,
        parent_id    TEXT,
        source_run_id TEXT,
        best_metrics_json TEXT,
        created_ts   TIMESTAMP
    )""")
    # Migrate older schemas (idempotent best-effort).
    for col, ddl in (
        ("plugin_name",       "ALTER TABLE strategies ADD COLUMN plugin_name TEXT"),
        ("stage",             "ALTER TABLE strategies ADD COLUMN stage TEXT"),
        ("display_id",        "ALTER TABLE strategies ADD COLUMN display_id TEXT"),
        ("type",              "ALTER TABLE strategies ADD COLUMN type TEXT"),
        ("recipe_json",       "ALTER TABLE strategies ADD COLUMN recipe_json TEXT"),
        ("tags",              "ALTER TABLE strategies ADD COLUMN tags TEXT"),
        ("best_metrics_json", "ALTER TABLE strategies ADD COLUMN best_metrics_json TEXT"),
    ):
        try:
            conn.execute(ddl)
        except Exception:
            pass  # column already exists

    # Components registry — discovered from disk, persisted for cross-referencing.
    conn.execute("""CREATE TABLE IF NOT EXISTS components (
        component_id  TEXT PRIMARY KEY,
        kind          TEXT,          -- 'entry'|'exit'|'pyramid'|'stop'|'reentry'
        name          TEXT,
        version       TEXT,
        description   TEXT,
        author        TEXT,
        uses_params   TEXT,          -- CSV of Params fields
        file_path     TEXT,
        first_seen_ts TIMESTAMP
    )""")
    # Persistent user settings — survives browser refresh / process restart.
    # Holds API keys, default benchmark, capital, frequency, dates, etc.
    conn.execute("""CREATE TABLE IF NOT EXISTS user_settings (
        key        TEXT PRIMARY KEY,
        value      TEXT,
        updated_ts TIMESTAMP
    )""")


def load_user_setting(key: str, default=None) -> Optional[str]:
    """Read a user setting from DuckDB (survives browser refresh)."""
    try:
        c = duckdb.connect(DB_PATH)
        _init_db(c)
        row = c.execute("SELECT value FROM user_settings WHERE key=?", [key]).fetchone()
        c.close()
        return row[0] if row else default
    except Exception:
        return default


def save_user_setting(key: str, value: str) -> bool:
    """Persist a single setting to DuckDB."""
    try:
        c = duckdb.connect(DB_PATH)
        _init_db(c)
        from datetime import datetime as _dt_us
        c.execute(
            "INSERT OR REPLACE INTO user_settings (key, value, updated_ts) VALUES (?,?,?)",
            [key, str(value) if value is not None else "", _dt_us.utcnow()],
        )
        c.close()
        return True
    except Exception:
        return False


def save_strategy(
    conn: duckdb.DuckDBPyConnection,
    name: str,
    p: "Params",
    notes: str = "",
    source_run_id: str = "",
    parent_id: str = "",
    stage: str = "research",
    tags: str = "",
    best_metrics: Optional[dict] = None,
) -> str:
    """Persist a named, versioned (plugin, Params, recipe) snapshot. Returns strategy_id."""
    import hashlib as _hl_strat
    from datetime import datetime as _dt_strat
    import json as _json_strat
    pj = _json_strat.dumps(asdict(p), sort_keys=True, default=str)
    ch = config_hash(p)
    plugin = getattr(p, "plugin_name", "dual_momentum")
    typ    = "composed" if plugin == "composed" else "monolithic"
    recipe = getattr(p, "recipe_json", "") or ""
    bm_json = _json_strat.dumps(best_metrics or {}, default=str)
    try:
        vmax = conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM strategies WHERE name=?", [name]
        ).fetchone()[0]
    except Exception:
        vmax = 0
    version = int(vmax) + 1
    sid = _hl_strat.md5(f"{name}|v{version}|{plugin}|{ch}|{recipe}".encode()).hexdigest()[:16]
    display_id = f"{name}_v{version}_{ch[:8]}"
    conn.execute(
        """INSERT OR REPLACE INTO strategies
           (strategy_id, display_id, name, version, type, plugin_name, recipe_json,
            stage, params_json, config_hash, tags, notes, parent_id, source_run_id,
            best_metrics_json, created_ts)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        [sid, display_id, name, version, typ, plugin, recipe, stage, pj, ch,
         tags, notes, parent_id, source_run_id, bm_json, _dt_strat.utcnow()],
    )
    return sid


def sync_components_to_db(conn: duckdb.DuckDBPyConnection) -> int:
    """Discover components from disk and INSERT OR REPLACE into the components table."""
    import hashlib as _hl_c
    from datetime import datetime as _dt_c
    n = 0
    all_components = component_loader.list_all()
    for kind, items in all_components.items():
        for c in items:
            m = c["meta"]
            comp_id = _hl_c.md5(f"{kind}|{c['name']}|{m.get('version','?')}".encode()).hexdigest()[:16]
            uses = ",".join(m.get("uses_params") or [])
            try:
                conn.execute(
                    """INSERT OR REPLACE INTO components
                       (component_id, kind, name, version, description, author,
                        uses_params, file_path, first_seen_ts)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    [comp_id, kind, c["name"], m.get("version", "?"),
                     m.get("description", ""), m.get("author", ""),
                     uses, c["path"], _dt_c.utcnow()],
                )
                n += 1
            except Exception:
                pass
    return n


def promote_strategy(
    conn: duckdb.DuckDBPyConnection,
    strategy_id: str,
    new_stage: str,
) -> bool:
    """Move a strategy along the lifecycle: research → paper → live (or back)."""
    if new_stage not in ("research", "paper", "live", "archived"):
        return False
    try:
        conn.execute(
            "UPDATE strategies SET stage=? WHERE strategy_id=?",
            [new_stage, strategy_id],
        )
        return True
    except Exception:
        return False


def list_strategies(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return all strategies, newest first per name."""
    try:
        return conn.execute(
            "SELECT strategy_id, "
            "COALESCE(display_id, name || '_v' || version) AS display_id, "
            "name, version, "
            "COALESCE(type, 'monolithic') AS type, "
            "COALESCE(plugin_name, 'dual_momentum') AS plugin_name, "
            "COALESCE(recipe_json, '') AS recipe_json, "
            "COALESCE(stage, 'research') AS stage, "
            "config_hash, "
            "COALESCE(tags, '') AS tags, "
            "notes, source_run_id, "
            "COALESCE(best_metrics_json, '{}') AS best_metrics_json, "
            "created_ts "
            "FROM strategies ORDER BY name ASC, version DESC"
        ).fetchdf()
    except Exception:
        return pd.DataFrame()


def load_strategy(conn: duckdb.DuckDBPyConnection, strategy_id: str) -> Optional["Params"]:
    """Load a saved strategy back into a Params object."""
    try:
        row = conn.execute(
            "SELECT params_json FROM strategies WHERE strategy_id=?",
            [strategy_id],
        ).fetchone()
        if not row:
            return None
        import json as _json_load
        d = _json_load.loads(row[0])
        return dict_to_p(d)
    except Exception:
        return None


def delete_strategy(conn: duckdb.DuckDBPyConnection, strategy_id: str) -> bool:
    try:
        conn.execute("DELETE FROM strategies WHERE strategy_id=?", [strategy_id])
        return True
    except Exception:
        return False


def save_backtest(conn: duckdb.DuckDBPyConnection, run_id: str, p: "Params", result: dict, pm: pd.DataFrame) -> None:
    """Persist a completed backtest run (metrics + equity curve + extracted trades) to DuckDB."""
    from datetime import datetime as _dt
    eq     = result.get("equity")
    met    = result.get("metrics", {})
    holds  = result.get("holdings")
    now_ts = _dt.utcnow()
    ch     = config_hash(p, data_fingerprint(pm))

    conn.execute("""INSERT OR REPLACE INTO backtests
        (run_id, run_ts, config_hash, params_json, metrics_json, tickers,
         start_date, end_date, n_periods, cagr, sharpe, max_dd)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", [
        run_id,
        now_ts,
        ch,
        json.dumps(asdict(p), default=str),
        json.dumps({k: float(v) if isinstance(v, (float, int, np.floating, np.integer)) else str(v)
                    for k, v in met.items()}, default=str),
        ",".join(p.risky_tickers + p.safe_tickers),
        str(pm.index.min().date()) if len(pm) else "",
        str(pm.index.max().date()) if len(pm) else "",
        len(pm),
        float(met.get("CAGR", 0.0)),
        float(met.get("Sharpe", 0.0)),
        float(met.get("MaxDD", 0.0)),
    ])

    if eq is not None and len(eq) > 0:
        eq_df = eq.reset_index()
        eq_df.columns = ["date", "equity"]
        eq_df["run_id"] = run_id
        eq_df["date"] = pd.to_datetime(eq_df["date"]).dt.date
        conn.execute(
            "DELETE FROM equity_curves WHERE run_id=?", [run_id]
        )
        conn.execute(
            "INSERT INTO equity_curves (run_id, date, equity) SELECT run_id, date::DATE, equity FROM eq_df"
        )

    if holds is not None and len(pm) > 0:
        _extract_and_save_trades(conn, run_id, holds, pm, p, now_ts)


def _extract_and_save_trades(
    conn: duckdb.DuckDBPyConnection,
    run_id: str,
    holdings: pd.DataFrame,
    pm: pd.DataFrame,
    p: "Params",
    ts,
) -> None:
    """Detect entry/exit transitions in holdings, pair them into trades, and persist."""
    import hashlib as _hl
    risky = [c for c in p.risky_tickers if c in holdings.columns and c in pm.columns]
    rows: List[dict] = []

    for col in risky:
        w  = holdings[col].fillna(0.0)
        px = pm[col].ffill()
        # State machine: track open position
        in_trade   = False
        entry_date = None
        entry_px   = None
        entry_w    = None

        for i, (date_val, w_val) in enumerate(w.items()):
            price = float(px.iloc[i]) if i < len(px) else np.nan
            if not in_trade and w_val > 0 and np.isfinite(price):
                in_trade   = True
                entry_date = date_val
                entry_px   = price
                entry_w    = w_val
            elif in_trade and (w_val == 0 or i == len(w) - 1):
                exit_date = date_val
                exit_px   = price
                exit_w    = w_val
                is_open_at_end = (w_val > 0 and i == len(w) - 1)
                ret       = (exit_px / entry_px - 1.0) if entry_px and entry_px != 0 else 0.0
                pnl       = ret * entry_w * float(p.initial_capital)
                tid_src   = f"{run_id}|{col}|{entry_date}"
                trade_id  = _hl.md5(tid_src.encode()).hexdigest()[:16]
                rows.append({
                    "trade_id":    trade_id,
                    "run_id":      run_id,
                    "ticker":      col,
                    "entry_date":  entry_date.date() if hasattr(entry_date, "date") else entry_date,
                    "exit_date":   exit_date.date() if hasattr(exit_date, "date") else exit_date,
                    "entry_price": entry_px,
                    "exit_price":  exit_px,
                    "weight_entry": entry_w,
                    "weight_exit":  exit_w,
                    "ret":         ret,
                    "pnl":         pnl,
                    "reason":      ("open_position" if is_open_at_end
                                    else "momentum_exit"),
                    "created_ts":  ts,
                })
                in_trade = False

    if not rows:
        return
    trades_df = pd.DataFrame(rows)  # noqa: F841 — referenced by name in the INSERT…SELECT replacement scan below
    conn.execute(
        "DELETE FROM trades WHERE run_id=?", [run_id]
    )
    conn.execute(
        """INSERT INTO trades
           (trade_id,run_id,ticker,entry_date,exit_date,entry_price,exit_price,
            weight_entry,weight_exit,ret,pnl,reason,created_ts)
           SELECT trade_id,run_id,ticker,entry_date::DATE,exit_date::DATE,
                  entry_price,exit_price,weight_entry,weight_exit,ret,pnl,reason,created_ts
           FROM trades_df"""
    )


def load_backtest_history(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return all persisted backtest runs ordered by most recent first."""
    try:
        return conn.execute(
            "SELECT run_id, run_ts, tickers, start_date, end_date, n_periods, "
            "cagr, sharpe, max_dd, config_hash FROM backtests ORDER BY run_ts DESC"
        ).fetchdf()
    except Exception:
        return pd.DataFrame()


def load_trades(conn: duckdb.DuckDBPyConnection, run_id: Optional[str] = None) -> pd.DataFrame:
    """Return persisted trades, optionally filtered to a specific run_id."""
    try:
        if run_id:
            return conn.execute(
                "SELECT * FROM trades WHERE run_id=? ORDER BY entry_date", [run_id]
            ).fetchdf()
        return conn.execute("SELECT * FROM trades ORDER BY entry_date DESC").fetchdf()
    except Exception:
        return pd.DataFrame()


def load_equity_curve(conn: duckdb.DuckDBPyConnection, run_id: str) -> pd.Series:
    """Return equity curve for a stored run_id."""
    try:
        df = conn.execute(
            "SELECT date, equity FROM equity_curves WHERE run_id=? ORDER BY date", [run_id]
        ).fetchdf()
        if df.empty:
            return pd.Series(dtype=float)
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")["equity"]
    except Exception:
        return pd.Series(dtype=float)


def _eodhd(ticker: str, key: str, start: str) -> pd.Series:
    """Cache-first EODHD price fetch via the official `eodhd` library.
    Returns the FULL cached series — incremental fetch happens internally if
    last cached bar is stale; entire API call is SKIPPED if already fresh.
    """
    try:
        import eodhd_client as _ec
        client = _ec.CachedEODHD(api_key=key, db_path=DB_PATH)
        s = client.get_prices(ticker, start=start)
        if s.empty:
            return pd.Series(dtype=float, name=ticker)
        s.name = ticker
        return s
    except Exception as e:
        st.warning(f"⚠️ EODHD {ticker}: {e}")
        return pd.Series(dtype=float, name=ticker)


def _yf(ticker: str, start: str) -> pd.Series:
    t = ticker
    if t.endswith(".US"):     t = t[:-3]
    elif t.endswith(".NSE"):  t = t[:-4] + ".NS"
    elif t.endswith(".BSE"):  t = t[:-4] + ".BO"
    elif t.endswith(".INDX"): t = "^" + t[:-5]
    elif t.endswith(".LSE"):  t = t[:-4] + ".L"
    try:
        import yfinance as yf
        raw = yf.download(t, start=start, progress=False, auto_adjust=True)
        if raw.empty: return pd.Series(dtype=float, name=ticker)
        if isinstance(raw.columns, pd.MultiIndex): raw = raw["Close"].iloc[:, 0]
        else: raw = raw["Close"] if "Close" in raw.columns else raw.iloc[:, 0]
        return raw.dropna().rename(ticker)
    except Exception as e:
        st.warning(f"⚠️ yfinance {ticker}: {e}")
        return pd.Series(dtype=float, name=ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(tickers: list, start: str, api_key: str) -> pd.DataFrame:
    """
    Load adjusted close prices from DuckDB cache, EODHD, or yfinance.

    FIX v8-#14: Cache freshness check — if the most recent cached date for a
    ticker is more than 7 days old, the ticker is re-fetched from the API and
    the cache is updated. Prevents stale prices from persisting forever.
    """
    cache_only = not (api_key or "").strip()
    if cache_only:
        from data_layer import open_db
        conn = open_db(read_only=True)
    else:
        conn = duckdb.connect(DB_PATH)
    if not cache_only:
        _init_db(conn)
        try:
            sync_components_to_db(conn)
        except Exception:
            pass
    series: List[pd.Series] = []
    today = pd.Timestamp.now().normalize()

    for tk in tickers:
        try:
            cached = conn.execute(
                "SELECT date, adj_close FROM price_cache WHERE ticker=? ORDER BY date", (tk,)
            ).fetchdf()
        except Exception:
            cached = pd.DataFrame()

        # Freshness check: if latest cached date is >7 days old, re-fetch
        cache_is_fresh = False
        if not cached.empty:
            latest_cached = pd.to_datetime(cached["date"]).max()
            if (today - latest_cached).days <= 7:
                cache_is_fresh = True

        if cache_is_fresh:
            s = cached.set_index("date")["adj_close"].rename(tk)
            s.index = pd.to_datetime(s.index)
            series.append(s)
            continue

        # Offline / no-key mode: do NOT fire a network call per stale ticker.
        # A full-universe backtest (e.g. ~1,200 NSE names) would otherwise
        # trigger hundreds of sequential yfinance downloads — minutes of hang —
        # merely to refresh a few stale days on data that is already cached and
        # fine for a backtest. Use the cache we have; only genuinely-uncached
        # tickers fall through to the network below. With an API key set, the
        # EODHD path does a cheap incremental top-up instead.
        if not api_key and not cached.empty:
            s = cached.set_index("date")["adj_close"].rename(tk)
            s.index = pd.to_datetime(s.index)
            series.append(s)
            continue

        # Fetch fresh data
        raw = _eodhd(tk, api_key, start) if api_key else _yf(tk, start)
        if raw.empty:
            # Fall back to stale cache if available
            if not cached.empty:
                s = cached.set_index("date")["adj_close"].rename(tk)
                s.index = pd.to_datetime(s.index)
                series.append(s)
            continue

        ins = raw.reset_index()
        ins.columns = ["date", "adj_close"]
        ins["ticker"] = tk
        ins["date"] = ins["date"].dt.date
        if not cache_only:
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO price_cache(ticker, date, adj_close) "
                    "SELECT ticker, date::DATE, adj_close FROM ins"
                )
            except Exception as e:
                try:
                    st.warning(f"⚠️ DB write {tk}: {e}")
                except Exception:
                    pass
        series.append(raw)
    conn.close()
    return pd.concat(series, axis=1).sort_index() if series else pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════════
# UNIVERSE BUILDER
# ══════════════════════════════════════════════════════════════════════════════
def filter_universe(regions: List[str], classes: List[str], exclude_safe: bool = True) -> List[str]:
    mask = REGISTRY["region"].isin(regions) & REGISTRY["asset_class"].isin(classes)
    if exclude_safe:
        mask &= REGISTRY["sub_class"] != "T-Bill"
    return REGISTRY[mask]["ticker"].tolist()


# ══════════════════════════════════════════════════════════════════════════════
# BACKTEST CORE
# ══════════════════════════════════════════════════════════════════════════════
def _atr(s: pd.Series, n: int) -> pd.Series:
    return s.diff().abs().rolling(n, min_periods=max(1, n // 2)).mean()


def _bench_for_ticker(tk: str, p: Params) -> str:
    """Resolve benchmark for Bharat RS. India names vs Nifty; others vs bench_ticker."""
    if getattr(p, "use_regional_bench", False):
        if tk.endswith(".NSE") or tk.endswith(".BSE"):
            return getattr(p, "bench_ticker_india", "NSEI.INDX") or p.bench_ticker
    return p.bench_ticker


def _bench_close_series(tk: str, pm: pd.DataFrame, p: Params) -> Optional[pd.Series]:
    bench = _bench_for_ticker(tk, p)
    if not bench or bench not in pm.columns:
        return None
    return pm[bench].replace(0, np.nan).ffill()


def _ema_bb_cross_mask(pm: pd.DataFrame, p: Params) -> pd.DataFrame:
    """
    Per-ticker binary entry/exit filter: 1 when EMA(span) > BB(period, std)[band].

    Example: 3-bar EMA above the 50-bar (1-std) upper band → bullish breakout → 1.
    Falls back to 1 (no filter) when pandas_ta isn't installed, so backtests
    don't silently zero out positions.

    Returns a DataFrame aligned to pm with one column per risky ticker.
    """
    if not TA_OK:
        return pd.DataFrame(1.0, index=pm.index, columns=[c for c in p.risky_tickers if c in pm.columns])
    band_key = {"upper": "BBU_", "mid": "BBM_", "lower": "BBL_"}.get(p.ema_bb_band, "BBU_")
    cols: Dict[str, pd.Series] = {}
    for tk in p.risky_tickers:
        if tk not in pm.columns:
            continue
        s = pm[tk].dropna()
        if len(s) < max(p.ema_bb_ema_span, p.ema_bb_period) + 2:
            cols[tk] = pd.Series(0.0, index=pm.index)
            continue
        ema = ta.ema(s, length=p.ema_bb_ema_span)
        bb  = ta.bbands(s, length=p.ema_bb_period, std=p.ema_bb_std)
        if bb is None or ema is None:
            cols[tk] = pd.Series(0.0, index=pm.index)
            continue
        band_col = next((c for c in bb.columns if c.startswith(band_key)), None)
        if band_col is None:
            cols[tk] = pd.Series(0.0, index=pm.index)
            continue
        # Buy when EMA above the chosen band; sell (mask=0) when not.
        mask = (ema > bb[band_col]).astype(float).fillna(0.0)
        cols[tk] = mask.reindex(pm.index, fill_value=0.0)
    return pd.DataFrame(cols, index=pm.index).fillna(0.0) if cols else pd.DataFrame(1.0, index=pm.index)


def _regime(pm: pd.DataFrame, p: Params) -> pd.Series:
    """
    Composite regime from SMA trend × rolling volatility percentile.

    FIX v8-#2: volatility threshold uses expanding quantile — at period t,
    only vol data [0..t] determines the threshold. No future data leaks.
    """
    ticker = p.risky_tickers[0] if p.risky_tickers else None
    if not p.use_regime or ticker is None or ticker not in pm.columns:
        return pd.Series("Neutral", index=pm.index)
    df = pm[ticker].dropna().to_frame("close")
    df["sma"] = df["close"].rolling(p.regime_sma, min_periods=1).mean()
    df["rv"]  = (df["close"].pct_change()
                 .rolling(p.regime_vol_lb, min_periods=3).std()
                 * np.sqrt(p.periods_per_year))
    # Expanding quantile: threshold at time t uses only vol history [0..t]
    vol_threshold = df["rv"].expanding(min_periods=p.regime_vol_lb).quantile(
        p.regime_vol_pct / 100
    )
    df["reg"] = "Neutral"
    df.loc[(df["close"] > df["sma"]) & (df["rv"] <= vol_threshold), "reg"] = "BullLowVol"
    df.loc[(df["close"] <= df["sma"]) | (df["rv"] > vol_threshold), "reg"] = "BearOrHighVol"
    return df["reg"].reindex(pm.index, fill_value="Neutral")


def _ta(series: pd.Series, p: Params) -> pd.Series:
    """
    Compute TA confidence score (0→1) for a single price series.

    Enabled indicators contribute graded scores:
      - EMA trend: 1 if fast>slow, 0 otherwise
      - RSI: linear ramp near oversold/overbought boundaries
      - RMI: linear ramp from rmi_thresh to rmi_thresh+20

    Returns: (1 - ta_weight) + ta_weight × mean(active_scores)
    Falls back to neutral 1.0 if pandas_ta is not installed.
    """
    df = series.dropna().to_frame("c")
    if not TA_OK or len(df) < 3:
        return pd.Series(1.0, index=series.index)
    sc: List[pd.Series] = []
    if p.use_ema and len(df) >= max(p.ema_fast, p.ema_slow) + 2:
        ef = ta.ema(df["c"], length=p.ema_fast)
        es = ta.ema(df["c"], length=p.ema_slow)
        if ef is not None and es is not None:
            sc.append((ef > es).astype(float))
    if p.use_rsi and len(df) >= p.rsi_period + 2:
        rsi = ta.rsi(df["c"], length=p.rsi_period)
        if rsi is not None:
            s2  = pd.Series(1.0, index=df.index)
            s2  = s2.where(rsi >= p.rsi_low,  ((rsi - (p.rsi_low  - 5)) / 5).clip(0, 1))
            s2  = s2.where(rsi <= p.rsi_high, (((p.rsi_high + 5) - rsi) / 5).clip(0, 1))
            sc.append(s2.fillna(1.0))
    if p.use_rmi:
        rmi = ta.rsi(df["c"].pct_change(p.rmi_mom), length=p.rmi_len)
        sc.append(((rmi - p.rmi_thresh) / 20.0).clip(0, 1).fillna(0.5))
    if p.use_bb:
        bb = ta.bbands(df["c"], length=p.bb_period, std=p.bb_std)
        if bb is not None:
            # column name varies by pandas_ta version; try both formats
            pct_b_col = next((c for c in bb.columns if c.startswith("BBP_")), None)
            if pct_b_col:
                pct_b = bb[pct_b_col].clip(0, 1)
                # bullish when price is in lower half of band (mean-reversion bias)
                sc.append((1 - pct_b).fillna(0.5))
    if p.use_macd:
        macd_df = ta.macd(df["c"], fast=p.macd_fast, slow=p.macd_slow, signal=p.macd_signal)
        if macd_df is not None:
            hist_col = next((c for c in macd_df.columns if c.startswith("MACDh_")), None)
            if hist_col:
                hist = macd_df[hist_col]
                # bullish when histogram is positive (MACD above signal); graded by magnitude.
                # Early-window NaN (rolling not yet matured) → fill with 1.0 so the
                # final formula `(1-w)+w*comp` reduces to the no-opinion identity,
                # rather than 0.5 which silently discounts early bars.
                norm = hist / (hist.abs().rolling(50, min_periods=5).max().replace(0, np.nan))
                sc.append(((norm + 1) / 2).clip(0, 1).fillna(1.0))
    if not sc:
        return pd.Series(1.0, index=series.index)
    comp = pd.concat(sc, axis=1).mean(axis=1)
    out = (1 - p.ta_weight) + p.ta_weight * comp
    return out.reindex(series.index, fill_value=1.0)


def _apply_region_class_cap(
    weights: pd.DataFrame, avail: List[str], p: Params
) -> pd.DataFrame:
    """
    Enforce per-region and per-asset-class concentration caps on the weight matrix.

    FIX v8-#5: Vectorised using column grouping instead of row-by-row iteration.
    For each region/class group, compute group sum as fraction of row total,
    and scale down all columns in the group if the fraction exceeds the cap.
    """
    if p.max_region_conc >= 1.0 and p.max_class_conc >= 1.0:
        return weights
    out = weights.copy()

    # Region cap (vectorised)
    if p.max_region_conc < 1.0:
        region_groups: Dict[str, List[str]] = {}
        for col in avail:
            reg = T2R.get(col, "?")
            region_groups.setdefault(reg, []).append(col)
        row_total = out[avail].sum(axis=1).replace(0, np.nan)
        for reg, cols_in_reg in region_groups.items():
            group_sum = out[cols_in_reg].sum(axis=1)
            group_frac = group_sum / row_total
            over_mask = group_frac > p.max_region_conc
            if over_mask.any():
                scale = (p.max_region_conc * row_total / group_sum).clip(upper=1.0)
                for col in cols_in_reg:
                    out.loc[over_mask, col] *= scale[over_mask]

    # Class cap (vectorised, using totals AFTER region scaling)
    if p.max_class_conc < 1.0:
        class_groups: Dict[str, List[str]] = {}
        for col in avail:
            cls = T2C.get(col, "?")
            class_groups.setdefault(cls, []).append(col)
        row_total2 = out[avail].sum(axis=1).replace(0, np.nan)
        for cls, cols_in_cls in class_groups.items():
            group_sum = out[cols_in_cls].sum(axis=1)
            group_frac = group_sum / row_total2
            over_mask = group_frac > p.max_class_conc
            if over_mask.any():
                scale = (p.max_class_conc * row_total2 / group_sum).clip(upper=1.0)
                for col in cols_in_cls:
                    out.loc[over_mask, col] *= scale[over_mask]

    return out


def _build_weights(
    pm: pd.DataFrame,
    mom: pd.DataFrame,
    p: Params,
) -> pd.DataFrame:
    """
    Construct target weight matrix from momentum scores, TA gates, regime, and crash filters.

    Signal pipeline (all vectorised, no row-level loops):
      1. Relative rank → top-N equal-weight selection
      2. Per-ticker absolute momentum gate (each ticker individually vs T-bill;
         NOTE: this departs from classic GEM which uses a blanket gate on the
         primary risky asset only — the per-ticker approach is more selective)
      3. TA confidence gate — either on primary risky only (p.ta_mode='primary')
         or per-position (p.ta_mode='per_position')
      4. Regime gate (BearOrHighVol → zero all equity)
      5. Crash protection — either primary-only or per-position
      6. Vol targeting with p.periods_per_year rolling window
      7. Region/class concentration caps (vectorised)
      8. Dual safe leg allocation (remaining budget → T-bill vs Bond by momentum)

    Returns: holdings DataFrame with same index/columns as pm.
    """
    returns = pm.pct_change()
    avail   = [c for c in p.risky_tickers if c in mom.columns]
    if not avail:
        return pd.DataFrame(0.0, index=pm.index, columns=pm.columns)

    # ── Step 1: Relative ranking → top-N equal weight ────────────────────
    # The ranking signal was proprietary and has been stripped.
    # To use this legacy `_build_weights` path, implement your own ranking
    # helper that takes (pm, p, mz_scores) and returns a rank DataFrame
    # (1 = strongest across the row). See STRIPPED_NOTES.md.
    # Alternatively, write a self-contained plugin that produces target
    # weights directly and skip `_build_weights` entirely (recommended;
    # see strategies/example_signal.py for the plugin API).
    raise NotImplementedError(
        "_build_weights: the ranking signal has been stripped from this "
        "shareable repo. Implement your own signal inside a strategy plugin "
        "and skip this helper. See STRIPPED_NOTES.md and "
        "strategies/example_signal.py."
    )
    mz_scores = mom[avail]
    rank      = None  # was: _relative_rank_signal(pm, p, mz_scores) — REMOVED
    in_top   = (rank <= p.top_n)
    n_active = in_top.sum(axis=1).clip(lower=1)
    weights  = pd.DataFrame(0.0, index=pm.index, columns=avail)
    for col in avail:
        weights[col] = in_top[col].astype(float) / n_active
    weights = weights.clip(upper=p.max_single_w)
    row_sum = weights.sum(axis=1).replace(0, np.nan)
    weights = weights.div(row_sum, axis=0).fillna(0)

    # ── Step 2: Per-ticker absolute momentum gate ─────────────────────────
    tbill_ticker = p.safe_tickers[0] if p.safe_tickers else None
    tbill_mom    = mom[tbill_ticker] if tbill_ticker and tbill_ticker in mom.columns else pd.Series(0.0, index=pm.index)
    for col in avail:
        if col in mom.columns:
            abs_gate = (mom[col] > tbill_mom).astype(float)
            weights[col] = weights[col] * abs_gate

    # ── Step 3: TA confidence gate ────────────────────────────────────────
    if p.ta_mode == "per_position":
        # Each ticker gets its own TA score
        for col in avail:
            if col in pm.columns:
                ta_score = _ta(pm[col], p).reindex(pm.index, fill_value=1.0)
                weights[col] = weights[col] * ta_score
    else:
        # Primary-only: single TA applied as blanket gate to all positions
        primary = p.risky_tickers[0] if p.risky_tickers else None
        if primary and primary in pm.columns:
            ta_score = _ta(pm[primary], p).reindex(pm.index, fill_value=1.0)
        else:
            ta_score = pd.Series(1.0, index=pm.index)
        for col in avail:
            weights[col] = weights[col] * ta_score

    # ── Step 3c: EMA × Bollinger Band cross filter (entry/exit) ───────────
    # Binary 0/1 mask per ticker. Buy condition: EMA(span) > BB band.
    # Exit (mask=0) is the natural inverse — weight is zeroed on the bar
    # the cross flips, and the stops module handles trailing risk on the
    # ones still open. Composable with all other gates above.
    if getattr(p, "use_ema_bb_cross", False):
        ebb_mask = _ema_bb_cross_mask(pm, p)
        for col in avail:
            if col in ebb_mask.columns:
                weights[col] = weights[col] * ebb_mask[col].reindex(pm.index, fill_value=0.0)

    # ── Step 4: Regime gate ───────────────────────────────────────────────
    regime_ok = (_regime(pm, p) != "BearOrHighVol").astype(float)
    for col in avail:
        weights[col] = weights[col] * regime_ok

    # ── Step 5: Crash protection ──────────────────────────────────────────
    if p.use_crash:
        if p.crash_mode == "per_position":
            for col in avail:
                if col in pm.columns:
                    trailing = pm[col].pct_change(p.crash_lb)
                    crash_gate = pd.Series(1.0, index=pm.index)
                    crash_gate[trailing < p.crash_thr] = p.crash_scale
                    weights[col] = weights[col] * crash_gate
        else:
            primary = p.risky_tickers[0] if p.risky_tickers else None
            if primary and primary in pm.columns:
                trailing = pm[primary].pct_change(p.crash_lb)
                crash_gate = pd.Series(1.0, index=pm.index)
                crash_gate[trailing < p.crash_thr] = p.crash_scale
                for col in avail:
                    weights[col] = weights[col] * crash_gate

    # ── Step 6: Vol targeting ─────────────────────────────────────────────
    if p.use_vol_target:
        vol_window = p.periods_per_year
        ann_vol = returns[avail].rolling(vol_window, min_periods=3).std() * np.sqrt(p.periods_per_year)
        for col in avail:
            if col in ann_vol.columns:
                leverage = (p.vol_target / ann_vol[col].clip(lower=0.01)).clip(upper=p.max_leverage)
                weights[col] = (weights[col] * leverage).clip(upper=p.max_pos_cap)
        total = weights.sum(axis=1).clip(lower=1e-9)
        over  = total > p.max_gross_exp
        weights.loc[over] = weights.loc[over].div(total[over], axis=0)

    # ── Step 7: Region/class concentration caps ───────────────────────────
    weights = _apply_region_class_cap(weights, avail, p)

    # ── Step 8: Assemble full holdings + dual safe leg ────────────────────
    holdings = pd.DataFrame(0.0, index=pm.index, columns=pm.columns)
    for col in avail:
        if col in holdings.columns:
            holdings[col] = weights[col]

    safe_budget = (1.0 - holdings[avail].sum(axis=1).clip(upper=1.0)).clip(lower=0.0)
    if p.use_bond_alt and len(p.safe_tickers) >= 2:
        t0, t1 = p.safe_tickers[0], p.safe_tickers[1]
        if t0 in mom.columns and t1 in mom.columns:
            use_bond = (mom[t1] > mom[t0]).astype(float)
            if t0 in holdings.columns: holdings[t0] += safe_budget * (1 - use_bond)
            if t1 in holdings.columns: holdings[t1] += safe_budget * use_bond
        elif t0 in holdings.columns:
            holdings[t0] += safe_budget
    elif p.safe_tickers and p.safe_tickers[0] in holdings.columns:
        holdings[p.safe_tickers[0]] += safe_budget

    return holdings.fillna(0.0)


def _apply_stops_single_pass(
    target_holdings: pd.DataFrame,
    pm: pd.DataFrame,
    p: Params,
) -> pd.DataFrame:
    """
    Single forward pass: apply stop losses, profit targets, and time stops
    to the pre-computed target weight matrix. When a stop fires, the position
    is zeroed and a cooldown of p.stop_cooldown periods is enforced — the
    weight stays at zero even if momentum still qualifies.

    FIX v8-#3: Replaces the logically unsound two-pass mechanism from v7.
    All stop state (entry price, peak, hold count, cooldown) is tracked in
    one forward loop, producing the final executable holdings directly.

    Returns: modified holdings DataFrame (safe asset receives freed weight).
    """
    avail = [c for c in p.risky_tickers if c in pm.columns and c in target_holdings.columns]
    safe  = p.safe_tickers[0] if p.safe_tickers else None

    if p.stop_type == "None" and not p.use_profit_target and not p.use_time_stop:
        return target_holdings

    out = target_holdings.copy()

    # Per-position state
    entry_price:  Dict[str, Optional[float]] = {c: None for c in avail}
    peak_price:   Dict[str, Optional[float]] = {c: None for c in avail}
    hold_count:   Dict[str, int]             = {c: 0    for c in avail}
    atr_at_entry: Dict[str, Optional[float]] = {c: None for c in avail}
    cooldown_remaining: Dict[str, int]       = {c: 0    for c in avail}

    # Pre-compute ATR series for all avail tickers
    atr_series = {c: _atr(pm[c], p.atr_period) for c in avail if c in pm.columns}

    for t_idx, date_val in enumerate(out.index):
        for col in avail:
            price     = float(pm[col].iloc[t_idx]) if t_idx < len(pm) else np.nan
            target_w  = float(out.loc[date_val, col])
            atr_val   = float(atr_series[col].iloc[t_idx]) if col in atr_series and t_idx < len(atr_series[col]) else np.nan

            # ── Cooldown enforcement: override target weight to 0 ─────
            if cooldown_remaining[col] > 0:
                freed = target_w
                out.loc[date_val, col] = 0.0
                if safe and safe in out.columns and freed > 0:
                    current_safe = float(out.loc[date_val, safe])
                    out.loc[date_val, safe] = min(1.0, current_safe + freed)
                cooldown_remaining[col] -= 1
                # Don't update entry/peak — position is not held
                entry_price[col] = peak_price[col] = atr_at_entry[col] = None
                hold_count[col] = 0
                continue

            if target_w > 0:
                # Track entry
                if entry_price[col] is None:
                    entry_price[col]  = price
                    peak_price[col]   = price
                    hold_count[col]   = 1
                    atr_at_entry[col] = atr_val
                else:
                    hold_count[col] += 1
                    if not np.isnan(price) and price > (peak_price[col] or 0):
                        peak_price[col] = price

                ep  = entry_price[col]
                pk  = peak_price[col]
                ae  = atr_at_entry[col]
                ret_from_entry = (price / ep - 1) if ep and ep != 0 else 0.0
                stop_hit = target_hit = False

                # ── Stop loss checks ──────────────────────────────────
                if p.stop_type == "Hard % Stop" and ret_from_entry < -p.hard_stop_pct:
                    stop_hit = True
                elif p.stop_type == "ATR Stop" and ep and ae and not np.isnan(ae):
                    if price < ep - p.atr_mult_stop * ae:
                        stop_hit = True
                elif p.stop_type == "Trailing % Stop" and pk:
                    if price < pk * (1 - p.trail_pct):
                        stop_hit = True
                elif p.stop_type == "Trailing ATR Stop" and pk and not np.isnan(atr_val):
                    if price < pk - p.trail_atr_mult * atr_val:
                        stop_hit = True

                # ── Profit target checks ──────────────────────────────
                if p.use_profit_target and not stop_hit:
                    if p.profit_r_mult > 0 and ae and ep and not np.isnan(ae):
                        stop_dist = p.atr_mult_stop * ae
                        r_target  = (p.profit_r_mult * stop_dist / ep) if ep != 0 else p.profit_target_pct
                        if ret_from_entry >= r_target:
                            target_hit = True
                    elif ret_from_entry >= p.profit_target_pct:
                        target_hit = True

                # ── Time stop ─────────────────────────────────────────
                if p.use_time_stop and hold_count[col] >= p.time_stop_n:
                    stop_hit = True

                # ── Execute stop / target ─────────────────────────────
                if stop_hit or target_hit:
                    freed = float(out.loc[date_val, col])
                    out.loc[date_val, col] = 0.0
                    if safe and safe in out.columns:
                        current_safe = float(out.loc[date_val, safe])
                        out.loc[date_val, safe] = min(1.0, current_safe + freed)
                    # Activate cooldown for next N periods
                    cooldown_remaining[col] = p.stop_cooldown
                    entry_price[col] = peak_price[col] = atr_at_entry[col] = None
                    hold_count[col] = 0
            else:
                # Position not held this period — reset state
                entry_price[col] = peak_price[col] = atr_at_entry[col] = None
                hold_count[col] = 0
                # Don't reset cooldown — it counts down regardless

    return out


def _metrics(
    equity: pd.Series,
    bench: Optional[pd.Series],
    p: Params,
    n_trades: int = 0,
    turnover: float = 0.0,
) -> dict:
    """
    FIX #10: Strip leading flat (warm-up) periods before computing CAGR/MaxDD.
    FIX #11: CAGR and MaxDD computed on the same trimmed series for consistent Calmar.
    FIX #12: Metric type allowlist used for formatting — ratio metrics never get % format.
    """
    r   = equity.pct_change().dropna()
    ppy = p.periods_per_year
    rf  = (1 + p.rf_annual) ** (1 / ppy) - 1

    # Strip warm-up: find first period with non-zero return
    active_start = r.ne(0).idxmax() if r.ne(0).any() else r.index[0]
    eq_active    = equity.loc[active_start:]
    r_active     = eq_active.pct_change().dropna()

    if len(eq_active) < 2 or eq_active.iloc[0] == 0:
        return {}

    n_active = len(eq_active)
    cagr     = (eq_active.iloc[-1] / eq_active.iloc[0]) ** (ppy / max(n_active, 1)) - 1
    ex       = r_active - rf
    std      = r_active.std()
    sharpe   = ex.mean() / std * np.sqrt(ppy) if std > 0 else 0.0
    neg      = ex[ex < 0]
    neg_std  = neg.std() if len(neg) > 1 else 0.0
    sortino  = ex.mean() / neg_std * np.sqrt(ppy) if neg_std and neg_std > 0 else 0.0
    maxdd    = float(((eq_active / eq_active.cummax()) - 1).min())
    calmar   = cagr / abs(maxdd) if maxdd != 0 else 0.0
    var_v    = float(np.percentile(r_active, p.var_pct))
    cvar_v   = float(r_active[r_active <= var_v].mean()) if (r_active <= var_v).any() else var_v

    m = dict(
        CAGR=cagr, Sharpe=sharpe, Sortino=sortino, Calmar=calmar, MaxDD=maxdd,
        VaR=var_v, CVaR=cvar_v, AnnVol=std * np.sqrt(ppy),
        Turnover=turnover, FinalValue=equity.iloc[-1], Trades=n_trades,
    )

    if bench is not None and len(bench) > 1:
        br = bench.pct_change().dropna()
        # Align on common dates: inner join to avoid NaN from reindex gaps
        common_idx = r_active.index.intersection(br.index)
        if len(common_idx) < 4:
            # Fallback: try nearest-date alignment for monthly data
            # method="nearest" deprecated in pandas 2.0 — use get_indexer instead
            _indexer = br.index.get_indexer(r_active.index, method="nearest",
                                            tolerance=pd.Timedelta("7D"))
            _valid   = _indexer >= 0
            br_reindexed = pd.Series(
                np.where(_valid, br.iloc[np.where(_valid, _indexer, 0)].values, np.nan),
                index=r_active.index,
                name=br.name,
            ).dropna()
            rr = r_active.reindex(br_reindexed.index).dropna()
            br = br_reindexed.reindex(rr.index)
        else:
            rr = r_active.loc[common_idx]
            br = br.loc[common_idx]

        if len(br) > 3 and len(rr) > 3:
            cv    = np.cov(rr, br)
            beta  = cv[0, 1] / cv[1, 1] if cv[1, 1] != 0 else 0.0
            bc    = (bench.iloc[-1] / bench.iloc[0]) ** (ppy / max(len(bench), 1)) - 1
            alpha = (cagr - p.rf_annual) - beta * (bc - p.rf_annual)
            te    = (rr - br).std() * np.sqrt(ppy)
            ir    = (rr - br).mean() / te * np.sqrt(ppy) if te > 0 else 0.0
            m.update(Beta=beta, Alpha=alpha, InfoRatio=ir, TrackErr=te)
    return m


# FIX #12: explicit allowlists for metric formatting
_PCT_METRICS   = {"CAGR","MaxDD","VaR","CVaR","AnnVol","Turnover","Alpha","TrackErr"}
_RATIO_METRICS = {"Sharpe","Sortino","Calmar","Beta","InfoRatio"}


def _fmt(m: dict) -> dict:
    out: Dict[str, str] = {}
    for k, v in m.items():
        if k == "Trades":      out[k] = str(v)
        elif k == "FinalValue": out[k] = f"${v:,.0f}"
        elif k in _PCT_METRICS: out[k] = f"{v:.2%}"
        elif k in _RATIO_METRICS: out[k] = f"{v:.2f}"
        elif isinstance(v, float): out[k] = f"{v:.4f}"
        else: out[k] = str(v)
    return out


def run_scenario(p: Params, prices_m_input: pd.DataFrame) -> dict:
    """
    Run a complete self-contained backtest for one Params instance.

    FIX v8-#3: Single forward pass — _build_weights produces target weights
    vectorised, then _apply_stops_single_pass runs one forward loop that
    applies stops + cooldown. No two-pass redundancy.

    FIX v8-#12: Uses prices_m_input without mutation (no in-place column adds).

    Returns dict with: equity, metrics, holdings, returns, bench.
    """
    # The benchmark column must be carried into `pm` even though it is never
    # tradeable: the BharatTrader RS signals (_rs_bharat_rank_signal /
    # _rs_bharat_score) divide each ticker by the benchmark and silently return
    # all-zeros when it is absent. Dropping it here made every RS-based
    # selection_mode (rs_bharat / blend) and the RS gate pick nothing → 0
    # trades, 0% return. Dedup so a bench that is also a risky/safe ticker is
    # not duplicated; bench is not in p.risky_tickers, so _build_weights never
    # selects it as a holding.
    _needed = list(p.risky_tickers) + list(p.safe_tickers)
    if getattr(p, "bench_ticker", None):
        _needed.append(p.bench_ticker)
    if getattr(p, "use_regional_bench", False) and getattr(p, "bench_ticker_india", None):
        _needed.append(p.bench_ticker_india)
    avail_all = [c for c in dict.fromkeys(_needed) if c in prices_m_input.columns]
    pm = prices_m_input[avail_all].ffill() if avail_all else prices_m_input.copy()

    # Single pass: dispatch to the chosen strategy plugin → target weights,
    # then apply shared stops/cooldown post-processing. The plugin owns the
    # entry logic; the platform owns the exits.
    plugin_name = getattr(p, "plugin_name", "dual_momentum")
    try:
        signal_fn = strategy_loader.load_signal(plugin_name)
    except KeyError:
        signal_fn = strategy_loader.load_signal("dual_momentum")
    target_holdings = signal_fn(pm, p, _sys.modules[__name__])

    # Stop dispatch: composed strategies provide their own stop component;
    # monolithic strategies use the platform default _apply_stops_single_pass.
    if plugin_name == "composed":
        import json as _json_stops
        try:
            recipe = _json_stops.loads(getattr(p, "recipe_json", "") or "{}") or {}
        except Exception:
            recipe = {}
        stop_name = recipe.get("stop", "platform_default")
        try:
            stop_fn = component_loader.load("stop", stop_name)
            final_holdings = stop_fn(target_holdings, pm, p, _sys.modules[__name__])
        except KeyError:
            final_holdings = _apply_stops_single_pass(target_holdings, pm, p)
    else:
        final_holdings = _apply_stops_single_pass(target_holdings, pm, p)

    if not VBT_OK:
        ret_m    = pm.pct_change()
        port_ret = (final_holdings.shift(1) * ret_m).sum(axis=1) - p.tc_pct * final_holdings.diff().abs().sum(axis=1)
        equity   = (1 + port_ret).cumprod() * p.initial_capital
        equity.name = "Portfolio"
        turnover = float(final_holdings.diff().abs().sum(axis=1).mean())
        n_trades = int((final_holdings.diff().abs() > 0.01).sum().sum())
    else:
        size    = final_holdings
        entries = size > 0
        exits   = size == 0
        try:
            pf = vbt.Portfolio.from_signals(
                pm, entries=entries, exits=exits,
                size=size, size_type="targetpercent", direction="longonly",
                init_cash=p.initial_capital, fees=p.tc_pct, freq=p.freq,
                group_by=True, cash_sharing=True,
            )
        except Exception:
            pf = vbt.Portfolio.from_signals(
                pm, entries=entries, exits=exits,
                direction="longonly", init_cash=p.initial_capital,
                fees=p.tc_pct, freq=p.freq,
            )
        equity = pf.total_value() if hasattr(pf, "total_value") else pf.value()
        if isinstance(equity, pd.DataFrame):
            if equity.empty:
                equity = pd.Series(dtype=float, name="Portfolio")
            else:
                equity = equity.iloc[:, 0]
        if not isinstance(equity, pd.Series) or equity.empty:
            equity = pd.Series(dtype=float, name="Portfolio")
        equity.name = "Portfolio"
        try:
            turnover = float(pf.turnover.mean())
        except Exception:
            turnover = float(final_holdings.diff().abs().sum(axis=1).mean())
        n_trades = len(pf.orders) if hasattr(pf, "orders") else 0

    bench = prices_m_input[p.bench_ticker].ffill() if p.bench_ticker in prices_m_input.columns else None
    met   = _metrics(equity, bench, p, n_trades, turnover)
    result = dict(
        equity=equity, metrics=met, holdings=final_holdings,
        returns=equity.pct_change().dropna(), bench=bench,
    )

    # Persist backtest + trades to DuckDB
    try:
        _conn = duckdb.connect(DB_PATH)
        _init_db(_conn)
        # Include the calendar date so same-day re-runs overwrite (cheap to
        # iterate during development) but cross-day runs accumulate history.
        # config_hash is also stored on the row for grouping/comparison.
        import hashlib as _hl_run
        from datetime import date as _date_run
        _ch = config_hash(p, data_fingerprint(pm))
        _run_id = _hl_run.md5(f"{_ch}|{_date_run.today().isoformat()}".encode()).hexdigest()[:16]
        save_backtest(_conn, _run_id, p, result, pm)
        _conn.close()
    except Exception:
        pass

    return result


# ══════════════════════════════════════════════════════════════════════════════
# RETROSPECTIVE RANKING ENGINE (as-of-date analysis)
# ══════════════════════════════════════════════════════════════════════════════

def compute_retrospective_rankings(
    prices_m_input: pd.DataFrame,
    tickers: List[str],
    return_windows: List[int],
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    top_n: int = 50,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    For each month-end date in [date_start, date_end], compute trailing
    returns over each window in return_windows, rank all tickers, and
    return the top_n for each date.

    Uses only data available up to each as-of date — no look-ahead.

    Args:
        prices_m_input: monthly resampled price DataFrame
        tickers: list of ticker columns to rank
        return_windows: list of lookback periods in months (e.g. [1, 3, 6, 12])
        date_start: optional start date filter (inclusive)
        date_end: optional end date filter (inclusive)
        top_n: how many tickers to show per date

    Returns:
        (long_table, per_date_rankings)
        long_table: DataFrame with columns [Date, Ticker, 1M_Ret, 3M_Ret, ..., Composite_Rank]
        per_date_rankings: dict mapping date_str → DataFrame of top_n ranked tickers
    """
    available = [t for t in tickers if t in prices_m_input.columns]
    if not available:
        return pd.DataFrame(), {}

    pm = prices_m_input[available].ffill()
    idx = pm.index
    if date_start:
        idx = idx[idx >= pd.Timestamp(date_start)]
    if date_end:
        idx = idx[idx <= pd.Timestamp(date_end)]

    # Pre-compute all return matrices
    ret_matrices: Dict[int, pd.DataFrame] = {}
    for window in return_windows:
        ret_matrices[window] = pm.pct_change(window)

    all_rows: List[dict] = []
    per_date: Dict[str, pd.DataFrame] = {}

    for dt in idx:
        row_data: List[dict] = []
        for ticker in available:
            entry: dict = {"Date": dt.strftime("%Y-%m-%d"), "Ticker": ticker}
            entry["Region"] = T2R.get(ticker, "?")
            entry["Class"]  = T2C.get(ticker, "?")
            for window in return_windows:
                col_name = f"{window}M_Ret"
                val = ret_matrices[window].loc[dt, ticker] if dt in ret_matrices[window].index else np.nan
                entry[col_name] = float(val) if not np.isnan(val) else np.nan
            row_data.append(entry)

        df_date = pd.DataFrame(row_data)

        # Composite rank: average rank across all return windows (lower = better)
        rank_cols = []
        for window in return_windows:
            col_name = f"{window}M_Ret"
            rank_col = f"{window}M_Rank"
            df_date[rank_col] = df_date[col_name].rank(ascending=False, na_option="bottom")
            rank_cols.append(rank_col)

        df_date["Composite_Rank"] = df_date[rank_cols].mean(axis=1).rank()

        # Top N
        df_top = df_date.nsmallest(top_n, "Composite_Rank").copy()
        df_top = df_top.sort_values("Composite_Rank")

        # Format returns as percentages for display
        date_key = dt.strftime("%Y-%m-%d")
        per_date[date_key] = df_top
        all_rows.extend(df_top.to_dict("records"))

    long_table = pd.DataFrame(all_rows)
    return long_table, per_date

# ══════════════════════════════════════════════════════════════════════════════
# DATA QUALITY DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════════════════

def run_data_quality_checks(pm: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """
    Comprehensive data quality audit for backtesting integrity.

    Checks per ticker:
      - Date range coverage (first/last available date)
      - Total data points
      - Missing/NaN count and percentage
      - Longest gap (consecutive NaN/missing periods)
      - Stale price detection (consecutive identical closes)
      - Zero-return streaks (potential delisting/suspension)
      - Outlier returns (|return| > 3σ count)
      - Survivorship flag (data starts late or ends early)

    Returns DataFrame with one row per ticker, columns = check results.
    """
    results: List[dict] = []
    for tk in tickers:
        if tk not in pm.columns:
            results.append({"Ticker": tk, "Status": "❌ NOT LOADED", "Coverage": "N/A"})
            continue
        series = pm[tk]
        total  = len(series)
        nans   = int(series.isna().sum())
        clean  = series.dropna()
        if len(clean) < 2:
            results.append({"Ticker": tk, "Status": "❌ <2 data points", "Coverage": "N/A"})
            continue

        first_date = clean.index[0].strftime("%Y-%m-%d")
        last_date  = clean.index[-1].strftime("%Y-%m-%d")

        # Longest gap: consecutive NaN streak
        is_nan  = series.isna().astype(int)
        groups  = is_nan.ne(is_nan.shift()).cumsum()
        longest_gap = is_nan.groupby(groups).sum().max() if nans > 0 else 0

        # Stale prices: longest streak of identical closes
        diffs   = clean.diff().abs()
        is_zero = (diffs == 0).astype(int)
        groups2 = is_zero.ne(is_zero.shift()).cumsum()
        stale_streak = is_zero.groupby(groups2).sum().max() if is_zero.sum() > 0 else 0

        # Zero-return streaks
        rets    = clean.pct_change()
        zero_ret = (rets == 0).astype(int)
        groups3 = zero_ret.ne(zero_ret.shift()).cumsum()
        zero_streak = zero_ret.groupby(groups3).sum().max() if zero_ret.sum() > 0 else 0

        # Outlier returns (|r| > 3σ)
        ret_std = rets.std()
        outliers = int((rets.abs() > 3 * ret_std).sum()) if ret_std > 0 else 0

        # Survivorship risk flags
        overall_first = pm.index[0]
        overall_last  = pm.index[-1]
        late_start = (clean.index[0] - overall_first).days > 365
        early_end  = (overall_last - clean.index[-1]).days > 90

        status = "✅ OK"
        warnings_list = []
        if nans / total > 0.1:     warnings_list.append(f"High NaN: {nans/total:.0%}")
        if longest_gap > 6:        warnings_list.append(f"Gap: {longest_gap} periods")
        if stale_streak > 5:       warnings_list.append(f"Stale: {stale_streak} identical")
        if zero_streak > 5:        warnings_list.append(f"Zero-ret: {zero_streak} periods")
        if outliers > 10:          warnings_list.append(f"Outliers: {outliers}")
        if late_start:             warnings_list.append("Late start (survivorship?)")
        if early_end:              warnings_list.append("Early end (delisted?)")
        if warnings_list:
            status = "⚠️ " + " | ".join(warnings_list)

        results.append({
            "Ticker":       tk,
            "Region":       T2R.get(tk, "?"),
            "First Date":   first_date,
            "Last Date":    last_date,
            "Points":       len(clean),
            "NaN %":        f"{nans/total:.1%}" if total > 0 else "N/A",
            "Longest Gap":  int(longest_gap),
            "Stale Streak": int(stale_streak),
            "Zero Streak":  int(zero_streak),
            "Outlier Rets": outliers,
            "Status":       status,
        })

    return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════════════════════
# WALK-FORWARD OPTIMIZATION (restored from v5, adapted to v8 Params)
# ══════════════════════════════════════════════════════════════════════════════

def run_walk_forward(
    p: Params,
    prices_m_input: pd.DataFrame,
    is_months: int = 60,
    oos_months: int = 12,
    lb_grid: Optional[List[int]] = None,
    topn_grid: Optional[List[int]] = None,
    opt_metric: str = "Calmar",
    prog=None,
) -> Tuple[Optional[pd.Series], Optional[pd.DataFrame], Optional[str]]:
    """
    Walk-Forward Optimization: rolling in-sample optimisation → out-of-sample evaluation.

    For each window:
      1. Optimise (lookback, top_n) on IS period by maximising opt_metric
      2. Apply best params to OOS period
      3. Chain-link OOS equity curves

    Uses the v8 backtest engine (expanding z-scores, single-pass stops) throughout.
    Regime is re-computed independently on each IS/OOS slice — no leakage.

    Args:
        p: base Params (other params stay fixed; lb_windows and top_n are swept)
        prices_m_input: monthly price DataFrame (not mutated)
        is_months: in-sample window length
        oos_months: out-of-sample step length
        lb_grid: lookback values to search (default [3,6,9,12,15,18])
        topn_grid: top-N values to search (default [1,2,3])
        opt_metric: metric to maximise in IS (Calmar/Sharpe/Sortino)
        prog: optional st.progress bar

    Returns: (stitched_oos_equity, param_history_df, error_string_or_None)
    """
    if lb_grid is None:
        lb_grid = [3, 6, 9, 12, 15, 18]
    if topn_grid is None:
        topn_grid = [1, 2, 3]

    pm = prices_m_input.copy()
    need = is_months + oos_months
    if len(pm) < need:
        return None, None, f"Need ≥{need} monthly bars. Have {len(pm)}."

    dates   = pm.index
    segs: List[pd.Series] = []
    history: List[dict]   = []
    idx     = 0
    total   = max(1, (len(dates) - is_months - oos_months) // oos_months)

    while idx + is_months + oos_months <= len(dates):
        is_end  = idx + is_months
        oos_end = is_end + oos_months
        if oos_end > len(dates):
            break

        is_pm  = pm.iloc[idx:is_end]
        oos_pm = pm.iloc[is_end:oos_end]

        # Grid search on IS
        best_score  = -np.inf
        best_params = {"lb": lb_grid[0], "topn": topn_grid[0]}

        for lb_val in lb_grid:
            for tn_val in topn_grid:
                try:
                    p_is = params_from({**asdict(p), "lb_windows": [lb_val], "top_n": tn_val})
                    res_is = run_scenario(p_is, is_pm)
                    score  = res_is["metrics"].get(opt_metric, -np.inf)
                    if isinstance(score, (int, float)) and score > best_score:
                        best_score  = score
                        best_params = {"lb": lb_val, "topn": tn_val}
                except Exception:
                    continue

        # Apply best to OOS
        try:
            p_oos = params_from({**asdict(p), "lb_windows": [best_params["lb"]], "top_n": best_params["topn"]})
            res_oos = run_scenario(p_oos, oos_pm)
        except Exception:
            idx += oos_months
            continue

        segs.append(res_oos["equity"])
        oos_met = res_oos["metrics"]
        history.append({
            "IS Start":         str(dates[idx].date()),
            "IS End":           str(dates[is_end - 1].date()),
            "OOS Start":        str(dates[is_end].date()),
            "OOS End":          str(dates[oos_end - 1].date()),
            "Best Lookback":    best_params["lb"],
            "Best Top-N":       best_params["topn"],
            f"IS {opt_metric}": round(best_score, 2),
            "OOS Calmar":       round(float(oos_met.get("Calmar", 0)), 2),
            "OOS Sharpe":       round(float(oos_met.get("Sharpe", 0)), 2),
            "OOS CAGR":         f"{oos_met.get('CAGR', 0):.2%}",
        })

        if prog:
            prog.progress(min(len(history) / total, 1.0), text=f"WFO {len(history)}/{total}")
        idx += oos_months

    if prog:
        prog.empty()

    if not segs:
        return None, None, "No valid OOS windows produced."

    # Chain-link: scale each segment so it starts where the previous ended
    stitched = segs[0].copy()
    for seg in segs[1:]:
        scale    = stitched.iloc[-1] / seg.iloc[0] if seg.iloc[0] != 0 else 1.0
        stitched = pd.concat([stitched, seg * scale])
    stitched = stitched[~stitched.index.duplicated(keep="last")]
    stitched.name = "WFO_OOS"

    return stitched, pd.DataFrame(history), None


# ══════════════════════════════════════════════════════════════════════════════
# TURNOVER & COST IMPACT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def compute_turnover_impact(
    holdings: pd.DataFrame,
    prices_m_input: pd.DataFrame,
    p: Params,
) -> dict:
    """
    Decompose strategy returns into gross vs net, quantify cost drag,
    and compute turnover statistics.

    Returns dict with:
      - gross_equity: equity curve without any transaction costs
      - net_equity: equity curve with TC applied
      - cost_drag_annual: annualised cost drag (gross CAGR - net CAGR)
      - avg_monthly_turnover: mean absolute weight change per period
      - turnover_series: time series of per-period turnover
      - cost_series: time series of per-period cost paid
      - holding_period_avg: average holding period in months
    """
    avail = [c for c in holdings.columns if c in prices_m_input.columns]
    pm = prices_m_input[avail].ffill()
    ret_m = pm.pct_change()

    # Weight changes = turnover
    weight_changes = holdings[avail].diff().abs()
    turnover_series = weight_changes.sum(axis=1)
    cost_series     = turnover_series * p.tc_pct

    # Gross returns (no TC)
    gross_port_ret = (holdings[avail].shift(1) * ret_m[avail]).sum(axis=1)
    gross_equity   = (1 + gross_port_ret).cumprod() * p.initial_capital
    gross_equity.name = "Gross"

    # Net returns (with TC)
    net_port_ret = gross_port_ret - cost_series
    net_equity   = (1 + net_port_ret).cumprod() * p.initial_capital
    net_equity.name = "Net"

    # Compute CAGR for both
    ppy = p.periods_per_year
    n   = len(gross_equity)
    if n > 1 and gross_equity.iloc[0] > 0:
        gross_cagr = (gross_equity.iloc[-1] / gross_equity.iloc[0]) ** (ppy / n) - 1
        net_cagr   = (net_equity.iloc[-1]   / net_equity.iloc[0])   ** (ppy / n) - 1
    else:
        gross_cagr = net_cagr = 0.0

    cost_drag_annual = gross_cagr - net_cagr

    # Average holding period (inverse of one-way turnover)
    avg_turnover = float(turnover_series.mean())
    holding_period_avg = (2.0 / avg_turnover) if avg_turnover > 0 else float("inf")

    return dict(
        gross_equity=gross_equity,
        net_equity=net_equity,
        gross_cagr=gross_cagr,
        net_cagr=net_cagr,
        cost_drag_annual=cost_drag_annual,
        avg_monthly_turnover=avg_turnover,
        turnover_series=turnover_series,
        cost_series=cost_series,
        holding_period_avg=holding_period_avg,
    )


# ══════════════════════════════════════════════════════════════════════════════
# SCENARIO ENGINE HELPERS
# ══════════════════════════════════════════════════════════════════════════════
METRIC_KEYS = ["CAGR","Sharpe","Sortino","Calmar","MaxDD","AnnVol","VaR","CVaR","FinalValue"]
NEG_METRICS  = {"MaxDD","AnnVol","VaR","CVaR","TrackErr"}

SWEEP_CATALOG = {
    "Lookback (max months)":  ("lb_windows",   [3,6,9,12,15,18,24], "lb"),
    "Top-N Positions":        ("top_n",         [1,2,3,4,5],         "int"),
    "Hard Stop %":            ("hard_stop_pct", [0.05,0.08,0.10,0.15,0.20,0.25], "float"),
    "Trailing Stop %":        ("trail_pct",     [0.05,0.08,0.10,0.15,0.20],      "float"),
    "Vol Target %":           ("vol_target",    [0.08,0.10,0.12,0.15,0.20,0.25], "float"),
    "Risk % Per Trade":       ("risk_pct",      [0.005,0.01,0.015,0.02,0.03],    "float"),
    "Max Gross Exposure":     ("max_gross_exp", [0.5,0.6,0.7,0.8,0.9,1.0],       "float"),
    "Portfolio Heat %":       ("heat_limit",    [0.04,0.06,0.08,0.10,0.15],      "float"),
    "Exec Delay":             ("exec_delay",    [0,1,2],                          "int"),
    "Regime SMA":             ("regime_sma",    [5,8,10,12,15,18],                "int"),
    "TC %":                   ("tc_pct",        [0.0,0.001,0.002,0.005,0.01],     "float"),
    "Crash Scale":            ("crash_scale",   [0.0,0.25,0.5,0.75,1.0],          "float"),
    "Max Leverage":           ("max_leverage",  [1.0,1.5,2.0,2.5,3.0],            "float"),
    "RS Exit Threshold":      ("rs_exit_thr",   [0.25,0.35,0.45,0.55,0.65],      "float"),
    "RSI Exit Threshold":     ("rsi_exit_thr",  [40.0,45.0,50.0,55.0,60.0],      "float"),
}

CRISIS = {
    "Dot-com (2000–02)":  ("2000-03-01","2002-10-31"),
    "GFC (2007–09)":      ("2007-10-01","2009-03-31"),
    "Flash Crash (2010)": ("2010-05-01","2010-07-31"),
    "Euro Debt (2011)":   ("2011-07-01","2011-10-31"),
    "COVID (2020-Q1)":    ("2020-02-01","2020-05-31"),
    "Rate Hike (2022)":   ("2022-01-01","2022-12-31"),
}


def _override(p: Params, key: str, val: Any, kind: str) -> Params:
    """Override one Params field. Ensures lb values are integers before wrapping in list."""
    d = asdict(p)
    if kind == "lb":
        d[key] = [int(val)]          # always integer for pct_change(lb)
    elif kind == "int":
        d[key] = int(val)
    else:
        d[key] = val
    return params_from(d)


def monte_carlo(returns: pd.Series, p: Params, n: int = 500, block: int = 6) -> pd.DataFrame:
    """
    Block-bootstrap Monte Carlo simulation.

    Samples contiguous blocks of length `block` from the historical return
    stream to preserve autocorrelation, then chains them to produce `n`
    simulated equity paths.

    FIX v8-#3 (from v7): guard against n_per <= block to prevent OOB.

    Args:
        returns: historical return series (e.g. monthly)
        p: Params for initial_capital
        n: number of simulated paths
        block: block size in periods (6 = 6 months standard)

    Returns: DataFrame of shape (n_periods, n) — simulated equity paths.
    """
    r     = returns.values
    n_per = len(r)
    if n_per <= block:         # FIX #3
        return pd.DataFrame()
    paths = np.empty((n_per, n))
    rng   = np.random.default_rng(max(0, int(p.seed)) if p.seed is not None else 42)
    for s in range(n):
        res: List[float] = []
        while len(res) < n_per:
            st = rng.integers(0, n_per - block)   # safe: n_per-block >= 1
            res.extend(r[st : st + block].tolist())
        paths[:, s] = np.cumprod(1 + np.array(res[:n_per])) * p.initial_capital
    return pd.DataFrame(paths, index=returns.index)


def stress_test(
    equity: pd.Series,
    returns: pd.Series,
    p: Params,
    extra: Optional[Tuple] = None,
) -> pd.DataFrame:
    """
    Isolate strategy performance during historical crisis windows.

    For each crisis period (Dot-com, GFC, COVID, etc.), extract the return
    series within that window and compute cumulative return, MaxDD, and Sharpe.

    FIX v8 (from v7-#13): pd.Timestamp() used for DatetimeIndex comparison.

    Args:
        equity: full backtest equity curve
        returns: full backtest return series
        p: Params for rf_annual and periods_per_year
        extra: optional (start_date, end_date) tuple for custom crisis window

    Returns: DataFrame with one row per crisis window.
    """
    windows = dict(CRISIS)
    if extra:
        windows["Custom"] = extra
    ppy = p.periods_per_year
    rf  = (1 + p.rf_annual) ** (1 / ppy) - 1
    rows = []
    for nm, (s, e) in windows.items():
        ts, te = pd.Timestamp(s), pd.Timestamp(e)          # FIX #13
        mask   = (returns.index >= ts) & (returns.index <= te)
        r      = returns[mask]
        if len(r) < 2:
            rows.append({"Period": nm, "Return":"N/A", "MaxDD":"N/A", "Sharpe":"N/A", "Periods": 0})
            continue
        cum  = float((1 + r).prod() - 1)
        eq2  = (1 + r).cumprod()
        dd   = float(((eq2 / eq2.cummax()) - 1).min())
        std  = r.std()
        sh   = (r - rf).mean() / std * np.sqrt(ppy) if std > 0 else 0.0
        rows.append({
            "Period": nm, "Return": f"{cum:.2%}", "MaxDD": f"{dd:.2%}",
            "Sharpe": f"{sh:.2f}", "Periods": int(mask.sum()),
        })
    return pd.DataFrame(rows)


def _pareto_front(obj1: np.ndarray, obj2: np.ndarray) -> np.ndarray:
    """
    FIX #6: Vectorised Pareto domination check using numpy broadcasting.
    Returns boolean mask of non-dominated solutions.
    O(n²) loop replaced with O(n²) numpy broadcast — same complexity but
    ~100x faster in practice due to eliminated Python interpreter overhead.
    """
    o1   = obj1[:, None]  # (n,1) broadcast column
    o2   = obj2[:, None]
    # dominated[i] = True if any j dominates i
    dom  = (obj1[None, :] >= o1) & (obj2[None, :] >= o2) & (
           (obj1[None, :] > o1)  | (obj2[None, :] > o2))
    dominated = dom.any(axis=1)
    return ~dominated

# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for _k in ["scenarios", "sc_results", "stress_cache", "sweep_cache"]:
    if _k not in st.session_state:
        st.session_state[_k] = {}
if "bt" not in st.session_state:
    st.session_state["bt"] = None

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
sb = st.sidebar

# ── Module selector (FIRST thing the user sees) ──────────────────────────────
MODULES = {
    "📦 Data Warehouse":       ["dw"],
    "🎯 Strategy Builder":     ["strategies"],
    "🔬 Backtest & Simulator": ["bt", "sig", "risk", "cost", "sc", "sweep",
                                 "mc", "stress", "gs", "mv", "wfo", "journal"],
    "📄 Paper Trading":        ["paper"],
    "📊 Market Analysis":      ["ma_macro", "ma_market", "ma_sentiment",
                                 "ma_momentum", "ma_portfolio", "ma_risk", "ma_execution",
                                 "ma_integrity", "ma_attribution", "ma_screen", "ma_breadth",
                                 "ma_sector", "ma_relative", "dq", "retro", "uni"],
    "🔴 Live Trading":         ["live"],
}
MODULE = sb.radio(
    "📦 Module",
    list(MODULES.keys()),
    index=2,  # Default to Backtest & Simulator — most useful entry point
    key="active_module",
    help="Pick the workspace: build / research / paper-test / analyze / trade.",
)
SHOW = {k: k in MODULES[MODULE] for k in
        ["bt", "sig", "risk", "dq", "retro", "wfo", "cost", "sc", "uni",
         "sweep", "mc", "stress", "gs", "mv", "journal", "paper",
         "strategies", "live", "dw",
         "ma_momentum", "ma_portfolio", "ma_risk", "ma_execution", "ma_integrity",
         "ma_attribution", "ma_screen", "ma_breadth", "ma_sector", "ma_relative",
         "ma_macro", "ma_market", "ma_sentiment"]}
sb.caption(f"**Active:** {MODULE}")
sb.divider()

sb.info(
    "**Quick Start**\n\n"
    "1. Expand **🗺️ Universe Builder** → set your tickers\n"
    "2. Expand **🌐 Data Source** → add dates & optional API key\n"
    "3. Click **🚀 Run Backtest** in the main panel\n\n"
    "_Other expanders below are optional / advanced._"
)

# ── 🔧 Dev tools (hot-reload modules without restarting Streamlit) ──────
with sb.expander("🔧 Dev Tools", expanded=False):
    if st.button("♻️ Hot-reload all modules", key="devtools_reload",
                  help="Pick up code changes in market_analysis.py, data_warehouse.py, "
                       "etc. without restarting Streamlit. Dev-only — production builds "
                       "should be immutable containers."):
        try:
            import data_layer as _dl
            _dl.reset_connection()
            results = _dl.reload_all_project_modules()
            st.success("Reloaded: " + ", ".join(f"{m}={'✅' if ok else '❌'}" for m, ok in results.items()))
        except Exception as _re:
            st.error(f"Reload failed: {_re}")
    if st.button("🩺 DB health check", key="devtools_health"):
        try:
            import data_layer as _dl
            st.json(_dl.health())
        except Exception as _he:
            st.error(f"Health check failed: {_he}")

# Editor visibility: strategy filters render only in Strategy Builder + Backtest
_EDIT_MODES = ("🎯 Strategy Builder", "🔬 Backtest & Simulator")
_EDITOR_VISIBLE = MODULE in _EDIT_MODES
# Data Source (API key + dates + benchmark) is relevant for data-fetching too,
# so it ALSO renders in the Data Warehouse module.
_DATA_SOURCE_MODES = _EDIT_MODES + ("📦 Data Warehouse",)
_DATA_SOURCE_VISIBLE = MODULE in _DATA_SOURCE_MODES

# ── Data Source: persisted to DuckDB, survives browser refresh ───────────────
# First load: hydrate session_state from DB. Subsequent loads: session_state
# already has values; just read them.
def _hydrate_setting(skey: str, default):
    if skey not in st.session_state:
        v = load_user_setting(skey, None)
        if v is not None and v != "":
            # Cast back to the right type based on default
            try:
                if isinstance(default, bool):
                    v = v.lower() in ("true", "1", "yes")
                elif isinstance(default, int):
                    v = int(float(v))
                elif isinstance(default, float):
                    v = float(v)
                elif isinstance(default, date):
                    from datetime import datetime as _dt_h
                    v = _dt_h.strptime(v[:10], "%Y-%m-%d").date()
            except Exception:
                v = default
            st.session_state[skey] = v
        else:
            st.session_state[skey] = default

# Persistent settings (survive refresh)
_hydrate_setting("eodhd_key", "")
_hydrate_setting("bench_raw", "SPY.US")
_hydrate_setting("start_date", date(1995, 1, 1))
_hydrate_setting("rebal", "Monthly")
_hydrate_setting("cap", 1_000_000)
_hydrate_setting("tc_pct_input", 0.1)   # stored as %
_hydrate_setting("rf_pct_input", 4.5)   # stored as %

def _persist_data_source():
    """on_change callback for Data Source widgets — writes to DuckDB."""
    for k in ("eodhd_key", "bench_raw", "start_date", "rebal", "cap",
              "tc_pct_input", "rf_pct_input"):
        if k in st.session_state:
            save_user_setting(k, st.session_state[k])

# Read current values (hydrated or session)
eodhd_key  = st.session_state["eodhd_key"]
bench_raw  = st.session_state["bench_raw"]
start_date = st.session_state["start_date"]
rebal      = st.session_state["rebal"]
cap        = st.session_state["cap"]
tc         = st.session_state["tc_pct_input"] / 100   # convert from stored %
rf         = st.session_state["rf_pct_input"] / 100

if _DATA_SOURCE_VISIBLE:
    with sb.expander("🌐 Data Source", expanded=False):
        eodhd_key  = st.text_input("EODHD API Key", type="password",
                                    key="eodhd_key", on_change=_persist_data_source)
        bench_raw  = st.text_input("Benchmark", key="bench_raw",
                                    on_change=_persist_data_source)
        start_date = st.date_input("Backtest Start", key="start_date",
                                    on_change=_persist_data_source)
        # Frequency / capital / TC / RF only matter for the backtest engine, not
        # for raw data fetching — gate behind _EDITOR_VISIBLE so the sidebar
        # stays small in Data Warehouse mode.
        if _EDITOR_VISIBLE:
            rebal      = st.selectbox("Rebalance Frequency", ["Weekly","Monthly","Quarterly"],
                                       key="rebal", on_change=_persist_data_source,
                                       help="Weekly resamples the panel to W-FRI (52/yr) — "
                                            "pairs with weekly RS/RSI strategies.")
            cap        = st.number_input("Initial Capital", min_value=10_000,
                                          step=50_000, key="cap", on_change=_persist_data_source)
            tc         = st.slider("TC %", 0.0, 0.5,
                                    step=0.05, key="tc_pct_input", on_change=_persist_data_source) / 100
            rf         = st.slider("Risk-Free Rate %", 0.0, 8.0,
                                    step=0.1, key="rf_pct_input", on_change=_persist_data_source) / 100
        if eodhd_key:
            st.caption(f"🔒 Key saved locally (`{eodhd_key[:6]}…`). Survives refresh.")

freq  = {"Weekly": "W-FRI", "Monthly": "ME", "Quarterly": "QE"}.get(rebal, "ME")
ppy   = {"Weekly": 52,      "Monthly": 12,   "Quarterly": 4}.get(rebal, 12)
bench = bench_raw.strip().upper()

# ── Stub defaults: when the editor doesn't render (Paper/Live/Market modes), ──
# BASE still constructs cleanly. These are restored from session_state if the
# user already authored values in Strategy Builder or Backtest mode.
def _ssg(key, default):
    return st.session_state.get(key, default)

# Strategy params with defaults
sel_regions  = _ssg("sel_regions",  ["US", "Global", "EM"])
sel_classes  = _ssg("sel_classes",  ["Equity"])
use_auto     = _ssg("use_auto",     True)
manual_risky = _ssg("manual_risky", "SPY.US,VEU.US,EEM.US")
safe_raw     = _ssg("safe_raw",     "BIL.US,AGG.US")
max_reg_conc = _ssg("max_reg_conc", 1.0)
max_cls_conc = _ssg("max_cls_conc", 1.0)
lb_raw       = _ssg("lb_raw",       "3,6,9,12")
skip         = _ssg("skip",         False)
delay        = _ssg("delay",        1)
topn         = _ssg("topn",         1)
stop_t       = _ssg("stop_t",       "None")
hsp          = _ssg("hsp",          0.15)
trp          = _ssg("trp",          0.10)
use_pt       = _ssg("use_pt",       False)
pt_pct       = _ssg("pt_pct",       0.30)
pt_r         = _ssg("pt_r",         2.0)
stop_cooldown_val = _ssg("stop_cooldown_val", 1)
vt_pct       = _ssg("vt_pct",       0.15)
lev          = _ssg("lev",          2.0)
heat         = _ssg("heat",         0.10)
gross_exp    = _ssg("gross_exp",    1.0)
use_reg      = _ssg("use_reg",      True)
reg_sma      = _ssg("reg_sma",      10)
use_crash    = _ssg("use_crash",    True)
cr_thr       = _ssg("cr_thr",       -0.15)
cr_sc        = _ssg("cr_sc",        0.5)
crash_mode_val = _ssg("crash_mode_val", "primary")
ta_mode_val  = _ssg("ta_mode_val",  "primary")
use_bb_val   = _ssg("use_bb_val",   False)
bb_period_val = _ssg("bb_period_val", 20)
bb_std_val   = _ssg("bb_std_val",   2.0)
use_macd_val = _ssg("use_macd_val", False)
macd_fast_val = _ssg("macd_fast_val", 12)
macd_slow_val = _ssg("macd_slow_val", 26)
macd_sig_val = _ssg("macd_sig_val", 9)
use_ema_bb_cross_val = _ssg("use_ema_bb_cross_val", False)
ema_bb_ema_span_val  = _ssg("ema_bb_ema_span_val",  3)
ema_bb_period_val    = _ssg("ema_bb_period_val",    50)
ema_bb_std_val       = _ssg("ema_bb_std_val",       1.0)
ema_bb_band_val      = _ssg("ema_bb_band_val",      "upper")
use_bond_alt_sidebar = _ssg("use_bond_alt_sidebar", True)
seed_val             = _ssg("seed_val",             42)

# Compute auto_tickers each run (cheap)
auto_tickers = filter_universe(sel_regions, sel_classes, exclude_safe=True)

# (_EDIT_MODES and _EDITOR_VISIBLE were set right after the MODULE radio above.)

if not _EDITOR_VISIBLE:
    sb.info(
        f"📦 **{MODULE}** uses a saved (or default) strategy.\n\n"
        "To edit strategy filters, switch to **🎯 Strategy Builder** or "
        "**🔬 Backtest & Simulator** in the Module selector above."
    )

if _EDITOR_VISIBLE:
    with sb.expander("🗺️ Universe Builder", expanded=False):
        st.markdown("**📤 Paste / upload a custom ticker list**")
        st.caption(
            "For indexes EODHD blocks (Russell 1000/2000/3000 etc.) — grab holdings "
            "from any source and paste here. We'll save them as a universe."
        )
        _paste_col1, _paste_col2 = st.columns([3, 1])
        with _paste_col1:
            _paste_name = st.text_input(
                "Universe name", "MY_UNIVERSE", key="up_paste_name",
            )
            _paste_default_suffix = st.selectbox(
                "Default ticker suffix (if not present)",
                ["US", "NSE", "BSE", "LSE", "XETRA", "TO", "AU", "HK"],
                key="up_paste_suffix",
            )
        with _paste_col2:
            _paste_file = st.file_uploader(
                "Or upload CSV", type=["csv", "txt"], key="up_paste_file",
                help="One ticker per line, or CSV with 'Symbol'/'Ticker' column.",
            )
        _paste_text = st.text_area(
            "Tickers (one per line or comma-separated)",
            "", height=120, key="up_paste_text",
            help="Examples — Russell 2000 from iShares fact sheet, or NSE top-100 from NSE India.",
        )
        if st.button("📤 Save as universe", key="up_paste_save"):
            _tks: list[str] = []
            if _paste_file is not None:
                try:
                    raw = _paste_file.read().decode("utf-8", errors="ignore")
                    if "," in raw and "\n" in raw:
                        import io as _io
                        df = pd.read_csv(_io.StringIO(raw))
                        df.columns = [c.strip() for c in df.columns]
                        tk_col = next((c for c in df.columns
                                        if c.lower() in ("symbol","ticker","code")), None)
                        if tk_col:
                            _tks = df[tk_col].dropna().astype(str).tolist()
                        else:
                            _tks = [c.strip() for c in raw.replace("\n",",").split(",")]
                    else:
                        _tks = [c.strip() for c in raw.replace("\n",",").split(",")]
                except Exception as _ue:
                    st.error(f"Could not parse upload: {_ue}")
            if _paste_text.strip():
                _tks += [c.strip() for c in _paste_text.replace("\n",",").split(",")]
            _tks = [t.upper() for t in _tks if t and t.upper() not in ("NAN","NONE")]
            # Normalize suffix
            _norm = []
            for t in _tks:
                if "." not in t:
                    t = f"{t}.{_paste_default_suffix}"
                _norm.append(t)
            _tks = sorted(set(_norm))
            if not _tks:
                st.error("No valid tickers found.")
            elif not _paste_name.strip():
                st.error("Need a universe name.")
            else:
                from datetime import datetime as _dt_psu
                try:
                    _pconn = duckdb.connect(DB_PATH)
                    _init_db(_pconn)
                    uid = f"{_paste_name.strip()}@{date.today().isoformat()}"
                    _pconn.execute("DELETE FROM universe_members WHERE universe_id=?", [uid])
                    _pconn.execute("DELETE FROM universes WHERE universe_id=?", [uid])
                    _pconn.execute(
                        "INSERT INTO universes (universe_id, universe_code, "
                        "asof_date, n_members, source, fetched_ts) VALUES (?,?,?,?,?,?)",
                        [uid, _paste_name.strip(), date.today(), len(_tks),
                         "manual_paste", _dt_psu.utcnow()],
                    )
                    for tk in _tks:
                        _pconn.execute(
                            "INSERT INTO universe_members (universe_id, ticker, "
                            "weight, sector, market_cap) VALUES (?,?,?,?,?)",
                            [uid, tk, None, "", None],
                        )
                    _pconn.close()
                    st.success(f"✅ Saved **{uid}** with {len(_tks)} tickers. "
                                "Visible in the dropdown below + in 🗄️ Universes tab.")
                    # Auto-fill the manual_risky list with the new universe
                    st.session_state["manual_risky"] = ",".join(_tks)
                    st.session_state["use_auto"] = False
                except Exception as _pe:
                    st.error(f"Save failed: {_pe}")

        st.divider()
        st.markdown("**📊 Load from Index**")
        _region_filter = st.selectbox(
            "Region filter",
            ["All"] + _up.regions(),
            key="up_region_filter",
        )
        _idx_list = _up.list_indices(
            None if _region_filter == "All" else _region_filter
        )
        _idx_labels = {f"{m['label']}  ·  {m['universe_code']}": m["universe_code"] for m in _idx_list}
        _picked_label = st.selectbox(
            "Index / Universe",
            list(_idx_labels.keys()) or ["(none available)"],
            key="up_index_pick",
            help="EODHD constituents are cached for 7 days in DuckDB. "
                 "Top-N by mcap is cached for 1 day.",
        )
        _ucol1, _ucol2 = st.columns(2)
        with _ucol1:
            _load_universe = st.button("📥 Load", key="up_load_btn", use_container_width=True)
        with _ucol2:
            _refresh_universe = st.button("🔄 Refresh from EODHD", key="up_refresh_btn",
                                          use_container_width=True,
                                          help="Force re-fetch from EODHD (ignores cache).")
        if (_load_universe or _refresh_universe) and _picked_label in _idx_labels:
            _ucode = _idx_labels[_picked_label]
            if not eodhd_key:
                st.error("EODHD API key required. Add it in the 🌐 Data Source expander above.")
            else:
                try:
                    with st.spinner(f"Loading {_picked_label}…"):
                        _up_inst = _up.UniverseProvider(eodhd_key=eodhd_key, db_path=DB_PATH)
                        _tks = _up_inst.get_universe(_ucode, force_refresh=_refresh_universe)
                    if _tks:
                        st.success(f"✅ Loaded **{len(_tks)}** tickers from {_picked_label}.")
                        # Persist to session_state — replaces the manual list
                        st.session_state["manual_risky"] = ",".join(_tks)
                        st.session_state["use_auto"] = False
                        st.rerun()
                    else:
                        st.warning("Empty universe returned. Check API key or try Refresh.")
                except Exception as _ue:
                    st.error(f"Universe load failed: {_ue}")

        st.divider()
        st.markdown("**📦 Load ALL stocks from local warehouse** — _offline, no API key_")
        st.caption(
            "Pulls every ticker already cached in your DuckDB price warehouse for "
            "an exchange. This is the way to backtest the **full India (NSE) universe**."
        )
        _wh_ex_labels = {
            "NSE — India (all cached NSE stocks)": "NSE",
            "US — United States (all cached US tickers)": "US",
            "BSE — India (Bombay)": "BSE",
            "LSE — London": "LSE",
            "XETRA — Germany": "XETRA",
        }
        _wh_pick = st.selectbox(
            "Exchange", list(_wh_ex_labels.keys()), key="wh_ex_pick",
        )
        _wh_suffix = _wh_ex_labels[_wh_pick]
        _wh_min_bars = st.slider(
            "Min history (trading days)", 0, 5000, 1000, step=250, key="wh_min_bars",
            help="Skip thinly-traded / recently-listed names. 1000 ≈ 4 trading years. "
                 "Set to 0 to include everything cached.",
        )
        # Live count so the user sees how big the universe is BEFORE loading.
        try:
            _wconn = duckdb.connect(DB_PATH)
            _wh_avail = _wconn.execute(
                "SELECT COUNT(*) FROM (SELECT ticker FROM price_cache "
                "WHERE ticker LIKE ? GROUP BY ticker HAVING COUNT(*) >= ?)",
                [f"%.{_wh_suffix}", int(_wh_min_bars)],
            ).fetchone()[0]
            _wconn.close()
            st.caption(f"**{_wh_avail:,}** `.{_wh_suffix}` tickers in warehouse meet this filter.")
        except Exception as _wce:
            _wh_avail = 0
            st.caption(f"⚠️ Could not count warehouse: {_wce}")
        if st.button(f"📦 Load all {_wh_suffix} stocks", key="wh_load_btn",
                     use_container_width=True):
            try:
                _wconn = duckdb.connect(DB_PATH)
                _wh_tks = [r[0] for r in _wconn.execute(
                    "SELECT ticker FROM price_cache WHERE ticker LIKE ? "
                    "GROUP BY ticker HAVING COUNT(*) >= ? ORDER BY ticker",
                    [f"%.{_wh_suffix}", int(_wh_min_bars)],
                ).fetchall()]
                _wconn.close()
                if _wh_tks:
                    st.session_state["manual_risky"] = ",".join(_wh_tks)
                    st.session_state["use_auto"] = False
                    st.success(
                        f"✅ Loaded **{len(_wh_tks):,}** `.{_wh_suffix}` tickers from the "
                        "warehouse into the Risky Universe below. Now set your benchmark "
                        "(🌐 Data Source) and click 🚀 Run Backtest."
                    )
                    st.rerun()
                else:
                    st.warning(
                        f"No `.{_wh_suffix}` tickers cached with ≥{_wh_min_bars} bars. "
                        "Lower the Min history slider or prefetch data first."
                    )
            except Exception as _we:
                st.error(f"Warehouse load failed: {_we}")

        st.divider()
        st.markdown("**🎯 Or filter by region / asset class** — _(curated ETF/index list only)_")
        sel_regions = st.multiselect("Regions", ALL_REGIONS, default=sel_regions, key="sel_regions")
        sel_classes = st.multiselect("Asset Classes", ALL_ASSET_CLASSES, default=sel_classes, key="sel_classes")
        auto_tickers = filter_universe(sel_regions, sel_classes, exclude_safe=True)
        st.caption(f"{len(auto_tickers)} tickers match filters")
        use_auto    = st.checkbox("Use filtered universe as Risky Universe", value=use_auto, key="use_auto")
        manual_risky = st.text_area(
            "Or override manually (comma-separated)",
            ",".join(auto_tickers) if auto_tickers and use_auto else manual_risky,
            height=120, key="manual_risky",
            help="Paste your full universe — no truncation. Top-N picks from this list.",
        )
        safe_raw     = st.text_input("Safe Tickers", safe_raw, key="safe_raw")
        max_reg_conc = st.slider("Max Region Concentration %", 10, 100, int(max_reg_conc*100), step=5, key="max_reg_conc_pct") / 100
        max_cls_conc = st.slider("Max Asset Class Concentration %", 10, 100, int(max_cls_conc*100), step=5, key="max_cls_conc_pct") / 100

        st.divider()
        st.markdown("**💾 Data Cache (DuckDB)**")
        _current_tickers = [t.strip().upper() for t in manual_risky.split(",") if t.strip()] + [
            t.strip().upper() for t in safe_raw.split(",") if t.strip()]
        st.caption(f"Current universe size: **{len(_current_tickers)}** tickers")

        _dc1, _dc2 = st.columns(2)
        with _dc1:
            _do_prefetch = st.button(
                "📥 Prefetch all prices",
                key="prefetch_btn", use_container_width=True,
                help="Downloads EOD prices for every ticker in the universe to DuckDB. "
                     "Skips tickers already cached fresh (≤7d). Also fills listing dates "
                     "(IPO / delisted) into ticker_fundamentals — used for PIT correctness.",
            )
        with _dc2:
            _export_mode = st.selectbox(
                "Export format",
                ["Per-ticker CSVs", "Single combined CSV"],
                key="export_mode_sel",
                label_visibility="collapsed",
            )
            _do_export = st.button(
                "📤 Export to CSV",
                key="export_btn", use_container_width=True,
                help="Dumps DuckDB price_cache → CSV files in ./exports/. Reuses cached data.",
            )

        if _do_prefetch:
            if not eodhd_key:
                st.error("EODHD API key required for prefetch.")
            elif not _current_tickers:
                st.error("Universe is empty.")
            else:
                _prog = st.progress(0.0, text=f"Starting prefetch of {len(_current_tickers)} tickers…")
                def _cb(i, n, tk):
                    _prog.progress(min(i / n, 1.0), text=f"[{i+1}/{n}] {tk}")
                try:
                    _up_inst = _up.UniverseProvider(eodhd_key=eodhd_key, db_path=DB_PATH)
                    _summary = _up_inst.prefetch_universe(
                        _current_tickers, start=str(start_date), progress_cb=_cb,
                    )
                    _prog.empty()
                    st.success(
                        f"✅ Prefetch done. Fetched **{_summary['fetched']}**, "
                        f"skipped fresh **{_summary['skipped_cached']}**, "
                        f"failed **{_summary['failed']}**, "
                        f"listing dates filled **{_summary['listing_dates_filled']}**."
                    )
                except Exception as _pe:
                    _prog.empty()
                    st.error(f"Prefetch failed: {_pe}")

        if _do_export:
            try:
                _up_inst = _up.UniverseProvider(eodhd_key=eodhd_key or "", db_path=DB_PATH)
                _summary = _up_inst.export_to_csv(
                    out_dir="exports",
                    tickers=_current_tickers if _current_tickers else None,
                    single_file=(_export_mode == "Single combined CSV"),
                )
                if _summary["n_tickers"] == 0:
                    st.warning("Nothing to export — DuckDB cache is empty for these tickers. Run Prefetch first.")
                else:
                    st.success(
                        f"📤 Exported **{_summary['n_tickers']}** tickers · "
                        f"{_summary['n_rows']:,} rows → `./exports/` "
                        f"({len(_summary['paths'])} files)"
                    )
            except Exception as _ee:
                st.error(f"Export failed: {_ee}")

# Build the active universe.
#   - use_auto=True  → use the full filtered universe (no [:10] truncation any more)
#   - use_auto=False → use the manual_risky textarea contents (e.g. a loaded index)
risky_list = (
    list(auto_tickers)
    if use_auto and auto_tickers
    else [t.strip().upper() for t in manual_risky.split(",") if t.strip()]
)
safe_list = [t.strip().upper() for t in safe_raw.split(",") if t.strip()]
all_tks   = list(dict.fromkeys(risky_list + safe_list + [bench]))

if _EDITOR_VISIBLE:
    with sb.expander("📐 Signal"):
        lb_raw = st.text_input("Lookback Windows (months)", lb_raw, key="lb_raw")
        skip  = st.checkbox("Skip Most-Recent Month", skip, key="skip")
        delay = st.slider("Exec Delay", 0, 2, delay, key="delay")
        _topn_max = max(50, len(risky_list) if 'risky_list' in dir() else 50)
        topn  = st.slider(
            "Top-N", 1, _topn_max, min(max(topn, 1), _topn_max), key="topn",
            help="How many top-ranked tickers to hold. Capped at max(50, universe size).")

    with sb.expander("🛑 Stops"):
        stop_t = st.selectbox(
            "Stop Type", ["None","Hard % Stop","Trailing % Stop","ATR Stop","Trailing ATR Stop"],
            index=["None","Hard % Stop","Trailing % Stop","ATR Stop","Trailing ATR Stop"].index(stop_t)
                  if stop_t in ["None","Hard % Stop","Trailing % Stop","ATR Stop","Trailing ATR Stop"] else 0,
            key="stop_t",
        )
        hsp    = st.slider("Hard Stop %",     1, 40, int(hsp*100), key="hsp_pct") / 100
        trp    = st.slider("Trailing Stop %", 1, 40, int(trp*100), key="trp_pct") / 100
        use_pt = st.checkbox("Profit Target", use_pt, key="use_pt")
        pt_pct = st.slider("Profit Target %",  5, 200, int(pt_pct*100), key="pt_pct_pct") / 100
        pt_r   = st.slider("R-Multiple Target", 0.5, 10.0, float(pt_r), step=0.5, key="pt_r")
        stop_cooldown_val = st.slider("Stop Cooldown (periods before re-entry)",
                                      0, 6, int(stop_cooldown_val), key="stop_cooldown_val")

    with sb.expander("⚖️ Sizing & Risk"):
        vt_pct    = st.slider("Vol Target %", 5, 30, int(vt_pct*100), key="vt_pct_pct") / 100
        lev       = st.slider("Max Leverage",       1.0, 3.0, float(lev), step=0.25, key="lev")
        heat      = st.slider("Portfolio Heat Limit %", 1, 30, int(heat*100), key="heat_pct") / 100
        gross_exp = st.slider("Max Gross Exposure %", 50, 200, int(gross_exp*100), step=5, key="gross_exp_pct") / 100

    with sb.expander("🌡️ Regime & Crash"):
        use_reg    = st.checkbox("Regime Filter", use_reg, key="use_reg")
        reg_sma    = st.slider("Regime SMA", 3, 24, int(reg_sma), key="reg_sma")
        use_crash  = st.checkbox("Crash Protection", use_crash, key="use_crash")
        cr_thr     = st.slider("Crash Trigger %", -30, -5, int(cr_thr*100), key="cr_thr_pct") / 100
        cr_sc      = st.slider("Crash Scale", 0.0, 1.0, float(cr_sc), step=0.1, key="cr_sc")
        crash_mode_val = st.selectbox("Crash Mode", ["primary","per_position"],
            index=["primary","per_position"].index(crash_mode_val) if crash_mode_val in ["primary","per_position"] else 0,
            key="crash_mode_val",
            help="primary = crash on risky_tickers[0] gates all. per_position = each ticker independently.")

    with sb.expander("📊 TA Settings"):
        ta_mode_val = st.selectbox("TA Mode", ["primary","per_position"],
            index=["primary","per_position"].index(ta_mode_val) if ta_mode_val in ["primary","per_position"] else 0,
            key="ta_mode_val")
        use_bb_val    = st.checkbox("Bollinger Bands gate", use_bb_val, key="use_bb_val")
        bb_period_val = st.slider("BB Period", 5, 50, int(bb_period_val), key="bb_period_val", disabled=not use_bb_val)
        bb_std_val    = st.slider("BB Std Dev", 1.0, 3.0, float(bb_std_val), step=0.5, key="bb_std_val", disabled=not use_bb_val)
        use_macd_val  = st.checkbox("MACD gate", use_macd_val, key="use_macd_val")
        macd_fast_val = st.slider("MACD Fast",   3, 30, int(macd_fast_val), key="macd_fast_val", disabled=not use_macd_val)
        macd_slow_val = st.slider("MACD Slow",  10, 60, int(macd_slow_val), key="macd_slow_val", disabled=not use_macd_val)
        macd_sig_val  = st.slider("MACD Signal", 3, 20, int(macd_sig_val),  key="macd_sig_val", disabled=not use_macd_val)

# Always compute lb_wins (used by BASE)
try:
    lb_wins = sorted(set(int(x.strip()) for x in lb_raw.split(",") if x.strip()))
except Exception:
    lb_wins = [3, 6, 9, 12]

if _EDITOR_VISIBLE:
    with sb.expander("🎯 EMA × Bollinger Band Cross (entry/exit)"):
        use_ema_bb_cross_val = st.checkbox(
            "Enable EMA-vs-BB cross filter", use_ema_bb_cross_val, key="use_ema_bb_cross_val",
        )
        ema_bb_ema_span_val = st.slider(
            "EMA Span (bars)", 2, 50, int(ema_bb_ema_span_val),
            key="ema_bb_ema_span_val", disabled=not use_ema_bb_cross_val,
        )
        ema_bb_period_val = st.slider(
            "BB Period (bars)", 10, 200, int(ema_bb_period_val),
            key="ema_bb_period_val", disabled=not use_ema_bb_cross_val,
        )
        ema_bb_std_val = st.slider(
            "BB Std Multiplier", 0.5, 3.0, float(ema_bb_std_val), step=0.5,
            key="ema_bb_std_val", disabled=not use_ema_bb_cross_val,
        )
        _band_opts = ["upper", "mid", "lower"]
        ema_bb_band_val = st.selectbox(
            "Band to cross", _band_opts,
            index=_band_opts.index(ema_bb_band_val) if ema_bb_band_val in _band_opts else 0,
            key="ema_bb_band_val", disabled=not use_ema_bb_cross_val,
        )
        st.caption("Buy when EMA > selected band · Sell when inverse.")

# ── Strategy plugin selector — only in editing modes (where it matters) ──────
_available_plugins = sorted([p["name"] for p in strategy_loader.list_plugins()]) or ["dual_momentum"]
_default_plugin_idx = _available_plugins.index("dual_momentum") if "dual_momentum" in _available_plugins else 0
plugin_name_val = st.session_state.get("plugin_name_val", "dual_momentum")
if _EDITOR_VISIBLE:
    plugin_name_val = sb.selectbox(
        "🧬 Strategy Plugin",
        _available_plugins,
        index=_available_plugins.index(plugin_name_val) if plugin_name_val in _available_plugins else _default_plugin_idx,
        key="plugin_name_val",
        help="Each plugin in strategies/ is a self-contained signal generator.",
    )
    _plugin_meta = strategy_loader.get_meta(plugin_name_val) or {}
    if _plugin_meta:
        sb.caption(
            f"📦 **{plugin_name_val}** · {_plugin_meta.get('version', '?')}  \n"
            f"_{_plugin_meta.get('description', '')[:120]}_"
        )

if _EDITOR_VISIBLE:
    use_bond_alt_sidebar = sb.checkbox("Dual Safe Leg (Bond vs T-bill)", use_bond_alt_sidebar,
                                        key="use_bond_alt_sidebar")
    seed_val = sb.number_input("Reproducibility Seed", value=int(seed_val), min_value=0, step=1,
                                key="seed_val",
    help="Same seed + same Params + same data → identical results (incl. Monte Carlo).")

if _EDITOR_VISIBLE:
    sb.caption("✅ HF v9 | Plugin-based · Composed strategies · Rule DSL · PIT-aware data")

# Build BASE
BASE = Params(
    risky_tickers=risky_list, safe_tickers=safe_list, bench_ticker=bench,
    start_date=str(start_date), freq=freq, periods_per_year=ppy, initial_capital=float(cap),
    universe_regions=sel_regions, universe_classes=sel_classes,
    max_region_conc=max_reg_conc, max_class_conc=max_cls_conc,
    lb_windows=lb_wins, skip_month=skip, exec_delay=delay, top_n=topn,
    stop_type=stop_t, hard_stop_pct=hsp, trail_pct=trp,
    use_profit_target=use_pt, profit_target_pct=pt_pct, profit_r_mult=pt_r,
    stop_cooldown=stop_cooldown_val,
    tc_pct=tc, max_gross_exp=gross_exp, use_heat=True, heat_limit=heat,
    vol_target=vt_pct, use_vol_target=True, max_leverage=lev,
    use_regime=use_reg, regime_sma=reg_sma,
    use_crash=use_crash, crash_thr=cr_thr, crash_scale=cr_sc,
    crash_mode=crash_mode_val,
    rf_annual=rf, use_bond_alt=use_bond_alt_sidebar,
    ta_mode=ta_mode_val, seed=int(seed_val),
    use_bb=use_bb_val, bb_period=bb_period_val, bb_std=float(bb_std_val),
    use_macd=use_macd_val, macd_fast=macd_fast_val, macd_slow=macd_slow_val,
    macd_signal=macd_sig_val,
    use_ema_bb_cross=use_ema_bb_cross_val,
    ema_bb_ema_span=ema_bb_ema_span_val,
    ema_bb_period=ema_bb_period_val,
    ema_bb_std=float(ema_bb_std_val),
    ema_bb_band=ema_bb_band_val,
    plugin_name=plugin_name_val,
)

# ── Load data — clear diagnostics, no hard-stop ─────────────────────────────
prices_raw = pd.DataFrame()
prices_m   = pd.DataFrame()
_data_status = ""
if not all_tks:
    _data_status = "⚠️ Universe is empty — add tickers in the Universe Builder."
elif not eodhd_key:
    _data_status = (
        "⚠️ No EODHD key configured — yfinance fallback will be used (slower, "
        "less reliable). Add a key in 🌐 Data Source for faster, cleaner data."
    )

with st.spinner(f"📡 Loading prices for {len(all_tks)} tickers…"):
    try:
        prices_raw = load_prices(all_tks, str(start_date), eodhd_key.strip() if eodhd_key else "")
    except Exception as _le:
        _data_status = f"❌ Data load failed: {_le}"

if not prices_raw.empty:
    prices_m = prices_raw.resample(freq).last().ffill()
    _n_loaded = prices_raw.shape[1]
    _n_failed = len(all_tks) - _n_loaded
    _first    = prices_raw.index.min().date() if len(prices_raw) else "?"
    _last     = prices_raw.index.max().date() if len(prices_raw) else "?"
    # Count how many distinct tickers exist in the warehouse total (vs just the
    # active strategy universe) — for clarity that the warehouse is much bigger
    try:
        _wh_total = duckdb.connect(DB_PATH).execute(
            "SELECT COUNT(DISTINCT ticker) FROM price_cache"
        ).fetchone()[0]
    except Exception:
        _wh_total = "?"
    _data_status = (
        f"✅ **Active strategy universe**: {_n_loaded}/{len(all_tks)} tickers "
        f"loaded · **{_first} → {_last}** · {len(prices_raw)} daily bars / "
        f"{len(prices_m)} {freq}-bars  \n"
        f"💾 Warehouse holds **{_wh_total} tickers total** "
        f"(see 📦 Data Warehouse → Catalog for the full inventory)"
        + (f"  \n⚠️ {_n_failed} active-universe tickers failed to load" if _n_failed > 0 else "")
    )

# ══════════════════════════════════════════════════════════════════════════════
# Tab containers for the active module (MODULE radio is at top of sidebar).
# ══════════════════════════════════════════════════════════════════════════════

# ── Main-pane module header + data status ───────────────────────────────────
st.markdown(f"## {MODULE}")
st.caption("Switch modules in the sidebar (📦 Module radio at top).")

# Data status banner — always visible so user knows what's actually loaded
if _data_status:
    if _data_status.startswith("✅"):
        st.success(_data_status)
    elif _data_status.startswith("⚠️"):
        st.warning(_data_status)
    else:
        st.error(_data_status)

# Flow guide — only on the Strategy Builder pane (where users land first and
# get most confused)
if MODULE == "🎯 Strategy Builder":
    with st.expander("📖 How this app works — quick guide", expanded=prices_m.empty):
        st.markdown(
            """
**The flow has four steps.**

1. **🎯 Strategy Builder** *(you are here)* — author a strategy:
   - Sidebar → 🌐 Data Source → paste EODHD API key (persisted across refreshes)
   - Sidebar → 🗺️ Universe Builder → load an index (e.g. Russell 3000) **or** paste tickers
   - (Optional) 📥 Prefetch all prices → caches EOD data to DuckDB
   - Use the **🧬 Strategy Studio** main pane to compose entry/exit/pyramid/stop/reentry rules — or use the **✍️ Rule Builder** for indicator-based conditions
   - Click **💾 Save Strategy** to register it (versioned, immutable)
2. **🔬 Backtest & Simulator** — switch to this module, then:
   - Click **🚀 Run Backtest** in the 📊 Backtest tab
   - View results in Risk, Cost, Scenarios, Sweep, Goal Seek, Monte Carlo, Multi-Var tabs
3. **📄 Paper Trading** — when satisfied: pick the saved strategy from the locked picker, run paper ticks
4. **🔴 Live Trading** — when promoted to `live` stage: connect broker, run real orders

**Right now:** the data status banner above tells you what's loaded. If it's red/yellow, fix it before continuing.
            """
        )

st.divider()

# Initialize all tab variables to None — only the active module sets them.
tab_bt = tab_sig = tab_risk = tab_dq = tab_retro = tab_wfo = tab_cost = None
tab_sc = tab_uni = tab_sweep = tab_mc = tab_stress = tab_gs = tab_mv = None
tab_journal = tab_paper = tab_strategies = tab_live = tab_dw = None
tab_ma_screen = tab_ma_breadth = tab_ma_sector = tab_ma_relative = None
tab_ma_momentum = tab_ma_portfolio = tab_ma_integrity = tab_ma_execution = None
tab_ma_risk = tab_ma_attribution = None
tab_ma_macro = tab_ma_market = tab_ma_sentiment = None

if MODULE == "📦 Data Warehouse":
    (tab_dw,) = st.tabs(["📦 Data Warehouse"])
elif MODULE == "🎯 Strategy Builder":
    (tab_strategies,) = st.tabs(["🧬 Strategy Studio"])
elif MODULE == "🔬 Backtest & Simulator":
    (tab_bt, tab_sig, tab_risk, tab_cost, tab_sc, tab_sweep,
     tab_mc, tab_stress, tab_gs, tab_mv, tab_wfo, tab_journal) = st.tabs([
        "📊 Backtest", "📈 Signal", "🛡️ Risk", "💸 Cost Impact",
        "🗂️ Scenarios", "🔥 Sensitivity", "🎲 Monte Carlo", "💥 Stress Test",
        "🎯 Goal Seek", "🧠 Multi-Var", "🔬 WFO", "📁 Trade Journal",
    ])
elif MODULE == "📄 Paper Trading":
    (tab_paper,) = st.tabs(["📄 Paper Trading"])
elif MODULE == "📊 Market Analysis":
    (tab_ma_macro, tab_ma_market, tab_ma_sentiment,
     tab_ma_momentum, tab_ma_portfolio, tab_ma_risk, tab_ma_execution, tab_ma_integrity,
     tab_ma_attribution, tab_ma_screen, tab_ma_breadth, tab_ma_sector, tab_ma_relative,
     tab_dq, tab_retro, tab_uni) = st.tabs([
        "🌐 Macro", "🌡️ Market Regime", "💬 Sentiment",
        "🚀 Momentum", "🧱 Portfolio", "📉 Risk", "⚙️ Execution", "🛡️ Integrity",
        "📊 Attribution", "📋 Screener Table", "📈 Market Breadth", "🏭 Sector Breadth",
        "🎯 Relative Strength", "🩺 Data Quality", "🔍 Retrospective Ranking", "🌍 Universe Sweep",
    ])
elif MODULE == "🔴 Live Trading":
    (tab_live,) = st.tabs(["🔴 Live Trading"])

COLORS = ["#00c9a7","#f28e2b","#e377c2","#9467bd","#17becf","#bcbd22","#ff7f0e","#d62728"]

# ── Backtest ──────────────────────────────────────────────────────────────────
if SHOW["bt"]:
    with tab_bt:
        st.subheader("Full Backtest")

        # ── 📂 Strategy Picker — choose a saved config by ID, OR use sidebar ─
        _all_configs = _cm.list_configs(include_sweeps=False)
        _picker_col1, _picker_col2 = st.columns([3, 1])
        with _picker_col1:
            _picker_options = ["[Use sidebar BASE params — live edit]"] + [
                f"📄 {c['id']}  ·  {c['strategy']}  ·  {c['created'][:19]}"
                for c in _all_configs
            ]
            _picked_idx = st.selectbox(
                "📂 Select strategy to backtest",
                range(len(_picker_options)),
                format_func=lambda i: _picker_options[i],
                key="bt_picker_idx",
                help="Pick a saved YAML config (immutable) OR use the live sidebar params. "
                     "Configs live in `configs/` — also editable via CLI / sweep.py.",
            )
        with _picker_col2:
            _show_yaml = st.toggle("Show config YAML", value=False, key="bt_show_yaml")

        # Resolve the run parameters
        if _picked_idx == 0:
            RUN_PARAMS = BASE
            _picked_config_id = None
            st.caption("🔧 **Live edit mode** — using current sidebar params.")
        else:
            _cfg = _all_configs[_picked_idx - 1]
            try:
                _cfg_data = _cm.load_config(_cfg["path"])
                RUN_PARAMS = _cm.params_to_dataclass(_cfg_data["params"], Params)
                _picked_config_id = _cfg["id"]
                _git = _cfg_data.get("git_commit")
                st.caption(
                    f"🔒 **Locked strategy:** `{_picked_config_id}` · "
                    f"plugin `{_cfg_data.get('strategy', '?')}` · "
                    f"created {_cfg_data.get('created', '?')[:19]}"
                    + (f" · git `{_git}`" if _git else "")
                )
                if _show_yaml:
                    with st.expander("📄 Config YAML", expanded=True):
                        with open(_cfg["path"]) as _f:
                            st.code(_f.read(), language="yaml")
            except Exception as _pe:
                st.error(f"Failed to load config: {_pe}")
                RUN_PARAMS = BASE
                _picked_config_id = None

        st.caption(
            f"Universe: {len(RUN_PARAMS.risky_tickers)} tickers · "
            f"LB: {RUN_PARAMS.lb_windows} · Top-{RUN_PARAMS.top_n} · "
            f"Stop: {RUN_PARAMS.stop_type} · Vol: {RUN_PARAMS.vol_target:.0%}"
        )

        # Pre-flight config validation
        _errs, _warns = validate_params(RUN_PARAMS, n_history=len(prices_m))
        if _errs:
            for e in _errs:
                st.error(f"❌ {e}")
            st.info("Fix the errors above before running.")
        for w in _warns:
            st.warning(f"⚠️ {w}")

        run_disabled = bool(_errs)
        if st.button("🚀 Run Backtest", type="primary", use_container_width=True, disabled=run_disabled):
            with st.spinner(f"Running backtest for `{_picked_config_id or 'BASE'}`…"):
                res = run_scenario(RUN_PARAMS, prices_m)
            st.session_state["bt"] = res
            st.session_state["last_run_config_id"] = _picked_config_id or "BASE"

            eq = res["equity"]; bs = res.get("bench")
            metrics = res["metrics"]
            tstats  = compute_trade_stats(eq, RUN_PARAMS)

            # Reproducibility stamp
            cfg = config_hash(RUN_PARAMS, data_fingerprint(prices_m))
            st.caption(f"🔁 Run ID `{cfg}` · seed `{RUN_PARAMS.seed}` · {data_fingerprint(prices_m)} — identical inputs reproduce this result")

            # ── REALISM GUARDRAIL — front and centre ─────────────────────────
            flags = realism_audit(metrics, tstats)
            if flags:
                st.error("🚨 **Realism audit: these results are statistically implausible**")
                for f in flags:
                    st.markdown(f"- {f}")
                st.caption(
                    "A real momentum book runs Sharpe ~1–2. Metrics far above that almost always "
                    "mean look-ahead bias, unrealistic fills, or overfitting — not edge. "
                    "Investigate before trusting these numbers."
                )
            else:
                st.success("✅ Realism audit passed — metrics are within plausible institutional ranges.")

            # ── Headline metrics ──────────────────────────────────────────────
            fmt  = _fmt(metrics)
            cols = st.columns(5)
            for i, (k, v) in enumerate(fmt.items()):
                cols[i % 5].metric(k, v)

            # ── Equity vs benchmark ───────────────────────────────────────────
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=eq.index, y=eq, line=dict(color="#00c9a7", width=2), name="Portfolio"))
            if bs is not None:
                scale = float(eq.iloc[0]) / float(bs.iloc[0]) if float(bs.iloc[0]) != 0 else 1
                b = bs.reindex(eq.index).ffill()
                fig.add_trace(go.Scatter(x=b.index, y=b*scale, line=dict(color="#888", dash="dash"), name=bench))
            fig.update_layout(template=DARK, height=380, title="Equity vs Benchmark")
            st.plotly_chart(fig, use_container_width=True)

            # ── Underwater drawdown bars (peak-to-trough, below 0) ────────────
            dd_series = (eq / eq.cummax() - 1)
            fig_uw = go.Figure(go.Bar(
                x=dd_series.index, y=dd_series.values,
                marker_color="#ff6b6b", name="Underwater",
            ))
            fig_uw.update_layout(
                title="Drawdown (peak-to-trough — bars below 0 = underwater)",
                yaxis_tickformat=".0%", template=DARK, height=240,
            )
            st.plotly_chart(fig_uw, use_container_width=True)

            # ── Trade-level statistics panel ──────────────────────────────────
            if tstats:
                st.markdown("##### Trade-Level Statistics")
                def _pf(v):  # format possibly-infinite ratios
                    return "∞" if v == float("inf") else f"{v:.2f}"
                r1 = st.columns(5)
                r1[0].metric("Win Rate", f"{tstats['win_rate']:.1%}")
                r1[1].metric("Profit Factor", _pf(tstats['profit_factor']))
                r1[2].metric("Payoff Ratio", _pf(tstats['payoff_ratio']))
                r1[3].metric("Expectancy", f"${tstats['expectancy']:,.0f}")
                r1[4].metric("Recovery Factor", _pf(tstats['recovery_factor']))
                r2 = st.columns(5)
                r2[0].metric("Avg Win", f"${tstats['avg_win']:,.0f}")
                r2[1].metric("Avg Loss", f"${tstats['avg_loss']:,.0f}")
                r2[2].metric("Best Period", f"${tstats['best_period']:,.0f}")
                r2[3].metric("Max Win Streak", f"{tstats['max_win_streak']}")
                r2[4].metric("Max Loss Streak", f"{tstats['max_loss_streak']}")

            # ── Monthly PnL calendar ──────────────────────────────────────────
            st.markdown("##### Monthly PnL Calendar")
            pnl = eq.diff().dropna()
            if not pnl.empty:
                pnl_idx = pnl.copy(); pnl_idx.index = pd.to_datetime(pnl_idx.index)
                monthly = pnl_idx.groupby([pnl_idx.index.year, pnl_idx.index.month]).sum().unstack()
                month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
                monthly.columns = [month_labels[int(m)-1] if 1 <= int(m) <= 12 else f"M{m}"
                                   for m in monthly.columns]
                monthly["Total"] = monthly.sum(axis=1)
                fig_cal = go.Figure(go.Heatmap(
                    z=monthly.values, x=monthly.columns.tolist(), y=monthly.index.astype(str).tolist(),
                    colorscale="RdYlGn", zmid=0,
                    text=np.round(monthly.values, 0), texttemplate="%{text}",
                    textfont={"size": 10},
                ))
                fig_cal.update_layout(title="Monthly PnL (currency)", template=DARK,
                                      height=max(200, len(monthly) * 50))
                st.plotly_chart(fig_cal, use_container_width=True)

            # ── Holdings heatmap ──────────────────────────────────────────────
            h    = res["holdings"]
            cols2 = [c for c in risky_list + safe_list if c in h.columns]
            if cols2:
                fig2 = go.Figure(go.Heatmap(
                    z=h[cols2].T.values, x=[str(d.date()) for d in h.index],
                    y=cols2, colorscale="RdYlGn", zmin=0, zmax=1,
                ))
                fig2.update_layout(title="Monthly Weights", template=DARK, height=max(280, len(cols2)*40))
            else:
                fig2 = go.Figure().add_annotation(text="No holdings data", showarrow=False)
                fig2.update_layout(title="Monthly Weights", template=DARK, height=280)
            st.plotly_chart(fig2, use_container_width=True)
            st.success("✅ Cached — Risk & Cost tabs ready.")

            # ── 💾 Save as Strategy ───────────────────────────────────────────
            st.divider()
            st.markdown("### 💾 Promote this configuration to a Strategy")
            st.caption(
                "Saves the current sidebar `Params` as a named, versioned snapshot "
                "in DuckDB. Paper Trading and Live tabs pick from saved strategies — "
                "the params are then **locked** so you can't accidentally drift them mid-session."
            )
            save_c1, save_c2, save_c3 = st.columns([2, 2, 1])
            with save_c1:
                _strat_name = st.text_input(
                    "Strategy name", value="my_strategy",
                    help="Re-using a name increments the version number.",
                )
            with save_c2:
                _strat_notes = st.text_input(
                    "Notes (optional)", value="",
                    help="E.g. \"baseline Jan 2026 with RS gate\".",
                )
            with save_c3:
                st.write("")  # spacer
                st.write("")
                if st.button("Save", use_container_width=True):
                    if not _strat_name.strip():
                        st.error("Name required.")
                    else:
                        try:
                            _sconn = duckdb.connect(DB_PATH)
                            _init_db(_sconn)
                            _sid = save_strategy(
                                _sconn, _strat_name.strip(), BASE,
                                notes=_strat_notes.strip(),
                                source_run_id="",
                            )
                            _sconn.close()
                            # Also write YAML config for CLI/sweep use
                            _yaml_path = _cm.save_config(
                                config_id=f"{_strat_name.strip()}_v{_sid[:6]}",
                                plugin_name=BASE.plugin_name,
                                params_dict=asdict(BASE),
                                notes=_strat_notes.strip(),
                            )
                            st.success(
                                f"✅ Saved as `{_strat_name}` (DB id `{_sid}`)  \n"
                                f"📄 YAML config: `{_yaml_path}`"
                            )
                        except Exception as _e:
                            st.error(f"Save failed: {_e}")

# ── Signal ────────────────────────────────────────────────────────────────────
if SHOW["sig"]:
    with tab_sig:
        st.subheader("Live Signal")
        st.warning(
            "⚠️ Live Signal tab is disabled in the stripped shareable repo — "
            "the momentum scoring function it uses (`_mom_score`) was proprietary. "
            "See STRIPPED_NOTES.md. Rewire this tab to your own signal to re-enable."
        )
        st.stop()
        # (Unreachable — kept for reference; original code below would recompute
        #  a live signal snapshot using the removed _mom_score.)
        avail_now = [c for c in risky_list if c in prices_m.columns]
        pm_sig    = prices_m[avail_now + safe_list].ffill() if avail_now else prices_m
        mom_now   = None  # was: _mom_score(pm_sig, BASE) — REMOVED
            ml        = mom_now.iloc[-1] if not mom_now.empty else pd.Series(dtype=float)
            risky_rank = (
                ml[avail_now].sort_values(ascending=False)
                if avail_now and all(c in ml.index for c in avail_now)
                else pd.Series(dtype=float)
            )
            first = risky_list[0] if risky_list else None
            tbill = safe_list[0]  if safe_list  else None
            # Absolute momentum: primary risky vs T-bill (for signal display)
            abs_ok = (
                float(ml.get(first, -np.inf)) > float(ml.get(tbill, -np.inf))
                if first and tbill else False
            )
            cur_reg = _regime(prices_m, BASE).iloc[-1]
            signal  = "EQUITY (Risk-on)" if abs_ok and cur_reg != "BearOrHighVol" else "SAFE (Risk-off)"
            if not signal.startswith("EQUITY") and use_bond_alt_sidebar and len(safe_list) >= 2:
                safe_rec = (
                    safe_list[1]
                    if float(ml.get(safe_list[1], -np.inf)) > float(ml.get(safe_list[0], -np.inf))
                    else safe_list[0]
                )
            else:
                safe_rec = safe_list[0] if safe_list else "SAFE"

        icon = {"BullLowVol":"🟢","BearOrHighVol":"🔴","Neutral":"🟡"}.get(cur_reg, "🟡")
        top_rec = risky_rank.index[0] if len(risky_rank) > 0 else "—"
        st.success(
            f"**{prices_m.index[-1].date()}** → **{signal}** | "
            f"Regime: {icon} **{cur_reg}** | "
            f"Rec: **{safe_rec if not signal.startswith('EQUITY') else top_rec}**"
        )
        ca, cb = st.columns([3, 2])
        with ca:
            rows = [
                {"Ticker": tk, "Region": T2R.get(tk,"?"), "Class": T2C.get(tk,"?"),
                 "Norm Mom Score": round(float(ml.get(tk, np.nan)), 3)}
                for tk in avail_now if tk in ml.index
            ]
            rdf = pd.DataFrame(rows)
            if not rdf.empty:
                st.dataframe(
                    rdf.sort_values("Norm Mom Score", ascending=False).style
                    .background_gradient(cmap="RdYlGn", subset=["Norm Mom Score"]),
                    use_container_width=True,
                )
        with cb:
            if len(risky_rank) > 0:
                fig = go.Figure(go.Bar(
                    x=risky_rank.index, y=risky_rank.values,
                    marker_color=["#00c9a7" if v > 0 else "#ff4b4b" for v in risky_rank.values],
                ))
                fig.update_layout(template=DARK, height=320, showlegend=False,
                                  title="Normalised Momentum Scores")
                st.plotly_chart(fig, use_container_width=True)

# ── Risk ──────────────────────────────────────────────────────────────────────
if SHOW["risk"]:
    with tab_risk:
        st.subheader("Risk Dashboard")
        if st.session_state["bt"] is None:
            st.info("Run Backtest tab first.")
            if st.button("Compute Now"):
                with st.spinner("…"):
                    st.session_state["bt"] = run_scenario(BASE, prices_m)
        if st.session_state["bt"]:
            d   = st.session_state["bt"]
            eq  = d["equity"]; rm = d["metrics"]; ret = d["returns"]
            st.dataframe(pd.DataFrame([_fmt(rm)]), use_container_width=True)
            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=ret, nbinsx=60, marker_color="#4e79a7", opacity=0.8))
                fig.add_vline(x=rm.get("VaR",0),  line_dash="dash",  line_color="orange", annotation_text="VaR")
                fig.add_vline(x=rm.get("CVaR",0), line_dash="dot",   line_color="red",    annotation_text="CVaR")
                fig.update_layout(title="Return Distribution", template=DARK, height=320)
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                dd = eq / eq.cummax() - 1
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color="#ff4b4b")))
                fig2.update_layout(title="Drawdown", yaxis_tickformat=".1%", template=DARK, height=320)
                st.plotly_chart(fig2, use_container_width=True)
            ppy2 = BASE.periods_per_year; rf2 = (1+BASE.rf_annual)**(1/ppy2)-1
            rs = (ret-rf2).rolling(ppy2).apply(
                lambda r: r.mean()/r.std()*np.sqrt(ppy2) if r.std()>0 else 0
            )
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=rs.index, y=rs, line=dict(color="#f28e2b")))
            fig3.add_hline(y=0, line_dash="dash", line_color="white")
            fig3.update_layout(title=f"Rolling {ppy2}-Period Excess Sharpe", template=DARK, height=300)
            st.plotly_chart(fig3, use_container_width=True)
            ret2 = ret.copy(); ret2.index = pd.to_datetime(ret2.index)
            piv  = ret2.groupby([ret2.index.year, ret2.index.month]).mean().unstack() * 100
            piv.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                           "Jul","Aug","Sep","Oct","Nov","Dec"][:len(piv.columns)]
            fig4 = go.Figure(go.Heatmap(
                z=piv.values, x=piv.columns.tolist(), y=piv.index.tolist(),
                colorscale="RdYlGn", text=np.round(piv.values,1), texttemplate="%{text}%",
            ))
            fig4.update_layout(title="Monthly Returns (%)", template=DARK, height=max(380,len(piv)*22))
            st.plotly_chart(fig4, use_container_width=True)

# ── Data Quality Diagnostics ──────────────────────────────────────────────────
if SHOW["dq"]:
    with tab_dq:
        st.subheader("🩺 Data Quality Diagnostics")
        st.markdown(
            "Audit every ticker for gaps, stale prices, outliers, and survivorship bias indicators. "
            "Run this **before** trusting any backtest results."
        )
        all_loaded_tickers = [c for c in prices_m.columns]
        if st.button("▶️ Run Data Quality Audit", type="primary", use_container_width=True):
            with st.spinner("Auditing data quality…"):
                dq_df = run_data_quality_checks(prices_m, all_loaded_tickers)
            st.session_state["dq_results"] = dq_df

        if "dq_results" in st.session_state:
            dq_df = st.session_state["dq_results"]

            # Summary metrics
            total_tks = len(dq_df)
            ok_count  = int(dq_df["Status"].str.startswith("✅").sum()) if "Status" in dq_df.columns else 0
            warn_count = total_tks - ok_count
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Tickers", total_tks)
            c2.metric("Clean ✅", ok_count)
            c3.metric("Warnings ⚠️", warn_count)

            # Filter
            show_warnings_only = st.checkbox("Show warnings only", False)
            display_df = dq_df[~dq_df["Status"].str.startswith("✅")] if show_warnings_only else dq_df
            st.dataframe(display_df, use_container_width=True)

            # Survivorship warning
            late_starts = dq_df[dq_df["Status"].str.contains("Late start", na=False)]
            early_ends  = dq_df[dq_df["Status"].str.contains("Early end", na=False)]
            if len(late_starts) > 0:
                st.warning(
                    f"⚠️ **Survivorship Bias Risk**: {len(late_starts)} ticker(s) have late data start "
                    f"(>1 year after earliest ticker). These may have been added to the universe after "
                    f"they were already performing well — results may be inflated."
                )
            if len(early_ends) > 0:
                st.warning(
                    f"⚠️ **Delisting Risk**: {len(early_ends)} ticker(s) stop reporting data before the "
                    f"end of the backtest period. ffill() will create phantom static prices."
                )

            # Coverage timeline
            if "First Date" in dq_df.columns and "Last Date" in dq_df.columns:
                clean_dq = dq_df[dq_df["First Date"] != "N/A"].copy()
                if not clean_dq.empty:
                    fig_cov = go.Figure()
                    for _, row in clean_dq.iterrows():
                        color = "#00c9a7" if row["Status"].startswith("✅") else "#ff7f0e"
                        fig_cov.add_trace(go.Scatter(
                            x=[row["First Date"], row["Last Date"]],
                            y=[row["Ticker"], row["Ticker"]],
                            mode="lines", line=dict(color=color, width=8),
                            name=row["Ticker"], showlegend=False,
                        ))
                    fig_cov.update_layout(
                        title="Data Coverage Timeline (green=clean, orange=warning)",
                        template=DARK, height=max(300, len(clean_dq) * 28),
                    )
                    st.plotly_chart(fig_cov, use_container_width=True)

            st.download_button("⬇️ Export DQ Report",
                dq_df.to_csv(index=False), "data_quality.csv", "text/csv")

# ── Retrospective Ranking ──────────────────────────────────────────────────
if SHOW["retro"]:
    with tab_retro:
        st.subheader("🔍 Retrospective As-of-Date Ranking")
        st.markdown(
            "Point-in-time momentum rankings: for each historical month-end, see how "
            "every ticker ranked based on trailing 1M, 3M, 6M, 12M returns. "
            "No look-ahead — all data strictly up to each as-of date."
        )

        with st.expander("⚙️ Configuration", expanded=True):
            retro_c1, retro_c2 = st.columns(2)
            with retro_c1:
                retro_windows_raw = st.text_input(
                    "Return Windows (months, comma-separated)", "1,3,6,12",
                    help="E.g. '1,3' for 1-month and 1-quarter returns."
                )
                try:
                    retro_windows = sorted(set(int(x.strip()) for x in retro_windows_raw.split(",") if x.strip()))
                except Exception:
                    retro_windows = [1, 3, 6, 12]
                retro_top_n = st.slider("Top-N to Display per Date", 5, 100, 20, key="retro_topn")
            with retro_c2:
                retro_date_start = st.date_input("From Date", date(2020, 1, 1), key="retro_ds")
                retro_date_end   = st.date_input("To Date", date(2025, 12, 31), key="retro_de")
                retro_tickers_raw = st.text_input(
                    "Tickers to Rank (blank = full universe)",
                    "", key="retro_tks",
                    help="Leave blank to rank all tickers in the loaded universe. Or enter specific tickers."
                )

        retro_tickers = (
            [t.strip().upper() for t in retro_tickers_raw.split(",") if t.strip()]
            if retro_tickers_raw.strip()
            else [c for c in prices_m.columns if c not in safe_list]
        )

        if st.button("▶️ Run Retrospective Rankings", type="primary", use_container_width=True):
            with st.spinner("Computing rankings across all month-ends…"):
                long_table, per_date_rankings = compute_retrospective_rankings(
                    prices_m_input=prices_m,
                    tickers=retro_tickers,
                    return_windows=retro_windows,
                    date_start=str(retro_date_start),
                    date_end=str(retro_date_end),
                    top_n=retro_top_n,
                )

            if long_table.empty:
                st.warning("No data available for the selected tickers and date range.")
            else:
                st.session_state["retro_long"] = long_table
                st.session_state["retro_per_date"] = per_date_rankings

                # ── Date selector for detailed view ────────────────────────
                available_dates = sorted(per_date_rankings.keys(), reverse=True)
                st.subheader("📅 Ranking at a Specific Date")
                selected_date = st.selectbox("As-of Date", available_dates, key="retro_date_sel")

                if selected_date and selected_date in per_date_rankings:
                    df_sel = per_date_rankings[selected_date].copy()
                    # Format returns as percentages
                    ret_cols = [f"{w}M_Ret" for w in retro_windows if f"{w}M_Ret" in df_sel.columns]
                    rank_cols = [f"{w}M_Rank" for w in retro_windows if f"{w}M_Rank" in df_sel.columns]
                    display_cols = ["Ticker","Region","Class"] + ret_cols + rank_cols + ["Composite_Rank"]
                    display_cols = [c for c in display_cols if c in df_sel.columns]
                    df_display = df_sel[display_cols].copy()
                    for rc in ret_cols:
                        df_display[rc] = df_display[rc].map(lambda v: f"{v:.2%}" if not pd.isna(v) else "—")

                    st.dataframe(df_display.reset_index(drop=True), use_container_width=True)

                    # Bar chart: composite rank by ticker
                    fig_retro_bar = go.Figure(go.Bar(
                        x=df_sel["Ticker"], y=df_sel[f"{retro_windows[0]}M_Ret"] * 100,
                        marker_color=["#00c9a7" if v > 0 else "#ff4b4b"
                                      for v in df_sel[f"{retro_windows[0]}M_Ret"]],
                    ))
                    fig_retro_bar.update_layout(
                        title=f"Top-{retro_top_n} by {retro_windows[0]}M Return — {selected_date}",
                        yaxis_title="Return %", template=DARK, height=380,
                    )
                    st.plotly_chart(fig_retro_bar, use_container_width=True)

                # ── Time series: rank evolution for top tickers ────────────
                st.subheader("📈 Rank Evolution Over Time")
                if len(long_table) > 0 and "Ticker" in long_table.columns:
                    # Find tickers that appear most frequently in top rankings
                    top_freq = long_table["Ticker"].value_counts().head(8).index.tolist()
                    track_tickers = st.multiselect(
                        "Track Tickers", sorted(long_table["Ticker"].unique()),
                        default=top_freq[:5], key="retro_track",
                    )
                    if track_tickers:
                        fig_rank_evo = go.Figure()
                        for i, tk in enumerate(track_tickers):
                            tk_data = long_table[long_table["Ticker"] == tk].copy()
                            if tk_data.empty:
                                continue
                            tk_data["Date"] = pd.to_datetime(tk_data["Date"])
                            tk_data = tk_data.sort_values("Date")
                            fig_rank_evo.add_trace(go.Scatter(
                                x=tk_data["Date"], y=tk_data["Composite_Rank"],
                                name=tk, line=dict(color=COLORS[i % len(COLORS)], width=2),
                                mode="lines",
                            ))
                        fig_rank_evo.update_layout(
                            title="Composite Rank Over Time (lower = better)",
                            yaxis=dict(title="Composite Rank", autorange="reversed"),
                            template=DARK, height=420,
                        )
                        st.plotly_chart(fig_rank_evo, use_container_width=True)

                # ── Heatmap: return by ticker × date ───────────────────────
                st.subheader("🗺️ Return Heatmap")
                if len(retro_windows) > 0:
                    hm_window = st.selectbox("Return Window for Heatmap",
                        [f"{w}M_Ret" for w in retro_windows], key="retro_hm_w")
                    # Pivot: dates as rows, tickers as columns
                    if hm_window in long_table.columns:
                        hm_pivot = long_table.pivot_table(
                            index="Date", columns="Ticker", values=hm_window, aggfunc="first"
                        )
                        # Limit to top tickers by frequency
                        top_tks = long_table["Ticker"].value_counts().head(15).index.tolist()
                        hm_pivot = hm_pivot[[c for c in top_tks if c in hm_pivot.columns]]
                        if not hm_pivot.empty:
                            fig_hm = go.Figure(go.Heatmap(
                                z=hm_pivot.values * 100,
                                x=hm_pivot.columns.tolist(),
                                y=hm_pivot.index.tolist(),
                                colorscale="RdYlGn",
                                text=np.round(hm_pivot.values * 100, 1),
                                texttemplate="%{text}%",
                            ))
                            fig_hm.update_layout(
                                title=f"{hm_window} — Ticker × Date",
                                template=DARK, height=max(400, len(hm_pivot) * 25),
                            )
                            st.plotly_chart(fig_hm, use_container_width=True)

                # ── Export ──────────────────────────────────────────────────
                st.download_button(
                    "⬇️ Download Full Rankings CSV",
                    long_table.to_csv(index=False),
                    "retrospective_rankings.csv", "text/csv",
                    use_container_width=True,
                )

# ── Walk-Forward Optimization ──────────────────────────────────────────────
if SHOW["wfo"]:
    with tab_wfo:
        st.subheader("🔬 Walk-Forward Optimization")
        st.markdown(
            "Rolling in-sample optimisation → pure out-of-sample evaluation. "
            "The gold standard for strategy robustness validation."
        )
        with st.expander("⚙️ WFO Configuration", expanded=True):
            wfo_c1, wfo_c2 = st.columns(2)
            with wfo_c1:
                wfo_is  = st.slider("In-Sample Window (months)", 36, 120, 60, key="wfo_is")
                wfo_oos = st.slider("OOS Step (months)", 6, 24, 12, key="wfo_oos")
                wfo_met = st.selectbox("Optimise On (IS metric)", ["Calmar","Sharpe","Sortino"], key="wfo_m")
            with wfo_c2:
                wfo_lb_raw = st.text_input("Lookback Grid", "3,6,9,12,15,18", key="wfo_lb")
                try: wfo_lb_grid = sorted(set(int(x.strip()) for x in wfo_lb_raw.split(",") if x.strip()))
                except Exception: wfo_lb_grid = [3,6,9,12,15,18]
                wfo_tn_raw = st.text_input("Top-N Grid", "1,2,3", key="wfo_tn")
                try: wfo_tn_grid = sorted(set(int(x.strip()) for x in wfo_tn_raw.split(",") if x.strip()))
                except Exception: wfo_tn_grid = [1,2,3]
                est_per_window = len(wfo_lb_grid) * len(wfo_tn_grid)
                est_windows    = max(1, (len(prices_m) - wfo_is - wfo_oos) // wfo_oos)
                st.caption(f"~{est_windows} windows × {est_per_window} combos/window = {est_windows * est_per_window} total runs")

        if st.button("🚀 Run Walk-Forward Optimization", type="primary", use_container_width=True):
            prog = st.progress(0, text="WFO in progress…")
            stitched, hist_df, err = run_walk_forward(
                p=BASE, prices_m_input=prices_m,
                is_months=wfo_is, oos_months=wfo_oos,
                lb_grid=wfo_lb_grid, topn_grid=wfo_tn_grid,
                opt_metric=wfo_met, prog=prog,
            )
            if err:
                st.error(err)
            else:
                st.success("✅ WFO complete — pure out-of-sample equity below")
                fig_wfo = go.Figure()
                fig_wfo.add_trace(go.Scatter(
                    x=stitched.index, y=stitched,
                    line=dict(color="#00ff88", width=2), name="WFO OOS Equity",
                ))
                fig_wfo.update_layout(title="Walk-Forward OOS Equity Curve", template=DARK, height=420)
                st.plotly_chart(fig_wfo, use_container_width=True)

                oos_met = _metrics(stitched, None, BASE)
                c1, c2, c3 = st.columns(3)
                c1.metric("OOS CAGR",   f"{oos_met.get('CAGR', 0):.2%}")
                c2.metric("OOS Sharpe", f"{oos_met.get('Sharpe', 0):.2f}")
                c3.metric("OOS Calmar", f"{oos_met.get('Calmar', 0):.2f}")

                st.subheader("Parameter Stability Across Windows")
                st.dataframe(hist_df, use_container_width=True)

                if hist_df is not None and "Best Lookback" in hist_df.columns:
                    lbc = hist_df["Best Lookback"].value_counts().reset_index()
                    lbc.columns = ["Lookback", "Count"]
                    fig_lb = go.Figure(go.Bar(
                        x=lbc["Lookback"].astype(str), y=lbc["Count"], marker_color="#c9a700",
                    ))
                    fig_lb.update_layout(title="Lookback Selection Frequency", template=DARK, height=280)
                    st.plotly_chart(fig_lb, use_container_width=True)

                st.download_button("⬇️ WFO History CSV",
                    hist_df.to_csv(index=False), "wfo_history.csv", "text/csv")

# ── Cost & Turnover Impact ─────────────────────────────────────────────────
if SHOW["cost"]:
    with tab_cost:
        st.subheader("💸 Turnover & Cost Impact Analysis")
        st.markdown(
            "Decompose strategy returns into gross (no-friction) vs net (with TC). "
            "Quantify how much performance you're losing to trading costs."
        )
        if st.session_state.get("bt") is None:
            st.info("Run the Backtest tab first — holdings are needed for this analysis.")
            if st.button("Compute Now (Cost Tab)", key="cost_compute"):
                with st.spinner("Running backtest…"):
                    st.session_state["bt"] = run_scenario(BASE, prices_m)

        if st.session_state.get("bt"):
            bt_data = st.session_state["bt"]
            with st.spinner("Computing cost decomposition…"):
                impact = compute_turnover_impact(
                    holdings=bt_data["holdings"],
                    prices_m_input=prices_m,
                    p=BASE,
                )

            # Metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Gross CAGR",         f"{impact['gross_cagr']:.2%}")
            c2.metric("Net CAGR",           f"{impact['net_cagr']:.2%}")
            c3.metric("Cost Drag (annual)", f"{impact['cost_drag_annual']:.2%}")
            c4.metric("Avg Hold Period",    f"{impact['holding_period_avg']:.1f} months")

            # Gross vs Net equity chart
            fig_gn = go.Figure()
            fig_gn.add_trace(go.Scatter(x=impact["gross_equity"].index, y=impact["gross_equity"],
                name="Gross (no TC)", line=dict(color="#00c9a7", width=2)))
            fig_gn.add_trace(go.Scatter(x=impact["net_equity"].index, y=impact["net_equity"],
                name=f"Net (TC={BASE.tc_pct:.2%})", line=dict(color="#f28e2b", width=2, dash="dash")))
            fig_gn.update_layout(title="Gross vs Net Equity", template=DARK, height=380)
            st.plotly_chart(fig_gn, use_container_width=True)

            # Turnover time series
            c_left, c_right = st.columns(2)
            with c_left:
                fig_to = go.Figure()
                fig_to.add_trace(go.Bar(x=impact["turnover_series"].index,
                    y=impact["turnover_series"], marker_color="#9467bd", opacity=0.7))
                fig_to.update_layout(title="Monthly Turnover (Σ|Δw|)",
                    yaxis_tickformat=".1%", template=DARK, height=300)
                st.plotly_chart(fig_to, use_container_width=True)
            with c_right:
                fig_cc = go.Figure()
                cumulative_cost = impact["cost_series"].cumsum()
                fig_cc.add_trace(go.Scatter(x=cumulative_cost.index, y=cumulative_cost,
                    line=dict(color="#ff4b4b", width=2), fill="tozeroy"))
                fig_cc.update_layout(title="Cumulative TC Paid",
                    yaxis_tickformat=".4f", template=DARK, height=300)
                st.plotly_chart(fig_cc, use_container_width=True)

            st.caption(
                f"Avg monthly turnover: {impact['avg_monthly_turnover']:.2%} | "
                f"TC rate: {BASE.tc_pct:.3%} per unit traded | "
                f"Annual cost drag: {impact['cost_drag_annual']:.2%}"
            )

# ── Scenario Manager ──────────────────────────────────────────────────────────
if SHOW["sc"]:
    with tab_sc:
        st.subheader("Scenario Manager")
        with st.expander("➕ Add Scenario", expanded=True):
            sc_name = st.text_input("Name", "Scenario A", key="sc_nm")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                sc_lb   = st.text_input("Lookbacks","3,6,9,12",key="sc_lb")
                sc_topn = st.slider("Top-N",1,max(1,len(risky_list)),1,key="sc_tn")
                sc_stop = st.selectbox("Stop",["None","Hard % Stop","Trailing % Stop","ATR Stop","Trailing ATR Stop"],key="sc_st")
                sc_hsp  = st.slider("Hard Stop %",1,40,15,key="sc_hs")/100
                sc_trp  = st.slider("Trailing Stop %",1,40,10,key="sc_trp")/100
            with c2:
                sc_vt   = st.slider("Vol Target %",5,30,15,key="sc_vt")/100
                sc_lev  = st.slider("Max Leverage",1.0,3.0,2.0,step=0.25,key="sc_lv")
                sc_tc2  = st.slider("TC %",0.0,0.5,0.1,step=0.05,key="sc_tc2")/100
                sc_gexp = st.slider("Max Gross Exp %",50,200,100,step=5,key="sc_gx")/100
                sc_heat = st.slider("Heat Limit %",1,30,10,key="sc_ht")/100
            with c3:
                sc_reg    = st.checkbox("Regime Filter",True,key="sc_rg")
                sc_crash  = st.checkbox("Crash Protection",True,key="sc_cr")
                sc_ema    = st.checkbox("EMA Filter",True,key="sc_ema")
                sc_rsi    = st.checkbox("RSI Filter",True,key="sc_rsi")
                sc_rmi    = st.checkbox("RMI Filter",True,key="sc_rmi")
                sc_ta_m   = st.selectbox("TA Mode",["primary","per_position"],key="sc_tam")
            with c4:
                sc_pt     = st.checkbox("Profit Target",False,key="sc_pt")
                sc_pt_pct = st.slider("Profit Target %",5,200,30,key="sc_ptp")/100
                sc_ts     = st.checkbox("Time Stop",False,key="sc_ts")
                sc_ts_n   = st.slider("Time Stop Periods",1,36,12,key="sc_tsn")
                sc_cool   = st.slider("Stop Cooldown Periods",0,6,1,key="sc_cd")
                sc_crash_m= st.selectbox("Crash Mode",["primary","per_position"],key="sc_crm")
            if st.button("💾 Save", use_container_width=True):
                try: lbs = sorted(set(int(x.strip()) for x in sc_lb.split(",") if x.strip()))
                except Exception: lbs = [3,6,9,12]
                p2 = Params(
                    risky_tickers=risky_list, safe_tickers=safe_list, bench_ticker=bench,
                    start_date=str(start_date), freq=freq, periods_per_year=ppy,
                    initial_capital=float(cap), universe_regions=sel_regions,
                    universe_classes=sel_classes, max_region_conc=max_reg_conc,
                    max_class_conc=max_cls_conc, lb_windows=lbs, top_n=sc_topn,
                    stop_type=sc_stop, hard_stop_pct=sc_hsp, trail_pct=sc_trp,
                    vol_target=sc_vt, max_leverage=sc_lev, use_regime=sc_reg,
                    use_crash=sc_crash, tc_pct=sc_tc2, rf_annual=rf,
                    max_gross_exp=sc_gexp, heat_limit=sc_heat,
                    use_ema=sc_ema, use_rsi=sc_rsi, use_rmi=sc_rmi, ta_mode=sc_ta_m,
                    use_profit_target=sc_pt, profit_target_pct=sc_pt_pct,
                    use_time_stop=sc_ts, time_stop_n=sc_ts_n,
                    stop_cooldown=sc_cool, crash_mode=sc_crash_m,
                )
                st.session_state["scenarios"][sc_name] = p_to_dict(p2)
                st.success(f"Saved: {sc_name}")

        if st.session_state["scenarios"]:
            rows_sc = [
                {"Name": nm, "Lookbacks": str(dict_to_p(d).lb_windows),
                 "Top-N": dict_to_p(d).top_n, "Stop": dict_to_p(d).stop_type,
                 "Vol": f"{dict_to_p(d).vol_target:.0%}", "TC": f"{dict_to_p(d).tc_pct:.2%}",
                 "Regime": "✅" if dict_to_p(d).use_regime else "❌"}
                for nm, d in st.session_state["scenarios"].items()
            ]
            st.dataframe(pd.DataFrame(rows_sc), use_container_width=True)
            col_r, col_d, col_ex, col_imp = st.columns(4)
            with col_r:
                if st.button("🚀 Run All", type="primary", use_container_width=True):
                    prog = st.progress(0)
                    for i, (nm, d) in enumerate(st.session_state["scenarios"].items()):
                        st.session_state["sc_results"][nm] = run_scenario(dict_to_p(d), prices_m)
                        prog.progress((i+1)/len(st.session_state["scenarios"]))
                    prog.empty(); st.success("✅ All complete")
            with col_d:
                dn = st.selectbox("Delete", list(st.session_state["scenarios"].keys()), key="del_k")
                if st.button("🗑️ Delete", use_container_width=True):
                    st.session_state["scenarios"].pop(dn, None)
                    st.session_state["sc_results"].pop(dn, None)
                    st.rerun()
            with col_ex:
                st.download_button(
                    "⬇️ Export JSON", json.dumps(st.session_state["scenarios"], indent=2),
                    "scenarios.json", "application/json", use_container_width=True,
                )
            with col_imp:
                up = st.file_uploader("⬆️ Import JSON", type="json", key="sc_imp")
                if up:
                    imported = json.load(up)
                    st.session_state["scenarios"].update(imported)
                    st.success(f"Imported {len(imported)} scenarios"); st.rerun()

        res_d = st.session_state["sc_results"]
        if res_d:
            fig_eq = go.Figure()
            for i, (nm, r) in enumerate(res_d.items()):
                fig_eq.add_trace(go.Scatter(
                    x=r["equity"].index, y=r["equity"],
                    name=nm, line=dict(color=COLORS[i%len(COLORS)], width=2),
                ))
            fig_eq.update_layout(title="Equity Curves", template=DARK, height=400)
            st.plotly_chart(fig_eq, use_container_width=True)
            mrows = [{"Scenario": nm, **_fmt(r["metrics"])} for nm, r in res_d.items()]
            mdf   = pd.DataFrame(mrows).set_index("Scenario")
            st.dataframe(mdf, use_container_width=True)
            st.download_button("⬇️ CSV", mdf.reset_index().to_csv(index=False), "comparison.csv", "text/csv")

# ── Universe Sweep ─────────────────────────────────────────────────────────────
if SHOW["uni"]:
    with tab_uni:
        st.subheader("Universe Sweep")
        st.markdown("Run the same strategy across different universe compositions.")
        with st.expander("Define Universe Variants"):
            n_uni = st.slider("Number of Universe Variants", 2, 6, 3)
            uni_variants: List[dict] = []
            for i in range(n_uni):
                c1u, c2u, c3u = st.columns(3)
                with c1u: nm_u   = st.text_input(f"Name {i+1}", f"Universe {i+1}", key=f"un{i}")
                with c2u: regs_u = st.multiselect(f"Regions {i+1}", ALL_REGIONS,
                    default=["US"] if i==0 else (["EM","Asia"] if i==1 else ["US","Global","EM"]), key=f"ur{i}")
                with c3u: cls_u  = st.multiselect(f"Classes {i+1}", ALL_ASSET_CLASSES,
                    default=["Equity"], key=f"uc{i}")
                uni_variants.append({"name": nm_u, "regions": regs_u, "classes": cls_u})
        metric_u = st.selectbox("Compare on", METRIC_KEYS, key="u_met")
        if st.button("▶️ Run Universe Sweep", type="primary", use_container_width=True):
            prog = st.progress(0); uni_res: Dict[str, dict] = {}
            # FIX v8-#12: use a local copy so global prices_m is never mutated
            prices_m_local = prices_m.copy()
            for i, uv in enumerate(uni_variants):
                tks = filter_universe(uv["regions"], uv["classes"])[:10]
                if not tks: tks = risky_list[:3]
                missing = [t for t in tks if t not in prices_m_local.columns]
                if missing:
                    new_px = load_prices(missing, str(start_date), eodhd_key.strip() if eodhd_key else "")
                    for c in new_px.columns:
                        prices_m_local[c] = new_px[c]
                p_u = params_from({
                    **asdict(BASE), "risky_tickers": tks,
                    "universe_regions": uv["regions"], "universe_classes": uv["classes"],
                })
                uni_res[uv["name"]] = run_scenario(p_u, prices_m_local)
                prog.progress((i+1)/len(uni_variants), text=f"Done: {uv['name']}")
            prog.empty()
            fig_u = go.Figure()
            for i, (nm, r) in enumerate(uni_res.items()):
                fig_u.add_trace(go.Scatter(x=r["equity"].index, y=r["equity"],
                    name=nm, line=dict(color=COLORS[i%len(COLORS)], width=2)))
            fig_u.update_layout(title="Universe Equity Curves", template=DARK, height=400)
            st.plotly_chart(fig_u, use_container_width=True)
            urows = [{"Universe": nm, **_fmt(r["metrics"])} for nm, r in uni_res.items()]
            st.dataframe(pd.DataFrame(urows).set_index("Universe"), use_container_width=True)

# ── Sensitivity Sweep ─────────────────────────────────────────────────────────
if SHOW["sweep"]:
    with tab_sweep:
        st.subheader("Sensitivity Sweep")
        dim = st.radio("Dimensions", ["1-D","2-D"], horizontal=True)
        p1l = st.selectbox("Parameter 1", list(SWEEP_CATALOG.keys()), key="sw1")
        k1, v1, d1 = SWEEP_CATALOG[p1l]
        v1_edit = st.text_input(f"Values for {p1l}", ",".join(str(x) for x in v1), key="sv1")
        try: v1_use = [float(x.strip()) if d1=="float" else int(x.strip()) for x in v1_edit.split(",") if x.strip()]
        except Exception: v1_use = v1
        if dim == "2-D":
            p2l = st.selectbox("Parameter 2", list(SWEEP_CATALOG.keys()), key="sw2", index=1)
            k2, v2, d2 = SWEEP_CATALOG[p2l]
            v2_edit = st.text_input(f"Values for {p2l}", ",".join(str(x) for x in v2), key="sv2")
            try: v2_use = [float(x.strip()) if d2=="float" else int(x.strip()) for x in v2_edit.split(",") if x.strip()]
            except Exception: v2_use = v2
        met_sw = st.selectbox("Metric", METRIC_KEYS, key="sw_m")
        est    = len(v1_use) * (len(v2_use) if dim=="2-D" else 1)
        st.caption(f"Estimated runs: {est}")
        if st.button("▶️ Run Sweep", type="primary", use_container_width=True):
            prog = st.progress(0); rows_sw = []
            combos = list(itertools.product(v1_use, v2_use)) if dim=="2-D" else [(v,) for v in v1_use]
            for i, combo in enumerate(combos):
                p_sw = _override(BASE, k1, combo[0], d1)
                if dim == "2-D": p_sw = _override(p_sw, k2, combo[1], d2)
                res_sw = run_scenario(p_sw, prices_m)
                row    = {p1l: combo[0], met_sw: res_sw["metrics"].get(met_sw, np.nan)}
                if dim == "2-D": row[p2l] = combo[1]
                rows_sw.append(row)
                prog.progress((i+1)/len(combos))
            prog.empty(); df_sw = pd.DataFrame(rows_sw)
            if dim == "1-D":
                fig_sw = go.Figure(go.Scatter(x=df_sw[p1l], y=df_sw[met_sw],
                    mode="lines+markers", line=dict(color="#00c9a7",width=2), marker=dict(size=8)))
                fig_sw.update_layout(title=f"{met_sw} vs {p1l}", template=DARK, height=380)
                st.plotly_chart(fig_sw, use_container_width=True)
            else:
                piv   = df_sw.pivot(index=p2l, columns=p1l, values=met_sw)
                sign  = -1 if met_sw in NEG_METRICS else 1
                cmap  = "RdYlGn" if sign > 0 else "RdYlGn_r"
                fig_sw= go.Figure(go.Heatmap(z=piv.values,
                    x=[str(c) for c in piv.columns], y=[str(r) for r in piv.index],
                    colorscale=cmap, text=np.round(piv.values,4), texttemplate="%{text}"))
                fig_sw.update_layout(title=f"{met_sw}: {p1l} × {p2l}", template=DARK, height=450)
                st.plotly_chart(fig_sw, use_container_width=True)
            st.dataframe(df_sw, use_container_width=True)
            st.download_button("⬇️ CSV", df_sw.to_csv(index=False), "sweep.csv", "text/csv")

# ── Monte Carlo ───────────────────────────────────────────────────────────────
if SHOW["mc"]:
    with tab_mc:
        st.subheader("Monte Carlo")
        mc_sc  = st.selectbox("Scenario", ["Base"] + list(st.session_state["scenarios"].keys()), key="mc_s")
        mc_n   = st.slider("Simulations", 50, 2000, 500, step=50)
        mc_blk = st.slider("Block Size", 1, 24, 6)
        mc_ci  = st.slider("CI %", 50, 99, 90, step=5)
        if st.button("▶️ Run Monte Carlo", type="primary", use_container_width=True):
            p_mc = BASE if mc_sc == "Base" else dict_to_p(st.session_state["scenarios"][mc_sc])
            with st.spinner("Running base…"): res_mc = run_scenario(p_mc, prices_m)
            with st.spinner(f"Bootstrapping {mc_n} paths…"):
                paths = monte_carlo(res_mc["returns"], p_mc, mc_n, mc_blk)
            if paths.empty:
                st.error("Insufficient data for MC (need more than block_size periods).")
            else:
                lo  = ((100-mc_ci)/2)/100; hi = 1-lo
                p5  = paths.quantile(lo, axis=1)
                p50 = paths.quantile(0.5, axis=1)
                p95 = paths.quantile(hi, axis=1)
                fig_mc = go.Figure()
                fig_mc.add_trace(go.Scatter(
                    x=pd.concat([paths.index.to_series(), paths.index.to_series()[::-1]]),
                    y=pd.concat([p95, p5[::-1]]),
                    fill="toself", fillcolor="rgba(0,201,167,0.15)",
                    line=dict(color="rgba(0,0,0,0)"), name=f"{mc_ci}% CI",
                ))
                fig_mc.add_trace(go.Scatter(x=p50.index, y=p50, line=dict(color="#00c9a7",width=2), name="MC Median"))
                fig_mc.add_trace(go.Scatter(x=res_mc["equity"].index, y=res_mc["equity"],
                    line=dict(color="#f28e2b",width=2,dash="dash"), name="Actual"))
                fig_mc.update_layout(title=f"MC Fan — {mc_sc} ({mc_n} paths)", template=DARK, height=420)
                st.plotly_chart(fig_mc, use_container_width=True)
                am = res_mc["metrics"]
                mc_rows = []
                for mkey, actual_val in [("CAGR",am.get("CAGR",0)),("MaxDD",am.get("MaxDD",0)),("Sharpe",am.get("Sharpe",0))]:
                    vals = []
                    for col in paths.columns:
                        eq2 = paths[col]; r2 = eq2.pct_change().dropna()
                        ppy3 = p_mc.periods_per_year; rf3 = (1+p_mc.rf_annual)**(1/ppy3)-1
                        if   mkey=="CAGR":   vals.append((eq2.iloc[-1]/eq2.iloc[0])**(ppy3/max(len(eq2),1))-1)
                        elif mkey=="MaxDD":  vals.append(float(((eq2/eq2.cummax())-1).min()))
                        elif mkey=="Sharpe": std2=r2.std(); vals.append((r2-rf3).mean()/std2*np.sqrt(ppy3) if std2>0 else 0)
                    vs = pd.Series(vals).dropna()
                    fmt_v = f"{actual_val:.2%}" if mkey in _PCT_METRICS else f"{actual_val:.2f}"
                    mc_rows.append({
                        "Metric": mkey, "Actual": fmt_v,
                        "MC Median": f"{vs.median():.2%}" if mkey in _PCT_METRICS else f"{vs.median():.2f}",
                        f"p{int(lo*100)}": f"{vs.quantile(lo):.2%}" if mkey in _PCT_METRICS else f"{vs.quantile(lo):.2f}",
                        f"p{int(hi*100)}": f"{vs.quantile(hi):.2%}" if mkey in _PCT_METRICS else f"{vs.quantile(hi):.2f}",
                        "P(worse)": f"{(vs<actual_val).mean():.1%}",
                    })
                st.dataframe(pd.DataFrame(mc_rows), use_container_width=True)

# ── Stress Test ───────────────────────────────────────────────────────────────
if SHOW["stress"]:
    with tab_stress:
        st.subheader("Stress Test")
        custom_range = st.checkbox("Add Custom Date Range")
        custom_dates = None
        if custom_range:
            cs, ce = st.columns(2)
            with cs: csd = st.date_input("Custom Start", date(2015,1,1), key="csd")
            with ce: ced = st.date_input("Custom End",   date(2016,1,1), key="ced")
            custom_dates = (str(csd), str(ced))
        stress_names = ["Base"] + list(st.session_state["scenarios"].keys())
        if st.button("▶️ Run Stress Tests", type="primary", use_container_width=True):
            prog = st.progress(0); all_st: Dict[str, pd.DataFrame] = {}
            for i, sc in enumerate(stress_names):
                p_st   = BASE if sc=="Base" else dict_to_p(st.session_state["scenarios"][sc])
                r_st   = run_scenario(p_st, prices_m)
                all_st[sc] = stress_test(r_st["equity"], r_st["returns"], p_st, custom_dates)
                prog.progress((i+1)/len(stress_names))
            prog.empty()
            st.session_state["stress_cache"] = all_st
        if st.session_state["stress_cache"]:
            sr      = st.session_state["stress_cache"]
            periods = list(CRISIS.keys()) + (["Custom"] if custom_dates else [])
            mat     = []
            for sc in stress_names:
                if sc not in sr: continue
                df_st = sr[sc].set_index("Period")
                row   = []
                for per in periods:
                    try:
                        v = df_st.loc[per, "Return"]
                        row.append(float(v.strip("%"))/100 if isinstance(v,str) and v!="N/A" else np.nan)
                    except Exception: row.append(np.nan)
                mat.append(row)
            fig_s = go.Figure(go.Heatmap(
                z=[[v*100 if not np.isnan(v) else np.nan for v in r] for r in mat],
                x=periods, y=[s for s in stress_names if s in sr], colorscale="RdYlGn",
                text=[[f"{v*100:.1f}%" if not np.isnan(v) else "N/A" for v in r] for r in mat],
                texttemplate="%{text}",
            ))
            fig_s.update_layout(title="Stress Returns", xaxis_tickangle=-30, template=DARK,
                                height=max(300, len(mat)*55))
            st.plotly_chart(fig_s, use_container_width=True)
            sel = st.selectbox("Detail", [s for s in stress_names if s in sr])
            st.dataframe(sr[sel], use_container_width=True)
            all_dfs = [df.assign(Scenario=sc) for sc, df in sr.items()]
            st.download_button("⬇️ CSV", pd.concat(all_dfs).to_csv(index=False), "stress.csv", "text/csv")

# ── Goal Seek ─────────────────────────────────────────────────────────────────
if SHOW["gs"]:
    with tab_gs:
        st.subheader("Goal Seek — Single Variable")
        st.markdown("Binary-search one parameter to hit a metric target.")
        c1g, c2g = st.columns(2)
        with c1g:
            gs_par = st.selectbox("Parameter", list(SWEEP_CATALOG.keys()), key="gsp")
            gs_met = st.selectbox("Target Metric", METRIC_KEYS, key="gsm")
            gs_tgt = st.number_input("Target Value", value=0.20, step=0.01, key="gst")
            gs_dir = st.selectbox("Direction", ["≤ target","≥ target"], key="gsd")
        with c2g:
            gs_tol = st.slider("Tolerance", 0.001, 0.05, 0.005, step=0.001, key="gstol")
            gs_itr = st.slider("Max Iterations", 5, 50, 25, key="gsit")
            k_gs, v_gs, d_gs = SWEEP_CATALOG[gs_par]
            lo_gs, hi_gs = float(min(v_gs)), float(max(v_gs))
            st.info(f"Search range: [{lo_gs}, {hi_gs}]")
        if st.button("🔍 Run Goal Seek", type="primary", use_container_width=True):
            prog = st.progress(0); log: List[dict] = []; best = None; lo2, hi2 = lo_gs, hi_gs
            p_lo = _override(BASE, k_gs, lo2, d_gs); p_hi = _override(BASE, k_gs, hi2, d_gs)
            m_lo = run_scenario(p_lo, prices_m)["metrics"].get(gs_met, np.nan)
            m_hi = run_scenario(p_hi, prices_m)["metrics"].get(gs_met, np.nan)
            if not (np.isnan(m_lo) or np.isnan(m_hi)) and abs(m_hi - m_lo) < gs_tol * 0.1:
                st.warning(f"⚠️ Metric appears insensitive to {gs_par} in this range.")
            for i in range(gs_itr):
                mid = (lo2 + hi2) / 2
                if d_gs == "int": mid = round(mid)
                p2       = _override(BASE, k_gs, mid, d_gs)
                achieved = run_scenario(p2, prices_m)["metrics"].get(gs_met, np.nan)
                log.append({"Iter":i+1,"Param":round(mid,4), gs_met: round(achieved,4) if not np.isnan(achieved) else np.nan, "Target":gs_tgt})
                prog.progress((i+1)/gs_itr, text=f"Iter {i+1}: {gs_par}={mid:.4f} → {gs_met}={achieved:.4f}")
                if np.isnan(achieved): break
                if abs(achieved - gs_tgt) <= gs_tol: best = mid; break
                if gs_dir == "≤ target":
                    if achieved > gs_tgt: lo2 = mid
                    else: hi2 = mid; best = mid
                else:
                    if achieved < gs_tgt: hi2 = mid
                    else: lo2 = mid; best = mid
                if d_gs == "int" and round(lo2) == round(hi2): best = round(mid); break
            prog.empty()
            if best is not None:
                st.success(f"✅ **{gs_par} = {best:.4f}** achieves {gs_met} ≈ {gs_tgt:.4f}")
            else:
                st.warning("Could not converge. Try wider range or more iterations.")
            log_df = pd.DataFrame(log)
            if not log_df.empty:
                fig_gs = make_subplots(rows=2, cols=1, subplot_titles=["Param","Metric"])
                fig_gs.add_trace(go.Scatter(x=log_df["Iter"],y=log_df["Param"],mode="lines+markers",line=dict(color="#00c9a7")),row=1,col=1)
                fig_gs.add_trace(go.Scatter(x=log_df["Iter"],y=log_df[gs_met],mode="lines+markers",line=dict(color="#f28e2b")),row=2,col=1)
                fig_gs.add_hline(y=gs_tgt, line_dash="dash", line_color="red", row=2, col=1)
                fig_gs.update_layout(template=DARK, height=450, showlegend=False)
                st.plotly_chart(fig_gs, use_container_width=True)
                st.dataframe(log_df, use_container_width=True)

# ── Multi-Var Optimiser ───────────────────────────────────────────────────────
if SHOW["mv"]:
    with tab_mv:
        st.subheader("Multi-Variable Constraint Optimiser")
        st.markdown(
            "Sweep N parameters simultaneously, apply M constraints, "
            "and visualise the Pareto frontier of any two objectives."
        )
        with st.expander("📐 Parameters", expanded=True):
            mv_pars = st.multiselect("Sweep Parameters", list(SWEEP_CATALOG.keys()),
                default=["Hard Stop %","Vol Target %","Top-N Positions"])
            mv_grids: Dict[str, list] = {}
            for pl in mv_pars:
                k3, v3, d3 = SWEEP_CATALOG[pl]
                raw3 = st.text_input(f"Values — {pl}", ",".join(str(x) for x in v3), key=f"mvg_{pl}")
                try:
                    mv_grids[pl] = [float(x.strip()) if d3=="float" else int(x.strip()) for x in raw3.split(",") if x.strip()]
                except Exception:
                    mv_grids[pl] = v3
        with st.expander("🔒 Constraints", expanded=True):
            n_con = st.slider("Constraints", 1, 4, 2)
            cons: List[dict] = []
            for ci in range(n_con):
                cc1, cc2, cc3 = st.columns(3)
                with cc1: cm2  = st.selectbox(f"Metric {ci+1}", METRIC_KEYS, key=f"cm2_{ci}")
                with cc2: cop2 = st.selectbox(f"Op {ci+1}", ["≤","≥"], key=f"cop2_{ci}")
                with cc3: ct2  = st.number_input(f"Value {ci+1}", value=0.20 if ci==0 else 0.80, step=0.01, key=f"ct2_{ci}")
                cons.append({"metric": cm2, "op": cop2, "target": ct2})
            st.info(" AND ".join(f"{c['metric']} {c['op']} {c['target']}" for c in cons))
        with st.expander("🏆 Objectives"):
            o1 = st.selectbox("Objective 1", METRIC_KEYS, index=0, key="o1")
            o2 = st.selectbox("Objective 2", METRIC_KEYS, index=2, key="o2")

        est_mv = 1
        for pl in mv_pars: est_mv *= len(mv_grids.get(pl, [1]))
        st.info(f"Estimated runs: **{est_mv}** "
                f"({'fast' if est_mv<=100 else 'moderate' if est_mv<=500 else 'slow'})")

        if mv_pars and st.button("🧠 Run Optimiser", type="primary", use_container_width=True):
            grids_list = [
                [(pl, SWEEP_CATALOG[pl][0], v, SWEEP_CATALOG[pl][2])
                 for v in mv_grids.get(pl, SWEEP_CATALOG[pl][1])]
                for pl in mv_pars
            ]
            combos_mv  = list(itertools.product(*grids_list))
            prog       = st.progress(0); results_mv = []
            ops_fn     = {"≤": lambda v, t: v <= t, "≥": lambda v, t: v >= t}

            for i, combo in enumerate(combos_mv):
                p_mv = BASE; label_parts = []
                for (pl, key, val, kind) in combo:
                    p_mv = _override(p_mv, key, val, kind)
                    label_parts.append(f"{pl}={val}")
                res_mv = run_scenario(p_mv, prices_m); m_mv = res_mv["metrics"]
                row    = {pl: v for (pl, _, v, _) in combo}
                row["Label"] = " · ".join(label_parts)
                for mk in METRIC_KEYS: row[mk] = m_mv.get(mk, np.nan)
                row["Feasible"] = all(
                    ops_fn.get(c["op"], lambda v,t: True)(m_mv.get(c["metric"], np.nan), c["target"])
                    for c in cons if not np.isnan(m_mv.get(c["metric"], np.nan))
                )
                results_mv.append(row)
                prog.progress((i+1)/len(combos_mv))

            prog.empty(); df_mv = pd.DataFrame(results_mv)
            feas = df_mv[df_mv["Feasible"]].copy()
            st.success(f"✅ **{len(feas)} feasible** / {len(df_mv)} total")

            if not feas.empty:
                s1 = -1 if o1 in NEG_METRICS else 1
                s2 = -1 if o2 in NEG_METRICS else 1
                o1v = feas[o1].values * s1
                o2v = feas[o2].values * s2
                # FIX #6: vectorised Pareto using numpy broadcasting
                is_pareto       = _pareto_front(o1v, o2v)
                feas["Pareto"]  = is_pareto
                par             = feas[is_pareto].sort_values(o1, ascending=(s1 < 0))

                fig_p = go.Figure()
                fig_p.add_trace(go.Scatter(
                    x=feas[o1]*s1, y=feas[o2]*s2, mode="markers",
                    marker=dict(color="#4e79a7", size=8, opacity=0.5), name="Feasible",
                    text=feas["Label"],
                    hovertemplate="<b>%{text}</b><br>%{x:.4f} / %{y:.4f}<extra></extra>",
                ))
                fig_p.add_trace(go.Scatter(
                    x=par[o1]*s1, y=par[o2]*s2, mode="markers+lines",
                    marker=dict(color="#ff7f0e", size=12, symbol="star"),
                    line=dict(color="#ff7f0e", width=1, dash="dot"), name="Pareto Front",
                    text=par["Label"],
                    hovertemplate="<b>%{text}</b><br>%{x:.4f} / %{y:.4f}<extra></extra>",
                ))
                fig_p.update_layout(title=f"Pareto: {o1} vs {o2}", template=DARK, height=460)
                st.plotly_chart(fig_p, use_container_width=True)

                st.subheader("⭐ Pareto-Optimal Configurations")
                disp = par[["Label"] + mv_pars + ["CAGR","Sharpe","Calmar","MaxDD","AnnVol"]].copy()
                for col in ["CAGR","MaxDD","AnnVol"]:
                    if col in disp: disp[col] = disp[col].map(lambda v: f"{v:.2%}")
                for col in ["Sharpe","Calmar"]:
                    if col in disp: disp[col] = disp[col].map(lambda v: f"{v:.2f}")
                st.dataframe(disp.reset_index(drop=True), use_container_width=True)
            else:
                st.error("No feasible combinations. Relax constraints or widen parameter ranges.")

            if len(mv_pars) >= 2:
                p_x, p_y = mv_pars[0], mv_pars[1]
                if p_x in df_mv.columns and p_y in df_mv.columns:
                    hf    = df_mv.groupby([p_x, p_y])["Feasible"].mean().reset_index()
                    piv_h = hf.pivot(index=p_y, columns=p_x, values="Feasible")
                    fig_fh = go.Figure(go.Heatmap(
                        z=piv_h.values * 100,
                        x=[str(c) for c in piv_h.columns], y=[str(r) for r in piv_h.index],
                        colorscale="RdYlGn", zmin=0, zmax=100,
                        text=np.round(piv_h.values*100, 0).astype(int), texttemplate="%{text}%",
                    ))
                    fig_fh.update_layout(title=f"Feasibility% — {p_x} × {p_y}", template=DARK, height=380)
                    st.plotly_chart(fig_fh, use_container_width=True)

            st.download_button("⬇️ All Results CSV", df_mv.to_csv(index=False), "mv_results.csv", "text/csv")

# ── Trade Journal ─────────────────────────────────────────────────────────────
if SHOW["journal"]:
    with tab_journal:
        st.subheader("📁 Trade Journal & Backtest History")

        # Show last-run config_id prominently
        _last_cfg = st.session_state.get("last_run_config_id")
        if _last_cfg:
            st.info(f"📂 **Last backtest run**: config `{_last_cfg}`")

        try:
            _jconn = duckdb.connect(DB_PATH)
            _init_db(_jconn)

            # ── Filter by config_id ────────────────────────────────────────────
            _configs = _cm.list_configs(include_sweeps=True)
            _filter_options = ["All runs"] + [f"📂 {c['id']}" for c in _configs]
            _filter_choice = st.selectbox(
                "🔎 Filter by strategy config",
                _filter_options, key="journal_filter_choice",
                help="Narrow the run history to a specific saved config.",
            )

            # ── Backtest run history ───────────────────────────────────────────
            st.markdown("### 🗂️ Saved Backtest Runs")
            hist_df = load_backtest_history(_jconn)
            # Surface a `config_match` flag: rows whose config_hash matches a known YAML
            if not hist_df.empty and _configs:
                _yaml_hashes = {}
                for c in _configs:
                    try:
                        _yd = _cm.load_config(c["path"])
                        _ph = config_hash(_cm.params_to_dataclass(_yd["params"], Params))
                        _yaml_hashes[_ph] = c["id"]
                    except Exception:
                        pass
                hist_df["config_id"] = hist_df["config_hash"].map(
                    lambda h: _yaml_hashes.get(h, "(unmapped)")
                ) if "config_hash" in hist_df.columns else "(unknown)"
                if _filter_choice != "All runs":
                    _wanted_id = _filter_choice.replace("📂 ", "")
                    hist_df = hist_df[hist_df["config_id"] == _wanted_id]

            if hist_df.empty:
                st.info("No saved backtests match this filter.")
            else:
                for col in ["cagr", "max_dd"]:
                    if col in hist_df.columns:
                        hist_df[col] = hist_df[col].map(lambda v: f"{v:.2%}" if isinstance(v, float) else v)
                if "sharpe" in hist_df.columns:
                    hist_df["sharpe"] = hist_df["sharpe"].map(lambda v: f"{v:.2f}" if isinstance(v, float) else v)
                st.dataframe(hist_df, use_container_width=True)

                # Equity curve comparison across runs
                raw_hist = load_backtest_history(_jconn)
                if not raw_hist.empty and len(raw_hist) > 1:
                    st.markdown("### 📈 Equity Curve Comparison")
                    run_ids_to_compare = raw_hist["run_id"].tolist()[:6]
                    fig_cmp = go.Figure()
                    for rid in run_ids_to_compare:
                        ec = load_equity_curve(_jconn, rid)
                        if not ec.empty:
                            label = rid[:10]
                            norm = ec / ec.iloc[0]
                            fig_cmp.add_trace(go.Scatter(x=norm.index, y=norm, mode="lines", name=label))
                    fig_cmp.update_layout(template=DARK, height=360, title="Normalised Equity (multiple runs)",
                                           yaxis_tickformat=".2f")
                    st.plotly_chart(fig_cmp, use_container_width=True)

            st.divider()

            # ── Trade log ─────────────────────────────────────────────────────
            st.markdown("### 📋 All Trades")
            run_filter = st.selectbox(
                "Filter by Run ID",
                ["All"] + (load_backtest_history(_jconn)["run_id"].tolist() if not hist_df.empty else []),
                key="journal_run_filter",
            )
            trades_df = load_trades(_jconn, run_filter if run_filter != "All" else None)
            if trades_df.empty:
                st.info("No trades found.")
            else:
                # Exclude still-open positions from win-rate / pnl aggregates —
                # their "exit price" is just the last bar mark-to-market.
                closed_df = (trades_df[trades_df["reason"] != "open_position"]
                             if "reason" in trades_df.columns else trades_df)
                n_open = len(trades_df) - len(closed_df)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Trades", len(trades_df),
                          help=f"{len(closed_df)} closed, {n_open} still open" if n_open else None)
                win_rate = float((closed_df["ret"] > 0).mean()) if "ret" in closed_df.columns and len(closed_df) else 0.0
                c2.metric("Win Rate", f"{win_rate:.1%}")
                avg_ret  = float(closed_df["ret"].mean()) if "ret" in closed_df.columns and len(closed_df) else 0.0
                c3.metric("Avg Return / Trade", f"{avg_ret:.2%}")
                total_pnl = float(closed_df["pnl"].sum()) if "pnl" in closed_df.columns else 0.0
                c4.metric("Total P&L", f"${total_pnl:,.0f}")

                # Return distribution
                if "ret" in trades_df.columns and len(trades_df) > 4:
                    fig_dist = go.Figure(go.Histogram(
                        x=trades_df["ret"] * 100, nbinsx=40,
                        marker_color="#00c9a7", name="Trade Returns %",
                    ))
                    fig_dist.update_layout(template=DARK, height=280,
                        title="Trade Return Distribution (%)",
                        xaxis_title="Return %", yaxis_title="Count")
                    st.plotly_chart(fig_dist, use_container_width=True)

                # Table
                disp_trades = trades_df.copy()
                for col in ["ret", "weight_entry", "weight_exit"]:
                    if col in disp_trades.columns:
                        disp_trades[col] = disp_trades[col].map(lambda v: f"{v:.2%}" if isinstance(v, float) else v)
                if "pnl" in disp_trades.columns:
                    disp_trades["pnl"] = disp_trades["pnl"].map(lambda v: f"${v:,.0f}" if isinstance(v, float) else v)
                st.dataframe(disp_trades, use_container_width=True)

                # Download
                st.download_button(
                    "⬇️ Download Trades CSV",
                    trades_df.to_csv(index=False),
                    "trades.csv", "text/csv",
                )

            _jconn.close()
        except Exception as _e:
            st.error(f"Trade Journal error: {_e}")


# ── Paper Trading ─────────────────────────────────────────────────────────────
if SHOW["paper"]:
    with tab_paper:
        if _PAPER_TAB_OK:
            _render_paper_tab(BASE, prices_m, eodhd_key.strip() if eodhd_key else "")
        else:
            st.error(
                "paper_trader.py not found in the same directory. "
                "Place it alongside hf_dual_momentum_pro_v8.py and restart."
            )


# ── Strategies (plugin registry + saved strategies + stage promotion) ─────────
if SHOW["strategies"]:
    with tab_strategies:
        st.subheader("🧬 Strategies")
        st.caption(
            "Strategy = (plugin code, Params snapshot, stage). Plugins live in "
            "`strategies/`; saved strategies in DuckDB. Stage gates use: "
            "`research` (free iteration) → `paper` (paper trading allowed) → "
            "`live` (live broker allowed) → `archived` (read-only)."
        )

        st_left, st_components, st_builder, st_rule, st_sweep, st_right = st.tabs([
            "📦 Plugins", "🧩 Components", "🛠️ Strategy Builder",
            "✍️ Rule Builder (No-Code)", "🔬 Recipe Sweep", "💾 Saved Strategies",
        ])

        # ── Plugin registry view ────────────────────────────────────────────
        with st_left:
            if st.button("🔄 Rescan strategies/ folder"):
                strategy_loader.discover(reload=True)
                st.success(f"Rescanned. Found {len(strategy_loader.list_plugins())} plugin(s).")
            plugins = strategy_loader.list_plugins()
            if not plugins:
                st.warning(
                    "No plugins found in `strategies/`. Drop a Python file there with a "
                    "`META` dict and a `signal(prices_m, params, core)` function, then rescan."
                )
            else:
                for pl in plugins:
                    m = pl["meta"]
                    with st.expander(f"**{pl['name']}**  ·  {m.get('version', '?')}  ·  by {m.get('author', '?')}", expanded=False):
                        st.markdown(m.get("description", "_no description_"))
                        st.caption(f"📂 `{pl['path']}`")
                        if "uses_params" in m:
                            st.caption("**Reads Params fields:**")
                            st.code(", ".join(m["uses_params"]), language="text")
            st.divider()
            st.markdown("### ➕ Add a new plugin")
            st.markdown(
                """
                1. Create a new file in `strategies/your_strategy.py`
                2. Add a `META` dict and a `signal(prices_m, params, core)` function
                3. Click **Rescan** above

                Minimal template:
                ```python
                META = {
                    "name": "your_strategy",
                    "version": "v1",
                    "description": "What this does in one line.",
                    "author": "you",
                    "uses_params": ["risky_tickers", "safe_tickers", "top_n"],
                }

                def signal(prices_m, params, core):
                    # core exposes _mom_score, _build_weights, _ta, _ema_bb_cross_mask, etc.
                    # Return a weights DataFrame aligned to prices_m.
                    ...
                ```
                """
            )

        # ── Component registry view ──────────────────────────────────────────
        with st_components:
            if st.button("🔄 Rescan components/ folder", key="rescan_components"):
                component_loader.discover(reload=True)
                try:
                    _cconn = duckdb.connect(DB_PATH)
                    _init_db(_cconn)
                    n_synced = sync_components_to_db(_cconn)
                    _cconn.close()
                    st.success(f"Rescanned. Synced {n_synced} components to DB.")
                except Exception as _e:
                    st.warning(f"Rescanned in memory; DB sync failed: {_e}")
            all_comp = component_loader.list_all()
            kind_emoji = {"entry": "🟢", "exit": "🔴", "pyramid": "📈", "stop": "🛑", "reentry": "🔄"}
            for kind, items in all_comp.items():
                st.markdown(f"### {kind_emoji.get(kind, '·')} {kind.upper()}  ·  {len(items)} available")
                if not items:
                    st.caption(f"_No components in `components/{kind}/` yet._")
                    continue
                for c in items:
                    m = c["meta"]
                    with st.expander(f"**{c['name']}**  ·  {m.get('version', '?')}", expanded=False):
                        st.markdown(m.get("description", "_no description_"))
                        st.caption(f"📂 `{c['path']}`  ·  author: {m.get('author', '?')}")
                        if m.get("uses_params"):
                            st.code(", ".join(m["uses_params"]), language="text")

        # ── Strategy Builder ─────────────────────────────────────────────────
        with st_builder:
            st.markdown("### 🛠️ Compose a strategy from components")
            st.caption(
                "Pick one component of each kind. The composed strategy will run "
                "Entry → Exit → Pyramid → (host applies Stop) at every bar. "
                "Save it like any other strategy — it gets `type='composed'` in the DB "
                "and can be paper-traded, swept, goal-seeked just like monolithic plugins."
            )
            all_comp_b = component_loader.list_all()
            defaults = component_loader.default_recipe()

            def _pick(kind: str, label: str, help_text: str = "") -> str:
                names = [c["name"] for c in all_comp_b.get(kind, [])]
                if not names:
                    st.warning(f"No `{kind}` components found — using fallback default.")
                    # Fall back to whatever default_recipe resolved; empty string is
                    # never propagated into a recipe (would crash the composer).
                    return defaults.get(kind, "")
                idx = names.index(defaults.get(kind, names[0])) if defaults.get(kind, names[0]) in names else 0
                return st.selectbox(label, names, index=idx, key=f"build_{kind}", help=help_text)

            bcol1, bcol2 = st.columns(2)
            with bcol1:
                entry_pick   = _pick("entry",   "🟢 Entry",   "When to BUY a ticker.")
                exit_pick    = _pick("exit",    "🔴 Exit",    "When to SELL a held ticker (non-stop).")
                pyramid_pick = _pick("pyramid", "📈 Pyramid", "When to ADD to a winning position.")
            with bcol2:
                stop_pick    = _pick("stop",    "🛑 Stop",     "Loss-limiting rule.")
                reentry_pick = _pick("reentry", "🔄 Re-entry", "How soon to re-enter after a stop.")

            recipe = {
                "entry":   entry_pick,   "exit":    exit_pick,
                "pyramid": pyramid_pick, "stop":    stop_pick,
                "reentry": reentry_pick,
            }
            st.markdown("**Recipe preview:**")
            st.json(recipe)

            st.divider()
            st.markdown("### 💾 Save composed strategy")
            sc1, sc2, sc3 = st.columns([2, 2, 1])
            with sc1:
                _csname = st.text_input("Strategy name", value="composed_strat", key="csname")
            with sc2:
                _csnotes = st.text_input("Notes (optional)", value="", key="csnotes")
                _cstags  = st.text_input("Tags (CSV)", value="", key="cstags",
                                         help="E.g. `breakout,trend,intraday` for filtering.")
            with sc3:
                st.write(""); st.write("")
                if st.button("Save", key="save_composed", use_container_width=True):
                    if not _csname.strip():
                        st.error("Name required.")
                    elif any(not v for v in recipe.values()):
                        _missing = [k for k, v in recipe.items() if not v]
                        st.error(f"Recipe incomplete: no component selected for {_missing}. "
                                 f"Add a component file under `components/{_missing[0]}/` then rescan.")
                    else:
                        try:
                            import json as _json_b
                            _bconn = duckdb.connect(DB_PATH)
                            _init_db(_bconn)
                            # Build a Params object copying current sidebar BASE, but with
                            # plugin_name='composed' and the recipe embedded.
                            from dataclasses import replace as _dc_replace_b
                            p_composed = _dc_replace_b(
                                BASE,
                                plugin_name="composed",
                                recipe_json=_json_b.dumps(recipe),
                            )
                            sid = save_strategy(
                                _bconn, _csname.strip(), p_composed,
                                notes=_csnotes.strip(), tags=_cstags.strip(),
                            )
                            _bconn.close()
                            _yaml_path = _cm.save_config(
                                config_id=f"{_csname.strip()}_v{sid[:6]}",
                                plugin_name="composed",
                                params_dict=asdict(p_composed),
                                notes=_csnotes.strip(),
                                tags=[t.strip() for t in _cstags.split(",") if t.strip()],
                            )
                            st.success(
                                f"✅ Saved `{_csname}` (DB id `{sid}`)  \n"
                                f"📄 YAML config: `{_yaml_path}`"
                            )
                        except Exception as _e:
                            st.error(f"Save failed: {_e}")

        # ── ✍️ Rule Builder (no-code) ────────────────────────────────────────
        with st_rule:
            st.markdown("### ✍️ Build a strategy from indicators — no code required")
            st.caption(
                "Pick indicators on the **left** and **right** of a comparison; combine "
                "multiple conditions with AND / OR. Save it as a named strategy — it "
                "then flows through Backtest, Sweep, Goal Seek, Monte Carlo, Paper Trading "
                "and (eventually) Live Trading like any other strategy."
            )

            # Initialise rule state in session
            if "rule_entry" not in st.session_state:
                st.session_state["rule_entry"] = {"logic": "and", "conditions": []}
            if "rule_exit" not in st.session_state:
                st.session_state["rule_exit"]  = {"logic": "or",  "conditions": []}

            IND_LABELS = {k: f"{v['label']}  ·  {k}" for k, v in _indicators.CATALOG.items()}
            IND_KEYS = list(_indicators.CATALOG.keys())

            def _render_indicator_picker(side_key: str, role: str, idx: int):
                """Render Indicator dropdown + timeframe + its param inputs.
                Returns (indicator_id, params_dict). params_dict includes 'timeframe'."""
                colA, colTF, colB = st.columns([3, 1, 4])
                with colA:
                    chosen = st.selectbox(
                        f"{role} indicator",
                        IND_KEYS,
                        format_func=lambda k: IND_LABELS[k],
                        key=f"{side_key}_{idx}_{role}_ind",
                    )
                params_out = {}
                spec = _indicators.CATALOG[chosen]
                with colTF:
                    _tf_codes = list(_indicators.TIMEFRAMES.keys())
                    _tf_labels = {k: f"{k} ({_indicators.TIMEFRAMES[k][0]})" for k in _tf_codes}
                    chosen_tf = st.selectbox(
                        "Timeframe",
                        _tf_codes,
                        format_func=lambda k: _tf_labels[k],
                        index=0,
                        key=f"{side_key}_{idx}_{role}_tf",
                        help=("Compute this indicator on the chosen timeframe. "
                              "E.g. EMA(3) on Weekly = 3-week EMA. "
                              "Result is shifted 1 bar (no look-ahead) and forward-filled "
                              "to backtest frequency for comparison."),
                    )
                    params_out["timeframe"] = chosen_tf
                with colB:
                    if not spec["params"]:
                        st.caption(f"_{spec['desc']}_")
                    cols_p = st.columns(max(1, len(spec["params"])))
                    for j, (pname, plabel, pdef, pmin, pmax, pstep, ptype) in enumerate(spec["params"]):
                        with cols_p[j]:
                            if ptype == "int":
                                params_out[pname] = st.number_input(
                                    plabel, min_value=int(pmin), max_value=int(pmax),
                                    value=int(pdef), step=int(pstep),
                                    key=f"{side_key}_{idx}_{role}_p_{pname}",
                                )
                            else:
                                params_out[pname] = st.number_input(
                                    plabel, min_value=float(pmin), max_value=float(pmax),
                                    value=float(pdef), step=float(pstep),
                                    key=f"{side_key}_{idx}_{role}_p_{pname}",
                                )
                return chosen, params_out

            def _render_side(side_label: str, side_key: str, default_logic: str):
                st.markdown(f"#### {side_label}")
                state_key = f"rule_{side_key}"
                state = st.session_state[state_key]
                state["logic"] = st.radio(
                    "Combine conditions with",
                    ["and", "or"],
                    index=["and", "or"].index(state.get("logic", default_logic)),
                    horizontal=True,
                    key=f"{side_key}_logic",
                    help="AND = every condition must be true. OR = any one true.",
                )

                # Render each condition
                for i, c in enumerate(list(state["conditions"])):
                    with st.container(border=True):
                        cc1, cc2, cc3, cc4 = st.columns([5, 1, 5, 1])
                        with cc1:
                            st.caption("**LEFT**")
                            L_id, L_p = _render_indicator_picker(side_key, "left", i)
                        with cc2:
                            st.caption("**OP**")
                            op_id = st.selectbox(
                                " ", _indicators.OPS,
                                format_func=lambda k: _indicators.OP_LABELS[k],
                                index=_indicators.OPS.index(c.get("op", "greater_than"))
                                      if c.get("op") in _indicators.OPS else 0,
                                key=f"{side_key}_{i}_op",
                            )
                        with cc3:
                            st.caption("**RIGHT**")
                            R_id, R_p = _render_indicator_picker(side_key, "right", i)
                        with cc4:
                            st.caption(" ")
                            if st.button("🗑️", key=f"{side_key}_{i}_del", use_container_width=True):
                                state["conditions"].pop(i)
                                st.rerun()
                        state["conditions"][i] = {
                            "left":  {"indicator": L_id, "params": L_p},
                            "op":    op_id,
                            "right": {"indicator": R_id, "params": R_p},
                        }

                # Add condition
                if st.button(f"➕ Add {side_label} condition", key=f"{side_key}_add"):
                    state["conditions"].append({
                        "left":  {"indicator": "ema",      "params": {"length": 20}},
                        "op":    "greater_than",
                        "right": {"indicator": "sma",      "params": {"length": 50}},
                    })
                    st.rerun()

                if not state["conditions"]:
                    st.info(f"No {side_label.lower()} conditions yet. Add at least one to use this side.")

            _render_side("🟢 Entry conditions", "entry", "and")
            st.divider()
            _render_side("🔴 Exit conditions",  "exit",  "or")

            # Live preview of rule JSON
            rule_obj = {
                "entry": st.session_state["rule_entry"],
                "exit":  st.session_state["rule_exit"],
            }
            with st.expander("🔍 Preview rule JSON", expanded=False):
                st.json(rule_obj)

            st.divider()
            st.markdown("### 💾 Save this rule as a Strategy")
            rsc1, rsc2, rsc3 = st.columns([2, 2, 1])
            with rsc1:
                _rname = st.text_input("Strategy name", value="my_rule_strategy", key="rule_name")
            with rsc2:
                _rnotes = st.text_input("Notes", value="", key="rule_notes")
                _rtags  = st.text_input("Tags (CSV)", value="rule_dsl", key="rule_tags")
            with rsc3:
                st.write(""); st.write("")
                save_rule = st.button("Save Strategy", key="save_rule_btn",
                                      use_container_width=True, type="primary")

            if save_rule:
                if not _rname.strip():
                    st.error("Name required.")
                elif not st.session_state["rule_entry"]["conditions"]:
                    st.error("Need at least one entry condition.")
                else:
                    try:
                        import json as _json_r
                        from dataclasses import replace as _dc_replace_r
                        _rconn = duckdb.connect(DB_PATH)
                        _init_db(_rconn)
                        p_rule = _dc_replace_r(
                            BASE,
                            plugin_name="rule_dsl",
                            rule_json=_json_r.dumps(rule_obj),
                        )
                        rsid = save_strategy(
                            _rconn, _rname.strip(), p_rule,
                            notes=_rnotes.strip(), tags=_rtags.strip(),
                        )
                        _rconn.close()
                        _yaml_path = _cm.save_config(
                            config_id=f"{_rname.strip()}_v{rsid[:6]}",
                            plugin_name="rule_dsl",
                            params_dict=asdict(p_rule),
                            notes=_rnotes.strip(),
                            tags=[t.strip() for t in _rtags.split(",") if t.strip()],
                        )
                        st.success(
                            f"✅ Saved `{_rname}` as strategy `{rsid}`. "
                            f"Now visible in **Saved Strategies** and the Paper Trading picker. "
                            f"Switch the sidebar **🧬 Strategy Plugin** to `rule_dsl` "
                            f"and run the Backtest tab to see results."
                        )
                    except Exception as _e:
                        st.error(f"Save failed: {_e}")

            with st.expander("📚 Example rules", expanded=False):
                st.markdown(
                    """
**Trend-following:** Buy when `EMA(20) > SMA(50)`; sell when `EMA(20) < SMA(50)`.

**RSI mean-reversion:** Buy when `RSI(14) < Constant(30)`; sell when `RSI(14) > Constant(70)`.

**MACD crossover:** Buy when `MACD Line crosses ↑ MACD Signal`; sell when `MACD Line crosses ↓ MACD Signal`.

**Bollinger breakout (your 3-week EMA + 50,1 BB rule):** Buy when `EMA(length=3) > Bollinger Upper(length=50, std=1.0)`; sell when `EMA(length=3) < Bollinger Lower(length=50, std=1.0)`.

**Combined entry:** AND-combine `RSI(14) > Constant(50)` with `EMA(20) > SMA(50)` for trend + momentum confirmation.
                """
            )

    # ── Recipe Sweep — optimum across component combos ───────────────────
        with st_sweep:
            st.markdown("### 🔬 Recipe Sweep")
            st.caption(
                "Pick one slot to **vary** and the alternatives to try. The other "
                "slots are held at the values you select. The platform runs one "
                "backtest per recipe and shows a metrics table — use it to find "
                "the best component for a given slot."
            )
            if prices_m is None or prices_m.empty:
                st.info("Load data first (in the main sidebar).")
            else:
                all_comp_s = component_loader.list_all()
                defaults_s = component_loader.default_recipe()
                sweep_kind = st.selectbox(
                    "Slot to vary",
                    ["entry", "exit", "pyramid", "stop", "reentry"],
                    key="sweep_kind",
                )
                choices = [c["name"] for c in all_comp_s.get(sweep_kind, [])]
                if len(choices) < 2:
                    st.warning(f"Need ≥2 `{sweep_kind}` components to sweep. "
                               f"Currently have: {choices}")
                else:
                    picked = st.multiselect(
                        f"Try these {sweep_kind} components",
                        choices,
                        default=choices[: min(3, len(choices))],
                        key="sweep_picked",
                    )
                    fixed = {}
                    cols_f = st.columns(4)
                    kinds_fixed = [k for k in ("entry", "exit", "pyramid", "stop", "reentry") if k != sweep_kind]
                    for i, k in enumerate(kinds_fixed):
                        names_k = [c["name"] for c in all_comp_s.get(k, [])]
                        if not names_k:
                            continue
                        with cols_f[i % 4]:
                            idx = names_k.index(defaults_s.get(k, names_k[0])) if defaults_s.get(k, names_k[0]) in names_k else 0
                            fixed[k] = st.selectbox(k, names_k, index=idx, key=f"sweep_fix_{k}")

                    if st.button("▶️ Run Recipe Sweep", key="run_sweep_recipe", type="primary"):
                        if not picked:
                            st.error("Select at least one variant.")
                        else:
                            import json as _json_sw
                            from dataclasses import replace as _dc_replace_sw
                            rows = []
                            prog = st.progress(0.0)
                            for i, variant in enumerate(picked):
                                recipe_v = dict(fixed)
                                recipe_v[sweep_kind] = variant
                                p_var = _dc_replace_sw(
                                    BASE,
                                    plugin_name="composed",
                                    recipe_json=_json_sw.dumps(recipe_v),
                                )
                                try:
                                    r = run_scenario(p_var, prices_m)
                                    m = r.get("metrics", {})
                                    rows.append({
                                        "variant":    variant,
                                        "recipe":     " | ".join(f"{k}={v}" for k, v in recipe_v.items()),
                                        "CAGR":       float(m.get("CAGR", 0)),
                                        "Sharpe":     float(m.get("Sharpe", 0)),
                                        "MaxDD":      float(m.get("MaxDD", 0)),
                                        "Calmar":     float(m.get("Calmar", 0)) if "Calmar" in m else float(m.get("CAGR", 0)) / abs(float(m.get("MaxDD", 1)) or 1),
                                        "Vol":        float(m.get("AnnVol", 0)),
                                    })
                                except Exception as _e:
                                    rows.append({"variant": variant, "recipe": "ERROR",
                                                 "CAGR": 0, "Sharpe": 0, "MaxDD": 0, "Calmar": 0, "Vol": 0})
                                prog.progress((i + 1) / len(picked))
                            df_sw = pd.DataFrame(rows).sort_values("Sharpe", ascending=False)
                            st.success(f"Done. {len(df_sw)} recipes evaluated.")
                            st.dataframe(
                                df_sw.style.format({
                                    "CAGR": "{:.2%}", "Sharpe": "{:.2f}", "MaxDD": "{:.2%}",
                                    "Calmar": "{:.2f}", "Vol": "{:.2%}",
                                }).background_gradient(cmap="RdYlGn", subset=["Sharpe", "CAGR", "Calmar"])
                                  .background_gradient(cmap="RdYlGn_r", subset=["MaxDD", "Vol"]),
                                use_container_width=True,
                            )
                            st.caption(
                                f"🏆 Best `{sweep_kind}` by Sharpe: **{df_sw.iloc[0]['variant']}** "
                                f"(Sharpe {df_sw.iloc[0]['Sharpe']:.2f})"
                            )

        # ── Saved strategy registry view ────────────────────────────────────
        with st_right:
            try:
                _sconn_view = duckdb.connect(DB_PATH)
                _init_db(_sconn_view)
                saved = list_strategies(_sconn_view)
            except Exception as _e:
                st.error(f"DB error: {_e}")
                saved = pd.DataFrame()

            if saved.empty:
                st.info(
                    "No saved strategies yet. Run a backtest, scroll to "
                    "**💾 Promote this configuration to a Strategy**, give it a name."
                )
            else:
                # Stage filter
                stage_filter = st.multiselect(
                    "Filter by stage",
                    ["research", "paper", "live", "archived"],
                    default=["research", "paper", "live"],
                )
                sf = saved[saved["stage"].isin(stage_filter)] if stage_filter else saved

                for _, row in sf.iterrows():
                    stage_emoji = {"research": "🟡", "paper": "🟢", "live": "🔴", "archived": "⚫"}.get(row["stage"], "⚪")
                    with st.expander(
                        f"{stage_emoji} **{row['name']}** v{int(row['version'])}  ·  "
                        f"`{row['plugin_name']}`  ·  {row['stage']}  ·  "
                        f"{str(row['config_hash'])[:8]}",
                        expanded=False,
                    ):
                        c1, c2 = st.columns([3, 2])
                        with c1:
                            st.caption(f"📝 {row['notes'] or '_no notes_'}")
                            st.caption(f"🆔 `{row['strategy_id']}`")
                            st.caption(f"📅 {row['created_ts']}")
                            if row.get("source_run_id"):
                                st.caption(f"🔗 from run `{row['source_run_id']}`")
                        with c2:
                            # Stage promotion buttons
                            new_stage = st.selectbox(
                                "Promote to",
                                ["research", "paper", "live", "archived"],
                                index=["research", "paper", "live", "archived"].index(row["stage"]),
                                key=f"stage_{row['strategy_id']}",
                            )
                            if st.button("Apply", key=f"promo_{row['strategy_id']}", use_container_width=True):
                                if promote_strategy(_sconn_view, row["strategy_id"], new_stage):
                                    st.success(f"Moved to **{new_stage}** — refresh to see.")
                                else:
                                    st.error("Promotion failed.")

            try:
                _sconn_view.close()
            except Exception:
                pass


# ── Live Trading module (stub) ────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
# 📦 Data Warehouse module
# ══════════════════════════════════════════════════════════════════════════════
import data_warehouse as _dw

if SHOW["dw"]:
    with tab_dw:
        st.subheader("📦 Data Warehouse")
        st.caption(
            "Single source of truth for all market data, fundamentals, and saved "
            "universes. Backtests, paper trader, and live trader all read from here. "
            "Refresh, audit, and export from this one place."
        )

        # ── 🕒 Daily auto-refresh status & install ───────────────────────
        with st.expander("🕒 Daily Auto-Refresh (runs at close every day)", expanded=False):
            import subprocess as _sp
            from pathlib import Path as _Path

            _plist = _Path.home() / "Library/LaunchAgents/com.archit.trading.daily_refresh.plist"
            _installed = _plist.exists()
            if _installed:
                st.success(f"✅ Installed — plist at `{_plist}`")
                _r = _sp.run(["launchctl", "list", "com.archit.trading.daily_refresh"],
                              capture_output=True, text=True)
                if _r.returncode == 0:
                    st.code(_r.stdout, language="text")
                else:
                    st.warning("⚠️ Plist present but not loaded — re-install below.")
            else:
                st.info("Not installed yet. Configure below and click Install.")

            _ar1, _ar2, _ar3 = st.columns(3)
            with _ar1:
                _ar_hour = st.number_input("Hour (0-23 local)", 0, 23, 18, key="ar_hour")
            with _ar2:
                _ar_min  = st.number_input("Minute (0-59)", 0, 59, 30, key="ar_min")
            with _ar3:
                _ar_exch = st.text_input("Exchanges (CSV)", "US", key="ar_exch")
            _ar_univs = st.text_input(
                "Saved universe codes to refresh fully (CSV, optional)",
                "", key="ar_univs",
                help="e.g. `SP500,RUSSELL3000` — these get per-ticker incremental fetch "
                     "+ history snapshot in addition to bulk-EOD.",
            )
            _ar_fund = st.checkbox(
                "Also refresh fundamentals + snapshot history daily", True, key="ar_fund",
            )

            _ari1, _ari2 = st.columns(2)
            with _ari1:
                if st.button("📅 Install / Update schedule", type="primary", key="ar_install"):
                    _here = _Path(__file__).resolve().parent
                    _args = [
                        _sys.executable,
                        str(_here / "install_daily_refresh.py"),
                        "install",
                        "--hour", str(_ar_hour), "--minute", str(_ar_min),
                        "--exchanges", _ar_exch,
                    ]
                    if _ar_univs.strip():
                        _args += ["--universes", _ar_univs.strip()]
                    if _ar_fund:
                        _args += ["--with-fundamentals"]
                    _ir = _sp.run(_args, capture_output=True, text=True)
                    if _ir.returncode == 0:
                        st.success(f"✅ Scheduled at {_ar_hour:02d}:{_ar_min:02d} daily")
                        st.code(_ir.stdout, language="text")
                        st.caption("Logs: `/tmp/hf_refresh.log` (script) · `/tmp/hf_refresh.out.log` · `/tmp/hf_refresh.err.log`")
                    else:
                        st.error(_ir.stderr or "install failed")
            with _ari2:
                if _installed and st.button("🗑️ Uninstall schedule", key="ar_uninstall"):
                    _here = _Path(__file__).resolve().parent
                    _ur = _sp.run(
                        [_sys.executable, str(_here / "install_daily_refresh.py"), "uninstall"],
                        capture_output=True, text=True,
                    )
                    if _ur.returncode == 0:
                        st.success("Uninstalled.")
                        st.rerun()
                    else:
                        st.error(_ur.stderr or "uninstall failed")

            st.caption(
                "Daily refresh runs `daily_refresh.py` headlessly via macOS launchd. "
                "It calls bulk-EOD per exchange (one API call each), incrementally refreshes "
                "any saved universe members, and snapshots fundamentals to history. "
                "Equivalent CLI: `python daily_refresh.py --exchanges US --universes SP500`."
            )

        # ── Top: warehouse stats + fundamentals coverage breakdown ────────
        try:
            _stats = _dw.warehouse_stats(DB_PATH)
            _cov   = _dw.fundamentals_coverage(DB_PATH)
            _m1, _m2, _m3, _m4, _m5 = st.columns(5)
            _m1.metric("Tickers", f"{_stats['n_tickers']:,}")
            _m2.metric("Price bars", f"{_stats['n_rows']:,}")
            _m3.metric(
                "Fundamentals",
                f"{_stats['n_fundamentals']:,}",
                f"{_cov['coverage']*100:.1f}% of tickers covered",
            )
            _m4.metric("Universes", _stats["n_universes"])
            _m5.metric("DB size", f"{_stats['size_mb']} MB")
            if _stats["oldest"]:
                st.caption(f"📅 Data spans **{_stats['oldest']} → {_stats['newest']}**")
            # Source breakdown caption
            if not _cov["by_source"].empty:
                _src_pairs = " · ".join(
                    f"**{r['src']}** {int(r['n']):,}"
                    for _, r in _cov["by_source"].iterrows()
                )
                st.caption(f"🧬 Fundamentals by source: {_src_pairs}")
            # Re-verify EODHD button — clears the persisted 403 flag
            import eodhd_client as _ec_top
            try:
                _conn_chk = duckdb.connect(DB_PATH)
                try:
                    _blocked_row = _conn_chk.execute(
                        "SELECT value FROM user_settings WHERE key='eodhd_blocked_fundamentals'"
                    ).fetchone()
                finally:
                    _conn_chk.close()
                if _blocked_row and str(_blocked_row[0]).lower() == "true":
                    _c1, _c2 = st.columns([3, 1])
                    with _c1:
                        st.warning(
                            "⚠️ EODHD fundamentals endpoint marked **blocked** (403) — "
                            "every fundamentals request goes straight to yfinance. "
                            "Saves ~3K wasted EODHD calls/day."
                        )
                    with _c2:
                        if st.button("🔄 Re-verify EODHD", key="reverify_eodhd"):
                            _ec_top.clear_blocked_flags(DB_PATH)
                            st.success("Cleared — next fundamentals call will retry EODHD.")
                            st.rerun()
            except Exception:
                pass
        except Exception as _de:
            st.error(f"Warehouse stats failed: {_de}")

        # ── 🇮🇳 NSE access check (runs in <1s, helps verify provisioning) ─
        with st.expander("🇮🇳 NSE / India access check", expanded=False):
            st.caption(
                "Per EODHD docs the official suffix is **`.NSE`** (e.g. `RELIANCE.NSE`). "
                "`XNSE` is the ISO 10383 MIC code — used in metadata only, NOT in API paths. "
                "If your support reply said `XNSE`, they may have given you the MIC instead "
                "of the API path. This check tests BOTH so you can see exactly what's gated."
            )
            if st.button("🔍 Check NSE access now", key="nse_check"):
                if not eodhd_key:
                    st.error("EODHD key required.")
                else:
                    import requests as _req
                    _checks = [
                        # Canonical .NSE (per official EODHD docs)
                        ("✅ canonical: eod/RELIANCE.NSE",      "eod/RELIANCE.NSE",         {"from": "2026-06-01"}),
                        ("✅ canonical: bulk-eod/NSE",          "eod-bulk-last-day/NSE",    {}),
                        ("✅ canonical: symbols/NSE",           "exchange-symbol-list/NSE", {}),
                        # Support's XNSE (MIC code — likely wrong path)
                        ("ℹ️ MIC variant: eod/RELIANCE.XNSE",   "eod/RELIANCE.XNSE",         {"from": "2026-06-01"}),
                        ("ℹ️ MIC variant: bulk-eod/XNSE",        "eod-bulk-last-day/XNSE",    {}),
                    ]
                    _any_ok = False
                    for name, path, extra in _checks:
                        params = {"api_token": eodhd_key.strip(), "fmt": "json", **extra}
                        try:
                            _r = _req.get(f"https://eodhd.com/api/{path}", params=params, timeout=10)
                            if _r.status_code == 200:
                                _data = _r.json()
                                _n = len(_data) if isinstance(_data, list) else 1
                                st.success(f"✅ {name}: HTTP 200, {_n:,} items")
                                _any_ok = True
                            else:
                                st.error(f"❌ {name}: HTTP {_r.status_code} — {_r.text[:80]}")
                        except Exception as _ee:
                            st.error(f"❌ {name}: {_ee}")
                    if _any_ok:
                        st.balloons()
                        st.success(
                            "🎉 NSE is live! Switch the Universe Builder to load "
                            "Nifty 50 / Top 1000 India and click **🌊 Fetch ALL endpoints**."
                        )
                    else:
                        st.warning(
                            "Both `.NSE` and `.XNSE` paths return 404. **NSE is not activated on your account yet.**\n\n"
                            "Reply to EODHD support with this exact text:\n\n"
                            "> *I tested both `https://eodhd.com/api/eod/RELIANCE.NSE` and "
                            "`https://eodhd.com/api/eod/RELIANCE.XNSE` — both return HTTP 404 'Ticker Not Found'. "
                            "Per your documentation (https://eodhd.com/exchange/NSE), the NSE suffix is `.NSE`. "
                            "Please confirm: which API key on my account has India provisioning, and is `.NSE` "
                            "or another path the correct endpoint?*\n\n"
                            "Meanwhile, NSE tickers continue to work via the yfinance fallback (verified)."
                        )

        # ── EODHD plan / usage right now ─────────────────────────────────
        if eodhd_key:
            try:
                import requests as _req
                _pr = _req.get(
                    "https://eodhd.com/api/user",
                    params={"api_token": eodhd_key.strip(), "fmt": "json"},
                    timeout=8,
                )
                if _pr.status_code == 200:
                    _pj = _pr.json()
                    _used  = _pj.get("apiRequests", 0)
                    _limit = _pj.get("dailyRateLimit", 100000)
                    _pct   = 100 * _used / max(_limit, 1)
                    _u1, _u2, _u3, _u4 = st.columns(4)
                    _u1.metric("📡 API calls today", f"{_used:,}",
                                f"of {_limit:,} ({_pct:.1f}%)")
                    _u2.metric("Plan", _pj.get("subscriptionType", "?"))
                    _u3.metric("Mode", _pj.get("subscriptionMode", "?"))
                    _u4.metric("Remaining", f"{_limit - _used:,}")
                    if _pct > 80:
                        st.warning(f"⚠️ You've used {_pct:.0f}% of today's API quota.")
                else:
                    st.caption(f"⚠️ EODHD /user endpoint returned HTTP {_pr.status_code}")
            except Exception:
                pass

        st.divider()

        _dw_tabs = st.tabs([
            "🗂️ Catalog", "📥 Fetch", "🌊 Extended Data", "🩺 Data Quality",
            "🗄️ Universes", "📤 Export", "🎯 Screener",
        ])

        # ── Catalog: what's in the DB ─────────────────────────────────────
        with _dw_tabs[0]:
            st.markdown("### 🗂️ Catalog")
            st.caption("Every ticker in the warehouse with its date range, "
                       "coverage, last refresh, and fundamentals metadata.")
            try:
                _cat = _dw.catalog(DB_PATH)
                if _cat.empty:
                    st.info("Warehouse is empty. Use **📥 Fetch** to populate.")
                else:
                    _ccol1, _ccol2, _ccol3 = st.columns(3)
                    with _ccol1:
                        _sec_filter = st.multiselect(
                            "Filter by sector",
                            sorted([s for s in _cat["sector"].dropna().unique()]),
                            key="dw_sec_filter",
                        )
                    with _ccol2:
                        _stale_filter = st.slider(
                            "Max days stale", 0, 365, 365, key="dw_stale_filter",
                        )
                    with _ccol3:
                        _search = st.text_input(
                            "Search ticker", "", key="dw_search",
                            placeholder="e.g. SPY",
                        )
                    _f = _cat.copy()
                    if _sec_filter:
                        _f = _f[_f["sector"].isin(_sec_filter)]
                    if _stale_filter < 365:
                        _f = _f[_f["days_stale"] <= _stale_filter]
                    if _search:
                        _f = _f[_f["ticker"].str.contains(_search.upper(), na=False)]
                    _cols_to_show = [c for c in [
                        "ticker", "name", "source", "bar_shape",
                        "fundamentals_source", "type",
                        "sector", "industry", "country", "currency",
                        "market_cap", "pe_ratio", "eps", "revenue_ttm",
                        "operating_margin", "dividend_yield", "beta",
                        "first_date", "last_date", "n_bars",
                        "coverage_yrs", "days_stale",
                        "first_listed", "delisted_date", "is_delisted",
                    ] if c in _f.columns]
                    st.dataframe(
                        _f[_cols_to_show],
                        use_container_width=True,
                        height=500,
                        column_config={
                            "source":         st.column_config.TextColumn("Source", help="eodhd = canonical, yfinance = fallback, legacy = pre-source-tracking"),
                            "market_cap":     st.column_config.NumberColumn("Mkt Cap", format="$%.0f"),
                            "pe_ratio":       st.column_config.NumberColumn("P/E", format="%.1f"),
                            "dividend_yield": st.column_config.NumberColumn("Div Yld", format="%.2%%"),
                            "beta":           st.column_config.NumberColumn("Beta", format="%.2f"),
                        },
                    )
                    # Source breakdown
                    if "source" in _f.columns:
                        _src_counts = _f["source"].value_counts()
                        st.caption(
                            f"Showing **{len(_f)}** of {len(_cat)} tickers · "
                            f"Sources: " + " · ".join(f"{src}={n}" for src, n in _src_counts.items())
                        )
                    else:
                        st.caption(f"Showing **{len(_f)}** of {len(_cat)} tickers")
            except Exception as _ce:
                st.error(f"Catalog query failed: {_ce}")

        # ── Fetch: by ticker / by region / by date range ─────────────────
        with _dw_tabs[1]:
            st.markdown("### 📥 Fetch Data")
            if not eodhd_key:
                st.warning("EODHD API key not configured. Add it in 🌐 Data Source (Strategy Builder / Backtest module).")

            _fetch_mode = st.radio(
                "Fetch mode",
                [
                    "By ticker(s)",
                    "By region (index)",
                    "Re-fetch / extend date range",
                    "🌊 ALL endpoints (prices + fundamentals + dividends + splits + news + sentiment + real-time)",
                    "⚡ Bulk EOD (whole exchange in one call)",
                    "🔧 Repair fundamentals gaps (backfill missing rows)",
                    "📈 Backfill historical fundamentals (quarterly from yfinance, ~5 years)",
                ],
                horizontal=False,
                key="dw_fetch_mode",
            )

            if _fetch_mode == "By ticker(s)":
                _f_tickers = st.text_area(
                    "Tickers (comma-separated, e.g. `RELIANCE.NSE, TCS.NSE, INFY.NSE`)",
                    height=100, key="dw_fetch_tk",
                )
                _f_start = st.date_input("Start date", date(2010, 1, 1), key="dw_fetch_start")
                _f_force = st.checkbox("Force refresh (ignore cache)", False, key="dw_fetch_force")
                if st.button("📥 Fetch tickers", type="primary", key="dw_btn_fetch_tk"):
                    if not eodhd_key or not eodhd_key.strip():
                        st.error(
                            "EODHD key is empty. Paste it into the **🌐 Data Source** "
                            "expander in the sidebar (it persists across refreshes)."
                        )
                    else:
                        _tks = [t.strip().upper() for t in _f_tickers.split(",") if t.strip()]
                        if not _tks:
                            st.error("Provide at least one ticker.")
                        else:
                            _prog = st.progress(0.0, text="Starting…")
                            def _cb(i, n, tk):
                                _prog.progress(min(i / n, 1.0), text=f"[{i+1}/{n}] {tk}")
                            try:
                                _r = _dw.fetch_tickers(
                                    _tks, eodhd_key.strip(), DB_PATH, str(_f_start),
                                    progress_cb=_cb, force_refresh=_f_force,
                                )
                                _prog.empty()
                                if _r["fetched"] == 0 and _r["failed"] >= len(_tks):
                                    st.error(
                                        f"❌ All {_r['failed']} fetches failed. Likely causes:\n"
                                        f"- API key is invalid or expired (test it at "
                                        f"https://eodhd.com/cp/dashboard)\n"
                                        f"- Tickers are misspelled or use wrong suffix "
                                        f"(`.NSE` for India, `.US` for US, `.LSE` for UK, etc.)\n"
                                        f"- Your plan doesn't include the requested exchange"
                                    )
                                else:
                                    st.success(
                                        f"✅ Fetched {_r['fetched']}, "
                                        f"skipped (fresh) {_r['skipped_cached']}, "
                                        f"failed {_r['failed']}, "
                                        f"listing dates filled {_r['listing_dates_filled']}"
                                    )
                            except Exception as _fe:
                                _prog.empty()
                                st.error(f"Fetch failed: {_fe}")

            elif _fetch_mode == "By region (index)":
                _u_regions = st.selectbox("Region", ["All"] + _up.regions(), key="dw_u_region")
                _u_indices = _up.list_indices(None if _u_regions == "All" else _u_regions)
                _u_labels = {f"{m['label']} · {m['universe_code']}": m["universe_code"] for m in _u_indices}
                _u_pick = st.selectbox(
                    "Index / Universe",
                    list(_u_labels.keys()) or ["(none)"],
                    key="dw_u_pick",
                )
                _u_start = st.date_input("Start date", date(2010, 1, 1), key="dw_u_start")
                _u_with_prices = st.checkbox(
                    "Also fetch prices for every member", True, key="dw_u_prices",
                )
                _u_force = st.checkbox("Force refresh (ignore cache)", False, key="dw_u_force")
                if st.button("📥 Fetch index", type="primary", key="dw_btn_fetch_idx"):
                    if not eodhd_key:
                        st.error("EODHD key required.")
                    elif _u_pick in _u_labels:
                        _code = _u_labels[_u_pick]
                        _prog = st.progress(0.0, text=f"Loading {_u_pick}…")
                        def _cb(i, n, tk):
                            _prog.progress(min(i / n, 1.0), text=f"[{i+1}/{n}] {tk}")
                        try:
                            _r = _dw.fetch_universe(
                                _code, eodhd_key, DB_PATH, str(_u_start),
                                progress_cb=_cb, fetch_prices=_u_with_prices,
                                force_refresh=_u_force,
                            )
                            _prog.empty()
                            st.success(
                                f"✅ Loaded universe **{_code}** with {_r['n_members']} members"
                                + (f". Prefetch: fetched {_r['prices']['fetched']}, "
                                   f"skipped {_r['prices']['skipped_cached']}, "
                                   f"failed {_r['prices']['failed']}." if _r.get("prices") else ".")
                            )
                        except Exception as _fe:
                            _prog.empty()
                            st.error(f"Fetch failed: {_fe}")

            elif _fetch_mode.startswith("Re-fetch"):
                try:
                    _cat_for_pick = _dw.catalog(DB_PATH)
                except Exception:
                    _cat_for_pick = pd.DataFrame()
                if _cat_for_pick.empty:
                    st.info("No tickers in the warehouse yet — fetch some first.")
                else:
                    _rf_tickers = st.multiselect(
                        "Tickers to re-fetch",
                        _cat_for_pick["ticker"].tolist(),
                        key="dw_rf_tickers",
                    )
                    _rf_start = st.date_input("Start date", date(1995, 1, 1), key="dw_rf_start")
                    if st.button("🔄 Re-fetch selected", key="dw_btn_refetch"):
                        if not eodhd_key:
                            st.error("EODHD key required.")
                        elif not _rf_tickers:
                            st.error("Pick at least one ticker.")
                        else:
                            _prog = st.progress(0.0)
                            def _cb(i, n, tk):
                                _prog.progress(min(i / n, 1.0), text=f"[{i+1}/{n}] {tk}")
                            try:
                                _r = _dw.fetch_tickers(
                                    _rf_tickers, eodhd_key, DB_PATH, str(_rf_start),
                                    progress_cb=_cb, force_refresh=True,
                                )
                                _prog.empty()
                                st.success(
                                    f"✅ Re-fetched {_r['fetched']}, failed {_r['failed']}"
                                )
                            except Exception as _re:
                                _prog.empty()
                                st.error(f"Re-fetch failed: {_re}")

            elif _fetch_mode.startswith("🌊"):
                _all_tickers = st.text_area(
                    "Tickers to fully hydrate (one ticker per line or comma-separated)",
                    height=100, key="dw_all_tk",
                )
                _all_start = st.date_input("Start date (for prices)", date(2010, 1, 1),
                                           key="dw_all_start")
                _all_force = st.checkbox("Force refresh", False, key="dw_all_force")
                st.caption(
                    "Hits **all 7 working endpoints** per ticker: EOD prices · fundamentals "
                    "(EODHD→yfinance fallback) · dividends · splits · sentiment · news · "
                    "real-time quote. Cache-first throughout — already-cached endpoints skip API."
                )
                if st.button("🌊 Fetch ALL endpoints", type="primary", key="dw_btn_all"):
                    if not eodhd_key:
                        st.error("EODHD key required.")
                    else:
                        _tks = [t.strip().upper() for t in
                                _all_tickers.replace("\n", ",").split(",") if t.strip()]
                        if not _tks:
                            st.error("Provide at least one ticker.")
                        else:
                            import eodhd_client as _ec
                            client = _ec.CachedEODHD(api_key=eodhd_key.strip(), db_path=DB_PATH)
                            _prog = st.progress(0.0, text="Starting…")
                            def _cb(i, n, tk):
                                _prog.progress(min(i / n, 1.0), text=f"[{i}/{n}] {tk}")
                            try:
                                _r = client.prefetch_all_endpoints(
                                    _tks, start=str(_all_start),
                                    progress_cb=_cb, force_refresh=_all_force,
                                )
                                _prog.empty()
                                st.success(
                                    f"✅ Done. Prices: {_r['prices']['fetched']} fetched / "
                                    f"{_r['prices']['failed']} failed · "
                                    f"Fundamentals: {_r['fundamentals']} · "
                                    f"Dividends: {_r['dividends']} · "
                                    f"Splits: {_r['splits']} · "
                                    f"Sentiment days: {_r['sentiment']} · "
                                    f"News: {_r['news']} · "
                                    f"Real-time: {_r['realtime']}"
                                )
                            except Exception as _ae:
                                _prog.empty()
                                st.error(f"Fetch ALL failed: {_ae}")

            elif _fetch_mode.startswith("⚡"):
                _bulk_exchange = st.text_input(
                    "Exchange code (e.g. `US`, `LSE`, `XETRA`, `TO`)",
                    "US", key="dw_bulk_exch",
                )
                _bulk_refresh_meta = st.checkbox(
                    "Also refresh exchange list + symbols", True,
                    key="dw_bulk_meta",
                )
                st.caption(
                    "⚡ **One API call** returns last-day OHLCV for EVERY ticker on the exchange. "
                    "Massive speedup for daily refresh of broad universes."
                )
                if st.button("⚡ Run Bulk EOD", type="primary", key="dw_btn_bulk"):
                    if not eodhd_key:
                        st.error("EODHD key required.")
                    else:
                        import eodhd_client as _ec
                        client = _ec.CachedEODHD(api_key=eodhd_key.strip(), db_path=DB_PATH)
                        with st.spinner(f"Bulk-fetching {_bulk_exchange}…"):
                            try:
                                n_meta = 0
                                if _bulk_refresh_meta:
                                    client.refresh_exchanges()
                                    n_meta = client.refresh_exchange_symbols(_bulk_exchange)
                                n_bulk = client.bulk_eod_last_day(_bulk_exchange)
                                st.success(
                                    f"✅ Bulk EOD: **{n_bulk:,}** ticker-bars upserted · "
                                    f"Symbols catalogued: {n_meta}"
                                )
                            except Exception as _be:
                                st.error(f"Bulk EOD failed: {_be}")

            elif _fetch_mode.startswith("🔧"):
                st.caption(
                    "Backfills fundamentals for tickers in `price_cache` that are "
                    "missing or have NULL `market_cap` in `ticker_fundamentals`. "
                    "Goes EODHD → yfinance fallback per ticker. **yfinance rate-limits "
                    "after ~150 calls** — keep batches small."
                )
                _g_col1, _g_col2, _g_col3 = st.columns(3)
                with _g_col1:
                    _g_region = st.selectbox(
                        "Region scope",
                        ["All",
                         "India (.NSE + .BSE)",
                         "United States (.US)",
                         "United Kingdom (.LSE)",
                         "Germany (.XETRA/.F)",
                         "Japan (.TSE)",
                         "Hong Kong (.HK)",
                         "Canada (.TO/.V/.NEO)",
                         "Australia (.AU)"],
                        key="dw_g_region",
                    )
                with _g_col2:
                    _g_limit = st.slider(
                        "Max tickers per batch", 10, 2000, 200, step=10,
                        key="dw_g_limit",
                        help="yfinance throttles after ~150 unique calls/min. Stay small.",
                    )
                with _g_col3:
                    _g_strict = st.checkbox(
                        "Strict definition of gap (no sector AND no industry AND no mcap)",
                        value=False, key="dw_g_strict",
                        help="Default: a ticker is a gap if market_cap is NULL. "
                             "Strict: only if EVERYTHING is NULL.",
                    )

                _region_map = {
                    "All":                       None,
                    "India (.NSE + .BSE)":       "India",
                    "United States (.US)":       "United States",
                    "United Kingdom (.LSE)":     "United Kingdom",
                    "Germany (.XETRA/.F)":       "Germany",
                    "Japan (.TSE)":              "Japan",
                    "Hong Kong (.HK)":           "Hong Kong",
                    "Canada (.TO/.V/.NEO)":      "Canada",
                    "Australia (.AU)":           "Australia",
                }

                # Always preview the gap count before clicking the heavy button
                if st.button("🔍 Preview gaps", key="dw_g_preview"):
                    try:
                        _gaps = _dw.find_fundamentals_gaps(
                            DB_PATH,
                            region_filter=_region_map[_g_region],
                            limit=None,
                            only_missing_mcap=not _g_strict,
                        )
                        st.info(
                            f"📋 **{len(_gaps):,}** tickers have no fundamentals (or no market_cap) "
                            f"matching the filter. The repair will process the first **{_g_limit}** of them."
                        )
                        if _gaps[:20]:
                            st.caption("Sample (first 20): " + ", ".join(_gaps[:20]))
                    except Exception as _ge:
                        st.error(f"Preview failed: {_ge}")

                if st.button("🔧 Repair gaps now", type="primary", key="dw_g_run"):
                    if not eodhd_key:
                        st.error("EODHD key required (used for the first attempt; yfinance fallback handles the rest).")
                    else:
                        try:
                            _gaps_full = _dw.find_fundamentals_gaps(
                                DB_PATH,
                                region_filter=_region_map[_g_region],
                                limit=_g_limit,
                                only_missing_mcap=not _g_strict,
                            )
                        except Exception as _ge:
                            st.error(f"Gap search failed: {_ge}")
                            _gaps_full = []
                        if not _gaps_full:
                            st.success("✅ No gaps to repair under this filter — your fundamentals are already complete.")
                        else:
                            import eodhd_client as _ec
                            client = _ec.CachedEODHD(api_key=eodhd_key.strip(), db_path=DB_PATH)
                            _prog = st.progress(0.0, text=f"Starting repair of {len(_gaps_full)} tickers…")
                            _summary = {"filled": 0, "failed": 0, "yfinance": 0, "eodhd": 0}
                            for _i, _tk in enumerate(_gaps_full):
                                try:
                                    _f = client.get_fundamentals(_tk, force_refresh=True)
                                    if _f:
                                        _summary["filled"] += 1
                                        _src = _f.get("fundamentals_source") or "?"
                                        if _src == "yfinance":  _summary["yfinance"] += 1
                                        if _src == "eodhd":     _summary["eodhd"]    += 1
                                    else:
                                        _summary["failed"] += 1
                                except Exception:
                                    _summary["failed"] += 1
                                _prog.progress(min((_i+1) / len(_gaps_full), 1.0),
                                                text=f"[{_i+1}/{len(_gaps_full)}] {_tk}")
                            _prog.empty()
                            st.success(
                                f"✅ Repair complete. Filled **{_summary['filled']}** "
                                f"(yfinance: {_summary['yfinance']}, EODHD: {_summary['eodhd']}) · "
                                f"Failed: **{_summary['failed']}**"
                            )

            elif _fetch_mode.startswith("📈"):
                st.caption(
                    "Pulls **~5 years of quarterly financials per ticker** from yfinance and "
                    "computes time-series rows into `ticker_fundamentals_history`: market_cap, "
                    "eps_ttm, revenue_ttm, ebitda, operating_margin, etc. Per-row mcap is "
                    "reconstructed from shares × historical close. **Slow** (~10-20 sec/ticker) "
                    "because yfinance returns one financial-statement call per ticker."
                )
                _hb_col1, _hb_col2 = st.columns(2)
                with _hb_col1:
                    _hb_scope = st.selectbox(
                        "Scope",
                        ["📋 Active strategy universe",
                         "🌐 All tickers WITH fundamentals (current scalar row)",
                         "🇮🇳 India only (.NSE + .BSE)",
                         "🇺🇸 US only (.US)",
                         "🎯 Saved universe",
                         "✏️ Paste custom list"],
                        key="dw_hb_scope",
                    )
                with _hb_col2:
                    _hb_limit = st.slider(
                        "Max tickers (batch size)", 5, 1000, 100, step=5,
                        key="dw_hb_limit",
                        help="yfinance throttles after ~150 calls/min. Keep small.",
                    )

                # Resolve scope
                _hb_tks: list[str] = []
                if _hb_scope.startswith("📋"):
                    _hb_tks = list(all_tks)
                elif _hb_scope.startswith("🌐"):
                    try:
                        _c_hb = duckdb.connect(DB_PATH)
                        _hb_tks = [r[0] for r in _c_hb.execute(
                            "SELECT DISTINCT ticker FROM ticker_fundamentals "
                            "WHERE market_cap IS NOT NULL OR sector IS NOT NULL "
                            "ORDER BY ticker"
                        ).fetchall()]
                        _c_hb.close()
                    except Exception:
                        _hb_tks = []
                elif _hb_scope.startswith("🇮🇳"):
                    try:
                        _c_hb = duckdb.connect(DB_PATH)
                        _hb_tks = [r[0] for r in _c_hb.execute(
                            "SELECT DISTINCT ticker FROM price_cache "
                            "WHERE ticker LIKE '%.NSE' OR ticker LIKE '%.BSE' ORDER BY ticker"
                        ).fetchall()]
                        _c_hb.close()
                    except Exception:
                        _hb_tks = []
                elif _hb_scope.startswith("🇺🇸"):
                    try:
                        _c_hb = duckdb.connect(DB_PATH)
                        _hb_tks = [r[0] for r in _c_hb.execute(
                            "SELECT DISTINCT ticker FROM price_cache WHERE ticker LIKE '%.US' ORDER BY ticker"
                        ).fetchall()]
                        _c_hb.close()
                    except Exception:
                        _hb_tks = []
                elif _hb_scope.startswith("🎯"):
                    try:
                        _c_hb = duckdb.connect(DB_PATH)
                        _uids = [r[0] for r in _c_hb.execute(
                            "SELECT universe_id FROM universes ORDER BY fetched_ts DESC"
                        ).fetchall()]
                        _picked_uid = st.selectbox("Saved universe", _uids or ["(none)"], key="dw_hb_uid")
                        if _uids:
                            _hb_tks = [r[0] for r in _c_hb.execute(
                                "SELECT ticker FROM universe_members WHERE universe_id=?",
                                [_picked_uid],
                            ).fetchall()]
                        _c_hb.close()
                    except Exception:
                        _hb_tks = []
                else:
                    _hb_raw = st.text_area("Tickers (comma-separated)", "", key="dw_hb_paste")
                    _hb_tks = [t.strip().upper() for t in _hb_raw.replace("\n",",").split(",") if t.strip()]

                # Filter out tickers already backfilled recently (within 30 days)
                _hb_skip_existing = st.checkbox(
                    "Skip tickers backfilled in last 30 days",
                    value=True, key="dw_hb_skip",
                    help="History is cached 30 days per ticker. Disable to force-refresh.",
                )

                st.caption(f"Scope resolves to **{len(_hb_tks):,}** tickers. "
                            f"Will process the first **{_hb_limit:,}** (~{_hb_limit * 12 // 60} min estimate).")

                if st.button("📈 Run historical backfill", type="primary", key="dw_hb_run"):
                    if not _hb_tks:
                        st.error("No tickers in scope.")
                    else:
                        import eodhd_client as _ec
                        client = _ec.CachedEODHD(api_key=eodhd_key.strip(), db_path=DB_PATH)
                        _hb_targets = _hb_tks[:_hb_limit]
                        _prog = st.progress(0.0, text=f"Starting backfill of {len(_hb_targets)} tickers…")
                        _hb_summary = {"rows_written": 0, "tickers_processed": 0, "tickers_failed": 0, "skipped_fresh": 0}
                        for _i, _tk in enumerate(_hb_targets):
                            try:
                                _n_rows = client.backfill_history(_tk, force_refresh=not _hb_skip_existing)
                                if _n_rows > 0:
                                    _hb_summary["rows_written"] += _n_rows
                                    _hb_summary["tickers_processed"] += 1
                                else:
                                    _hb_summary["skipped_fresh"] += 1
                            except Exception as _hbe:
                                _hb_summary["tickers_failed"] += 1
                                log.warning("Backfill failed for %s: %s", _tk, _hbe)
                            _prog.progress(min((_i+1) / len(_hb_targets), 1.0),
                                            text=f"[{_i+1}/{len(_hb_targets)}] {_tk}")
                        _prog.empty()
                        st.success(
                            f"✅ Backfill complete · processed **{_hb_summary['tickers_processed']}** tickers · "
                            f"**{_hb_summary['rows_written']:,}** quarterly rows added to "
                            f"`ticker_fundamentals_history` · skipped (fresh): {_hb_summary['skipped_fresh']} · "
                            f"failed: {_hb_summary['tickers_failed']}"
                        )

        # ── 🌊 Extended Data — views over the new endpoint tables ─────────
        with _dw_tabs[2]:
            st.markdown("### 🌊 Extended Data")
            st.caption(
                "Browse data pulled from every paid EODHD endpoint: dividends, splits, "
                "news, sentiment, real-time quotes, exchanges & their symbol lists."
            )
            _ext_sub = st.tabs([
                "📈 Historical mcap/EPS/sales (per date)",
                "💰 Dividends", "🔀 Splits", "📰 News",
                "📊 Sentiment", "⏱️ Real-time", "🏛️ Exchanges",
            ])

            def _q(sql, params=None):
                _qc = duckdb.connect(DB_PATH)
                try:
                    return _qc.execute(sql, params or []).fetchdf()
                finally:
                    _qc.close()

            with _ext_sub[0]:
                st.caption(
                    "Time-series fundamentals — one row per quarter-end (backfilled "
                    "from yfinance) plus a daily snapshot from this point forward. "
                    "Use this for PIT backtests so 2015 doesn't see 2026's mcap."
                )
                _hist_ticker = st.text_input(
                    "Ticker", value="AAPL.US", key="dw_hist_ticker"
                )
                if _hist_ticker:
                    _hist = _q(
                        "SELECT date, market_cap, shares_outstanding, eps_ttm, "
                        "revenue_ttm, operating_margin, pe_ratio, book_value, source "
                        "FROM ticker_fundamentals_history WHERE ticker=? "
                        "ORDER BY date DESC LIMIT 500",
                        [_hist_ticker.strip().upper()],
                    )
                    if _hist.empty:
                        st.info(
                            f"No history for `{_hist_ticker}` yet. Use **🌊 Fetch ALL endpoints** "
                            f"— it auto-backfills quarterly history from yfinance "
                            f"and starts snapshotting daily."
                        )
                    else:
                        st.dataframe(_hist, use_container_width=True, height=400,
                                      column_config={
                                          "market_cap":       st.column_config.NumberColumn("Mkt Cap", format="$%.0f"),
                                          "revenue_ttm":      st.column_config.NumberColumn("Revenue (TTM)", format="$%.0f"),
                                          "shares_outstanding": st.column_config.NumberColumn("Shares Out", format="%.0f"),
                                          "eps_ttm":          st.column_config.NumberColumn("EPS (TTM)", format="%.2f"),
                                          "operating_margin": st.column_config.NumberColumn("OPM", format="%.2%%"),
                                          "pe_ratio":         st.column_config.NumberColumn("P/E", format="%.2f"),
                                          "book_value":       st.column_config.NumberColumn("Book Value", format="$%.0f"),
                                      })
                        # Chart mcap over time
                        if "market_cap" in _hist.columns and _hist["market_cap"].notna().any():
                            import plotly.express as _px
                            _h2 = _hist.dropna(subset=["market_cap"]).sort_values("date")
                            fig_mc = _px.line(_h2, x="date", y="market_cap",
                                              title=f"{_hist_ticker} — Market Cap over time")
                            st.plotly_chart(fig_mc, use_container_width=True)
            with _ext_sub[1]:
                _div = _q("SELECT * FROM ticker_dividends ORDER BY ex_date DESC LIMIT 500")
                if _div.empty:
                    st.info("No dividends cached yet. Use **🌊 Fetch ALL endpoints**.")
                else:
                    st.dataframe(_div, use_container_width=True, height=400)
                    st.caption(f"{len(_div)} most recent of {_q('SELECT COUNT(*) AS n FROM ticker_dividends')['n'].iloc[0]} total")
            with _ext_sub[2]:
                _spl = _q("SELECT * FROM ticker_splits ORDER BY split_date DESC LIMIT 500")
                if _spl.empty:
                    st.info("No splits cached yet.")
                else:
                    st.dataframe(_spl, use_container_width=True, height=400)
            with _ext_sub[3]:
                _news = _q(
                    "SELECT published_at, ticker, title, sentiment_polarity, link "
                    "FROM ticker_news ORDER BY published_at DESC LIMIT 200"
                )
                if _news.empty:
                    st.info("No news cached yet.")
                else:
                    st.dataframe(_news, use_container_width=True, height=400,
                                  column_config={"link": st.column_config.LinkColumn("Link")})
            with _ext_sub[4]:
                _sent = _q("SELECT * FROM ticker_sentiment ORDER BY date DESC LIMIT 500")
                if _sent.empty:
                    st.info("No sentiment cached yet.")
                else:
                    st.dataframe(_sent, use_container_width=True, height=400)
            with _ext_sub[5]:
                _rt = _q("SELECT * FROM realtime_quotes ORDER BY fetched_ts DESC")
                if _rt.empty:
                    st.info("No real-time quotes cached yet.")
                else:
                    st.dataframe(_rt, use_container_width=True, height=400)
            with _ext_sub[6]:
                _xch = _q("SELECT * FROM exchanges ORDER BY country, name")
                _xsy = _q("SELECT exchange, COUNT(*) AS n_symbols FROM exchange_symbols GROUP BY exchange ORDER BY n_symbols DESC")
                if _xch.empty and _xsy.empty:
                    st.info("No exchange catalogue cached yet. Use **⚡ Bulk EOD** with 'refresh metadata' ticked.")
                else:
                    st.markdown(f"**Exchanges catalogued: {len(_xch)}**")
                    st.dataframe(_xch, use_container_width=True, height=300)
                    if not _xsy.empty:
                        st.markdown(f"**Symbol lists cached: {len(_xsy)} exchanges**")
                        st.dataframe(_xsy, use_container_width=True)

        # ── Data Quality ──────────────────────────────────────────────────
        with _dw_tabs[3]:
            st.markdown("### 🩺 Data Quality")
            st.caption("Flags that suggest the warehouse needs attention.")

            _dq_sub = st.tabs(["🕳️ Gaps", "⏳ Stale", "⚠️ Anomalies", "🚫 NaN / zero"])

            with _dq_sub[0]:
                _gap_thresh = st.slider("Min gap (days)", 3, 60, 7, key="dw_gap_thresh")
                _gaps = _dw.detect_gaps(DB_PATH, min_gap_days=_gap_thresh)
                if _gaps.empty:
                    st.success("No gaps above threshold.")
                else:
                    st.dataframe(_gaps, use_container_width=True, height=400)
                    st.caption(f"⚠️ {len(_gaps)} gaps found")

            with _dq_sub[1]:
                _stale_thresh = st.slider("Days since last bar", 1, 90, 14, key="dw_stale_dq")
                _stale = _dw.detect_stale(DB_PATH, stale_days=_stale_thresh)
                if _stale.empty:
                    st.success("All tickers fresh.")
                else:
                    st.dataframe(_stale, use_container_width=True, height=400)
                    st.caption(f"⏳ {len(_stale)} stale tickers")

            with _dq_sub[2]:
                _anom_thresh = st.slider("Single-bar % move threshold", 0.10, 1.0, 0.50, step=0.05,
                                          key="dw_anom_thresh")
                _anom = _dw.detect_price_anomalies(DB_PATH, pct_threshold=_anom_thresh)
                if _anom.empty:
                    st.success("No anomalies above threshold.")
                else:
                    _anom["pct_chg"] = _anom["pct_chg"].map(lambda v: f"{v:+.1%}")
                    st.dataframe(_anom, use_container_width=True, height=400)
                    st.caption("Review: large single-bar moves are often splits / errors / illiquid prints.")

            with _dq_sub[3]:
                _nan = _dw.detect_nan_counts(DB_PATH)
                if _nan.empty:
                    st.success("No NaN / zero prices in warehouse.")
                else:
                    st.dataframe(_nan, use_container_width=True, height=400)

        # ── Universes ─────────────────────────────────────────────────────
        with _dw_tabs[4]:
            st.markdown("### 🗄️ Saved Universes")
            st.caption("Universe snapshots — index constituents fetched at a point in time.")
            try:
                _us = _dw.list_universe_snapshots(DB_PATH)
                if _us.empty:
                    st.info("No universes saved yet. Use **📥 Fetch → By region (index)** to create one.")
                else:
                    st.dataframe(_us, use_container_width=True)
                    _pick_u = st.selectbox(
                        "Inspect members of",
                        _us["universe_id"].tolist(),
                        key="dw_inspect_u",
                    )
                    if _pick_u:
                        _members = _dw.universe_members(DB_PATH, _pick_u)
                        st.markdown(f"#### Members of `{_pick_u}` ({len(_members)} tickers)")
                        st.dataframe(_members, use_container_width=True, height=400)
            except Exception as _ue:
                st.error(f"Universe view failed: {_ue}")

        # ── Export ────────────────────────────────────────────────────────
        with _dw_tabs[5]:
            st.markdown("### 📤 Export")
            st.caption("Dump warehouse data to disk for sharing or backup.")
            _ex_fmt = st.selectbox(
                "Format",
                ["csv_per_ticker", "csv_single", "parquet"],
                key="dw_ex_fmt",
                help="csv_per_ticker = one file per ticker; "
                     "csv_single = one long CSV; "
                     "parquet = columnar single file (smaller, faster).",
            )
            _ex_dir = st.text_input("Output directory", "exports", key="dw_ex_dir")
            _ex_all = st.checkbox("Export all tickers", True, key="dw_ex_all")
            if not _ex_all:
                try:
                    _cat_for_ex = _dw.catalog(DB_PATH)
                    _ex_picks = st.multiselect(
                        "Pick tickers",
                        _cat_for_ex["ticker"].tolist() if not _cat_for_ex.empty else [],
                        key="dw_ex_picks",
                    )
                except Exception:
                    _ex_picks = []
            else:
                _ex_picks = None

            if st.button("📤 Export", type="primary", key="dw_btn_ex"):
                try:
                    _r = _dw.export_prices(DB_PATH, _ex_dir, _ex_picks, _ex_fmt)
                    if _r["n_tickers"] == 0:
                        st.warning("Nothing to export — warehouse is empty for those tickers.")
                    else:
                        st.success(
                            f"📤 Exported {_r['n_tickers']} tickers · "
                            f"{_r['n_rows']:,} rows → `{_ex_dir}/` "
                            f"({len(_r['paths'])} files, format `{_r['format']}`)"
                        )
                except Exception as _ee:
                    st.error(f"Export failed: {_ee}")

            st.divider()
            st.caption("Or export fundamentals only:")
            if st.button("📤 Export fundamentals → CSV", key="dw_btn_ex_fund"):
                try:
                    import os
                    os.makedirs(_ex_dir, exist_ok=True)
                    n = _dw.export_fundamentals(DB_PATH, f"{_ex_dir}/ticker_fundamentals.csv")
                    st.success(f"📤 Exported {n} fundamentals rows → `{_ex_dir}/ticker_fundamentals.csv`")
                except Exception as _fe:
                    st.error(f"Fundamentals export failed: {_fe}")

        # ── 🎯 Screener — filter via local warehouse OR live EODHD screener ─
        with _dw_tabs[6]:
            st.markdown("### 🎯 Stock Screener")

            _sc_source = st.radio(
                "Search source",
                [
                    "🌐 EODHD Live Screener (NOW UNLOCKED — discover across EODHD's universe)",
                    "💾 Local warehouse (filter tickers already in DB)",
                    "⚡ Bulk EOD + fundamentals filter (use bulk + per-ticker)",
                ],
                horizontal=False, key="sc_source",
            )

            if _sc_source.startswith("🌐"):
                st.success(
                    "✅ EODHD's `/api/screener` is now unlocked on your upgraded plan. "
                    "Set filters below and click **🎯 Run Screener** — discovers tickers "
                    "across EODHD's entire universe in one API call."
                )
            elif _sc_source.startswith("⚡"):
                st.info(
                    "⚡ **Two-step discovery using endpoints you DO have:**\n\n"
                    "1. Call **bulk-eod-last-day** on an exchange (e.g. `US`) — gets "
                    "volume + OHLCV for every ticker on the exchange in **one API call**.\n"
                    "2. Filter by min volume locally.\n"
                    "3. For the survivors, fetch fundamentals (EODHD → yfinance fallback) "
                    "to get market cap.\n"
                    "4. Filter by min market cap.\n"
                    "5. Save as universe.\n\n"
                    "Slower than a true screener, but discovers the same tickers using "
                    "endpoints in your plan."
                )

            st.caption(
                "**Local warehouse** = fastest, but only finds tickers already in DB. "
                "**Bulk-EOD + fundamentals** = discovers across an entire exchange."
            )

            # Load enums for the multi-selects (cheap query)
            _sc = duckdb.connect(DB_PATH)
            try:
                _sectors_avail = [r[0] for r in _sc.execute(
                    "SELECT DISTINCT sector FROM ticker_fundamentals "
                    "WHERE sector IS NOT NULL ORDER BY sector"
                ).fetchall()]
                _countries_avail = [r[0] for r in _sc.execute(
                    "SELECT DISTINCT country FROM ticker_fundamentals "
                    "WHERE country IS NOT NULL ORDER BY country"
                ).fetchall()]
                _industries_avail = [r[0] for r in _sc.execute(
                    "SELECT DISTINCT industry FROM ticker_fundamentals "
                    "WHERE industry IS NOT NULL ORDER BY industry"
                ).fetchall()]
            finally:
                _sc.close()

            _scol1, _scol2, _scol3 = st.columns(3)
            with _scol1:
                st.markdown("**Size**")
                _mcap_min = st.number_input(
                    "Min market cap ($)", value=1_000_000_000, step=100_000_000,
                    min_value=0, key="sc_mcap_min",
                    help="e.g. 1e9 = $1B; 1e10 = $10B",
                )
                _mcap_max = st.number_input(
                    "Max market cap ($, 0 = no limit)", value=0, step=100_000_000,
                    min_value=0, key="sc_mcap_max",
                )
                _adv_min = st.number_input(
                    "Min average daily dollar volume ($, 30d)",
                    value=10_000_000, step=1_000_000, min_value=0, key="sc_adv_min",
                    help="e.g. 1e7 = $10M ADV. Filters out illiquid names you can't trade.",
                )
            with _scol2:
                st.markdown("**Valuation**")
                _pe_min = st.number_input("Min P/E (negative allowed)", value=-1000.0,
                                          step=1.0, key="sc_pe_min")
                _pe_max = st.number_input("Max P/E (1000 = no limit)", value=1000.0,
                                          step=1.0, key="sc_pe_max")
                _div_yld_min = st.number_input("Min dividend yield (e.g. 0.02 = 2%)",
                                                value=0.0, step=0.005, min_value=0.0,
                                                key="sc_divyld_min")
                _opm_min = st.number_input("Min operating margin (e.g. 0.10 = 10%)",
                                            value=-10.0, step=0.05, key="sc_opm_min")
            with _scol3:
                st.markdown("**Classification**")
                _sectors_pick = st.multiselect(
                    "Sectors (empty = all)", _sectors_avail, key="sc_sectors",
                )
                _countries_pick = st.multiselect(
                    "Countries (empty = all)", _countries_avail, key="sc_countries",
                )
                _eps_positive = st.checkbox("Only positive EPS", False, key="sc_eps_pos")

            _scol4, _scol5 = st.columns(2)
            with _scol4:
                _industries_pick = st.multiselect(
                    "Industries (empty = all)", _industries_avail, key="sc_industries",
                )
            with _scol5:
                _max_results = st.slider("Max results", 10, 5000, 200, step=10, key="sc_max")

            # Extra config for the bulk-EOD path
            if _sc_source.startswith("⚡"):
                _be_exchange = st.text_input(
                    "Exchange to scan (e.g. `US`, `LSE`, `XETRA`, `TO`)",
                    "US", key="sc_be_exchange",
                )
                _be_max_to_fundamentals = st.slider(
                    "Fetch fundamentals for top-N (by volume) after volume filter",
                    50, 1000, 200, step=50, key="sc_be_topn",
                    help="Limits how many tickers we hit fundamentals for — "
                         "yfinance throttles after a few hundred. "
                         "Reduce if you hit rate limits.",
                )

            _run_screen = st.button("🎯 Run Screener", type="primary", key="sc_run")

            # ── ⚡ Bulk EOD + Fundamentals discovery (works on current plan) ──
            if _run_screen and _sc_source.startswith("⚡"):
                if not eodhd_key:
                    st.error("EODHD key required.")
                else:
                    import eodhd_client as _ec
                    client = _ec.CachedEODHD(api_key=eodhd_key.strip(), db_path=DB_PATH)
                    with st.spinner(f"Bulk-fetching last-day OHLCV for `{_be_exchange}`…"):
                        try:
                            _n_bulk = client.bulk_eod_last_day(_be_exchange)
                            st.success(
                                f"✅ Step 1 — Bulk EOD fetched **{_n_bulk:,}** ticker-bars"
                            )
                        except Exception as _be_e:
                            st.error(f"Bulk EOD failed: {_be_e}")
                            _n_bulk = 0

                    if _n_bulk > 0:
                        # Query the just-loaded bulk data, apply volume filter
                        _wq = duckdb.connect(DB_PATH)
                        try:
                            _bulk_df = _wq.execute(f"""
                                SELECT ticker, close, volume, volume * close AS dollar_volume
                                FROM price_cache
                                WHERE source = 'eodhd_bulk'
                                  AND ticker LIKE '%.{_be_exchange}'
                                  AND date = (SELECT MAX(date) FROM price_cache WHERE source='eodhd_bulk')
                                ORDER BY dollar_volume DESC NULLS LAST
                            """).fetchdf()
                        finally:
                            _wq.close()

                        # Filter by min dollar volume
                        _vol_filtered = _bulk_df[_bulk_df["dollar_volume"] >= _adv_min] if _adv_min > 0 else _bulk_df
                        st.info(
                            f"📊 Step 2 — Volume filter: **{len(_vol_filtered):,}** / "
                            f"{len(_bulk_df):,} tickers above ${_adv_min:,.0f} avg daily $-volume"
                        )

                        _top_to_check = _vol_filtered.head(_be_max_to_fundamentals)["ticker"].tolist()
                        if _top_to_check:
                            _prog = st.progress(0.0, text=f"Fetching fundamentals for top {len(_top_to_check)}…")
                            _fetched = 0
                            for i, tk in enumerate(_top_to_check):
                                client.get_fundamentals(tk)
                                _fetched += 1
                                _prog.progress(min((i+1) / len(_top_to_check), 1.0),
                                                text=f"[{i+1}/{len(_top_to_check)}] {tk}")
                            _prog.empty()
                            st.success(f"✅ Step 3 — Fundamentals fetched for {_fetched} tickers")

                        # Now JOIN bulk volume with fundamentals and apply mcap filter
                        _wq = duckdb.connect(DB_PATH)
                        try:
                            _final = _wq.execute(f"""
                                SELECT f.ticker, f.name, f.sector, f.industry, f.country,
                                       f.market_cap, f.pe_ratio, f.eps, f.dividend_yield,
                                       f.operating_margin, b.volume, b.dollar_volume
                                FROM ticker_fundamentals f
                                JOIN (
                                    SELECT ticker, volume, volume * close AS dollar_volume
                                    FROM price_cache
                                    WHERE source = 'eodhd_bulk'
                                      AND date = (SELECT MAX(date) FROM price_cache WHERE source='eodhd_bulk')
                                ) b ON b.ticker = f.ticker
                                WHERE 1=1
                                  AND (f.market_cap >= {float(_mcap_min)} OR {1 if _mcap_min==0 else 0})
                                  {f"AND f.market_cap <= {float(_mcap_max)}" if _mcap_max > 0 else ""}
                                  AND b.dollar_volume >= {float(_adv_min)}
                                ORDER BY f.market_cap DESC NULLS LAST
                                LIMIT {int(_max_results)}
                            """).fetchdf()
                        finally:
                            _wq.close()

                        st.session_state["sc_last_results"] = _final
                        if _final.empty:
                            st.warning("No matches after applying mcap + volume filters. Loosen criteria.")
                        else:
                            st.success(f"✅ Step 4 — **{len(_final)}** tickers match all filters")
                            st.dataframe(
                                _final, use_container_width=True, height=500,
                                column_config={
                                    "market_cap":       st.column_config.NumberColumn("Mkt Cap", format="$%.0f"),
                                    "dollar_volume":    st.column_config.NumberColumn("Daily $ Vol", format="$%.0f"),
                                    "volume":           st.column_config.NumberColumn("Shares Vol", format="%.0f"),
                                    "pe_ratio":         st.column_config.NumberColumn("P/E", format="%.1f"),
                                    "dividend_yield":   st.column_config.NumberColumn("Div Yld", format="%.2%%"),
                                    "operating_margin": st.column_config.NumberColumn("OPM", format="%.2%%"),
                                    "eps":              st.column_config.NumberColumn("EPS", format="%.2f"),
                                },
                            )

            # ── EODHD Live path (will 403, but kept for completeness/upgrade) ──
            if _run_screen and _sc_source.startswith("🌐"):
                if not eodhd_key:
                    st.error("EODHD key required.")
                else:
                    # Build EODHD filter array
                    _eodhd_filters = []
                    if _mcap_min > 0:
                        _eodhd_filters.append(["market_capitalization", ">", float(_mcap_min)])
                    if _mcap_max > 0:
                        _eodhd_filters.append(["market_capitalization", "<", float(_mcap_max)])
                    if _adv_min > 0:
                        # EODHD uses avg volume (shares), not dollar volume — use a
                        # rough share estimate (ADV $ / $50 typical price)
                        _eodhd_filters.append(["avgvol_50d", ">", max(1, int(_adv_min / 50))])
                    if _div_yld_min > 0:
                        _eodhd_filters.append(["dividend_yield", ">", float(_div_yld_min)])
                    if _eps_positive:
                        _eodhd_filters.append(["earnings_share", ">", 0])
                    if _sectors_pick:
                        for s in _sectors_pick:
                            _eodhd_filters.append(["sector", "=", s])
                    if _industries_pick:
                        for ind in _industries_pick:
                            _eodhd_filters.append(["industry", "=", ind])

                    import eodhd_client as _ec
                    client = _ec.CachedEODHD(api_key=eodhd_key.strip(), db_path=DB_PATH)
                    with st.spinner(f"Calling EODHD screener with {len(_eodhd_filters)} filters…"):
                        try:
                            _hits = client.screen_eodhd(
                                filters=_eodhd_filters,
                                sort="market_capitalization.desc",
                                limit=int(_max_results),
                            )
                            _res = pd.DataFrame(_hits)
                            # Build a 'ticker' column in our 'CODE.EXCHANGE' format
                            if not _res.empty:
                                _res["ticker"] = _res.apply(
                                    lambda r: f"{r.get('code','')}.{r.get('exchange','')}", axis=1,
                                )
                        except Exception as _se:
                            st.error(f"EODHD screener failed: {_se}")
                            _res = pd.DataFrame()
                    st.session_state["sc_last_results"] = _res
                    if _res.empty:
                        st.warning("EODHD returned no matches for these filters.")
                    else:
                        st.success(
                            f"✅ EODHD found **{len(_res)}** tickers. "
                            f"Click **📥 Fetch all data** below to populate prices + fundamentals."
                        )
                        _eodhd_cols = [c for c in [
                            "ticker", "code", "exchange", "name", "sector", "industry",
                            "country", "market_capitalization", "earnings_share",
                            "dividend_yield", "avgvol_50d", "avgvol_200d",
                            "refund_1m_p", "refund_3m_p", "refund_1y_p",
                        ] if c in _res.columns]
                        st.dataframe(
                            _res[_eodhd_cols], use_container_width=True, height=500,
                            column_config={
                                "market_capitalization": st.column_config.NumberColumn("Mkt Cap", format="$%.0f"),
                                "dividend_yield":        st.column_config.NumberColumn("Div Yld", format="%.2f%%"),
                                "earnings_share":        st.column_config.NumberColumn("EPS", format="%.2f"),
                                "avgvol_50d":            st.column_config.NumberColumn("Avg Vol (50d)", format="%.0f"),
                                "avgvol_200d":           st.column_config.NumberColumn("Avg Vol (200d)", format="%.0f"),
                                "refund_1m_p":           st.column_config.NumberColumn("Ret 1m %", format="%.2f"),
                                "refund_3m_p":           st.column_config.NumberColumn("Ret 3m %", format="%.2f"),
                                "refund_1y_p":           st.column_config.NumberColumn("Ret 1y %", format="%.2f"),
                            },
                        )

                        # Big "fetch all the data" button
                        if st.button(
                            f"📥 Fetch all data for these {len(_res)} tickers "
                            f"(prices + fundamentals + dividends + splits + news + sentiment + real-time)",
                            type="primary", key="sc_fetch_all",
                        ):
                            _tks_to_fetch = _res["ticker"].dropna().unique().tolist()
                            _prog = st.progress(0.0, text="Starting…")
                            def _cb_screen(i, n, tk):
                                _prog.progress(min(i / n, 1.0), text=f"[{i}/{n}] {tk}")
                            try:
                                _summary = client.prefetch_all_endpoints(
                                    _tks_to_fetch, progress_cb=_cb_screen,
                                )
                                _prog.empty()
                                st.success(
                                    f"✅ Fetched into warehouse: "
                                    f"prices={_summary['prices']['fetched']}, "
                                    f"fundamentals={_summary['fundamentals']}, "
                                    f"dividends={_summary['dividends']}, "
                                    f"splits={_summary['splits']}, "
                                    f"news={_summary['news']}, "
                                    f"sentiment-days={_summary['sentiment']}, "
                                    f"history-q={_summary['history_q']}"
                                )
                            except Exception as _fe:
                                _prog.empty()
                                st.error(f"Fetch failed: {_fe}")

            # ── Local warehouse path (existing) ──────────────────────────
            if _run_screen and _sc_source.startswith("💾"):
                # Build SQL dynamically
                _filters = []
                _params = []

                # ADV (30-day average) computed in a CTE
                if _mcap_min > 0:
                    _filters.append("f.market_cap >= ?"); _params.append(float(_mcap_min))
                if _mcap_max > 0:
                    _filters.append("f.market_cap <= ?"); _params.append(float(_mcap_max))
                if _pe_min > -1000:
                    _filters.append("(f.pe_ratio >= ? OR f.pe_ratio IS NULL)"); _params.append(float(_pe_min))
                if _pe_max < 1000:
                    _filters.append("(f.pe_ratio <= ? OR f.pe_ratio IS NULL)"); _params.append(float(_pe_max))
                if _div_yld_min > 0:
                    _filters.append("f.dividend_yield >= ?"); _params.append(float(_div_yld_min))
                if _opm_min > -10:
                    _filters.append("f.operating_margin >= ?"); _params.append(float(_opm_min))
                if _eps_positive:
                    _filters.append("f.eps > 0")
                if _sectors_pick:
                    _filters.append(f"f.sector IN ({','.join(['?']*len(_sectors_pick))})")
                    _params.extend(_sectors_pick)
                if _countries_pick:
                    _filters.append(f"f.country IN ({','.join(['?']*len(_countries_pick))})")
                    _params.extend(_countries_pick)
                if _industries_pick:
                    _filters.append(f"f.industry IN ({','.join(['?']*len(_industries_pick))})")
                    _params.extend(_industries_pick)
                if _adv_min > 0:
                    _filters.append("adv.avg_dollar_volume >= ?")
                    _params.append(float(_adv_min))

                _where = (" AND ".join(_filters)) if _filters else "1=1"
                _sql = f"""
                    WITH adv AS (
                        SELECT ticker,
                               AVG(volume)                AS avg_volume,
                               AVG(volume * adj_close)    AS avg_dollar_volume
                        FROM price_cache
                        WHERE date >= CURRENT_DATE - INTERVAL '30 days'
                          AND volume IS NOT NULL
                        GROUP BY ticker
                    )
                    SELECT f.ticker, f.name, f.sector, f.industry, f.country,
                           f.currency, f.market_cap, f.pe_ratio, f.eps,
                           f.dividend_yield, f.operating_margin, f.beta,
                           adv.avg_volume, adv.avg_dollar_volume
                    FROM ticker_fundamentals f
                    LEFT JOIN adv ON adv.ticker = f.ticker
                    WHERE {_where}
                    ORDER BY f.market_cap DESC NULLS LAST
                    LIMIT {int(_max_results)}
                """
                try:
                    _sc = duckdb.connect(DB_PATH)
                    _res = _sc.execute(_sql, _params).fetchdf()
                    _sc.close()
                except Exception as _se:
                    st.error(f"Screener query failed: {_se}")
                    _res = pd.DataFrame()

                st.session_state["sc_last_results"] = _res
                if _res.empty:
                    st.warning(
                        "No tickers match these filters. Loosen the criteria, or "
                        "remember: only tickers in `ticker_fundamentals` are searchable — "
                        "use 🌊 Fetch ALL endpoints to populate more rows."
                    )
                else:
                    st.success(f"✅ Found **{len(_res)}** matching tickers")
                    st.dataframe(
                        _res, use_container_width=True, height=500,
                        column_config={
                            "market_cap":         st.column_config.NumberColumn("Mkt Cap", format="$%.0f"),
                            "pe_ratio":           st.column_config.NumberColumn("P/E", format="%.1f"),
                            "dividend_yield":     st.column_config.NumberColumn("Div Yld", format="%.2%%"),
                            "operating_margin":   st.column_config.NumberColumn("OPM", format="%.2%%"),
                            "beta":               st.column_config.NumberColumn("Beta", format="%.2f"),
                            "eps":                st.column_config.NumberColumn("EPS", format="%.2f"),
                            "avg_volume":         st.column_config.NumberColumn("Avg Vol (30d)", format="%.0f"),
                            "avg_dollar_volume":  st.column_config.NumberColumn("Avg $ Vol (30d)", format="$%.0f"),
                        },
                    )

            # Save as universe
            if "sc_last_results" in st.session_state and not st.session_state["sc_last_results"].empty:
                st.divider()
                st.markdown("### 💾 Save screener output as a strategy universe")
                _univ_name = st.text_input(
                    "Universe name (will be addressable as a saved universe in 🗄️ Universes)",
                    value="screened_universe", key="sc_univ_name",
                )
                if st.button("💾 Save universe", key="sc_save_univ"):
                    if not _univ_name.strip():
                        st.error("Need a name.")
                    else:
                        try:
                            from datetime import datetime as _dt_su
                            _sc = duckdb.connect(DB_PATH)
                            uid = f"{_univ_name.strip()}@{date.today().isoformat()}"
                            _sc.execute("DELETE FROM universe_members WHERE universe_id=?", [uid])
                            _sc.execute("DELETE FROM universes WHERE universe_id=?", [uid])
                            _sc.execute(
                                "INSERT INTO universes (universe_id, universe_code, "
                                "asof_date, n_members, source, fetched_ts) VALUES (?,?,?,?,?,?)",
                                [uid, _univ_name.strip(), date.today(),
                                 len(st.session_state["sc_last_results"]),
                                 "screener", _dt_su.utcnow()],
                            )
                            for _, _row in st.session_state["sc_last_results"].iterrows():
                                _sc.execute(
                                    "INSERT INTO universe_members (universe_id, ticker, "
                                    "weight, sector, market_cap) VALUES (?,?,?,?,?)",
                                    [uid, _row["ticker"], None,
                                     _row.get("sector"), _row.get("market_cap")],
                                )
                            _sc.close()
                            st.success(f"✅ Saved as **{uid}** — see 🗄️ Universes tab.")
                        except Exception as _ue:
                            st.error(f"Save universe failed: {_ue}")


# ══════════════════════════════════════════════════════════════════════════════
# 📊 Market Analysis module — world-class multi-view dashboard
# ══════════════════════════════════════════════════════════════════════════════
import market_analysis as _ma
import plotly.express as _px
import plotly.graph_objects as _pgo

if any(SHOW.get(k) for k in ["ma_macro","ma_market","ma_sentiment","ma_momentum","ma_portfolio","ma_risk","ma_execution","ma_integrity","ma_attribution","ma_screen","ma_breadth","ma_sector","ma_relative"]):
    # ── Shared filter bar (applies to ALL Market Analysis tabs) ─────────
    @st.cache_data(ttl=300, show_spinner=False)
    def _ma_classify(_db_path):
        return _ma.classify_universe(_db_path)

    # Cached top-down market-context primitives (shared across Macro / Market /
    # Sentiment tabs — caches are reused so a value computed on one tab is free
    # on the next). The leading "_db" is excluded from the cache key by Streamlit.
    @st.cache_data(ttl=300, show_spinner=False)
    def _macro_cached(_db):
        return _ma.macro_overview(_db)

    @st.cache_data(ttl=300, show_spinner=False)
    def _regime_cached(_db, bench, univ_tuple):
        return _ma.market_regime(_db, bench=bench,
                                 universe_tickers=list(univ_tuple) or None)

    @st.cache_data(ttl=300, show_spinner=False)
    def _sentiment_cached(_db):
        return _ma.sentiment_overview(_db)

    @st.cache_data(ttl=300, show_spinner=False)
    def _sector_sentiment_cached(_db):
        return _ma.sector_sentiment(_db)

    _cls = _ma_classify(DB_PATH)

    st.markdown("### 🎛️ Filters")
    _fcols = st.columns([2, 2, 2, 2, 1])
    with _fcols[0]:
        _regions = ["All"] + sorted(_cls["region"].dropna().unique().tolist())
        _f_region = st.multiselect("Region", _regions, default=["All"], key="ma_f_region")
    with _fcols[1]:
        _sectors = ["All"] + sorted(_cls["sector"].dropna().unique().tolist())
        _f_sector = st.multiselect("Sector", _sectors, default=["All"], key="ma_f_sector")
    with _fcols[2]:
        _tiers = ["All", "Mega ($200B+)", "Large ($10-200B)", "Mid ($2-10B)", "Small ($300M-2B)", "Micro (<$300M)", "Unknown"]
        _f_tier = st.multiselect("Market cap tier", _tiers, default=["All"], key="ma_f_tier")
    with _fcols[3]:
        _f_period = st.selectbox("Performance period", ["1W","1M","3M","6M","YTD","1Y","3Y"], index=1, key="ma_f_period")
    with _fcols[4]:
        st.write(""); st.write("")
        _f_run = st.button("🔄 Refresh", key="ma_refresh")

    # Apply filters → ticker universe
    def _filtered_tickers():
        f = _cls.copy()
        if _f_region and "All" not in _f_region: f = f[f["region"].isin(_f_region)]
        if _f_sector and "All" not in _f_sector: f = f[f["sector"].isin(_f_sector)]
        if _f_tier   and "All" not in _f_tier:   f = f[f["mcap_tier"].isin(_f_tier)]
        return f
    _filtered = _filtered_tickers()
    _univ_tickers = _filtered["ticker"].tolist()
    st.caption(f"🎯 Filtered universe: **{len(_univ_tickers):,}** tickers · "
                f"{len(_filtered['sector'].unique())} sectors · "
                f"{len(_filtered['region'].unique())} regions")
    if not _univ_tickers:
        st.warning("No tickers match these filters. Loosen the criteria.")
    st.divider()


# ── 🌐 Macro — cross-asset risk-on / risk-off ───────────────────────────────
if SHOW.get("ma_macro"):
    with tab_ma_macro:
        st.subheader("🌐 Macro — Cross-Asset Risk Regime")
        st.caption(
            "Risk-on vs risk-off read across equities, bonds, gold, credit and cash. "
            "Each sleeve uses the deepest-history ETF proxy available in the warehouse."
        )
        _macro = _macro_cached(DB_PATH)
        _mt = _macro["table"]
        if _mt.empty:
            st.info("No macro history available in the warehouse.")
        else:
            _rs = _macro["risk_score"]
            _reg = _macro["regime"]
            _reg_emoji = {"Risk-On": "🟢", "Neutral": "🟡", "Risk-Off": "🔴"}.get(_reg, "⚪")
            _c1, _c2, _c3, _c4 = st.columns(4)
            _c1.metric("Risk Regime", f"{_reg_emoji} {_reg}")
            _c2.metric("Risk Score", f"{_rs:+.2f}" if pd.notna(_rs) else "n/a",
                       help="Composite ∈ [-1,+1]. >+0.2 risk-on, <-0.2 risk-off.")
            _c3.metric("Stocks − Bonds (3M)",
                       f"{_macro['stock_bond']:+.2%}" if pd.notna(_macro["stock_bond"]) else "n/a")
            _c4.metric("Assets covered", _macro["n_assets"])

            if pd.notna(_rs):
                _g = _pgo.Figure(_pgo.Indicator(
                    mode="gauge+number", value=float(_rs),
                    number={"valueformat": "+.2f"},
                    gauge={"axis": {"range": [-1, 1]},
                           "bar": {"color": "#00c9a7"},
                           "steps": [{"range": [-1, -0.2], "color": "#5b1a1a"},
                                     {"range": [-0.2, 0.2], "color": "#5b4a1a"},
                                     {"range": [0.2, 1], "color": "#1a5b3a"}]},
                    title={"text": "Risk-Off ↔ Risk-On"}))
                _g.update_layout(template=DARK, height=260)
                st.plotly_chart(_g, use_container_width=True)

            _mt_sorted = _mt.sort_values("ret_3M", ascending=True)
            fig_m = _px.bar(
                _mt_sorted, x="ret_3M", y="sleeve", orientation="h",
                color="risk_class",
                color_discrete_map={"Risk-On": "#00c9a7", "Risk-Off": "#d62728", "Neutral": "#f28e2b"},
                hover_data=["ticker", "ret_1M", "ret_1Y", "vol_3m", "trend"],
                title="Trailing 3-Month Return by Macro Sleeve",
            )
            fig_m.update_xaxes(tickformat=".1%")
            fig_m.update_layout(template=DARK, height=380)
            st.plotly_chart(fig_m, use_container_width=True)

            st.markdown("**Macro sleeve detail**")
            _disp = _mt.copy()
            _disp["above_50dma"]  = _disp["above_50dma"].map({1.0: "✓", 0.0: "✗"})
            _disp["above_200dma"] = _disp["above_200dma"].map({1.0: "✓", 0.0: "✗"})
            st.dataframe(_disp, use_container_width=True, height=400,
                column_config={
                    "ret_1W": st.column_config.NumberColumn("1W", format="%.2%%"),
                    "ret_1M": st.column_config.NumberColumn("1M", format="%.2%%"),
                    "ret_3M": st.column_config.NumberColumn("3M", format="%.2%%"),
                    "ret_6M": st.column_config.NumberColumn("6M", format="%.2%%"),
                    "ret_1Y": st.column_config.NumberColumn("1Y", format="%.2%%"),
                    "vol_3m": st.column_config.NumberColumn("Vol 3M", format="%.1%%"),
                })
            st.caption(f"As of {_macro['asof']}")


# ── 🌡️ Market Regime — top-down context + benchmark detail ──────────────────
if SHOW.get("ma_market"):
    with tab_ma_market:
        st.subheader("🌡️ Market Regime")
        st.caption("Top-down read in one glance: macro risk regime, benchmark "
                   "trend / volatility / drawdown, and news sentiment.")

        _macro = _macro_cached(DB_PATH)
        _sent  = _sentiment_cached(DB_PATH)
        _reg_spy = _regime_cached(DB_PATH, "SPY.US", tuple(_univ_tickers))

        _macro_emoji = {"Risk-On": "🟢", "Neutral": "🟡", "Risk-Off": "🔴"}.get(_macro["regime"], "⚪")
        _mkt_emoji   = {"Bullish": "🟢", "Neutral": "🟡", "Bearish": "🔴"}.get(_reg_spy["regime"], "⚪")
        _sent_emoji  = {"Bullish": "🟢", "Neutral": "🟡", "Bearish": "🔴"}.get(_sent["label"], "⚪")
        _h1, _h2, _h3 = st.columns(3)
        _h1.metric("Macro", f"{_macro_emoji} {_macro['regime']}",
                   f"score {_macro['risk_score']:+.2f}" if pd.notna(_macro["risk_score"]) else "n/a")
        _h2.metric("Market (SPY)", f"{_mkt_emoji} {_reg_spy['regime']}",
                   f"score {_reg_spy['regime_score']:+.2f}" if pd.notna(_reg_spy["regime_score"]) else "n/a")
        _h3.metric("Sentiment", f"{_sent_emoji} {_sent['label']}",
                   f"{_sent['market_sentiment']:.2f}" if pd.notna(_sent["market_sentiment"]) else "n/a")
        st.divider()

        _bench_m = st.text_input("Benchmark ticker", "SPY.US", key="ma_mkt_bench")
        _reg = _regime_cached(DB_PATH, _bench_m, tuple(_univ_tickers))
        if _reg["n_obs"] < 60:
            st.info(f"Not enough price history for **{_bench_m}** to assess a regime.")
        else:
            _r1, _r2, _r3, _r4 = st.columns(4)
            _r1.metric("Regime", _reg["regime"],
                       f"score {_reg['regime_score']:+.2f}" if pd.notna(_reg["regime_score"]) else "n/a")
            _r2.metric("50/200 Cross", _reg["cross"])
            _r3.metric("Drawdown", f"{_reg['drawdown']:.2%}" if pd.notna(_reg["drawdown"]) else "n/a")
            _r4.metric("Below 52w High", f"{_reg['below_52w_high']:.2%}" if pd.notna(_reg["below_52w_high"]) else "n/a")
            _r5, _r6, _r7, _r8 = st.columns(4)
            _r5.metric("Last", f"{_reg['last']:.2f}")
            _r6.metric("50DMA", f"{_reg['dma50']:.2f}" if pd.notna(_reg["dma50"]) else "n/a")
            _r7.metric("200DMA", f"{_reg['dma200']:.2f}" if pd.notna(_reg["dma200"]) else "n/a")
            _r8.metric("Vol 21D (ann)", f"{_reg['vol_21d']:.1%}" if pd.notna(_reg["vol_21d"]) else "n/a")

            _ret = _reg["returns"]
            _rdf = pd.DataFrame({"horizon": list(_ret.keys()), "return": list(_ret.values())})
            fig_r = _px.bar(_rdf, x="horizon", y="return", color="return",
                            color_continuous_scale="RdYlGn",
                            title=f"{_bench_m} — trailing returns")
            fig_r.update_yaxes(tickformat=".1%")
            fig_r.update_layout(template=DARK, height=300, coloraxis_showscale=False)
            st.plotly_chart(fig_r, use_container_width=True)

            _bd = _reg.get("breadth")
            if _bd:
                st.markdown("**Universe breadth (filtered set)**")
                _bc1, _bc2 = st.columns(2)
                _bc1.metric("% above 50DMA",
                            f"{_bd['pct_above_50dma']:.0%}" if pd.notna(_bd["pct_above_50dma"]) else "n/a")
                _bc2.metric("% above 200DMA",
                            f"{_bd['pct_above_200dma']:.0%}" if pd.notna(_bd["pct_above_200dma"]) else "n/a")
            st.caption(f"As of {_reg['asof']} · {_reg['n_obs']} observations · "
                       f"vol percentile {_reg['vol_pct']:.0%}" if pd.notna(_reg["vol_pct"]) else
                       f"As of {_reg['asof']} · {_reg['n_obs']} observations")


# ── 💬 Sentiment — normalized news sentiment ────────────────────────────────
if SHOW.get("ma_sentiment"):
    with tab_ma_sentiment:
        st.subheader("💬 News Sentiment")
        st.caption("Normalized news sentiment (0 = very bearish, 0.5 = neutral, "
                   "1 = very bullish), article-weighted across covered names.")
        _sent = _sentiment_cached(DB_PATH)
        if _sent["n_tickers"] == 0:
            st.info("No news-sentiment data in the warehouse yet.")
        else:
            _ms = _sent["market_sentiment"]
            _lbl = _sent["label"]
            _lbl_emoji = {"Bullish": "🟢", "Neutral": "🟡", "Bearish": "🔴"}.get(_lbl, "⚪")
            _s1, _s2, _s3, _s4 = st.columns(4)
            _s1.metric("Market Sentiment", f"{_lbl_emoji} {_lbl}",
                       f"{_ms:.2f}" if pd.notna(_ms) else "n/a")
            _s2.metric("Tickers covered", _sent["n_tickers"])
            _s3.metric("Articles", _sent["n_articles"])
            _s4.metric("News polarity",
                       f"{_sent['news_avg_polarity']:.2f}" if pd.notna(_sent["news_avg_polarity"]) else "n/a")

            _d = _sent["distribution"]
            _dc1, _dc2, _dc3 = st.columns(3)
            _dc1.metric("🟢 Bullish", _d["bullish"])
            _dc2.metric("🟡 Neutral", _d["neutral"])
            _dc3.metric("🔴 Bearish", _d["bearish"])

            _ts = _sent["timeseries"]
            if not _ts.empty:
                fig_ts = _pgo.Figure()
                fig_ts.add_trace(_pgo.Scatter(x=_ts.index, y=_ts.values, name="Daily sentiment",
                                              line=dict(color="#00c9a7")))
                fig_ts.add_hline(y=0.5, line_dash="dash", line_color="gray")
                fig_ts.update_layout(title="Article-weighted daily sentiment", template=DARK, height=300)
                fig_ts.update_yaxes(range=[0, 1])
                st.plotly_chart(fig_ts, use_container_width=True)

            st.markdown("**By ticker (latest reading)**")
            st.dataframe(_sent["by_ticker"], use_container_width=True, height=280,
                column_config={
                    "sentiment": st.column_config.NumberColumn("Sentiment", format="%.3f"),
                    "articles":  st.column_config.NumberColumn("Articles", format="%d"),
                })

            _ssent = _sector_sentiment_cached(DB_PATH)
            if not _ssent.empty:
                st.markdown("**By sector**")
                fig_ss = _px.bar(_ssent, x="sentiment", y="sector", orientation="h",
                                 color="sentiment", color_continuous_scale="RdYlGn",
                                 range_color=[0, 1],
                                 hover_data=["n_tickers", "n_articles", "label"],
                                 title="Article-weighted sector sentiment")
                fig_ss.update_layout(template=DARK, height=320)
                st.plotly_chart(fig_ss, use_container_width=True)
            st.caption(f"As of {_sent['asof']}")


if SHOW["ma_screen"]:
    with tab_ma_screen:
        st.subheader("📋 Screener — fully filterable")
        st.caption("Per-stock view honouring the global filters above.")
        if _univ_tickers and st.button("📊 Compute screener", type="primary", key="ma_s_compute"):
            with st.spinner(f"Crunching {len(_univ_tickers)} tickers…"):
                _tbl = _ma.screener_table(DB_PATH, _univ_tickers)
            st.session_state["ma_screen_result"] = _tbl
        _tbl = st.session_state.get("ma_screen_result", pd.DataFrame())
        if not _tbl.empty:
            # Join classification for region/mcap_tier display
            _tbl = _tbl.merge(_cls[["ticker","region","mcap_tier"]], on="ticker", how="left")
            _sort_col = st.selectbox("Sort by",
                ["m1_pct","q1_pct","y1_pct","daily_rsi","monthly_rsi","market_cap","eps","roe","pct_above_200"],
                index=1, key="ma_s_sort")
            _asc = st.checkbox("Ascending", False, key="ma_s_asc")
            _disp = _tbl.sort_values(_sort_col, ascending=_asc)
            st.dataframe(_disp, use_container_width=True, height=600,
                column_config={
                    "weekly_pct":    st.column_config.NumberColumn("%Wk",   format="%.2%%"),
                    "m1_pct":        st.column_config.NumberColumn("%1M",   format="%.2%%"),
                    "q1_pct":        st.column_config.NumberColumn("%1Q",   format="%.2%%"),
                    "m6_change":     st.column_config.NumberColumn("6M",    format="%.2%%"),
                    "y1_pct":        st.column_config.NumberColumn("%1Y",   format="%.2%%"),
                    "market_cap":    st.column_config.NumberColumn("Mkt Cap", format="$%.0f"),
                    "sales_ttm":     st.column_config.NumberColumn("Sales TTM", format="$%.0f"),
                    "eps":           st.column_config.NumberColumn("EPS", format="%.2f"),
                    "roe":           st.column_config.NumberColumn("ROE", format="%.2%%"),
                    "roa":           st.column_config.NumberColumn("ROA", format="%.2%%"),
                    "daily_rsi":     st.column_config.NumberColumn("RSI", format="%.1f"),
                    "monthly_rsi":   st.column_config.NumberColumn("MoRSI", format="%.1f"),
                    "pct_above_200": st.column_config.NumberColumn("%>200DMA", format="%.2%%"),
                    "vol_20d":       st.column_config.NumberColumn("Vol 20D", format="%.2%%"),
                })
            st.download_button("⬇️ CSV", _disp.to_csv(index=False), "screener.csv", "text/csv")


if SHOW["ma_breadth"]:
    with tab_ma_breadth:
        st.subheader("📈 Market Breadth Diagnostics")
        st.caption(
            "A/D Line · McClellan Oscillator · New 52w Highs vs Lows · % above 50/100/200 DMAs. "
            "Click any sector bar or row to drill into the constituents."
        )
        _lb = st.slider("Lookback (trading days)", 60, 1000, 252, step=20, key="ma_b_lb")
        if _univ_tickers and st.button("📊 Compute breadth diagnostics", type="primary", key="ma_b_compute"):
            with st.spinner(f"Computing across {len(_univ_tickers)} tickers…"):
                st.session_state["ma_b_ad"]  = _ma.advance_decline(DB_PATH, _univ_tickers, _lb)
                st.session_state["ma_b_mc"]  = _ma.mcclellan_oscillator(DB_PATH, _univ_tickers, _lb)
                st.session_state["ma_b_hl"]  = _ma.new_highs_lows(DB_PATH, _univ_tickers, _lb)
                st.session_state["ma_b_ma"]  = _ma.pct_above_ma(DB_PATH, _univ_tickers, _lb)
                st.session_state["ma_b_rsi"] = _ma.breadth_timeseries(DB_PATH, _univ_tickers, "rsi", 14, 55, 45, _lb)

        _ad = st.session_state.get("ma_b_ad", pd.DataFrame())
        _mc = st.session_state.get("ma_b_mc", pd.DataFrame())
        _hl = st.session_state.get("ma_b_hl", pd.DataFrame())
        _maPct = st.session_state.get("ma_b_ma", pd.DataFrame())
        _rsi_bt = st.session_state.get("ma_b_rsi", pd.DataFrame())

        if not _ad.empty:
            _m1, _m2, _m3, _m4 = st.columns(4)
            _last_ad = _ad.iloc[-1]
            _m1.metric("Advances today",  int(_last_ad["advances"]))
            _m2.metric("Declines today",  int(_last_ad["declines"]))
            _m3.metric("A/D Diff",        int(_last_ad["ad_diff"]))
            _m4.metric("Cumulative A/D",  int(_last_ad["cumulative_ad"]))

            fig_ad = _pgo.Figure()
            fig_ad.add_trace(_pgo.Scatter(x=_ad.index, y=_ad["cumulative_ad"], name="Cumulative A/D Line", line=dict(color="#1f77b4")))
            fig_ad.update_layout(title="Cumulative Advance/Decline Line", template=DARK, height=320)
            st.plotly_chart(fig_ad, use_container_width=True)

        if not _mc.empty:
            fig_mc = _pgo.Figure()
            fig_mc.add_trace(_pgo.Scatter(x=_mc.index, y=_mc["mcclellan_oscillator"], name="McClellan Osc."))
            fig_mc.add_hline(y=0, line_dash="dash", line_color="gray")
            fig_mc.update_layout(title="McClellan Oscillator (>0 bullish breadth, <0 bearish)", template=DARK, height=280)
            st.plotly_chart(fig_mc, use_container_width=True)

        if not _hl.empty:
            fig_hl = _pgo.Figure()
            fig_hl.add_trace(_pgo.Scatter(x=_hl.index, y=_hl["pct_new_highs"], name="% New 52w Highs", line=dict(color="green")))
            fig_hl.add_trace(_pgo.Scatter(x=_hl.index, y=_hl["pct_new_lows"],  name="% New 52w Lows",  line=dict(color="red")))
            fig_hl.update_layout(title="New 52w Highs vs Lows", template=DARK, height=300, yaxis_tickformat=".0%")
            st.plotly_chart(fig_hl, use_container_width=True)

        if not _maPct.empty:
            cols_ma = [c for c in _maPct.columns if c.startswith("pct_above_")]
            fig_ma = _pgo.Figure()
            for c in cols_ma:
                fig_ma.add_trace(_pgo.Scatter(x=_maPct.index, y=_maPct[c], name=c.replace("pct_above_", "% above ").upper()))
            fig_ma.add_hline(y=0.5, line_dash="dash", line_color="gray")
            fig_ma.update_layout(title="% of Universe Above Key Moving Averages", template=DARK, height=300, yaxis_tickformat=".0%")
            st.plotly_chart(fig_ma, use_container_width=True)

        if not _rsi_bt.empty:
            fig_rsi = _pgo.Figure()
            fig_rsi.add_trace(_pgo.Scatter(x=_rsi_bt.index, y=_rsi_bt["pct_above_threshold"], name="% above RSI 55", line=dict(color="green")))
            fig_rsi.add_trace(_pgo.Scatter(x=_rsi_bt.index, y=_rsi_bt["pct_below_threshold"], name="% below RSI 45", line=dict(color="red")))
            fig_rsi.update_layout(title="% of Universe — RSI Breadth", template=DARK, height=280, yaxis_tickformat=".0%")
            st.plotly_chart(fig_rsi, use_container_width=True)


if SHOW["ma_sector"]:
    with tab_ma_sector:
        st.subheader("🏭 Sector Performance & Drill-down")
        st.caption("Bar chart of sector returns over the chosen period. Pick any sector below to see its constituents.")
        if _univ_tickers and st.button(f"🏭 Compute sector performance ({_f_period})", type="primary", key="ma_sec_compute"):
            with st.spinner("Computing…"):
                _sp = _ma.sector_performance(DB_PATH, _univ_tickers, _f_period)
            st.session_state["ma_sec_result"] = _sp
        _sp = st.session_state.get("ma_sec_result", pd.DataFrame())
        if not _sp.empty:
            fig_s = _px.bar(
                _sp, x="sector", y="median_return",
                color="median_return", color_continuous_scale="RdYlGn",
                hover_data=["n_stocks","mean_return","pct_positive"],
                title=f"Sector median return — period {_f_period}",
            )
            fig_s.update_yaxes(tickformat=".1%")
            st.plotly_chart(fig_s, use_container_width=True)
            st.markdown("**Sector performance table**")
            st.dataframe(_sp, use_container_width=True, height=320,
                column_config={
                    "median_return": st.column_config.NumberColumn("Median Return", format="%.2%%"),
                    "mean_return":   st.column_config.NumberColumn("Mean Return", format="%.2%%"),
                    "pct_positive":  st.column_config.NumberColumn("% Positive", format="%.0%%"),
                })

            # Click-equivalent drill-down: pick a sector → see its constituents
            st.divider()
            st.markdown("**🔍 Drill into a sector**")
            _picked_sec = st.selectbox(
                "Pick a sector to see its constituent tickers",
                _sp["sector"].tolist(), key="ma_sec_pick",
            )
            if _picked_sec:
                _sec_tks = _filtered[_filtered["sector"] == _picked_sec]["ticker"].tolist()
                with st.spinner(f"Loading {len(_sec_tks)} tickers in {_picked_sec}…"):
                    _sec_screen = _ma.screener_table(DB_PATH, _sec_tks)
                if not _sec_screen.empty:
                    _sec_screen = _sec_screen.merge(_cls[["ticker","mcap_tier","region"]], on="ticker", how="left")
                    _sec_screen = _sec_screen.sort_values("m1_pct", ascending=False)
                    st.dataframe(_sec_screen, use_container_width=True, height=420,
                        column_config={
                            "weekly_pct":    st.column_config.NumberColumn("%Wk", format="%.2%%"),
                            "m1_pct":        st.column_config.NumberColumn("%1M", format="%.2%%"),
                            "q1_pct":        st.column_config.NumberColumn("%1Q", format="%.2%%"),
                            "y1_pct":        st.column_config.NumberColumn("%1Y", format="%.2%%"),
                            "market_cap":    st.column_config.NumberColumn("Mkt Cap", format="$%.0f"),
                            "daily_rsi":     st.column_config.NumberColumn("RSI", format="%.1f"),
                            "pct_above_200": st.column_config.NumberColumn("%>200DMA", format="%.2%%"),
                            "eps":           st.column_config.NumberColumn("EPS", format="%.2f"),
                            "roe":           st.column_config.NumberColumn("ROE", format="%.2%%"),
                        })


if SHOW["ma_relative"]:
    with tab_ma_relative:
        st.subheader("🎯 Relative Strength Leaderboard")
        st.caption("Each ticker's return minus benchmark return over the chosen period. Top of list = strongest outperformers.")
        _bench_r = st.text_input("Benchmark ticker", "SPY.US", key="ma_r_bench")
        _lb_r = {"1W":5,"1M":21,"3M":63,"6M":126,"YTD":252,"1Y":252,"3Y":756}.get(_f_period, 21)
        if _univ_tickers and st.button(f"🎯 Compute relative strength ({_f_period})", type="primary", key="ma_r_compute"):
            with st.spinner("Computing…"):
                _rs = _ma.relative_momentum(DB_PATH, _univ_tickers, _bench_r, _lb_r)
            st.session_state["ma_r_result"] = _rs
        _rs = st.session_state.get("ma_r_result", pd.DataFrame())
        if not _rs.empty:
            _rs = _rs.merge(_cls[["ticker","sector","mcap_tier","region"]], on="ticker", how="left")
            st.metric(f"Benchmark {_bench_r} return", f"{_rs['bench_return'].iloc[0]:.2%}")
            st.dataframe(_rs, use_container_width=True, height=600,
                column_config={
                    "return":       st.column_config.NumberColumn("Return", format="%.2%%"),
                    "bench_return": st.column_config.NumberColumn("Bench ret", format="%.2%%"),
                    "rel_strength": st.column_config.NumberColumn("RS", format="%.2%%"),
                })


if SHOW.get("ma_momentum"):
    import momentum as _mom
    with tab_ma_momentum:
        st.subheader("🚀 Momentum — Absolute · Relative · Dual")
        st.caption(
            "Three flavours of momentum on the filtered universe, plus the "
            "signal-science diagnostics a factor desk lives by. "
            "**Absolute** (time-series): is each name trending up on its own? "
            "**Relative** (cross-sectional): who's strongest vs peers? "
            "**Dual** (Antonacci): pick relative winners, hold only while their "
            "absolute momentum is positive, else rotate to a safe asset. "
            "**Diagnostics**: Information Coefficient, decile spread, decay — "
            "does this signal actually predict forward returns here?"
        )
        if not _univ_tickers:
            st.warning("No tickers in the filtered universe. Loosen the filters above.")
        else:
            _m_sub = st.tabs(["📈 Absolute", "🏁 Relative", "⚖️ Dual", "🔬 Signal Diagnostics"])

            # ── 📈 ABSOLUTE (time-series) momentum ───────────────────────────
            with _m_sub[0]:
                st.markdown("**Time-series momentum** — each ticker scored on its own "
                            "trailing return (12-1 style: most-recent month skipped to "
                            "dodge short-term reversal). Signal **IN** when it clears the hurdle.")
                _a1, _a2, _a3, _a4 = st.columns(4)
                _a_lbs = _a1.multiselect("Lookbacks (months)", [1, 3, 6, 9, 12], default=[1, 3, 6, 12],
                                         key="mom_a_lbs")
                _a_skip = _a2.number_input("Skip (months)", 0, 3, 1, key="mom_a_skip")
                _a_voladj = _a3.toggle("Vol-adjust", value=False, key="mom_a_vol",
                                       help="Score = return / realised vol (a momentum Sharpe). More robust.")
                _a_cash = _a4.text_input("Cash hurdle ticker", "BIL.US", key="mom_a_cash",
                                         help="Absolute-momentum hurdle = this asset's trailing return (e.g. T-bill ETF BIL.US). Blank → 0%.")
                if st.button("📈 Compute absolute momentum", type="primary", key="mom_a_go"):
                    _lbs = tuple(int(x) * 21 for x in (_a_lbs or [12]))
                    with st.spinner(f"Scoring {len(_univ_tickers)} tickers…"):
                        st.session_state["mom_a_res"] = _mom.absolute_momentum(
                            DB_PATH, _univ_tickers, lookbacks=_lbs, skip=int(_a_skip) * 21,
                            vol_adjust=_a_voladj, cash_ticker=(_a_cash.strip() or None))
                _ar = st.session_state.get("mom_a_res", pd.DataFrame())
                if not _ar.empty:
                    _n_in = int((_ar["signal"] == "IN").sum())
                    _c1, _c2, _c3 = st.columns(3)
                    _c1.metric("Names IN (trend up)", f"{_n_in}/{len(_ar)}")
                    _c2.metric("Breadth (% IN)", f"{_n_in/max(len(_ar),1):.0%}")
                    _c3.metric("Hurdle", f"{_ar['hurdle'].iloc[0]:.2%}")
                    _ar2 = _ar.merge(_cls[["ticker", "sector", "region", "mcap_tier"]], on="ticker", how="left")
                    _ccfg = {c: st.column_config.NumberColumn(c.replace("mom_", "%").replace("_", " "), format="%.2%%")
                             for c in _ar2.columns if c.startswith("mom_")}
                    _ccfg["gate_return"] = st.column_config.NumberColumn("Gate ret", format="%.2%%")
                    _ccfg["blended_z"]   = st.column_config.NumberColumn("Blended z", format="%.2f")
                    _ccfg["hurdle"]      = st.column_config.NumberColumn("Hurdle", format="%.2%%")
                    st.dataframe(_ar2, use_container_width=True, height=480, column_config=_ccfg)
                    st.download_button("⬇️ CSV", _ar2.to_csv(index=False), "absolute_momentum.csv", "text/csv",
                                       key="mom_a_dl")

            # ── 🏁 RELATIVE (cross-sectional) momentum ───────────────────────
            with _m_sub[1]:
                st.markdown("**Cross-sectional momentum** — rank the whole universe by "
                            "trailing return; top decile = strongest relative strength.")
                _r1, _r2, _r3, _r4 = st.columns(4)
                _r_lb = _r1.selectbox("Lookback (months)", [1, 3, 6, 9, 12], index=4, key="mom_r_lb")
                _r_skip = _r2.number_input("Skip (months)", 0, 3, 1, key="mom_r_skip")
                _r_voladj = _r3.toggle("Vol-adjust", value=False, key="mom_r_vol")
                _r_topn = _r4.number_input("Top N", 1, 200, 20, key="mom_r_topn")
                if st.button("🏁 Rank universe", type="primary", key="mom_r_go"):
                    with st.spinner(f"Ranking {len(_univ_tickers)} tickers…"):
                        st.session_state["mom_r_res"] = _mom.relative_momentum_ranked(
                            DB_PATH, _univ_tickers, lookback=int(_r_lb) * 21,
                            skip=int(_r_skip) * 21, vol_adjust=_r_voladj, top_n=int(_r_topn))
                _rr = st.session_state.get("mom_r_res", pd.DataFrame())
                if not _rr.empty:
                    _rr2 = _rr.merge(_cls[["ticker", "sector", "region", "mcap_tier"]], on="ticker", how="left")
                    _topdf = _rr2[_rr2["selected"]]
                    fig_r = _px.bar(_topdf, x="ticker", y="score", color="decile",
                                    color_continuous_scale="RdYlGn_r",
                                    title=f"Top {len(_topdf)} by relative momentum (decile 1 = strongest)")
                    fig_r.update_layout(template=DARK, height=340)
                    st.plotly_chart(fig_r, use_container_width=True)
                    st.dataframe(_rr2, use_container_width=True, height=460, column_config={
                        "score":      st.column_config.NumberColumn("Score", format="%.2%%" if not _r_voladj else "%.2f"),
                        "percentile": st.column_config.NumberColumn("Pctile", format="%.0%%"),
                    })
                    st.download_button("⬇️ CSV", _rr2.to_csv(index=False), "relative_momentum.csv", "text/csv",
                                       key="mom_r_dl")

            # ── ⚖️ DUAL momentum ─────────────────────────────────────────────
            with _m_sub[2]:
                st.markdown("**Dual momentum (Antonacci)** — relative momentum picks the "
                            "winners; absolute momentum decides whether to hold them or "
                            "rotate to a safe asset. Risk-on only when winners are *also* "
                            "trending up on their own.")
                _d1, _d2, _d3 = st.columns(3)
                _d_lb = _d1.selectbox("Lookback (months)", [3, 6, 9, 12], index=3, key="mom_d_lb")
                _d_skip = _d2.number_input("Skip (months)", 0, 3, 1, key="mom_d_skip")
                _d_topn = _d3.number_input("Top N risky", 1, 20, 3, key="mom_d_topn")
                _d4, _d5 = st.columns(2)
                _d_safe = _d4.text_input("Safe assets (CSV)", "TLT.US,IEF.US,BIL.US", key="mom_d_safe",
                                         help="Risk-off destinations — bonds / cash. Best by absolute momentum is chosen.")
                _d_cash = _d5.text_input("Cash hurdle ticker", "BIL.US", key="mom_d_cash")
                if st.button("⚖️ Run dual momentum", type="primary", key="mom_d_go"):
                    _safe = [s.strip() for s in _d_safe.split(",") if s.strip()]
                    with st.spinner("Selecting…"):
                        st.session_state["mom_d_res"] = _mom.dual_momentum(
                            DB_PATH, _univ_tickers, _safe, lookback=int(_d_lb) * 21,
                            skip=int(_d_skip) * 21, top_n=int(_d_topn),
                            cash_ticker=(_d_cash.strip() or None))
                _dr = st.session_state.get("mom_d_res")
                if _dr is not None:
                    _regime = _dr["regime"]
                    _badge = {"RISK-ON": "🟢", "RISK-OFF": "🔴", "MIXED": "🟡"}.get(_regime, "⚪")
                    _g1, _g2 = st.columns([1, 2])
                    _g1.metric("Regime", f"{_badge} {_regime}")
                    _g2.metric("Absolute hurdle", f"{_dr['hurdle']:.2%}")
                    _picks = _dr["picks"]
                    if not _picks.empty:
                        st.markdown("**Selected legs** (relative pick → absolute gate → held):")
                        st.dataframe(_picks, use_container_width=True, column_config={
                            "score":      st.column_config.NumberColumn("Rel score", format="%.2%%"),
                            "abs_return": st.column_config.NumberColumn("Abs ret",   format="%.2%%"),
                        })
                    _alloc = _dr.get("allocation", {})
                    if _alloc:
                        _adf = pd.DataFrame({"ticker": list(_alloc.keys()), "weight": list(_alloc.values())})
                        fig_d = _px.pie(_adf, names="ticker", values="weight",
                                        title="Dual-momentum allocation (equal-weight held legs)", hole=0.45)
                        fig_d.update_layout(template=DARK, height=340)
                        st.plotly_chart(fig_d, use_container_width=True)
                    else:
                        st.info("Fully risk-off — no risky leg cleared the absolute hurdle, and no safe asset resolved.")

            # ── 🔬 SIGNAL DIAGNOSTICS (IC / decile spread / decay) ───────────
            with _m_sub[3]:
                st.markdown("**Does momentum actually predict forward returns in this "
                            "universe?** We score every month-end, then measure the rank "
                            "correlation (Information Coefficient) with the *subsequent* "
                            "month's return — strictly walk-forward, no look-ahead.")
                _x1, _x2, _x3 = st.columns(3)
                _x_lb = _x1.selectbox("Lookback (months)", [3, 6, 9, 12], index=3, key="mom_x_lb")
                _x_skip = _x2.number_input("Skip (months)", 0, 3, 1, key="mom_x_skip")
                _x_years = _x3.number_input("History (years)", 2, 15, 6, key="mom_x_years")
                if st.button("🔬 Run diagnostics", type="primary", key="mom_x_go"):
                    with st.spinner("Walk-forward IC across history…"):
                        st.session_state["mom_x_ic"] = _mom.momentum_ic(
                            DB_PATH, _univ_tickers, lookback_months=int(_x_lb),
                            skip_months=int(_x_skip), forward_months=1, years=int(_x_years))
                        st.session_state["mom_x_decay"] = _mom.ic_decay(
                            DB_PATH, _univ_tickers, lookback_months=int(_x_lb),
                            skip_months=int(_x_skip), horizons=(1, 3, 6, 12), years=int(_x_years))
                _ic = st.session_state.get("mom_x_ic")
                _decay = st.session_state.get("mom_x_decay", pd.DataFrame())
                if _ic is not None and _ic["n_periods"] > 0:
                    _k1, _k2, _k3, _k4 = st.columns(4)
                    _k1.metric("Mean IC", f"{_ic['mean_ic']:+.3f}",
                               help="Spearman corr of momentum score vs next-month return. >0.03 is a usable signal; institutional factors run 0.02–0.06.")
                    _k2.metric("IC IR", f"{_ic['ic_ir']:+.2f}" if _ic['ic_ir'] == _ic['ic_ir'] else "—",
                               help="mean(IC)/std(IC) — the consistency of the edge. >0.5 is strong.")
                    _k3.metric("Hit rate", f"{_ic['hit_rate']:.0%}", help="Fraction of months with positive IC.")
                    _k4.metric("Decile spread", f"{_ic['mean_decile_spread']:+.2%}" if _ic['mean_decile_spread'] == _ic['mean_decile_spread'] else "—",
                               help="Avg top-decile minus bottom-decile forward return.")
                    if _ic['mean_ic'] < 0:
                        st.warning("⚠️ Mean IC is **negative** in this universe/window — momentum is *reversing* here. "
                                   "Common in small or low-breadth samples. Widen the universe or lengthen history before trusting it.")
                    _ics = _ic["ic_series"]
                    if len(_ics) > 1:
                        fig_ic = _pgo.Figure()
                        fig_ic.add_trace(_pgo.Bar(x=_ics.index, y=_ics.values,
                                                  marker_color=["#00c9a7" if v > 0 else "#d62728" for v in _ics.values],
                                                  name="Monthly IC"))
                        fig_ic.add_trace(_pgo.Scatter(x=_ics.index, y=_ics.rolling(6).mean(),
                                                      name="6M avg IC", line=dict(color="#f0c808")))
                        fig_ic.add_hline(y=0, line_color="gray")
                        fig_ic.update_layout(title="Information Coefficient over time", template=DARK, height=300)
                        st.plotly_chart(fig_ic, use_container_width=True)
                    if not _decay.empty:
                        fig_dc = _px.bar(_decay, x="forward_months", y="mean_ic",
                                         title="IC decay — edge vs forward horizon (months)",
                                         color="mean_ic", color_continuous_scale="RdYlGn")
                        fig_dc.add_hline(y=0, line_color="gray")
                        fig_dc.update_layout(template=DARK, height=300)
                        st.plotly_chart(fig_dc, use_container_width=True)
                        st.dataframe(_decay, use_container_width=True, column_config={
                            "mean_ic":            st.column_config.NumberColumn("Mean IC", format="%.3f"),
                            "ic_ir":              st.column_config.NumberColumn("IC IR", format="%.2f"),
                            "mean_decile_spread": st.column_config.NumberColumn("Decile spread", format="%.2%%"),
                        })
                elif _ic is not None:
                    st.info("Not enough month-end history in this universe for diagnostics. "
                            "Widen the universe or reduce the lookback/skip.")


if SHOW.get("ma_portfolio"):
    import portfolio as _pf
    import momentum as _mom2
    with tab_ma_portfolio:
        st.subheader("🧱 Portfolio Construction")
        st.caption(
            "The institutional middle layer: turn a **signal** into **constrained "
            "position weights** with a real risk model. The momentum ranking gives "
            "expected-return scores; an optimiser (risk-parity, min-variance, "
            "max-Sharpe, …) sizes them; the constraints engine caps positions and "
            "sectors; and the ex-ante risk report shows where your risk actually lives "
            "— *before* you trade."
        )
        if not _univ_tickers:
            st.warning("No tickers in the filtered universe. Loosen the filters above.")
        else:
            _p1, _p2, _p3, _p4 = st.columns(4)
            _p_method = _p1.selectbox(
                "Weighting", list(_pf.WEIGHTING_METHODS), index=3, key="pf_method",
                help="risk_parity = equal risk per name · min_variance = lowest vol · "
                     "max_sharpe = uses momentum score as expected return · "
                     "score = signal-proportional · inverse_vol = risk-weighted.")
            _p_cov = _p2.selectbox("Risk model (covariance)",
                                   ["ledoit_wolf", "sample", "diagonal"], index=0, key="pf_cov",
                                   help="Ledoit-Wolf shrinkage = well-conditioned, the institutional default.")
            _p_topn = _p3.number_input("Top N by momentum", 2, 100, 15, key="pf_topn")
            _p_lb = _p4.selectbox("Signal lookback (months)", [3, 6, 9, 12], index=3, key="pf_lb")
            _p5, _p6, _p7, _p8 = st.columns(4)
            _p_maxw = _p5.slider("Max position", 0.05, 1.0, 0.20, 0.05, key="pf_maxw")
            _p_minw = _p6.slider("Min position (drop dust)", 0.0, 0.05, 0.01, 0.005, key="pf_minw")
            _p_secap = _p7.slider("Max sector weight", 0.10, 1.0, 1.0, 0.05, key="pf_secap",
                                  help="1.0 = no sector cap.")
            _p_covlb = _p8.selectbox("Covariance lookback (days)", [126, 252, 504], index=1, key="pf_covlb")
            _p_voladj = st.toggle("Vol-adjust momentum score", value=False, key="pf_voladj")

            if st.button("🧱 Build portfolio", type="primary", key="pf_go"):
                with st.spinner(f"Ranking + optimising {len(_univ_tickers)} candidates…"):
                    _rank = _mom2.relative_momentum_ranked(
                        DB_PATH, _univ_tickers, lookback=int(_p_lb) * 21,
                        vol_adjust=_p_voladj, top_n=int(_p_topn))
                    if _rank.empty:
                        st.session_state["pf_res"] = {"error": "No momentum scores — universe lacks history."}
                    else:
                        _scores = dict(zip(_rank["ticker"], _rank["score"]))
                        st.session_state["pf_res"] = _pf.construct_portfolio(
                            DB_PATH, _scores, method=_p_method, cov_method=_p_cov,
                            lookback=int(_p_covlb), top_n=int(_p_topn),
                            max_weight=float(_p_maxw), min_weight=float(_p_minw),
                            sector_cap=(None if _p_secap >= 1.0 else float(_p_secap)))

            _res = st.session_state.get("pf_res")
            if _res is not None:
                if "error" in _res:
                    st.error(f"⚠️ {_res['error']}")
                else:
                    _rep = _res["report"]
                    _w = _res["weights"]
                    _k1, _k2, _k3, _k4, _k5 = st.columns(5)
                    _k1.metric("Holdings", _res["n_assets"])
                    _k2.metric("Ann. volatility", f"{_rep['port_vol_annual']:.1%}",
                               help="Predicted (ex-ante) portfolio volatility from the risk model.")
                    _k3.metric("Diversification", f"{_rep['diversification_ratio']:.2f}",
                               help="Weighted-avg vol ÷ portfolio vol. Higher = better diversified.")
                    _k4.metric("Effective N", f"{_rep['effective_n']:.1f}",
                               help="1/HHI — effective number of independent bets.")
                    _k5.metric("1-day 95% VaR", f"{_rep['var_95_1d']:.2%}",
                               help="Parametric value-at-risk: expected worst daily loss at 95%.")
                    st.caption(f"Risk model: **{_res['cov_method']}** "
                               f"(shrinkage {_res['shrinkage']:.2f}) · "
                               f"weighting: **{_res['method']}** · "
                               f"top-5 concentration {_rep['top5_weight']:.0%}"
                               + (f" · ⚠️ {len(_res['dropped'])} dropped (no history)" if _res['dropped'] else ""))

                    _cc1, _cc2 = st.columns([1, 1])
                    with _cc1:
                        _wdf = _w.reset_index(); _wdf.columns = ["ticker", "weight"]
                        fig_w = _px.bar(_wdf, x="weight", y="ticker", orientation="h",
                                        title="Target weights", color="weight",
                                        color_continuous_scale="Blues")
                        fig_w.update_layout(template=DARK, height=420,
                                            yaxis={"categoryorder": "total ascending"})
                        st.plotly_chart(fig_w, use_container_width=True)
                    with _cc2:
                        _con = _rep["contributions"]
                        fig_r = _px.bar(_con, x="pct_risk", y="ticker", orientation="h",
                                        title="Risk contribution (% of total)", color="pct_risk",
                                        color_continuous_scale="Reds")
                        fig_r.update_layout(template=DARK, height=420,
                                            yaxis={"categoryorder": "total ascending"},
                                            xaxis_tickformat=".0%")
                        st.plotly_chart(fig_r, use_container_width=True)

                    _disp = _con.merge(_cls[["ticker", "sector", "region"]], on="ticker", how="left")
                    st.dataframe(_disp, use_container_width=True, height=360, column_config={
                        "weight":            st.column_config.NumberColumn("Weight", format="%.2%%"),
                        "vol":               st.column_config.NumberColumn("Ann. vol", format="%.1%%"),
                        "risk_contribution": st.column_config.NumberColumn("Risk contrib", format="%.4f"),
                        "pct_risk":          st.column_config.NumberColumn("% risk", format="%.1%%"),
                    })
                    st.download_button("⬇️ Weights CSV", _w.reset_index().to_csv(index=False),
                                       "portfolio_weights.csv", "text/csv", key="pf_dl")
                    st.info("💡 **Read the two charts together.** If a name's risk-contribution bar "
                            "is far bigger than its weight bar, it's a hidden risk concentration — "
                            "exactly what risk-parity equalises and naive weighting hides.")


if SHOW.get("ma_risk"):
    import risk_engine as _re
    with tab_ma_risk:
        st.subheader("📉 Risk Analytics")
        st.caption(
            "Pillar 4 — the path- and tail-aware view a covariance number can't "
            "give you. **Tail risk** (historical / Gaussian / Cornish-Fisher VaR & "
            "Expected Shortfall), **drawdown analytics** (the lived peak-to-trough "
            "experience), **factor exposures** (is your alpha just leveraged market / "
            "size / value beta?), and **historical stress tests** (what today's book "
            "would have lost in past crises)."
        )
        _rpf = st.session_state.get("pf_res")
        if _rpf and "error" not in _rpf and "weights" in _rpf:
            _rk_w = _rpf["weights"]
            _rsrc = f"Portfolio tab build ({len(_rk_w)} names, {_rpf['method']})"
        elif _univ_tickers:
            _rn = min(15, len(_univ_tickers))
            _rk_w = pd.Series(np.repeat(1.0 / _rn, _rn), index=_univ_tickers[:_rn])
            _rsrc = f"Equal-weight top {_rn} of filtered universe"
        else:
            _rk_w = pd.Series(dtype=float); _rsrc = None

        if _rk_w.empty:
            st.warning("No weights available. Build a portfolio in 🧱 Portfolio, "
                       "or widen the filters above.")
        else:
            st.info(f"📊 **Weights source:** {_rsrc}")
            _rc1, _rc2 = st.columns(2)
            _rk_lb = _rc1.selectbox("Lookback (trading days)", [252, 504, 756, 1260],
                                    index=2, key="rk_lb")
            _rk_opt = _rc2.toggle("Include bond/gold factors", value=False, key="rk_opt",
                                  help="Adds AGG (rates) and GLD (gold) to the factor set.")
            if st.button("📉 Run risk analytics", type="primary", key="rk_go"):
                with st.spinner("Computing tail risk, drawdowns, factor betas, stress…"):
                    st.session_state["rk_res"] = _re.risk_summary(
                        DB_PATH, _rk_w, lookback_days=int(_rk_lb),
                        include_optional_factors=_rk_opt)

            _rkr = st.session_state.get("rk_res")
            if _rkr is not None:
                if "error" in _rkr:
                    st.error(f"⚠️ {_rkr['error']}")
                else:
                    _m1, _m2, _m3, _m4, _m5 = st.columns(5)
                    _m1.metric("Ann. return", f"{_rkr['ann_return']:.1%}")
                    _m2.metric("Ann. volatility", f"{_rkr['ann_vol']:.1%}")
                    _m3.metric("Sharpe", f"{_rkr['sharpe']:.2f}")
                    _dd = _rkr["drawdown"]
                    _m4.metric("Max drawdown", f"{_dd['max_drawdown']:.1%}")
                    _m5.metric("Vol regime", f"{_rkr['vol_percentile']:.0%}-ile",
                               help="Current 21-day realised vol vs its own trailing "
                                    "distribution. High = stormy right now.")

                    _rt1, _rt2, _rt3, _rt4 = st.tabs(
                        ["🎢 Drawdown", "🪙 Tail Risk", "🧬 Factor Exposures", "💥 Stress Tests"])

                    # Drawdown
                    with _rt1:
                        _dser = _dd["drawdown_series"]
                        if not _dser.empty:
                            fig_dd = _pgo.Figure()
                            fig_dd.add_trace(_pgo.Scatter(
                                x=_dser.index, y=_dser, fill="tozeroy",
                                line=dict(color="#d62728"), name="Drawdown"))
                            fig_dd.update_layout(template=DARK, height=340,
                                                 title="Underwater curve",
                                                 yaxis_tickformat=".0%")
                            st.plotly_chart(fig_dd, use_container_width=True)
                        _d1, _d2, _d3, _d4 = st.columns(4)
                        _d1.metric("Calmar", f"{_dd['calmar']:.2f}" if _dd['calmar'] == _dd['calmar'] else "—",
                                   help="CAGR ÷ |max drawdown|. Return earned per unit of worst pain.")
                        _d2.metric("Time underwater", f"{_dd['time_underwater_pct']:.0%}")
                        _d3.metric("Ulcer index", f"{_dd['ulcer_index']:.3f}",
                                   help="RMS drawdown — penalises deep AND long drawdowns.")
                        _d4.metric("Recovery", f"{_dd['recovery_days']:.0f}d"
                                   if _dd['recovery_days'] == _dd['recovery_days'] else "not yet")
                        st.caption(f"Worst drawdown: peak **{_dd['peak_date']}** → trough "
                                   f"**{_dd['trough_date']}** → recovered "
                                   f"**{_dd['recovery_date'] or 'not yet'}**. "
                                   f"Currently {_dd['current_drawdown']:.1%} off the high.")

                    # Tail risk
                    with _rt2:
                        _tr = _rkr["tail"]
                        _tbl = _tr["table"].copy()
                        st.markdown("**1-day Value-at-Risk & Expected Shortfall** "
                                    "(loss as % of portfolio, three estimators)")
                        st.dataframe(_tbl, use_container_width=True, hide_index=True,
                                     column_config={
                            "confidence":         st.column_config.NumberColumn("Confidence", format="%.0%%"),
                            "hist_var":           st.column_config.NumberColumn("Historical VaR", format="%.2%%"),
                            "hist_es":            st.column_config.NumberColumn("Hist. ES (CVaR)", format="%.2%%"),
                            "gaussian_var":       st.column_config.NumberColumn("Gaussian VaR", format="%.2%%"),
                            "cornish_fisher_var": st.column_config.NumberColumn("Cornish-Fisher VaR", format="%.2%%"),
                                     })
                        _t1, _t2, _t3 = st.columns(3)
                        _t1.metric("Skew", f"{_tr['skew']:.2f}",
                                   help="Negative = crash-prone left tail.")
                        _t2.metric("Excess kurtosis", f"{_tr['excess_kurtosis']:.1f}",
                                   help="0 = normal. High = fat tails / outlier days.")
                        _t3.metric("Daily vol", f"{_tr['daily_vol']:.2%}")
                        if not _tr.get("cf_reliable", True):
                            st.warning("⚠️ Returns are strongly non-normal (extreme kurtosis) — "
                                       "the Cornish-Fisher figure is bounded to its validity region "
                                       "and should be read as indicative. Trust **historical ES** here.")
                        else:
                            st.caption("Cornish-Fisher adjusts the Gaussian quantile for the "
                                       "realised skew & fat tails — usually the most honest "
                                       "parametric tail estimate.")

                    # Factor exposures
                    with _rt3:
                        _fx = _rkr["factors"]
                        if _fx["betas"].empty:
                            st.info("Not enough overlapping history with the factor proxies "
                                    "(SPY / IWM / IWD / IWF) to estimate exposures.")
                        else:
                            _f1, _f2, _f3 = st.columns(3)
                            _f1.metric("R² (systematic)", f"{_fx['r_squared']:.0%}",
                                       help="Share of portfolio variance explained by the factors. "
                                            "High = your returns are mostly factor beta, not alpha.")
                            _f2.metric("Annualised alpha", f"{_fx['alpha_annual']:.2%}",
                                       help="Intercept — return not explained by factor exposure.")
                            _f3.metric("Idiosyncratic vol", f"{_fx['idiosyncratic_vol_annual']:.1%}",
                                       help="Annualised vol of the residual (stock-specific) risk.")
                            _bt = _fx["betas"]
                            fig_b = _px.bar(_bt, x="beta", y="factor", orientation="h",
                                            color="beta", color_continuous_scale="RdBu",
                                            title="Factor betas")
                            fig_b.update_layout(template=DARK, height=300)
                            st.plotly_chart(fig_b, use_container_width=True)
                            st.dataframe(_bt, use_container_width=True, hide_index=True,
                                         column_config={
                                "beta":     st.column_config.NumberColumn("Beta", format="%.3f"),
                                "t_stat":   st.column_config.NumberColumn("t-stat", format="%.1f"),
                                "var_contribution_pct": st.column_config.NumberColumn(
                                    "% of variance", format="%.1%%"),
                                         })
                            st.caption("|t-stat| > 2 ≈ statistically significant exposure. "
                                       "Factors: market = SPY · size = IWM−SPY · value = IWD−IWF.")

                    # Stress tests
                    with _rt4:
                        _ss = _rkr["stress"]
                        if _ss.empty:
                            st.info("No stress-window overlap for these names.")
                        else:
                            fig_s = _px.bar(_ss, x="scenario", y="port_return",
                                            color="port_return", color_continuous_scale="RdYlGn",
                                            title="Hypothetical P&L of today's weights in past crises")
                            fig_s.update_layout(template=DARK, height=340, yaxis_tickformat=".0%")
                            st.plotly_chart(fig_s, use_container_width=True)
                            st.dataframe(_ss, use_container_width=True, hide_index=True,
                                         column_config={
                                "port_return":  st.column_config.NumberColumn("Return", format="%.1%%"),
                                "worst_day":    st.column_config.NumberColumn("Worst day", format="%.1%%"),
                                "max_drawdown": st.column_config.NumberColumn("Max DD", format="%.1%%"),
                                "coverage":     st.column_config.NumberColumn("Data coverage", format="%.0%%"),
                                         })
                            if (_ss["coverage"] < 0.999).any():
                                st.caption("⚠️ **Coverage < 100%** for some windows: names that "
                                           "didn't exist then are excluded and weights renormalised — "
                                           "the loss for newer books is understated.")


if SHOW.get("ma_attribution"):
    import attribution as _attr
    with tab_ma_attribution:
        st.subheader("📊 Attribution & Monitoring")
        st.caption(
            "Pillar 6 — closes the loop. The other tabs say what to hold and what "
            "could go wrong; this one explains where the return **actually came from** "
            "and watches for the edge going stale. **Contribution** (per-name & "
            "per-sector P&L), **vs Benchmark** (active return, tracking error, info "
            "ratio, alpha, up/down capture), **Brinson-Fachler** (allocation vs "
            "selection vs interaction), and a **rolling monitor** for decay detection."
        )
        _apf = st.session_state.get("pf_res")
        if _apf and "error" not in _apf and "weights" in _apf:
            _at_w = _apf["weights"]
            _asrc = f"Portfolio tab build ({len(_at_w)} names, {_apf['method']})"
        elif _univ_tickers:
            _an = min(15, len(_univ_tickers))
            _at_w = pd.Series(np.repeat(1.0 / _an, _an), index=_univ_tickers[:_an])
            _asrc = f"Equal-weight top {_an} of filtered universe"
        else:
            _at_w = pd.Series(dtype=float); _asrc = None

        if _at_w.empty:
            st.warning("No weights available. Build a portfolio in 🧱 Portfolio, "
                       "or widen the filters above.")
        else:
            st.info(f"📊 **Weights source:** {_asrc}")
            _ac1, _ac2, _ac3 = st.columns([2, 2, 2])
            _at_bench = _ac1.text_input("Benchmark ticker", value=_attr.DEFAULT_BENCHMARK,
                                        key="attr_bench",
                                        help="Active return, beta, alpha & capture are measured "
                                             "against this. Default SPY (US large-cap).")
            _at_lb = _ac2.selectbox("Lookback (trading days)", [252, 504, 756, 1260],
                                    index=1, key="attr_lb")
            _at_grp = _ac3.selectbox("Group attribution by", ["sector", "industry", "mcap_tier"],
                                     index=0, key="attr_grp",
                                     help="The dimension the Brinson and contribution tables roll up to.")
            if st.button("📊 Run attribution", type="primary", key="attr_go"):
                with st.spinner("Decomposing contributions, benchmark stats, Brinson, rolling…"):
                    st.session_state["attr_res"] = _attr.attribution_summary(
                        DB_PATH, _at_w, benchmark=_at_bench.strip() or _attr.DEFAULT_BENCHMARK,
                        lookback_days=int(_at_lb), group_by=_at_grp)
                    st.session_state["attr_grp_used"] = _at_grp

            _atr = st.session_state.get("attr_res")
            if _atr is not None:
                if "error" in _atr:
                    st.error(f"⚠️ {_atr['error']}")
                else:
                    _grp_used = st.session_state.get("attr_grp_used", "sector")
                    _con = _atr["contributions"]
                    _bmk = _atr["benchmark_relative"]
                    _brn = _atr["brinson"]
                    _rol = _atr["rolling"]

                    _h1, _h2, _h3, _h4 = st.columns(4)
                    _h1.metric("Period return", f"{_con['portfolio_return']:.1%}",
                               help="Buy-and-hold return of these weights over the lookback.")
                    _h2.metric("Active vs bench", f"{_bmk['active_return_annual']:+.1%}",
                               help=f"Annualised return over {_bmk['benchmark']}.")
                    _h3.metric("Info ratio", f"{_bmk['information_ratio']:.2f}"
                               if _bmk['information_ratio'] == _bmk['information_ratio'] else "—",
                               help="Active return ÷ tracking error. >0.5 is good, >1 is excellent.")
                    _h4.metric("Beta", f"{_bmk['beta']:.2f}"
                               if _bmk['beta'] == _bmk['beta'] else "—",
                               help=f"Sensitivity to {_bmk['benchmark']} moves.")

                    _att1, _att2, _att3, _att4 = st.tabs(
                        ["💰 Contributions", "🎯 vs Benchmark", "🧩 Brinson", "📡 Rolling Monitor"])

                    # 1 — Return contributions
                    with _att1:
                        _by = _con["by_name"]
                        if _by.empty:
                            st.info("No covered names over this window.")
                        else:
                            st.caption(f"Buy-and-hold identity: **Σ contribution = "
                                       f"{_con['portfolio_return']:.2%}** (exact). "
                                       f"Coverage **{_con['coverage']:.0%}** of book weight.")
                            fig_c = _px.bar(_by, x="contribution", y="ticker", orientation="h",
                                            color="contribution", color_continuous_scale="RdYlGn",
                                            title="Contribution to return, by name")
                            fig_c.update_layout(template=DARK, height=max(300, 22 * len(_by)),
                                                yaxis=dict(autorange="reversed"),
                                                xaxis_tickformat=".1%")
                            st.plotly_chart(fig_c, use_container_width=True)
                            st.dataframe(_by, use_container_width=True, hide_index=True,
                                         column_config={
                                "weight":       st.column_config.NumberColumn("Weight", format="%.1%%"),
                                "asset_return": st.column_config.NumberColumn("Asset return", format="%.1%%"),
                                "contribution": st.column_config.NumberColumn("Contribution", format="%.2%%"),
                                         })
                            _bg = _con["by_group"]
                            if _bg is not None and not _bg.empty:
                                st.markdown(f"**By {_grp_used}**")
                                st.dataframe(_bg, use_container_width=True, hide_index=True,
                                             column_config={
                                    "weight":       st.column_config.NumberColumn("Weight", format="%.1%%"),
                                    "contribution": st.column_config.NumberColumn("Contribution", format="%.2%%"),
                                             })

                    # 2 — Benchmark-relative
                    with _att2:
                        if _bmk["n_obs"] < 30:
                            st.info(f"Not enough overlapping history with {_bmk['benchmark']} "
                                    "to compute active statistics.")
                        else:
                            _v1, _v2, _v3 = st.columns(3)
                            _v1.metric("Tracking error", f"{_bmk['tracking_error']:.1%}",
                                       help="Annualised vol of (portfolio − benchmark).")
                            _v2.metric("Annualised alpha", f"{_bmk['alpha_annual']:+.2%}",
                                       help="Return not explained by benchmark beta.")
                            _v3.metric("Correlation", f"{_bmk['correlation']:.2f}")
                            _v4, _v5, _v6 = st.columns(3)
                            _v4.metric("Up capture", f"{_bmk['up_capture']:.0%}"
                                       if _bmk['up_capture'] == _bmk['up_capture'] else "—",
                                       help="Share of benchmark's UP move you capture. >100% = amplify gains.")
                            _v5.metric("Down capture", f"{_bmk['down_capture']:.0%}"
                                       if _bmk['down_capture'] == _bmk['down_capture'] else "—",
                                       help="Share of benchmark's DOWN move you suffer. <100% = cushion losses.")
                            _v6.metric("Portfolio CAGR", f"{_bmk['port_cagr']:.1%}",
                                       help=f"vs benchmark {_bmk['bench_cagr']:.1%}.")
                            st.caption(
                                f"Over **{_bmk['n_obs']}** overlapping days vs **{_bmk['benchmark']}**. "
                                "A great active book has **up-capture > down-capture** (asymmetric: "
                                "rides rallies, ducks drawdowns) and a **positive information ratio**.")

                    # 3 — Brinson-Fachler
                    with _att3:
                        _bt = _brn["table"]
                        if _bt.empty:
                            st.info("Not enough classified names to run a Brinson decomposition.")
                        else:
                            _tot = _brn["totals"]
                            st.caption(
                                f"Active return **{_brn['active_return']:+.2%}** vs an equal-weight "
                                f"book over the same names, split into where it came from. "
                                f"Identity: allocation + selection + interaction = total.")
                            _g1, _g2, _g3, _g4 = st.columns(4)
                            _g1.metric("Allocation", f"{_tot['allocation']:+.2%}",
                                       help="Value from over/under-weighting the right groups.")
                            _g2.metric("Selection", f"{_tot['selection']:+.2%}",
                                       help="Value from picking the right names within a group.")
                            _g3.metric("Interaction", f"{_tot['interaction']:+.2%}")
                            _g4.metric("Total active", f"{_tot['total']:+.2%}")
                            _bm = _bt.melt(id_vars="group",
                                           value_vars=["allocation", "selection", "interaction"],
                                           var_name="effect", value_name="value")
                            fig_br = _px.bar(_bm, x="value", y="group", color="effect",
                                             orientation="h", barmode="relative",
                                             title=f"Active return by {_grp_used}: allocation vs selection")
                            fig_br.update_layout(template=DARK, height=max(320, 30 * len(_bt)),
                                                 xaxis_tickformat=".1%")
                            st.plotly_chart(fig_br, use_container_width=True)
                            st.dataframe(_bt, use_container_width=True, hide_index=True,
                                         column_config={
                                "port_weight":  st.column_config.NumberColumn("Port wt", format="%.1%%"),
                                "bench_weight": st.column_config.NumberColumn("Bench wt", format="%.1%%"),
                                "port_return":  st.column_config.NumberColumn("Port ret", format="%.1%%"),
                                "bench_return": st.column_config.NumberColumn("Bench ret", format="%.1%%"),
                                "allocation":   st.column_config.NumberColumn("Allocation", format="%.2%%"),
                                "selection":    st.column_config.NumberColumn("Selection", format="%.2%%"),
                                "interaction":  st.column_config.NumberColumn("Interaction", format="%.2%%"),
                                "total":        st.column_config.NumberColumn("Total", format="%.2%%"),
                                         })

                    # 4 — Rolling monitor
                    with _att4:
                        if _rol is None or _rol.empty:
                            st.info("Not enough history for a rolling monitor.")
                        else:
                            st.caption("63-day rolling diagnostics. A **downward drift** in rolling "
                                       "Sharpe or a **rising** rolling vol / tracking error is how "
                                       "strategy decay shows up before it hits the bottom line.")
                            _rcfg = [("rolling_sharpe", "Rolling Sharpe (63d)", "#00c9a7", None),
                                     ("rolling_vol", "Rolling volatility (ann.)", "#f28e2b", ".0%"),
                                     ("rolling_beta", "Rolling beta", "#9467bd", None),
                                     ("rolling_tracking_error", "Rolling tracking error (ann.)", "#d62728", ".0%")]
                            for _col, _ttl, _clr, _fmt in _rcfg:
                                if _col not in _rol.columns or _rol[_col].dropna().empty:
                                    continue
                                fig_r = _pgo.Figure()
                                fig_r.add_trace(_pgo.Scatter(
                                    x=_rol.index, y=_rol[_col], line=dict(color=_clr), name=_ttl))
                                fig_r.update_layout(template=DARK, height=240, title=_ttl,
                                                    margin=dict(t=40, b=20))
                                if _fmt:
                                    fig_r.update_layout(yaxis_tickformat=_fmt)
                                st.plotly_chart(fig_r, use_container_width=True)


if SHOW.get("ma_execution"):
    import execution as _ex
    with tab_ma_execution:
        st.subheader("⚙️ Execution & Capacity")
        st.caption(
            "Pillar 5 — what your edge actually nets after trading. A flat "
            "\"X bps per trade\" both overcharges small liquid trades and "
            "*undercharges* the big trades in thin names that quietly kill "
            "strategies. This engine charges **commission + bid-ask spread + "
            "square-root market impact** (Almgren), spreads oversized orders over "
            "days under a participation cap, and answers the institutional "
            "question a flat model can't: **how much capital can this run before "
            "its own footprint eats the alpha?**"
        )

        # Source the weights: prefer the Portfolio tab's last build, else equal-weight.
        _pf_res = st.session_state.get("pf_res")
        if _pf_res and "error" not in _pf_res and "weights" in _pf_res:
            _ex_w = _pf_res["weights"]
            _src = f"Portfolio tab build ({len(_ex_w)} names, {_pf_res['method']})"
        elif _univ_tickers:
            _topn = min(15, len(_univ_tickers))
            _picks = _univ_tickers[:_topn]
            _ex_w = pd.Series(np.repeat(1.0 / _topn, _topn), index=_picks)
            _src = f"Equal-weight top {_topn} of filtered universe (build a portfolio for a real book)"
        else:
            _ex_w = pd.Series(dtype=float)
            _src = None

        if _ex_w.empty:
            st.warning("No weights available. Build a portfolio in 🧱 Portfolio, "
                       "or widen the filters above.")
        else:
            st.info(f"📊 **Weights source:** {_src}")
            _e1, _e2, _e3, _e4 = st.columns(4)
            _e_cap = _e1.number_input("Capital (AUM, $)", 1e5, 5e10, 1e7, 1e6,
                                      format="%.0f", key="ex_cap")
            _e_comm = _e2.slider("Commission (bps)", 0.0, 10.0, 1.0, 0.5, key="ex_comm")
            _e_eta = _e3.slider("Impact coef (η)", 0.01, 0.50, 0.10, 0.01, key="ex_eta",
                                help="Strength of the square-root impact term. Higher = thinner liquidity assumed.")
            _e_part = _e4.slider("Max % of ADV / day", 0.01, 0.50, 0.10, 0.01, key="ex_part",
                                 help="Participation cap — bigger orders are spread over more days.")
            _e_freq = st.selectbox("Rebalance frequency", ["ME", "QE", "W", "2W"], index=0,
                                   key="ex_freq", help="ME = monthly, QE = quarterly.")

            if st.button("⚙️ Analyse execution", type="primary", key="ex_go"):
                _model = _ex.CostModel(commission_bps=float(_e_comm),
                                       impact_coef=float(_e_eta),
                                       participation_limit=float(_e_part))
                with st.spinner("Profiling liquidity, simulating fills, sweeping capacity…"):
                    _liq = _ex.liquidity_profile(DB_PATH, list(_ex_w.index), model=_model)
                    _rc = _ex.rebalance_cost(DB_PATH, pd.Series(dtype=float), _ex_w,
                                             float(_e_cap), model=_model, liq=_liq)
                    _sim = _ex.simulate_rebalance(DB_PATH, _ex_w, capital=float(_e_cap),
                                                  rebalance_freq=_e_freq, model=_model)
                    _capg = sorted({1e5, 1e6, 1e7, 5e7, 1e8, 5e8, 1e9, float(_e_cap)})
                    _capc = _ex.capacity_curve(DB_PATH, _ex_w, capital_grid=_capg,
                                               rebalance_freq=_e_freq, model=_model)
                    st.session_state["ex_res"] = {"liq": _liq, "rc": _rc,
                                                  "sim": _sim, "cap": _capc}

            _exr = st.session_state.get("ex_res")
            if _exr is not None:
                _sim, _rc, _liq, _capc = _exr["sim"], _exr["rc"], _exr["liq"], _exr["cap"]
                if "error" in _sim:
                    st.error(f"⚠️ {_sim['error']}")
                else:
                    _m1, _m2, _m3, _m4, _m5 = st.columns(5)
                    _m1.metric("Gross CAGR", f"{_sim['gross_cagr']:.2%}")
                    _m2.metric("Net CAGR", f"{_sim['net_cagr']:.2%}",
                               delta=f"-{_sim['cost_drag_annual']:.2%}", delta_color="inverse",
                               help="After realistic execution costs.")
                    _m3.metric("Cost drag (annual)", f"{_sim['cost_drag_annual']:.2%}")
                    _m4.metric("Avg turnover / rebal", f"{_sim['avg_turnover']:.1%}")
                    _cap_usd = _capc.get("capacity_capital", 0) if "error" not in _capc else 0
                    _m5.metric("Capacity", f"${_cap_usd/1e6:,.0f}M" if _cap_usd else "—",
                               help=f"Largest AUM whose annual cost drag stays under "
                                    f"{_capc.get('drag_budget_bps', 200):.0f}bps.")
                    st.caption(f"One-shot build cost from cash: **{_rc['total_cost_bps']:.1f} bps** "
                               f"(${_rc['total_cost']:,.0f}) · longest order "
                               f"{_rc['max_days_to_execute']:.0f} day(s) to execute under the cap.")

                    _ec1, _ec2 = st.columns([1, 1])
                    with _ec1:
                        fig_gn = _pgo.Figure()
                        fig_gn.add_trace(_pgo.Scatter(x=_sim["gross_equity"].index,
                                                      y=_sim["gross_equity"], name="Gross",
                                                      line=dict(color="#00c9a7")))
                        fig_gn.add_trace(_pgo.Scatter(x=_sim["net_equity"].index,
                                                      y=_sim["net_equity"], name="Net of costs",
                                                      line=dict(color="#f28e2b")))
                        fig_gn.update_layout(template=DARK, height=380,
                                             title="Gross vs net equity",
                                             legend=dict(orientation="h", y=1.02))
                        st.plotly_chart(fig_gn, use_container_width=True)
                    with _ec2:
                        if "error" not in _capc and not _capc["curve"].empty:
                            _cv = _capc["curve"]
                            fig_cap = _pgo.Figure()
                            fig_cap.add_trace(_pgo.Scatter(
                                x=_cv["capital"], y=_cv["cost_drag_bps"],
                                mode="lines+markers", line=dict(color="#e377c2")))
                            fig_cap.add_hline(y=_capc["drag_budget_bps"], line_dash="dash",
                                              line_color="#d62728",
                                              annotation_text="drag budget")
                            fig_cap.update_layout(
                                template=DARK, height=380, title="Capacity: cost drag vs AUM",
                                xaxis_type="log", xaxis_title="Capital ($, log)",
                                yaxis_title="Annual cost drag (bps)")
                            st.plotly_chart(fig_cap, use_container_width=True)

                    if not _rc["by_name"].empty:
                        st.markdown("**Per-name execution cost** (this build, sorted by $ cost)")
                        st.dataframe(_rc["by_name"], use_container_width=True, height=300,
                                     column_config={
                            "participation":  st.column_config.NumberColumn("% of ADV", format="%.2%%"),
                            "commission_bps": st.column_config.NumberColumn("Comm bps", format="%.1f"),
                            "spread_cost_bps": st.column_config.NumberColumn("Spread bps", format="%.1f"),
                            "impact_bps":     st.column_config.NumberColumn("Impact bps", format="%.1f"),
                            "total_bps":      st.column_config.NumberColumn("Total bps", format="%.1f"),
                            "total_cost":     st.column_config.NumberColumn("Cost $", format="$%.0f"),
                            "days_to_execute": st.column_config.NumberColumn("Days", format="%.0f"),
                                         })
                    st.info("💡 **Where impact bites:** the impact column scales with √(trade/ADV) — "
                            "small in liquid names, dominant in thin ones at size. If capacity is "
                            "far below your target AUM, either cap position sizes, tilt toward more "
                            "liquid names, or rebalance less often.")


if SHOW.get("ma_integrity"):
    import data_integrity as _di
    with tab_ma_integrity:
        st.subheader("🛡️ Data Integrity")
        st.caption(
            "Pillar 1 — the trust foundation. Every IC number, backtest and risk "
            "figure is only as honest as the data underneath it. This panel makes "
            "that honesty **measurable**: per-name quality gates, point-in-time "
            "universe membership (no look-ahead on entry), and a survivorship-bias "
            "audit. Clean your universe *here* before ranking or sizing it."
        )
        if not _univ_tickers:
            st.warning("No tickers in the filtered universe. Loosen the filters above.")
        else:
            _it1, _it2, _it3 = st.tabs(
                ["✅ Quality Scorecard", "📅 Point-in-Time Universe", "⚰️ Survivorship Audit"])

            # ── Quality scorecard ──────────────────────────────────────────
            with _it1:
                st.markdown("**Per-ticker quality gates.** Tune the thresholds, then "
                            "run. Names that fail any gate are flagged with the reason.")
                _g1, _g2, _g3, _g4 = st.columns(4)
                _g_hist = _g1.number_input("Min history (bars)", 0, 5000, 252, 21, key="di_hist")
                _g_stale = _g2.number_input("Max staleness (days)", 0, 365, 7, 1, key="di_stale")
                _g_gap = _g3.slider("Max missing-bar gap", 0.0, 0.5, 0.10, 0.01, key="di_gap")
                _g_flat = _g4.number_input("Max flat streak (days)", 0, 100, 15, 1, key="di_flat")
                _g5, _g6 = st.columns(2)
                _g_extreme = _g5.number_input("Max extreme (±50%) moves", 0, 100, 5, 1, key="di_extreme")
                _g_vol = _g6.number_input("Min avg volume (0 = off)", 0, 10_000_000, 0, 10_000, key="di_vol")

                if st.button("🛡️ Run scorecard", type="primary", key="di_go"):
                    _gates = {
                        "min_history_days": int(_g_hist), "max_staleness_days": int(_g_stale),
                        "max_gap_pct": float(_g_gap), "max_flat_streak": int(_g_flat),
                        "max_extreme_moves": int(_g_extreme), "min_avg_volume": float(_g_vol),
                    }
                    with st.spinner(f"Scoring {len(_univ_tickers)} tickers…"):
                        st.session_state["di_sc"] = _di.quality_scorecard(
                            DB_PATH, _univ_tickers, gates=_gates)

                _sc = st.session_state.get("di_sc")
                if _sc is not None:
                    if _sc.empty:
                        st.error("No data returned for these tickers.")
                    else:
                        _npass = int(_sc["passes"].sum())
                        _ntot = len(_sc)
                        _m1, _m2, _m3 = st.columns(3)
                        _m1.metric("Names scored", _ntot)
                        _m2.metric("Pass", _npass, help="Names that clear every gate.")
                        _m3.metric("Fail", _ntot - _npass,
                                   delta=f"{(_ntot - _npass) / _ntot:.0%}" if _ntot else None,
                                   delta_color="inverse")
                        _fails = _sc[~_sc["passes"]]
                        if not _fails.empty:
                            st.warning("⚠️ **Excluded names:** "
                                       + " · ".join(f"{r['ticker']} ({r['fail_reasons']})"
                                                    for _, r in _fails.iterrows()))
                        st.dataframe(_sc, use_container_width=True, height=420, column_config={
                            "gap_pct":   st.column_config.NumberColumn("Gap %", format="%.1%%"),
                            "avg_volume": st.column_config.NumberColumn("Avg vol", format="%.0f"),
                            "passes":    st.column_config.CheckboxColumn("Pass"),
                        })
                        st.download_button("⬇️ Scorecard CSV", _sc.to_csv(index=False),
                                           "quality_scorecard.csv", "text/csv", key="di_dl")
                        st.info("💡 Feed the **passing** set into 🚀 Momentum or 🧱 Portfolio "
                                "instead of the raw universe — bad ticks and stale feeds "
                                "quietly corrupt IC and covariance estimates.")

            # ── Point-in-time universe ─────────────────────────────────────
            with _it2:
                st.markdown("**Point-in-time membership.** Which names *already existed* "
                            "with enough history and were actively trading **as of** a past "
                            "date — the set you could legitimately have ranked back then.")
                _pt1, _pt2, _pt3 = st.columns(3)
                _pt_date = _pt1.date_input("As-of date", value=pd.Timestamp("2020-01-02"),
                                           key="di_asof")
                _pt_hist = _pt2.number_input("Min history (days)", 0, 5000, 252, 21, key="di_pt_hist")
                _pt_stale = _pt3.number_input("Max staleness (days)", 0, 365, 7, 1, key="di_pt_stale")
                if st.button("📅 Resolve as-of universe", type="primary", key="di_pt_go"):
                    with st.spinner("Resolving point-in-time membership…"):
                        _ta = _di.tradable_asof(
                            DB_PATH, _univ_tickers, _pt_date,
                            min_history_days=int(_pt_hist), max_staleness_days=int(_pt_stale))
                        st.session_state["di_ta"] = _ta
                _ta = st.session_state.get("di_ta")
                if _ta is not None:
                    _excl = sorted(set(_univ_tickers) - set(_ta))
                    _q1, _q2 = st.columns(2)
                    _q1.metric("Tradable as-of", len(_ta))
                    _q2.metric("Excluded (not yet listed / stale)", len(_excl))
                    st.success("✅ **In-universe then:** " + (", ".join(_ta) if _ta else "none"))
                    if _excl:
                        st.caption("🚫 **Excluded** (would be look-ahead to include): "
                                   + ", ".join(_excl))

            # ── Survivorship audit ─────────────────────────────────────────
            with _it3:
                st.markdown("**Survivorship audit.** Does the warehouse contain only "
                            "*survivors*? If delisted names are absent, every backtest and "
                            "IC number is optimistic — losers that died were never in the sample.")
                if st.button("⚰️ Run audit", type="primary", key="di_aud_go"):
                    with st.spinner("Auditing the candidate set…"):
                        st.session_state["di_aud"] = _di.survivorship_audit(DB_PATH, _univ_tickers)
                _aud = st.session_state.get("di_aud")
                if _aud is not None:
                    _a1, _a2, _a3 = st.columns(3)
                    _a1.metric("Names", _aud["total"])
                    _a2.metric("Delisted / stale", _aud["delisted"],
                               help="Last bar > 180d before the warehouse's latest date.")
                    _dp = _aud["delisted_pct"]
                    _a3.metric("Delisted %", f"{_dp:.1%}" if _dp == _dp else "—")
                    if _aud["survivorship_bias"]:
                        st.error(
                            "🚨 **Survivorship bias detected.** Zero delisted names in this "
                            "set — the warehouse holds only currently-listed tickers. Momentum "
                            "IC, backtest returns and Sharpe computed on it are **upward-biased**: "
                            "the losers that delisted were never sampled.\n\n"
                            "**Fix:** ingest delisted-security history (EODHD "
                            "`get_exchange_symbols(..., delisted=1)` + EOD). This panel is built "
                            "to consume it the moment it's present.")
                    else:
                        st.success(f"✅ {_aud['delisted']} delisted/stale names present — "
                                   "the sample includes non-survivors.")
                    _et = _aud["existed_then"]
                    if _et:
                        _etdf = pd.DataFrame(
                            {"Years ago": list(_et.keys()),
                             "Names that already existed": list(_et.values())})
                        st.dataframe(_etdf, use_container_width=True, hide_index=True)
                    st.caption(f"Reference date: **{_aud['as_of_date']}** (warehouse latest).")


if SHOW["live"]:
    with tab_live:
        st.subheader("🔴 Live Trading")
        st.caption(
            "Real broker execution. Picks a **`live`-staged** strategy from the "
            "registry, ticks it against live data, and submits orders via your "
            "configured broker (Alpaca paper/live, or Zerodha for Indian markets)."
        )

        try:
            _lconn = duckdb.connect(DB_PATH)
            _init_db(_lconn)
            _live_strats = _lconn.execute(
                "SELECT strategy_id, name, version, plugin_name, config_hash, notes "
                "FROM strategies WHERE COALESCE(stage,'research')='live' "
                "ORDER BY created_ts DESC"
            ).fetchdf()
            _lconn.close()
        except Exception as _e:
            st.error(f"DB error: {_e}")
            _live_strats = pd.DataFrame()

        if _live_strats.empty:
            st.warning(
                "⚠️ **No `live`-staged strategies yet.** This is intentional — live "
                "trading should only run strategies that have been promoted through "
                "the lifecycle.\n\n"
                "**Promotion path:**\n"
                "1. Build → 🎯 Strategy Builder\n"
                "2. Backtest → 🔬 Backtest & Simulator\n"
                "3. Save (research) → 📦 Saved Strategies\n"
                "4. Paper-trade → 📄 Paper Trading\n"
                "5. Promote to `paper`, observe, then promote to `live`"
            )
        else:
            st.markdown("### Promoted strategies eligible for live trading")
            st.dataframe(_live_strats, use_container_width=True)

        st.divider()
        st.markdown("### 🔌 Broker Configuration")
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            broker_mode = st.selectbox(
                "Broker mode",
                ["paper (PaperBroker — local sim)",
                 "alpaca-paper (Alpaca paper account)",
                 "alpaca-live (Alpaca LIVE — real money)",
                 "zerodha-kite (planned)"],
                index=0,
                help="`paper` writes to a local JSON state file. Alpaca needs "
                     "ALPACA_KEY_ID / ALPACA_SECRET_KEY in env. Zerodha-Kite "
                     "integration is planned but not yet wired.",
            )
            initial_cap = st.number_input(
                "Initial capital ($)", value=100_000, step=10_000, min_value=1000,
            )
        with bcol2:
            st.markdown("**Status**")
            if "alpaca-live" in broker_mode:
                st.error("🛑 LIVE mode selected. Real orders will be submitted.")
            elif "alpaca-paper" in broker_mode:
                st.warning("🧪 Alpaca paper account — no real money, but real broker API.")
            else:
                st.info("🟢 Local PaperBroker — pure simulation, persists to JSON.")
            st.caption("Configure API keys in env or .env: `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY`.")

        st.divider()
        st.markdown("### 🎛️ Controls")
        cc1, cc2, cc3, cc4 = st.columns(4)
        kill = cc1.toggle("🛑 KILL SWITCH", value=True,
                          help="Master kill — when ON, no orders are sent regardless of strategy signal.")
        cc2.metric("Equity", "—", help="Live broker equity will appear once connected.")
        cc3.metric("Open positions", "—")
        cc4.metric("Today P&L", "—")

        st.divider()
        st.info(
            "**Live broker execution loop is not yet wired in the UI** — it's the "
            "deliberate next step. The plumbing is ready: `live_broker.py` "
            "(PaperBroker + AlpacaBroker), `cli_runner.py tick` (headless tick "
            "loop), and the strategy-registry picker. Wiring them into this tab "
            "is a focused ~30-min job once you're comfortable with paper results."
        )

st.caption(
    "Install: `pip install streamlit requests yfinance pandas numpy vectorbt "
    "duckdb plotly pandas_ta`  ·  "
    "Run: `streamlit run hf_dual_momentum_pro_v8.py`  ·  v9"
)
