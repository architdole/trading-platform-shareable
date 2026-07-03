"""
risk_engine.py — Forward-looking portfolio risk analytics (Pillar 4).

`portfolio.risk_report()` answers "what is my ex-ante volatility and where does it
come from" from the covariance matrix. This module answers the harder, path- and
tail-aware questions a covariance number can't:

  • TAIL RISK — VaR and Expected Shortfall computed three ways: historical
    (empirical quantile, no distribution assumed), Gaussian-parametric, and
    Cornish-Fisher (adjusts the Gaussian quantile for the realised skew and fat
    tails). Real return distributions are left-skewed and fat-tailed; a Gaussian
    VaR systematically understates the loss that actually shows up.

  • DRAWDOWN ANALYTICS — the lived experience of the strategy: max drawdown and
    its peak→trough→recovery dates, time spent underwater, Ulcer & pain indices
    (depth-and-duration measures), and Calmar (return per unit of max drawdown).

  • FACTOR EXPOSURES — regress the portfolio's returns on tradable factor proxies
    (market = SPY, size = IWM−SPY, value = IWD−IWF, plus optional bond/gold) via
    OLS. Reports betas, t-stats, the systematic share of variance (R²) and the
    idiosyncratic vol left over. Tells you whether your "alpha" is just leveraged
    market/size/value beta.

  • STRESS TESTS — replays today's weights through named historical crisis windows
    (GFC, COVID crash, 2022 bear, 2018-Q4, 2011 downgrade) and reports what the
    current book would have lost, with a data-coverage caveat for names that
    didn't exist then.

Pure library (no Streamlit). Read-only over price_cache via market_analysis
helpers. No scipy — OLS via numpy.lstsq, Spearman/skew/kurtosis by hand.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from market_analysis import _load_panel, _safe_float

log = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252

# Factor proxies: (name, long_leg, short_leg or None). Short=None → the ETF's own
# return is the factor (market). Built only when both legs have history.
DEFAULT_FACTORS = [
    ("market", "SPY.US", None),
    ("size",   "IWM.US", "SPY.US"),
    ("value",  "IWD.US", "IWF.US"),
]
OPTIONAL_FACTORS = [
    ("bond",   "AGG.US", None),
    ("gold",   "GLD.US", None),
]

# Named historical stress windows (peak → trough of well-known drawdowns).
STRESS_WINDOWS = {
    "GFC 2008":          ("2007-10-09", "2009-03-09"),
    "2011 US downgrade": ("2011-07-22", "2011-10-03"),
    "2018 Q4 selloff":   ("2018-09-20", "2018-12-24"),
    "COVID crash 2020":  ("2020-02-19", "2020-03-23"),
    "2022 bear":         ("2022-01-03", "2022-10-12"),
}


# ─────────────────────────────────────────────────────────────────────────────
# Returns plumbing
# ─────────────────────────────────────────────────────────────────────────────

def portfolio_returns(
    db_path: str,
    weights: pd.Series,
    lookback_days: int = 756,
) -> pd.Series:
    """Daily return series of a fixed-weight (daily-rebalanced-to-target)
    portfolio. Weights are renormalised over the names that actually have data."""
    w = weights[weights.abs() > 0] if len(weights) else weights
    if w.empty:
        return pd.Series(dtype=float)
    w = w / w.sum()
    px = _load_panel(db_path, list(w.index), days=lookback_days)
    if px.empty:
        return pd.Series(dtype=float)
    rets = px.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")
    cols = [c for c in w.index if c in rets.columns]
    if not cols:
        return pd.Series(dtype=float)
    wv = w[cols] / w[cols].sum()
    pr = (rets[cols].fillna(0.0) * wv.values).sum(axis=1)
    return pr.dropna()


def _factor_returns(db_path: str, lookback_days: int, include_optional: bool) -> pd.DataFrame:
    """Build the factor-return panel from ETF proxies, skipping any whose legs
    lack history. Returns a wide DataFrame (date × factor)."""
    specs = list(DEFAULT_FACTORS) + (list(OPTIONAL_FACTORS) if include_optional else [])
    legs = sorted({t for _, a, b in specs for t in (a, b) if t})
    px = _load_panel(db_path, legs, days=lookback_days)
    if px.empty:
        return pd.DataFrame()
    rets = px.pct_change().replace([np.inf, -np.inf], np.nan)
    out = {}
    for name, long_leg, short_leg in specs:
        if long_leg not in rets.columns:
            continue
        if short_leg is None:
            out[name] = rets[long_leg]
        elif short_leg in rets.columns:
            out[name] = rets[long_leg] - rets[short_leg]
    return pd.DataFrame(out).dropna(how="all")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Tail risk
# ─────────────────────────────────────────────────────────────────────────────

def _skew_kurt(x: np.ndarray) -> tuple[float, float]:
    """Sample skewness and EXCESS kurtosis (0 for a normal), no scipy."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return 0.0, 0.0
    m = x.mean()
    s = x.std(ddof=0)
    if s == 0:
        return 0.0, 0.0
    z = (x - m) / s
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4) - 3.0)
    return skew, kurt


def tail_risk(returns: pd.Series, alphas: Sequence[float] = (0.95, 0.99)) -> dict:
    """VaR & Expected Shortfall by three methods (historical, Gaussian,
    Cornish-Fisher), plus the distribution's moments.

    VaR/ES are reported as POSITIVE loss fractions of a 1-day horizon.
    Returns {ann_vol, daily_vol, skew, excess_kurtosis, table (DataFrame)}.
    """
    r = returns.dropna().values
    out = {"ann_vol": np.nan, "daily_vol": np.nan, "skew": np.nan,
           "excess_kurtosis": np.nan, "cf_reliable": True, "table": pd.DataFrame()}
    if len(r) < 20:
        return out
    mu, sigma = float(r.mean()), float(r.std(ddof=1))
    skew, kurt = _skew_kurt(r)
    # Standard-normal quantiles (no scipy): inverse-erf approximation.
    def _norm_ppf(p):
        # Acklam's rational approximation — accurate to ~1e-9.
        a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00]
        plow, phigh = 0.02425, 1 - 0.02425
        if p < plow:
            q = np.sqrt(-2 * np.log(p))
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                   ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        if p > phigh:
            q = np.sqrt(-2 * np.log(1 - p))
            return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                    ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        q = p - 0.5
        r2 = q * q
        return (((((a[0]*r2+a[1])*r2+a[2])*r2+a[3])*r2+a[4])*r2+a[5])*q / \
               (((((b[0]*r2+b[1])*r2+b[2])*r2+b[3])*r2+b[4])*r2+1)

    # Cornish-Fisher is only a 4-moment approximation; outside a bounded
    # (skew, kurtosis) region the expansion becomes non-monotone and the quantile
    # is unreliable (Maillard 2018). Flag that, and bound the terms used so the
    # reported number stays sensible rather than exploding on a genuine fat tail.
    cf_reliable = (abs(skew) <= 2.0) and (kurt <= 7.0)
    skew_cf = float(np.clip(skew, -2.0, 2.0))
    kurt_cf = float(np.clip(kurt, 0.0, 7.0))

    rows = []
    for a in alphas:
        p = 1 - a                                  # lower-tail probability
        z = _norm_ppf(p)
        # Historical
        hist_var = -np.quantile(r, p)
        tail = r[r <= np.quantile(r, p)]
        hist_es = -tail.mean() if len(tail) else np.nan
        # Gaussian-parametric
        gauss_var = -(mu + z * sigma)
        # Cornish-Fisher modified quantile (skew/kurt adjusted, bounded domain)
        z_cf = (z + (z**2 - 1) * skew_cf / 6
                + (z**3 - 3*z) * kurt_cf / 24
                - (2*z**3 - 5*z) * skew_cf**2 / 36)
        cf_var = -(mu + z_cf * sigma)
        rows.append({
            "confidence": a,
            "hist_var": hist_var, "hist_es": hist_es,
            "gaussian_var": gauss_var, "cornish_fisher_var": cf_var,
        })
    out.update({
        "ann_vol": sigma * np.sqrt(TRADING_DAYS_PER_YEAR),
        "daily_vol": sigma, "skew": skew, "excess_kurtosis": kurt,
        "cf_reliable": cf_reliable, "table": pd.DataFrame(rows),
    })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. Drawdown analytics
# ─────────────────────────────────────────────────────────────────────────────

def drawdown_analytics(returns: pd.Series) -> dict:
    """Drawdown depth/duration metrics on the portfolio's compounded path.

    Returns {max_drawdown, peak_date, trough_date, recovery_date, recovery_days,
    time_underwater_pct, ulcer_index, pain_index, calmar, current_drawdown,
    drawdown_series}.
    """
    r = returns.dropna()
    empty = {"max_drawdown": np.nan, "peak_date": None, "trough_date": None,
             "recovery_date": None, "recovery_days": np.nan,
             "time_underwater_pct": np.nan, "ulcer_index": np.nan,
             "pain_index": np.nan, "calmar": np.nan, "current_drawdown": np.nan,
             "drawdown_series": pd.Series(dtype=float)}
    if len(r) < 5:
        return empty
    equity = (1 + r).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = float(dd.min())
    trough_date = dd.idxmin()
    peak_date = equity.loc[:trough_date].idxmax()
    # Recovery: first date after trough where equity regains the prior peak.
    peak_val = equity.loc[peak_date]
    after = equity.loc[trough_date:]
    recovered = after[after >= peak_val]
    recovery_date = recovered.index[0] if len(recovered) else None
    recovery_days = ((recovery_date - peak_date).days
                     if recovery_date is not None else np.nan)
    time_uw = float((dd < 0).mean())
    ulcer = float(np.sqrt((dd ** 2).mean()))        # RMS drawdown
    pain = float((-dd).mean())                       # average drawdown depth
    years = max(len(r) / TRADING_DAYS_PER_YEAR, 1e-9)
    cagr = equity.iloc[-1] ** (1 / years) - 1
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else np.nan
    return {
        "max_drawdown": max_dd,
        "peak_date": peak_date.date() if hasattr(peak_date, "date") else peak_date,
        "trough_date": trough_date.date() if hasattr(trough_date, "date") else trough_date,
        "recovery_date": (recovery_date.date() if recovery_date is not None
                          and hasattr(recovery_date, "date") else recovery_date),
        "recovery_days": recovery_days,
        "time_underwater_pct": time_uw,
        "ulcer_index": ulcer, "pain_index": pain, "calmar": calmar,
        "current_drawdown": float(dd.iloc[-1]),
        "drawdown_series": dd,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Factor exposures (OLS, no scipy)
# ─────────────────────────────────────────────────────────────────────────────

def factor_exposures(
    db_path: str,
    weights: pd.Series,
    lookback_days: int = 756,
    include_optional: bool = False,
    port_rets: Optional[pd.Series] = None,
) -> dict:
    """Regress portfolio returns on factor-proxy returns via OLS.

    Returns {alpha_annual, betas (DataFrame: factor, beta, t_stat,
    var_contribution_pct), r_squared, idiosyncratic_vol_annual, n_obs, factors}.
    """
    pr = port_rets if port_rets is not None else portfolio_returns(db_path, weights, lookback_days)
    fac = _factor_returns(db_path, lookback_days, include_optional)
    empty = {"alpha_annual": np.nan, "betas": pd.DataFrame(),
             "r_squared": np.nan, "idiosyncratic_vol_annual": np.nan,
             "n_obs": 0, "factors": list(fac.columns) if not fac.empty else []}
    if pr.empty or fac.empty:
        return empty
    df = pd.concat([pr.rename("port"), fac], axis=1).dropna()
    if len(df) < 30:
        return empty
    y = df["port"].values
    names = [c for c in fac.columns if c in df.columns]
    X = df[names].values
    X1 = np.column_stack([np.ones(len(X)), X])      # intercept + factors
    # macOS Accelerate BLAS emits spurious FPE warnings on these matmuls; the
    # results are correct (same benign quirk noted in portfolio.py).
    with np.errstate(all="ignore"):
        beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
        resid = y - X1 @ beta
        n, k = X1.shape
        dof = max(n - k, 1)
        sigma2 = float(resid @ resid) / dof
        XtX_inv = np.linalg.pinv(X1.T @ X1)
        se = np.sqrt(np.maximum(np.diag(sigma2 * XtX_inv), 0.0))
        t_stats = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)

    # Variance attribution: cov(factor_i contribution, y) share of var(y).
    var_y = float(np.var(y, ddof=1))
    contrib = {}
    for i, nm in enumerate(names):
        bi = beta[i + 1]
        contrib[nm] = float(bi * np.cov(X[:, i], y, ddof=1)[0, 1] / var_y) if var_y > 0 else np.nan

    r2 = 1.0 - (resid @ resid) / (var_y * (n - 1)) if var_y > 0 else np.nan
    rows = [{"factor": nm, "beta": float(beta[i + 1]), "t_stat": float(t_stats[i + 1]),
             "var_contribution_pct": contrib[nm]} for i, nm in enumerate(names)]
    return {
        "alpha_annual": float(beta[0] * TRADING_DAYS_PER_YEAR),
        "betas": pd.DataFrame(rows),
        "r_squared": float(r2),
        "idiosyncratic_vol_annual": float(np.sqrt(sigma2 * TRADING_DAYS_PER_YEAR)),
        "n_obs": int(n), "factors": names,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Historical stress tests
# ─────────────────────────────────────────────────────────────────────────────

def stress_test(
    db_path: str,
    weights: pd.Series,
    windows: Optional[dict] = None,
) -> pd.DataFrame:
    """Replay today's weights through named historical crisis windows.

    For each window, renormalise weights over the names that traded then, compound
    their actual returns, and report the book's hypothetical P&L plus a coverage
    fraction (how much of the target weight had data).

    Columns: scenario, start, end, port_return, worst_day, max_drawdown,
    coverage, n_names.
    """
    wins = windows or STRESS_WINDOWS
    w = weights[weights.abs() > 0] if len(weights) else weights
    cols = ["scenario", "start", "end", "port_return", "worst_day",
            "max_drawdown", "coverage", "n_names"]
    if w.empty:
        return pd.DataFrame(columns=cols)
    w = w / w.sum()

    # Pull each name's full needed span once.
    from market_analysis import _connect
    earliest = min(pd.to_datetime(s) for s, _ in wins.values())
    c = _connect(db_path)
    try:
        ph = ",".join(["?"] * len(w.index))
        df = c.execute(
            f"SELECT ticker, date, adj_close FROM price_cache "
            f"WHERE ticker IN ({ph}) AND date >= ? ORDER BY ticker, date",
            [*list(w.index), earliest.date()],
        ).fetchdf()
    finally:
        c.close()
    rows = []
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot_table(index="date", columns="ticker", values="adj_close").sort_index()

    for name, (s, e) in wins.items():
        s, e = pd.to_datetime(s), pd.to_datetime(e)
        seg = wide.loc[s:e]
        if seg.shape[0] < 2:
            rows.append({"scenario": name, "start": s.date(), "end": e.date(),
                         "port_return": np.nan, "worst_day": np.nan,
                         "max_drawdown": np.nan, "coverage": 0.0, "n_names": 0})
            continue
        avail = [t for t in w.index if t in seg.columns and seg[t].notna().sum() >= 2]
        coverage = float(w[avail].sum()) if avail else 0.0
        if not avail:
            rows.append({"scenario": name, "start": s.date(), "end": e.date(),
                         "port_return": np.nan, "worst_day": np.nan,
                         "max_drawdown": np.nan, "coverage": 0.0, "n_names": 0})
            continue
        ww = w[avail] / w[avail].sum()
        rets = seg[avail].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pr = (rets * ww.values).sum(axis=1)
        equity = (1 + pr).cumprod()
        dd = (equity / equity.cummax() - 1.0).min()
        rows.append({
            "scenario": name, "start": s.date(), "end": e.date(),
            "port_return": float(equity.iloc[-1] - 1.0),
            "worst_day": float(pr.min()),
            "max_drawdown": float(dd),
            "coverage": coverage, "n_names": len(avail),
        })
    return pd.DataFrame(rows, columns=cols)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def risk_summary(
    db_path: str,
    weights: pd.Series,
    lookback_days: int = 756,
    include_optional_factors: bool = False,
) -> dict:
    """One-call bundle: tail risk + drawdowns + factor exposures + stress, plus a
    current-vol regime read. Returns {error} when there's no history."""
    pr = portfolio_returns(db_path, weights, lookback_days)
    if pr.empty:
        return {"error": "No return history for these weights."}
    tr = tail_risk(pr)
    dd = drawdown_analytics(pr)
    fx = factor_exposures(db_path, weights, lookback_days,
                          include_optional=include_optional_factors, port_rets=pr)
    stress = stress_test(db_path, weights)
    # Regime: current 21-day realised vol vs its own trailing distribution.
    roll = pr.rolling(21).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    cur_vol = _safe_float(roll.iloc[-1]) if roll.notna().any() else np.nan
    vol_pct = float((roll.dropna() <= cur_vol).mean()) if roll.notna().any() else np.nan
    return {
        "n_obs": int(len(pr)),
        "ann_return": float((1 + pr).prod() ** (TRADING_DAYS_PER_YEAR / len(pr)) - 1),
        "ann_vol": tr["ann_vol"],
        "sharpe": float(pr.mean() / pr.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
                  if pr.std(ddof=1) > 0 else np.nan,
        "current_vol": cur_vol, "vol_percentile": vol_pct,
        "tail": tr, "drawdown": dd, "factors": fx, "stress": stress,
        "returns": pr,
    }
