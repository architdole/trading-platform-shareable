"""
portfolio.py — Institutional portfolio construction layer.

This is the middle layer that most retail backtesters skip: it takes a *signal*
(expected-return scores, e.g. from momentum.py) and turns it into actual target
weights, subject to a risk model and constraints. Signals rank; the optimizer
sizes.

Pipeline:
    scores ─┐
            ├─► weighting scheme ─► constraints engine ─► target weights
    Σ (risk)┘                                              │
                                                           └─► ex-ante risk report

Components
----------
1. COVARIANCE ESTIMATION
   - sample            : raw sample covariance (noisy, often singular when N>T)
   - diagonal          : variances only (ignores correlation)
   - ledoit_wolf       : Ledoit & Wolf (2004) linear shrinkage toward a scaled
                         identity — well-conditioned and invertible even for
                         large universes. The practitioner default. Fully
                         vectorised closed form (no scipy).

2. WEIGHTING SCHEMES
   - equal             : 1/N over the selected names
   - score             : weights ∝ positive scores (signal-proportional)
   - inverse_vol       : risk-weighted, w ∝ 1/σ
   - risk_parity       : equal risk contribution (cyclical fixed-point)
   - min_variance      : long-only minimum-variance (active-set drop)
   - max_sharpe        : long-only tangency portfolio using scores as μ

3. CONSTRAINTS ENGINE
   - max position cap (iterative water-filling)
   - min position floor (drop dust, renormalise)
   - sector caps (cap each sector's total, redistribute)

4. RISK REPORT (ex-ante / forward-looking)
   - portfolio volatility (annualised)
   - per-name marginal + percentage risk contribution
   - diversification ratio, effective N, concentration (HHI), top-5 weight
   - parametric 1-day 95% / 99% VaR

All optimisation is numpy-only. The DB-backed orchestrator `construct_portfolio`
reuses the shared data_layer connection via market_analysis helpers.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from market_analysis import _load_panel, classify_universe

log = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252
_CAL_PER_TRADING = 365.0 / 252.0


def _calendar_days_for(trading_days: int, buffer: int = 90) -> int:
    return int(trading_days * _CAL_PER_TRADING) + buffer


# ─────────────────────────────────────────────────────────────────────────────
# 1. Covariance estimation
# ─────────────────────────────────────────────────────────────────────────────

def estimate_covariance(returns: pd.DataFrame, method: str = "ledoit_wolf") -> tuple[pd.DataFrame, float]:
    """Annualised covariance matrix from a daily-returns DataFrame (T×N).

    Returns (cov_df, shrinkage). `shrinkage` is the Ledoit-Wolf intensity in
    [0,1] (0 for sample/diagonal). Columns/index are the asset tickers.
    """
    X = returns.dropna(axis=1, how="all").dropna(axis=0, how="any")
    tickers = list(X.columns)
    T, N = X.shape
    if N == 0 or T < 3:
        return pd.DataFrame(index=tickers, columns=tickers, dtype=float), 0.0

    Xc = X.values - X.values.mean(axis=0, keepdims=True)
    S = (Xc.T @ Xc) / T                      # MLE sample covariance (÷T)

    if method == "sample":
        cov = S
        shrink = 0.0
    elif method == "diagonal":
        cov = np.diag(np.diag(S))
        shrink = 0.0
    else:  # ledoit_wolf — shrink toward μ·I (well-conditioned estimator, 2004)
        mu = np.trace(S) / N                                    # avg variance
        # normalised Frobenius: <A,B> = trace(A Bᵀ)/N
        trace_S2 = np.sum(S * S)                                # trace(S Sᵀ)=‖S‖²_F
        d2 = trace_S2 / N - mu * mu                             # ‖S-μI‖²_norm
        # b̄² = (1/T²)(1/N)(Σ_t‖x_tx_tᵀ‖²_F − T·trace(S²))  (vectorised identity)
        row_sumsq = np.einsum("ti,ti->t", Xc, Xc)              # ‖x_t‖² per row
        sum_norm4 = np.sum(row_sumsq * row_sumsq)              # Σ_t ‖x_t‖⁴
        b_bar2 = (sum_norm4 - T * trace_S2) / (T * T) / N
        b2 = max(0.0, min(b_bar2, d2))
        shrink = (b2 / d2) if d2 > 0 else 0.0
        cov = shrink * mu * np.eye(N) + (1.0 - shrink) * S

    cov *= TRADING_DAYS_PER_YEAR
    return pd.DataFrame(cov, index=tickers, columns=tickers), float(shrink)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Weighting schemes  (all return a numpy weight vector summing to 1, long-only)
# ─────────────────────────────────────────────────────────────────────────────

def _normalize(w: np.ndarray) -> np.ndarray:
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.clip(w, 0.0, None)
    s = w.sum()
    if s <= 0:
        return np.full(len(w), 1.0 / len(w))
    return w / s


def w_equal(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def w_score(scores: np.ndarray) -> np.ndarray:
    return _normalize(np.clip(scores, 0.0, None))


def w_inverse_vol(cov: np.ndarray) -> np.ndarray:
    vol = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    return _normalize(1.0 / vol)


def w_risk_parity(cov: np.ndarray, iters: int = 1000, tol: float = 1e-10) -> np.ndarray:
    """Equal-risk-contribution weights via cyclical coordinate descent
    (Griveau-Billion, Richard & Roncalli 2013) — provably convergent for PD Σ.

    Minimises ½wᵀΣw − Σ bᵢ ln(wᵢ); the per-coordinate optimum solves
    Σᵢᵢ·wᵢ² + cᵢ·wᵢ − bᵢ = 0  where  cᵢ = Σⱼ≠ᵢ Σᵢⱼ wⱼ. Weights stay strictly
    positive throughout (the log barrier), then are normalised to sum 1.
    """
    n = cov.shape[0]
    diag = np.clip(np.diag(cov), 1e-12, None)
    b = np.full(n, 1.0 / n)                       # equal risk budgets
    w = w_inverse_vol(cov)                        # warm start (positive)
    for _ in range(iters):
        w_prev = w.copy()
        for i in range(n):
            c_i = cov[i] @ w - diag[i] * w[i]     # cross term Σⱼ≠ᵢ Σᵢⱼ wⱼ
            # positive root of Σᵢᵢ wᵢ² + cᵢ wᵢ − bᵢ = 0
            w[i] = (-c_i + np.sqrt(c_i * c_i + 4.0 * diag[i] * b[i])) / (2.0 * diag[i])
        if np.max(np.abs(w - w_prev)) < tol:
            break
    return _normalize(w)


def _long_only_quadratic(cov: np.ndarray, mu: Optional[np.ndarray]) -> np.ndarray:
    """Active-set: solve the unconstrained optimum, drop negative names, repeat.

    mu=None → minimum-variance (Σ⁻¹1). mu given → tangency (Σ⁻¹μ)."""
    n = cov.shape[0]
    active = np.ones(n, dtype=bool)
    for _ in range(n):
        idx = np.where(active)[0]
        if len(idx) == 0:
            return w_equal(n)
        sub = cov[np.ix_(idx, idx)]
        # Ridge for numerical stability of the inverse.
        sub = sub + np.eye(len(idx)) * 1e-10
        try:
            inv = np.linalg.inv(sub)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(sub)
        rhs = np.ones(len(idx)) if mu is None else mu[idx]
        raw = inv @ rhs
        if raw.sum() != 0:
            raw = raw / raw.sum()
        full = np.zeros(n)
        full[idx] = raw
        if (full >= -1e-9).all():
            return _normalize(full)
        active[idx[raw < 0]] = False           # drop the most-violating names
    return _normalize(np.where(active, 1.0, 0.0))


def w_min_variance(cov: np.ndarray) -> np.ndarray:
    return _long_only_quadratic(cov, mu=None)


def w_max_sharpe(cov: np.ndarray, scores: np.ndarray) -> np.ndarray:
    mu = np.where(np.isfinite(scores), scores, 0.0)
    if (mu <= 0).all():                         # no positive expected return → min-var
        return w_min_variance(cov)
    return _long_only_quadratic(cov, mu=mu)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Constraints engine
# ─────────────────────────────────────────────────────────────────────────────

def cap_weights(w: np.ndarray, max_weight: float, iters: int = 100) -> np.ndarray:
    """Iterative water-filling: cap any weight above max_weight and redistribute
    the excess proportionally to uncapped names. Repeats until feasible."""
    if max_weight is None or max_weight >= 1.0:
        return _normalize(w)
    n = len(w)
    if max_weight * n < 1.0 - 1e-9:
        return np.full(n, 1.0 / n)              # infeasible → equal weight fallback
    w = _normalize(w).astype(float)
    for _ in range(iters):
        over = w > max_weight + 1e-12
        if not over.any():
            break
        excess = (w[over] - max_weight).sum()
        w[over] = max_weight
        free = ~over
        if not free.any() or w[free].sum() <= 0:
            break
        w[free] += excess * (w[free] / w[free].sum())
    return _normalize(w)


def apply_sector_caps(w: np.ndarray, sectors: Sequence[str], sector_cap: float) -> np.ndarray:
    """Cap each sector's total weight, redistribute to under-cap sectors pro-rata."""
    if sector_cap is None or sector_cap >= 1.0 or not sectors:
        return _normalize(w)
    w = _normalize(w).astype(float)
    sectors = np.array([s if s is not None else "(Unknown)" for s in sectors])
    for _ in range(100):
        changed = False
        for sec in np.unique(sectors):
            mask = sectors == sec
            tot = w[mask].sum()
            if tot > sector_cap + 1e-12:
                excess = tot - sector_cap
                w[mask] *= sector_cap / tot       # scale this sector down
                other = ~mask
                if w[other].sum() > 0:
                    w[other] += excess * (w[other] / w[other].sum())
                    changed = True
        if not changed:
            break
    return _normalize(w)


def drop_dust(w: np.ndarray, min_weight: float) -> np.ndarray:
    if not min_weight or min_weight <= 0:
        return _normalize(w)
    w = np.where(w < min_weight, 0.0, w)
    return _normalize(w)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Ex-ante risk report
# ─────────────────────────────────────────────────────────────────────────────

def risk_report(weights: pd.Series, cov: pd.DataFrame) -> dict:
    """Forward-looking risk decomposition for a weight vector + covariance."""
    tk = list(weights.index)
    w = weights.values.astype(float)
    C = cov.loc[tk, tk].values
    var = float(w @ C @ w)
    vol = float(np.sqrt(max(var, 0.0)))
    sig = np.sqrt(np.clip(np.diag(C), 0, None))

    if vol > 0:
        mrc = (C @ w) / vol                       # marginal risk contribution
        rc = w * mrc                              # absolute risk contribution
        pct_rc = rc / vol                         # % of total risk
    else:
        mrc = rc = pct_rc = np.zeros_like(w)

    weighted_avg_vol = float(np.sum(w * sig))
    div_ratio = (weighted_avg_vol / vol) if vol > 0 else np.nan
    hhi = float(np.sum(w ** 2))
    eff_n = (1.0 / hhi) if hhi > 0 else 0.0
    top5 = float(np.sort(w)[::-1][:5].sum())

    daily_vol = vol / np.sqrt(TRADING_DAYS_PER_YEAR)
    contrib = pd.DataFrame({
        "ticker": tk, "weight": w,
        "vol": sig, "risk_contribution": rc, "pct_risk": pct_rc,
    }).sort_values("pct_risk", ascending=False)

    return {
        "port_vol_annual": vol,
        "diversification_ratio": div_ratio,
        "effective_n": eff_n,
        "concentration_hhi": hhi,
        "top5_weight": top5,
        "var_95_1d": 1.645 * daily_vol,
        "var_99_1d": 2.326 * daily_vol,
        "contributions": contrib,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. DB-backed orchestrator
# ─────────────────────────────────────────────────────────────────────────────

WEIGHTING_METHODS = ("equal", "score", "inverse_vol", "risk_parity",
                     "min_variance", "max_sharpe")


def construct_portfolio(
    db_path: str,
    scores: pd.Series | dict | None,
    tickers: Optional[Sequence[str]] = None,
    method: str = "risk_parity",
    cov_method: str = "ledoit_wolf",
    lookback: int = TRADING_DAYS_PER_YEAR,
    top_n: Optional[int] = None,
    max_weight: Optional[float] = None,
    min_weight: float = 0.005,
    sector_cap: Optional[float] = None,
) -> dict:
    """Build a constrained, risk-modelled portfolio from a signal.

    Args:
        scores: ticker→score (expected-return signal). Required for 'score' and
                'max_sharpe'; for top_n selection it ranks names. May be None for
                the pure-risk methods if `tickers` is given.
        tickers: explicit candidate set (else derived from `scores`).
        method: weighting scheme (see WEIGHTING_METHODS).
        top_n: keep only the top_n names by score before weighting.
    Returns dict: weights (Series), cov (DataFrame), shrinkage, report (dict),
                  method, n_assets, dropped (names lacking price history).
    """
    if isinstance(scores, dict):
        scores = pd.Series(scores, dtype=float)

    # Candidate universe.
    if tickers is not None:
        cand = list(dict.fromkeys(tickers))
    elif scores is not None and len(scores):
        cand = list(scores.index)
    else:
        return {"weights": pd.Series(dtype=float), "error": "No tickers or scores supplied."}

    # Top-N pre-selection by score.
    if top_n and scores is not None and len(scores):
        ranked = scores.reindex(cand).dropna().sort_values(ascending=False)
        cand = list(ranked.head(top_n).index)

    if not cand:
        return {"weights": pd.Series(dtype=float), "error": "Empty candidate set."}

    # Load returns over the lookback.
    px = _load_panel(db_path, cand, days=_calendar_days_for(lookback))
    if px.empty:
        return {"weights": pd.Series(dtype=float), "error": "No price history for candidates."}
    px = px.tail(lookback + 1)
    rets = px.pct_change().dropna(how="all")

    cov, shrink = estimate_covariance(rets, method=cov_method)
    tk = list(cov.columns)
    dropped = [t for t in cand if t not in tk]
    if not tk:
        return {"weights": pd.Series(dtype=float), "error": "Covariance estimation failed (no overlapping history)."}

    C = cov.values
    sc = (scores.reindex(tk).fillna(0.0).values if scores is not None
          else np.zeros(len(tk)))

    if method == "equal":
        raw = w_equal(len(tk))
    elif method == "score":
        raw = w_score(sc)
    elif method == "inverse_vol":
        raw = w_inverse_vol(C)
    elif method == "risk_parity":
        raw = w_risk_parity(C)
    elif method == "min_variance":
        raw = w_min_variance(C)
    elif method == "max_sharpe":
        raw = w_max_sharpe(C, sc)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose from {WEIGHTING_METHODS}.")

    # Constraints pipeline: dust → position cap → sector cap → renormalise.
    raw = drop_dust(raw, min_weight)
    raw = cap_weights(raw, max_weight)
    if sector_cap is not None:
        cls = classify_universe(db_path, tk)
        sec_map = dict(zip(cls["ticker"], cls["sector"])) if not cls.empty else {}
        sectors = [sec_map.get(t, "(Unknown)") for t in tk]
        raw = apply_sector_caps(raw, sectors, sector_cap)
        raw = cap_weights(raw, max_weight)        # re-enforce position cap after sector redistribution

    weights = pd.Series(raw, index=tk).sort_values(ascending=False)
    weights = weights[weights > 0]
    report = risk_report(weights, cov)

    return {
        "weights": weights,
        "cov": cov,
        "shrinkage": shrink,
        "report": report,
        "method": method,
        "cov_method": cov_method,
        "n_assets": int((weights > 0).sum()),
        "dropped": dropped,
    }
