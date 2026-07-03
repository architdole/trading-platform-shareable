"""
test_selection.py — 12-test integration suite for the selection layer.

Mirrors the existing platform convention: synthetic data, deterministic seeds,
no network. Runnable two ways:
    pytest test_selection.py
    python test_selection.py          # prints a PASS/FAIL table

The headline test (#12) is the walk-forward check that target_exposure()
delivers a shallower drawdown through an engineered crash than RS-ranking alone.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selection import (  # noqa: E402
    SelectionParams, _features_for_ticker, screen, target_exposure,
)


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #
def _ohlcv(close: pd.Series, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(close)
    high = close * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.004, n)))
    vol = rng.integers(100_000, 500_000, n).astype(float)
    return pd.DataFrame({"close": close, "high": high, "low": low, "volume": vol})


def make_universe(n: int = 30, days: int = 700, seed: int = 7):
    """A correlated equity universe with a bull run, a sharp crash + rebound."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-01", periods=days)

    drift = np.full(days, 0.0007)
    vol = np.full(days, 0.008)
    crash = days - 180
    drift[crash:crash + 30] = -0.013      # ~32% drawdown over 30 sessions
    vol[crash:crash + 30] = 0.030
    drift[crash + 30:crash + 70] = 0.0008  # choppy rebound
    vol[crash + 30:crash + 70] = 0.020
    mkt = rng.normal(drift, vol)
    index = pd.Series(1000 * np.cumprod(1 + mkt), index=dates, name="close")

    data, sectors = {}, {}
    secs = ["FIN", "IT", "PHARMA", "ENERGY", "FMCG"]
    for i in range(n):
        beta = rng.uniform(0.8, 1.3)
        idio = rng.normal(rng.normal(0.0004, 0.0004), 0.012, days)
        close = pd.Series(100 * np.cumprod(1 + beta * mkt + idio), index=dates)
        tkr = f"STK{i:02d}"
        data[tkr] = _ohlcv(close, seed=seed + i)
        sectors[tkr] = secs[i % len(secs)]
    return data, index, sectors


def _trend(direction: float, days: int = 320, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.normal(direction, 0.006, days)
    return _ohlcv(pd.Series(100 * np.cumprod(1 + r),
                            index=pd.bdate_range("2018-01-01", periods=days)))


def _bull_index(annual_vol: float, days: int = 260, drift: float = 0.0008,
                seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, annual_vol / np.sqrt(252), days)
    return pd.Series(1000 * np.cumprod(1 + r),
                     index=pd.bdate_range("2018-01-01", periods=days), name="close")


def _max_dd(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1.0).min())


def walk_forward(data, index, sectors, p, step=10, overlay=True) -> pd.Series:
    dates = index.index
    start = max(p.ma_slow, p.high_window) + p.rs_skip_days + 5
    eq, equity, t = 1.0, [1.0], start
    while t + step < len(dates):
        asof = dates[t]
        picks = screen({k: v.loc[:asof] for k, v in data.items()}, sectors, p)
        expo = target_exposure(index.loc[:asof], p) if overlay else p.max_gross
        if len(picks) == 0 or expo == 0:
            ret = 0.0
        else:
            fwd = [data[tk]["close"].iloc[t + step] / data[tk]["close"].iloc[t] - 1.0
                   for tk in picks.index]
            ret = expo * float(np.mean(fwd))
        eq *= (1.0 + ret)
        equity.append(eq)
        t += step
    return pd.Series(equity)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
P = SelectionParams()
UNIV, INDEX, SECTORS = make_universe()
# Selection tests evaluate during the bull phase; the full series ends mid-crash,
# where the trend gate (correctly) filters everything to an empty shortlist.
BULL = {k: v.iloc[:420] for k, v in UNIV.items()}


def test_01_features_keys_and_finite():
    f = _features_for_ticker(_trend(0.0015), P)
    for k in ["rs_raw", "px", "atr", "trend_ok", "extension_atr",
              "risk_pct", "adv", "tightness", "nearhigh"]:
        assert k in f
    assert np.isfinite(f["rs_raw"]) and np.isfinite(f["atr"])


def test_02_short_series_guard():
    short = _trend(0.001, days=120)
    assert np.isnan(_features_for_ticker(short, P)["rs_raw"])


def test_03_rs_skip_changes_signal():
    df = _trend(0.0012, seed=9)
    a = _features_for_ticker(df, SelectionParams(rs_skip_days=0))["rs_raw"]
    b = _features_for_ticker(df, SelectionParams(rs_skip_days=15))["rs_raw"]
    assert a != b


def test_04_nearhigh_bounded():
    nh = _features_for_ticker(_trend(0.0012), P)["nearhigh"]
    assert 0.0 <= nh <= 1.0


def test_05_trend_gate_direction():
    assert _features_for_ticker(_trend(0.0015), P)["trend_ok"] is True
    assert _features_for_ticker(_trend(-0.0015), P)["trend_ok"] is False


def test_06_respects_max_positions():
    out = screen(BULL, SECTORS, SelectionParams(max_positions=5, sector_cap=5))
    assert 0 < len(out) <= 5


def test_07_respects_sector_cap():
    out = screen(BULL, SECTORS, SelectionParams(max_positions=20, sector_cap=2))
    assert out["sector"].value_counts().max() <= 2


def test_08_sorted_by_score():
    out = screen(BULL, SECTORS, P)
    assert list(out["score"]) == sorted(out["score"], reverse=True)


def test_09_score_in_unit_interval():
    out = screen(BULL, SECTORS, P)
    assert (out["score"] >= 0).all() and (out["score"] <= 1).all()


def test_10_exposure_zero_in_bear():
    rng = np.random.default_rng(2)
    bear = pd.Series(1000 * np.cumprod(1 + rng.normal(-0.0015, 0.012, 260)),
                     index=pd.bdate_range("2018-01-01", periods=260))
    assert target_exposure(bear, P) == 0.0


def test_11_exposure_scales_inverse_vol():
    p = SelectionParams(max_gross=3.0)
    lo = target_exposure(_bull_index(0.10, seed=3), p)
    hi = target_exposure(_bull_index(0.25, seed=4), p)
    assert 0 < hi < lo <= p.max_gross


def test_12_overlay_reduces_drawdown():
    with_overlay = walk_forward(UNIV, INDEX, SECTORS, P, overlay=True)
    no_overlay = walk_forward(UNIV, INDEX, SECTORS, P, overlay=False)
    dd_on, dd_off = _max_dd(with_overlay), _max_dd(no_overlay)
    # both negative; the overlay's drawdown must be shallower (closer to zero)
    assert dd_on >= dd_off
    test_12_overlay_reduces_drawdown.detail = (
        f"drawdown  overlay={dd_on:6.1%}   unscaled={dd_off:6.1%}")


# --------------------------------------------------------------------------- #
# Standalone runner
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    tests = sorted(k for k in globals() if k.startswith("test_"))
    passed = 0
    print(f"\nRunning {len(tests)} tests against synthetic data\n" + "-" * 52)
    for name in tests:
        try:
            globals()[name]()
            detail = getattr(globals()[name], "detail", "")
            print(f"PASS  {name:42s} {detail}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {name:42s} {e}")
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {name:42s} {type(e).__name__}: {e}")
    print("-" * 52)
    print(f"{passed}/{len(tests)} passed")
    sys.exit(0 if passed == len(tests) else 1)
