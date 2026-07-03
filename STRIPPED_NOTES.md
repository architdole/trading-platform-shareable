# Stripped notes — what was removed from this repo

This is a **stripped shareable version** of a private research/trading platform.
Certain proprietary components have been removed. The framework, data layer,
UI shell, and generic plumbing remain intact — but the strategy signals
themselves are gone.

## What was removed

### Entire files deleted
- `momentum.py` — standalone portfolio-level momentum utilities
- `strategies/dual_momentum.py` — dual-momentum strategy plugin
- `strategies/rs_rotation.py` — RS rotation strategy plugin
- `fetch_delisted_nse.py` — delisted-name data ingestion research
- `test_momentum.py`, `test_hf_momentum.py` — tests of removed code
- `rs_ema_pyramid.py` — proprietary RS-with-EMA-pyramiding research
- `run_rs_*.py` — several proprietary research/sweep scripts
- `configs/india_*_bharat_momentum.yaml` — BharatTrader-specific configs

### Surgically removed from `hf_dual_momentum_pro_v8.py`
- `_mom_score()` — composite z-score momentum signal
- `_rs_bharat_score()` — BharatTrader RS 0..1 confidence score
- `_rs_bharat_rank_signal()` — arctan-slope RS ranking signal
- `_roc_blend()` — rate-of-change momentum ranking
- `_sharpe_mom_blend()` — Sharpe-adjusted momentum ranking
- `_relative_rank_signal()` — cross-sectional ranking dispatcher
- Sidebar expander: "🇮🇳 RS of a Stock (BharatTrader)"
- Params dataclass fields:
  `use_rs_bharat`, `rs_bharat_sma`, `rs_bharat_trend_lb`, `rs_bharat_floor`,
  `rs_exit_thr`, `rsi_exit_thr`, `selection_mode`
- Session-state initializers and BASE Params kwargs for the above
- Step-3b RS-gate block inside `_build_weights()`

### Removed from `indicators.py`
- `ind_rs_bharat()` — single-series RS indicator
- Its CATALOG registry entry

### Never in the repo (already gitignored)
- All `.duckdb` warehouse files — contain price data + EODHD API key
- `.env` / API keys / credentials
- `exports/` and research CSVs (`backtest_results.csv`, `india_all_backtest.csv`, `rs_cagr_*.csv`)
- Pickled research artefacts

## What still works out of the box

- Data warehouse layer (`data_layer.py`, `data_warehouse.py`, `eodhd_client.py`)
- Universe provider (`universe_provider.py`) with all constituent-fetch code
- Config manager (`config_manager.py`) — YAML strategy configs
- Strategy plugin loader (`strategy_loader.py`) + component loader
- Composed strategy engine (`strategies/composed.py`) and its rule DSL
- EMA×BB cross plugin (`strategies/ema_bb_cross.py`)
- Sidebar UI shell, module selector, all non-signal UI
- Backtesting engine framework (`_build_weights` outer shell, stops, etc.)
- Paper trading + live broker scaffolding
- Market analysis module

## What you must add before running a backtest

The strategy dispatch path in `run_scenario()` calls `strategy_loader.load_signal(plugin_name)`.
The default plugin name is `dual_momentum`, which has been removed. You need to either:

1. **Change the default plugin name** — set the sidebar `Strategy Plugin` to
   `example_signal` (a trivial buy-and-hold demo we ship as
   `strategies/example_signal.py`), OR:
2. **Add your own strategy plugin** — drop a `.py` file in `strategies/`
   exporting `META` and `signal(prices_m, params, core)`. See
   `strategies/example_signal.py` for the contract.
3. **If you need a signal-scoring helper** — the removed `_mom_score`,
   `_rs_bharat_score`, `_relative_rank_signal` used to live in
   `hf_dual_momentum_pro_v8.py`. Reimplement in your plugin or add a
   helper module.

## Quick start

```bash
# 1. Create a virtualenv and install deps
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the Streamlit app
streamlit run hf_dual_momentum_pro_v8.py

# 3. In the sidebar, set "Strategy Plugin" = "example_signal"
#    Set data source, pick tickers, click Run Backtest.
```

## Notes on structure

- The engine expects strategy plugins to return a target-weights `DataFrame`
  aligned to the monthly price panel.
- `_build_weights()` is now a thin shell — the ranking logic lived in the
  removed functions. You'll need to reimplement whatever ranking / sizing
  logic your strategy needs inside your plugin's `signal()`.
- Stops (`_apply_stops_single_pass`) still work as-is; plugins only need
  to produce the target weights.
- The Params dataclass no longer has RS-specific fields; add your own to
  `Params` if you need them.

## License

Original codebase is proprietary. This stripped version is shared under
whatever terms the original author negotiated with you separately.
