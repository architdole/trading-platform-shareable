"""
strategy_loader.py — Pluggable strategy registry.

A strategy plugin is a `.py` file under `strategies/` that defines:

    META = {
        "name":        "<unique_name>",         # required; used as primary key
        "version":     "v1",                    # plugin's own version string
        "description": "<one-liner>",
        "author":      "<who>",
        "uses_params": ["lb_windows", "top_n", ...],  # which Params fields it actually reads
    }

    def signal(prices_m, params, core):
        '''Return target weights DataFrame aligned to prices_m.'''
        ...

`core` is the host module (the Streamlit app or the paper trader's exec'd
namespace) — it exposes shared helpers (_mom_score, _build_weights,
_ema_bb_cross_mask, _ta, etc.) so plugins don't need direct imports.

Discovery is filesystem-driven (no manifest), so dropping a new file in
`strategies/` registers it on the next `discover(reload=True)` call.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

_REGISTRY: dict[str, dict[str, Any]] = {}


def _strategies_dir() -> Path:
    return Path(__file__).resolve().parent / "strategies"


def discover(reload: bool = False) -> dict[str, dict[str, Any]]:
    """Scan strategies/ and register every plugin that exports META + signal()."""
    global _REGISTRY
    if _REGISTRY and not reload:
        return _REGISTRY
    _REGISTRY = {}
    sdir = _strategies_dir()
    sdir.mkdir(exist_ok=True, parents=True)
    for f in sorted(sdir.glob("*.py")):
        if f.name.startswith("_"):
            continue
        try:
            mod_name = f"_strategy_plugin_{f.stem}"
            spec = importlib.util.spec_from_file_location(mod_name, f)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            meta = getattr(mod, "META", None)
            fn = getattr(mod, "signal", None)
            if not isinstance(meta, dict) or not callable(fn):
                log.warning("Skipped %s: missing META or signal()", f.name)
                continue
            name = meta.get("name") or f.stem
            _REGISTRY[name] = {
                "module": mod,
                "signal": fn,
                "meta": meta,
                "path": str(f),
            }
        except Exception as e:
            log.exception("Failed to load strategy plugin %s: %s", f, e)
    return _REGISTRY


def load_signal(name: str) -> Callable:
    """Return the signal callable for a plugin by name. Reloads once on miss."""
    if name not in _REGISTRY:
        discover(reload=True)
    if name not in _REGISTRY:
        raise KeyError(
            f"Strategy plugin '{name}' not found. Available: {list(_REGISTRY)}"
        )
    return _REGISTRY[name]["signal"]


def get_meta(name: str) -> dict | None:
    discover()
    return _REGISTRY.get(name, {}).get("meta")


def list_plugins() -> list[dict]:
    """Return a list of {name, meta, path} for every registered plugin."""
    discover()
    return [
        {"name": n, "meta": v["meta"], "path": v["path"]}
        for n, v in _REGISTRY.items()
    ]


def has(name: str) -> bool:
    discover()
    return name in _REGISTRY
