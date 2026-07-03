"""
component_loader.py — Pluggable strategy COMPONENTS.

A strategy can be a monolithic plugin (one signal() function) OR a composition
of mix-and-match COMPONENTS, each implementing one role:

    KINDS = {entry, exit, pyramid, stop, reentry}

Layout on disk:
    components/entry/dual_momentum_rank.py
    components/exit/momentum_reversal.py
    components/pyramid/momentum_boost.py
    components/stop/trailing_pct.py
    components/reentry/cooldown.py

Each component file exports:
    META = {
        "name":        "<unique within kind>",
        "kind":        "entry" | "exit" | "pyramid" | "stop" | "reentry",
        "version":     "v1",
        "description": "<one-liner>",
        "author":      "<who>",
        "uses_params": ["lb_windows", ...],   # Params fields the component reads
    }

    # Signatures by kind:
    #   entry:    entry_mask(prices_m, params, core) -> DataFrame[0/1]
    #             1 = ticker is a buy candidate at that bar
    #   exit:     exit_mask(prices_m, params, core)  -> DataFrame[0/1]
    #             1 = if currently held, exit at that bar
    #   pyramid:  pyramid_factor(prices_m, params, core, weights) -> DataFrame (>=1)
    #             multiplier applied to existing weights
    #   stop:     stop_apply(weights, prices_m, params, core)     -> DataFrame
    #             returns weights post-stop (full replacement for _apply_stops_single_pass)
    #   reentry:  reentry_cooldown(prices_m, params, core)        -> int (bars)
    #             how many bars to block re-entry after a stop fires

A "recipe" picks one of each kind. The composer in strategies/composed.py
resolves the recipe at run time, calls each component in order, and returns
final weights — making any combination of (entry × exit × pyramid × stop ×
reentry) backtestable, sweepable, and paper-tradable.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

KINDS = ("entry", "exit", "pyramid", "stop", "reentry")

# Nested registry: {kind: {name: {module, fn, meta, path}}}
_REGISTRY: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in KINDS}


def _components_dir() -> Path:
    return Path(__file__).resolve().parent / "components"


def _entry_fn_name(kind: str) -> str:
    return {
        "entry":   "entry_mask",
        "exit":    "exit_mask",
        "pyramid": "pyramid_factor",
        "stop":    "stop_apply",
        "reentry": "reentry_cooldown",
    }[kind]


def discover(reload: bool = False) -> dict[str, dict[str, dict[str, Any]]]:
    """Scan components/<kind>/*.py and register every valid component."""
    global _REGISTRY
    if any(_REGISTRY[k] for k in KINDS) and not reload:
        return _REGISTRY
    _REGISTRY = {k: {} for k in KINDS}
    root = _components_dir()
    root.mkdir(exist_ok=True, parents=True)
    for kind in KINDS:
        kdir = root / kind
        kdir.mkdir(exist_ok=True, parents=True)
        for f in sorted(kdir.glob("*.py")):
            if f.name.startswith("_"):
                continue
            try:
                mod_name = f"_component_{kind}_{f.stem}"
                spec = importlib.util.spec_from_file_location(mod_name, f)
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                meta = getattr(mod, "META", None)
                fn_name = _entry_fn_name(kind)
                fn = getattr(mod, fn_name, None)
                if not isinstance(meta, dict) or not callable(fn):
                    log.warning("Skipped %s: missing META or %s()", f.name, fn_name)
                    continue
                # Enforce META.kind == folder; reject mismatches loudly.
                meta_kind = meta.get("kind")
                if meta_kind and meta_kind != kind:
                    log.warning(
                        "Skipped %s: META.kind=%r but folder=%r",
                        f.name, meta_kind, kind,
                    )
                    continue
                if not meta_kind:
                    # Auto-stamp kind to prevent later confusion.
                    meta = {**meta, "kind": kind}
                name = meta.get("name") or f.stem
                if name in _REGISTRY[kind]:
                    log.warning(
                        "Duplicate component name %r in kind %r — %s overrides %s",
                        name, kind, f, _REGISTRY[kind][name]["path"],
                    )
                _REGISTRY[kind][name] = {
                    "module": mod,
                    "fn": fn,
                    "meta": meta,
                    "path": str(f),
                }
            except Exception as e:
                log.exception("Failed to load component %s/%s: %s", kind, f, e)
    return _REGISTRY


def load(kind: str, name: str) -> Callable:
    """Return the implementation function for a component."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind {kind!r}. Valid: {KINDS}")
    if name not in _REGISTRY.get(kind, {}):
        discover(reload=True)
    if name not in _REGISTRY.get(kind, {}):
        raise KeyError(
            f"Component '{name}' not found in kind '{kind}'. "
            f"Available: {list(_REGISTRY.get(kind, {}).keys())}"
        )
    return _REGISTRY[kind][name]["fn"]


def get_meta(kind: str, name: str) -> dict | None:
    discover()
    return _REGISTRY.get(kind, {}).get(name, {}).get("meta")


def list_kind(kind: str) -> list[dict]:
    """Return [{name, meta, path}, ...] for one kind."""
    discover()
    return [
        {"name": n, "meta": v["meta"], "path": v["path"]}
        for n, v in _REGISTRY.get(kind, {}).items()
    ]


def list_all() -> dict[str, list[dict]]:
    """Return {kind: [{name, meta, path}, ...]} for every kind."""
    discover()
    return {k: list_kind(k) for k in KINDS}


def default_recipe() -> dict[str, str]:
    """A recipe of safe defaults — one entry per kind."""
    discover()
    out = {}
    for kind in KINDS:
        names = list(_REGISTRY.get(kind, {}).keys())
        if not names:
            continue
        # Prefer "none" or "default" if present; otherwise the first one
        for preferred in ("none", "default"):
            if preferred in names:
                out[kind] = preferred
                break
        else:
            out[kind] = names[0]
    return out
