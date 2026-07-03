"""
config_manager.py — File-based strategy config registry.

Each strategy = (plugin code in `strategies/`, parameter set in `configs/<id>.yaml`).

A YAML config file looks like:
    id: bb_breakout_v3
    strategy: ema_bb_cross         # plugin name (file in strategies/)
    notes: "Tuned for QQQ + IWM"
    tags: ["breakout", "trend"]
    created: 2026-06-06T12:34:56
    git_commit: a1b2c3d4              # optional, set if in a git repo
    params:
        risky_tickers: [SPY.US, QQQ.US, ...]
        safe_tickers:  [BIL.US, AGG.US]
        lb_windows: [3, 6, 9, 12]
        top_n: 5
        ema_bb_period: 50
        ...

Why this separation:
    * Code (.py) lives in git, changes rarely, code-reviewed
    * Params (YAML) live in git too but change per backtest/sweep
    * A backtest run = (code commit hash + config_id) — fully reproducible
    * Sweeps generate ephemeral configs in configs/sweeps/

CLI:
    python -c "from config_manager import save_config; ..."   # programmatic
    python run_backtest.py configs/bb_v3.yaml                   # one-shot
    python sweep.py configs/bb_v3.yaml --vary top_n=1,3,5,10    # parameter sweep
"""
from __future__ import annotations

import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml

CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
CONFIGS_DIR.mkdir(exist_ok=True, parents=True)
(CONFIGS_DIR / "sweeps").mkdir(exist_ok=True, parents=True)


# ─────────────────────────────────────────────────────────────────────────────
# IDs and paths
# ─────────────────────────────────────────────────────────────────────────────

def _sanitize_id(s: str) -> str:
    """Make an id safe for filenames."""
    s = re.sub(r"[^a-zA-Z0-9_\-.]", "_", s.strip())
    return s or f"unnamed_{int(datetime.utcnow().timestamp())}"


def config_path(config_id: str, sweeps: bool = False) -> Path:
    base = CONFIGS_DIR / "sweeps" if sweeps else CONFIGS_DIR
    return base / f"{_sanitize_id(config_id)}.yaml"


def _try_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Save / load / list
# ─────────────────────────────────────────────────────────────────────────────

def save_config(
    config_id: str,
    plugin_name: str,
    params_dict: dict,
    notes: str = "",
    tags: Optional[list[str]] = None,
    sweeps: bool = False,
    parent_id: Optional[str] = None,
) -> str:
    """Write a YAML config file. Returns the absolute path."""
    out_path = config_path(config_id, sweeps=sweeps)
    data = {
        "id":         _sanitize_id(config_id),
        "strategy":   plugin_name,
        "notes":      notes,
        "tags":       tags or [],
        "parent_id":  parent_id,
        "git_commit": _try_git_commit(),
        "created":    datetime.utcnow().isoformat(timespec="seconds"),
        "params":     _normalize_params(params_dict),
    }
    with open(out_path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)
    return str(out_path)


def load_config(path_or_id: str) -> dict:
    """Load a YAML config. Accepts either a full path or just the config ID."""
    p = Path(path_or_id)
    if not p.exists() and not p.is_absolute():
        # Try as ID in configs/ or configs/sweeps/
        for candidate in (config_path(path_or_id, False), config_path(path_or_id, True)):
            if candidate.exists():
                p = candidate
                break
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {path_or_id}")
    with open(p) as f:
        d = yaml.safe_load(f)
    if not isinstance(d, dict):
        raise ValueError(f"Malformed config {p}: not a mapping")
    return d


def get_config_by_id(config_id: str) -> Optional[dict]:
    """Return the config dict, or None if not found. Tries main and sweeps dirs."""
    try:
        return load_config(config_id)
    except FileNotFoundError:
        return None


def list_configs(include_sweeps: bool = False) -> list[dict]:
    """Return [{id, strategy, created, tags, notes, path, is_sweep}] sorted newest first."""
    out: list[dict] = []
    dirs = [CONFIGS_DIR]
    if include_sweeps:
        dirs.append(CONFIGS_DIR / "sweeps")
    for d in dirs:
        if not d.exists():
            continue
        for p in d.glob("*.yaml"):
            try:
                cfg = load_config(str(p))
                out.append({
                    "id":       cfg.get("id", p.stem),
                    "strategy": cfg.get("strategy", "?"),
                    "created":  cfg.get("created", ""),
                    "tags":     cfg.get("tags", []),
                    "notes":    cfg.get("notes", ""),
                    "path":     str(p),
                    "is_sweep": "sweeps" in str(p),
                })
            except Exception:
                continue
    return sorted(out, key=lambda r: r["created"], reverse=True)


def delete_config(config_id: str, sweeps: bool = False) -> bool:
    p = config_path(config_id, sweeps=sweeps)
    if p.exists():
        p.unlink()
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Params normalisation — Params dataclass → plain dict (YAML-safe)
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_params(p: Any) -> dict:
    """
    Convert various input shapes into a plain dict of primitives/lists for YAML.
    Accepts: a Params dataclass instance, a plain dict, or any object with __dict__.
    """
    if hasattr(p, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(p)
    if isinstance(p, dict):
        return p
    if hasattr(p, "__dict__"):
        return dict(p.__dict__)
    raise TypeError(f"Cannot normalize params of type {type(p)}")


def params_to_dataclass(params_dict: dict, params_cls):
    """
    Build an instance of `params_cls` (the Params dataclass) from a YAML-loaded
    dict, ignoring keys that aren't fields. Use this when applying a config.
    """
    from dataclasses import fields
    valid = {f.name for f in fields(params_cls)}
    filtered = {k: v for k, v in params_dict.items() if k in valid}
    return params_cls(**filtered)


# ─────────────────────────────────────────────────────────────────────────────
# Sweep grid utility — expand "vary" axes into N child configs
# ─────────────────────────────────────────────────────────────────────────────

def expand_sweep(
    base_config: dict,
    vary: dict[str, list],
) -> list[dict]:
    """
    Given a base config and a {param: [values]} dict, return a list of child
    config dicts — one per parameter combination. Used by sweep.py.
    """
    import itertools
    keys = list(vary.keys())
    grids = list(itertools.product(*[vary[k] for k in keys]))
    children = []
    for combo in grids:
        child = {**base_config}
        child["params"] = {**base_config.get("params", {})}
        suffix_parts = []
        for k, v in zip(keys, combo):
            child["params"][k] = v
            suffix_parts.append(f"{k}={v}")
        child["id"]        = f"{base_config['id']}__{'__'.join(suffix_parts)}"
        child["parent_id"] = base_config.get("id")
        child["created"]   = datetime.utcnow().isoformat(timespec="seconds")
        children.append(child)
    return children
