"""YAML configuration loading with profile inheritance."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .utils import stable_hash


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config; `extends: other.yaml` is resolved relative to the file."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    cfg.setdefault("profile", path.stem)
    validate_config(cfg)
    return cfg


REQUIRED_KEYS = ["profile", "output_dir", "seeds", "agents", "sandbox", "detection", "protection", "analysis"]


def validate_config(cfg: dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"config missing keys: {missing}")
    if not cfg["agents"]:
        raise ValueError("config must list at least one agent")
    for a in cfg["agents"]:
        for k in ("name", "backend", "model"):
            if k not in a:
                raise ValueError(f"agent entry missing '{k}': {a}")
        if a["backend"] not in {"mock", "openai_compat", "anthropic"}:
            raise ValueError(f"unknown backend {a['backend']}")
    alpha = cfg["detection"].get("conformal_alpha", 0.05)
    if not 0 < alpha < 1:
        raise ValueError("conformal_alpha must be in (0,1)")


def experiment_id(cfg: dict[str, Any]) -> str:
    return f"{cfg['profile']}-{stable_hash(cfg, 8)}"
