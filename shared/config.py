"""Memuat YAML dan menggabungkannya di atas env_defaults.yaml."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = Path(__file__).with_name("env_defaults.yaml")


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_chain(path) -> dict:
    """YAML misi; kunci `inherit` (path relatif terhadap berkas itu) = berkas misi lain yang ditimpa olehnya."""
    path = Path(path)
    y = load_yaml(path)
    base = y.pop("inherit", None)
    return deep_merge(_load_chain(path.parent / base), y) if base else y


def load_env_config(mission_yaml=None, overrides: dict | None = None) -> dict:
    cfg = load_yaml(DEFAULTS)
    if mission_yaml is not None:
        cfg = deep_merge(cfg, _load_chain(mission_yaml))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg
