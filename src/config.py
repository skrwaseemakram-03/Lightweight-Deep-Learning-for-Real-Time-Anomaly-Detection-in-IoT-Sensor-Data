from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    config_path = (PROJECT_ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        base = load_config(parent)
        cfg = deep_update(base, cfg)
    cfg["_config_path"] = str(config_path)
    return cfg


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def path_from_config(cfg: dict[str, Any], section: str, key: str) -> Path:
    return resolve_path(cfg[section][key])


def ensure_directories(cfg: dict[str, Any]) -> None:
    for section in ("paths",):
        for key, value in cfg.get(section, {}).items():
            if key.endswith("_dir") or key in {"outputs_dir"}:
                resolve_path(value).mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # type: ignore

        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass
