"""Configuration loading and global seeding."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into a copy of base."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def is_smoke(flag: bool = False) -> bool:
    """Smoke mode is on when the flag is passed or GFD_SMOKE=1."""
    return flag or os.environ.get("GFD_SMOKE") == "1"


def load_config(smoke: bool = False) -> dict:
    """Load config.yaml, deep-merged with smoke.yaml in smoke mode."""
    cfg = yaml.safe_load((CONFIG_DIR / "config.yaml").read_text(encoding="utf-8"))
    cfg["smoke"] = False
    if is_smoke(smoke):
        cfg = _deep_merge(cfg, yaml.safe_load((CONFIG_DIR / "smoke.yaml").read_text(encoding="utf-8")))
    cfg["prompts"] = {int(k): v for k, v in cfg["prompts"].items()}
    cfg["data"]["garment_labels"] = {int(k): v for k, v in cfg["data"]["garment_labels"].items()}
    return cfg


def seed_everything(seed: int) -> None:
    """Seed python, numpy and torch (CPU and CUDA)."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
