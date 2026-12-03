"""Đọc cấu hình YAML trong configs/."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def load_yaml(name: str | Path) -> dict[str, Any]:
    p = Path(name)
    if not p.is_absolute() and not p.exists():
        p = CONFIG_DIR / p
        if p.suffix == "":
            p = p.with_suffix(".yaml")
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
