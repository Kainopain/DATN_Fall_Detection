"""Tiện ích chung: seed, chuẩn hóa (thống kê CHỈ từ train), đóng gói model để suy luận."""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.models.feature_sets import FEATURE_SETS
from src.models.temporal import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        flat = X.reshape(-1, X.shape[-1])
        return cls(flat.mean(0).astype(np.float32), np.maximum(flat.std(0), 1e-3).astype(np.float32))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: Path) -> "Standardizer":
        z = np.load(path)
        return cls(z["mean"], z["std"])


@torch.no_grad()
def predict_proba(model: torch.nn.Module, X: np.ndarray, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


class FallClassifier:
    """Gói model đã train để suy luận: chọn đặc trưng → chuẩn hóa → p(fall)."""

    def __init__(self, model_dir: str | Path):
        d = Path(model_dir)
        self.cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.feat_idx = FEATURE_SETS[self.cfg["feature_set"]]
        self.scaler = Standardizer.load(d / "scaler.npz")
        self.model = build_model(self.cfg["model"], len(self.feat_idx), **self.cfg.get("model_kw", {}))
        self.model.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        self.window = int(self.cfg["preprocess"]["window"])
        self.stride = int(self.cfg["preprocess"]["stride"])
        self.fps = float(self.cfg["preprocess"]["fps"])
        self.min_valid = float(self.cfg["preprocess"].get("min_valid_ratio", 0.6))
        self.last_latency_ms: Optional[float] = None

    def __call__(self, x: np.ndarray) -> float:
        """x: [T, D_full] → p(fall)."""
        t0 = time.perf_counter()
        z = self.scaler(x[None, :, self.feat_idx])
        with torch.no_grad():
            p = float(torch.sigmoid(self.model(torch.from_numpy(z)))[0])
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return p
