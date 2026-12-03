"""B0 — Baseline luật hình học trên một cửa sổ.

Ngã ≈ (1) hông đi xuống nhanh + (2) thân nghiêng mạnh ở cuối cửa sổ
+ (3) tổng độ hạ hông đủ lớn. Điểm số mềm để vẽ PR / quét ngưỡng:
    score = clip(min(v/v_thr, a/a_thr, d/d_thr) / 2, 0, 1)
→ score ≥ 0.5  ⇔  thỏa cả ba điều kiện.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.features.window import SCALAR_IDX


@dataclass
class RuleParams:
    v_thr: float = 2.0      # vận tốc hông xuống (s/giây), s = chiều dài thân
    angle_thr: float = 50.0  # góc thân cuối cửa sổ (độ)
    drop_thr: float = 0.8    # độ hạ hông tối đa trong cửa sổ (đơn vị s)
    tail: int = 3            # số frame cuối dùng để ước lượng tư thế sau

    def to_dict(self) -> dict:
        return asdict(self)


def rule_score(x: np.ndarray, angle_deg: np.ndarray, p: RuleParams) -> float:
    vy = x[:, SCALAR_IDX["v_hip_y"]]
    dy = x[:, SCALAR_IDX["disp_y"]]
    v = float(np.max(vy))
    a = float(np.median(angle_deg[-p.tail:]))
    d = float(np.max(dy) - np.min(dy[: max(1, len(dy) // 2)]))
    r = min(v / p.v_thr, a / p.angle_thr, d / p.drop_thr)
    return float(np.clip(r / 2.0, 0.0, 1.0))


def rule_scores(X: np.ndarray, angles: np.ndarray, p: RuleParams) -> np.ndarray:
    return np.array([rule_score(x, a, p) for x, a in zip(X, angles)], dtype=np.float32)


def angle_from_features(X: np.ndarray) -> np.ndarray:
    """Khôi phục |góc thân| (độ) từ sin/cos đã lưu trong tensor đặc trưng."""
    s = X[..., SCALAR_IDX["trunk_sin"]]
    c = X[..., SCALAR_IDX["trunk_cos"]]
    return np.degrees(np.abs(np.arctan2(s, c)))
