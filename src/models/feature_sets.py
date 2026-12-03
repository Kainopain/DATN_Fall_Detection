"""Tập con đặc trưng cho ablation 'chỉ tọa độ' vs 'tọa độ + vận tốc'."""
from __future__ import annotations

import numpy as np

from src.features.window import FEATURE_DIM, FEATURE_NAMES

_VEL = {"v_hip_x", "v_hip_y", "v_angle", "v_bbox_h"}

FEATURE_SETS: dict[str, list[int]] = {
    "all": list(range(FEATURE_DIM)),
    # chỉ tọa độ khớp chuẩn hóa + mask + cờ hợp lệ (không có hình học/động học tường minh)
    "coords": list(range(0, 51)) + [FEATURE_NAMES.index("frame_valid")],
    # bỏ riêng các kênh vận tốc
    "no_velocity": [i for i, n in enumerate(FEATURE_NAMES) if n not in _VEL],
}


def select(x: np.ndarray, name: str) -> np.ndarray:
    return x[..., FEATURE_SETS[name]]
