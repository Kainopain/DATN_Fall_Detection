import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.keypoints import (L_ANK, L_HIP, L_KNE, L_SHO, NOSE, R_ANK, R_HIP,  # noqa: E402
                                  R_KNE, R_SHO)


def standing_pose(cx=320.0, foot_y=400.0, h=300.0) -> np.ndarray:
    """Người đứng thẳng tổng hợp (pixel)."""
    kp = np.zeros((17, 2), np.float32)
    kp[:, 0] = cx
    kp[NOSE] = (cx, foot_y - h)
    for j in range(1, 5):
        kp[j] = (cx + (-8 if j % 2 else 8), foot_y - h + 5)
    kp[L_SHO], kp[R_SHO] = (cx - 25, foot_y - h * 0.8), (cx + 25, foot_y - h * 0.8)
    kp[7], kp[8] = (cx - 30, foot_y - h * 0.6), (cx + 30, foot_y - h * 0.6)
    kp[9], kp[10] = (cx - 30, foot_y - h * 0.45), (cx + 30, foot_y - h * 0.45)
    kp[L_HIP], kp[R_HIP] = (cx - 15, foot_y - h * 0.5), (cx + 15, foot_y - h * 0.5)
    kp[L_KNE], kp[R_KNE] = (cx - 15, foot_y - h * 0.25), (cx + 15, foot_y - h * 0.25)
    kp[L_ANK], kp[R_ANK] = (cx - 15, foot_y), (cx + 15, foot_y)
    return kp


def rotate(kp: np.ndarray, deg: float, pivot: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    return (kp - pivot) @ R.T + pivot


def fall_sequence(n=40, fps=10.0, fall_start=15, fall_len=6):
    """Đứng → ngã xoay quanh mắt cá 90° trong fall_len frame → nằm."""
    base = standing_pose()
    pivot = base[L_ANK].copy()
    kps = []
    for i in range(n):
        frac = np.clip((i - fall_start) / fall_len, 0, 1)
        kps.append(rotate(base, 90 * frac, pivot))
    kp = np.stack(kps)
    conf = np.ones((n, 17), np.float32) * 0.9
    t = np.arange(n) / fps
    return kp, conf, t


def static_sequence(n=40, fps=10.0):
    kp = np.repeat(standing_pose()[None], n, 0)
    return kp, np.ones((n, 17), np.float32) * 0.9, np.arange(n) / fps


@pytest.fixture
def fall_seq():
    return fall_sequence()


@pytest.fixture
def static_seq():
    return static_sequence()
