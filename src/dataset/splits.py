"""Chia tập ở mức NHÓM (người / phiên / chuỗi) trước khi tạo cửa sổ — chống rò rỉ."""
from __future__ import annotations

import numpy as np


def group_split(groups: list[str], labels: list[int], train: float = 0.7, val: float = 0.15,
                seed: int = 42) -> dict[str, str]:
    """Chia phân tầng theo nhãn nhóm (nhóm có ngã / không ngã) để giữ tỷ lệ lớp."""
    rng = np.random.default_rng(seed)
    out: dict[str, str] = {}
    groups = np.asarray(groups)
    labels = np.asarray(labels)
    for lab in np.unique(labels):
        g = groups[labels == lab].copy()
        rng.shuffle(g)
        n = len(g)
        n_tr = int(round(n * train))
        n_va = int(round(n * val))
        if n >= 3:
            n_va = max(n_va, 1)
            n_te = max(n - n_tr - n_va, 1)
            n_tr = n - n_va - n_te
        for i, x in enumerate(g):
            out[str(x)] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return out


def scenario_matched_split(groups: list[str], labels: list[int], scenarios: list[str],
                           seed: int = 42) -> dict[str, str]:
    """Val và test mỗi tập = 1 nhóm FALL + 1 nhóm NON_FALL CÙNG bối cảnh (2 bối cảnh khác nhau),
    phần còn lại là train. Tránh tập test mà lớp trùng với bối cảnh (vd. ngã-từ-giường vs đứng)."""
    rng = np.random.default_rng(seed)
    g, lab, sc = np.asarray(groups), np.asarray(labels), np.asarray(scenarios)
    shared = sorted(set(sc[lab == 1]) & set(sc[lab == 0]))
    if len(shared) < 2:
        raise ValueError("cần ≥ 2 bối cảnh có cả hai lớp")
    picks = rng.choice(shared, size=2, replace=False)
    out = {str(x): "train" for x in g}
    for part, s in zip(("val", "test"), picks):
        for cls in (1, 0):
            cand = sorted(g[(lab == cls) & (sc == s)])
            out[str(cand[int(rng.integers(len(cand)))])] = part
    return out


def group_kfold(groups: np.ndarray, labels: np.ndarray, k: int, seed: int = 42) -> list[np.ndarray]:
    """Trả về k mảng nhóm (fold) phân tầng theo nhãn nhóm."""
    rng = np.random.default_rng(seed)
    folds: list[list] = [[] for _ in range(k)]
    for lab in np.unique(labels):
        g = groups[labels == lab].copy()
        rng.shuffle(g)
        for i, x in enumerate(g):
            folds[i % k].append(x)
    return [np.array(f) for f in folds]
