"""Baseline B0 (luật hình học) và B1 (MLP / Random Forest trên thống kê window)."""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset.windows import WindowSet
from src.features.window import SCALAR_IDX, window_stats
from src.models.rules import RuleParams, angle_from_features, rule_scores


def labeled_train_windows(ws: WindowSet, train_clips, min_valid: float) -> tuple[np.ndarray, np.ndarray]:
    """Window có nhãn 0/1 + (với clip FALL chỉ có nhãn clip) 1 window giả-dương mỗi clip:
    window có vận tốc hông đi xuống lớn nhất. Ghi rõ đây là nhãn giả cho baseline."""
    usable = ws.valid >= min_valid
    m = ws.subset_clips(train_clips) & usable
    idx = list(np.where(m & (ws.y >= 0))[0])
    y = list(ws.y[idx].astype(int))
    vy = ws.X[..., SCALAR_IDX["v_hip_y"]].max(1)
    for c in train_clips:
        if ws.clips[c]["label"] != 1:
            continue
        ci = np.where((ws.clip == c) & usable)[0]
        if len(ci) and not (ws.y[ci] == 1).any():
            idx.append(int(ci[np.argmax(vy[ci])]))
            y.append(1)
    return np.array(idx, int), np.array(y, int)


def fit_rules(ws: WindowSet, idx: np.ndarray, y: np.ndarray) -> RuleParams:
    """Chọn ngưỡng luật bằng lưới trên TẬP TRAIN (F1 window)."""
    X = ws.X[idx]
    ang = angle_from_features(X)
    best, best_p = -1.0, RuleParams()
    for v, a, d in itertools.product([1.0, 1.5, 2.0, 3.0, 4.0], [35, 45, 55, 65], [0.3, 0.6, 0.9, 1.2]):
        p = RuleParams(v, a, d)
        f = f1_score(y, rule_scores(X, ang, p) >= 0.5, zero_division=0)
        if f > best:
            best, best_p = f, p
    return best_p


def predict_rules(ws: WindowSet, p: RuleParams) -> np.ndarray:
    return rule_scores(ws.X, angle_from_features(ws.X), p)


def stats_matrix(X: np.ndarray) -> np.ndarray:
    return np.stack([window_stats(x) for x in X]) if len(X) else np.zeros((0, 55), np.float32)


def fit_sklearn(kind: str, ws: WindowSet, idx: np.ndarray, y: np.ndarray, seed: int = 42):
    # augment: thêm bản lật ngang
    S = np.concatenate([stats_matrix(ws.X[idx]), stats_matrix(ws.Xf[idx])])
    yy = np.concatenate([y, y])
    if kind == "mlp":
        clf = make_pipeline(StandardScaler(), MLPClassifier((64, 32), alpha=1e-3, max_iter=400,
                                                             early_stopping=True, random_state=seed))
    elif kind == "rf":
        clf = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced",
                                     n_jobs=-1, random_state=seed)
    else:
        raise ValueError(kind)
    clf.fit(S, yy)
    return clf


def predict_sklearn(clf, ws: WindowSet, S_cache: np.ndarray | None = None) -> np.ndarray:
    S = S_cache if S_cache is not None else stats_matrix(ws.X)
    return clf.predict_proba(S)[:, 1].astype(np.float32)
