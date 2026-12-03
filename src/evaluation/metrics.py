"""Chỉ số đánh giá: cấp window (hỗ trợ), cấp sự kiện/clip (chính), vận hành.

Định nghĩa (chốt TRƯỚC khi xem kết quả):
- Cấp clip (FallVision, chỉ có nhãn clip): clip FALL là TP nếu có ≥1 cảnh báo;
  FN nếu không có. Clip NON_FALL: mỗi cảnh báo là một FP; TN nếu không cảnh báo.
- Cấp sự kiện có mốc thời gian (UR Fall): cảnh báo khớp sự kiện nếu nằm trong
  [t_onset − tol_before, t_impact + tol_after]. Mỗi sự kiện khớp tối đa 1 cảnh báo
  (cảnh báo đầu tiên); cảnh báo khác ngoài khoảng là FP.
- False alarms/hour = số FP trên video ÂM TÍNH / số giờ video âm tính (tử và mẫu cùng tập).
  FP nằm trong clip FALL (ngoài khoảng dung sai) vẫn tính vào Precision.
- Detection delay = t_alert − t_impact (âm = báo trước khi chạm đất).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def window_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p) >= thr).astype(int)
    out = {
        "n": int(len(y)), "pos": int(y.sum()), "thr": float(thr),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "confusion": confusion_matrix(y, yhat, labels=[0, 1]).tolist(),
    }
    if 0 < y.sum() < len(y):
        out["auprc"] = float(average_precision_score(y, p))
        out["auroc"] = float(roc_auc_score(y, p))
    return out


@dataclass
class ClipResult:
    clip_id: str
    label: int                     # 1 = FALL
    duration_s: float
    alert_times: list[float]
    t_onset: Optional[float] = None
    t_impact: Optional[float] = None
    group: str = ""
    scenario: str = ""
    max_p: float = 0.0
    n_windows: int = 0
    n_unknown: int = 0
    threshold: float = float("nan")
    confirm_k: int = 0


@dataclass
class EventSummary:
    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0
    fp_neg: int = 0          # cảnh báo sai trên video âm tính (tử số của FA/giờ)
    neg_hours: float = 0.0
    delays: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        spec = self.tn / (self.tn + self.fp) if self.tn + self.fp else 0.0
        d = np.array(self.delays) if self.delays else None
        return {
            "tp": self.tp, "fn": self.fn, "fp": self.fp, "tn": self.tn,
            "precision": p, "recall": r, "f1": f1, "specificity": spec,
            "fp_neg": self.fp_neg, "neg_hours": self.neg_hours,
            "false_alarms_per_hour": (self.fp_neg / self.neg_hours) if self.neg_hours > 0 else None,
            "delay_n": 0 if d is None else int(len(d)),
            "delay_mean_s": None if d is None else float(d.mean()),
            "delay_median_s": None if d is None else float(np.median(d)),
            "delay_p95_s": None if d is None else float(np.percentile(d, 95)),
        }


def event_level(results: list[ClipResult], tol_before: float = 1.0,
                tol_after: float = 3.0) -> EventSummary:
    s = EventSummary()
    for r in results:
        if r.label == 1:
            if r.t_onset is not None and r.t_impact is not None:
                lo, hi = r.t_onset - tol_before, r.t_impact + tol_after
                hits = [a for a in r.alert_times if lo <= a <= hi]
                if hits:
                    s.tp += 1
                    s.delays.append(hits[0] - r.t_impact)
                else:
                    s.fn += 1
                s.fp += sum(1 for a in r.alert_times if not (lo <= a <= hi))
            else:
                # chỉ có nhãn clip
                if r.alert_times:
                    s.tp += 1
                else:
                    s.fn += 1
        else:
            s.neg_hours += r.duration_s / 3600.0
            if r.alert_times:
                s.fp += len(r.alert_times)
                s.fp_neg += len(r.alert_times)
            else:
                s.tn += 1
    return s


def bootstrap_ci(results: list[ClipResult], metric: str = "f1", n: int = 1000,
                 seed: int = 0, **kw) -> tuple[float, float]:
    """Khoảng tin cậy 95% bootstrap theo clip/sự kiện."""
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(results))
    for _ in range(n):
        sample = [results[i] for i in rng.choice(idx, len(idx), replace=True)]
        v = event_level(sample, **kw).to_dict()[metric]
        if v is not None:
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
