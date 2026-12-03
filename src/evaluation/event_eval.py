"""Đưa xác suất từng window qua máy trạng thái → cảnh báo → chỉ số cấp sự kiện."""
from __future__ import annotations

import numpy as np

from src.alerts.event_engine import EngineConfig, is_upright, run_engine
from src.dataset.windows import WindowSet
from src.evaluation.metrics import ClipResult, event_level


def _clip_slices(ws: WindowSet) -> dict[int, np.ndarray]:
    """Chỉ số window của từng clip, sắp theo thời gian — tính một lần rồi cache trên ws
    (quét θ×k mỗi epoch trên hàng nghìn clip sẽ quá chậm nếu dùng np.where mỗi lần)."""
    cache = getattr(ws, "_slices_cache", None)
    if cache is None or cache[0] != len(ws.clip):
        order = np.lexsort((ws.t_end, ws.clip))
        clips_sorted = ws.clip[order]
        starts = np.flatnonzero(np.r_[True, clips_sorted[1:] != clips_sorted[:-1]])
        ends = np.r_[starts[1:], len(order)]
        cache = (len(ws.clip), {int(clips_sorted[s]): order[s:e] for s, e in zip(starts, ends)})
        ws._slices_cache = cache
    return cache[1]


def _upright(ws: WindowSet, cfg: EngineConfig) -> np.ndarray:
    key = (cfg.upright_angle, cfg.upright_height, len(ws.y))
    cache = getattr(ws, "_upright_cache", None)
    if cache is None or cache[0] != key:
        cache = (key, is_upright(ws.X, cfg))
        ws._upright_cache = cache
    return cache[1]


def clip_results(ws: WindowSet, p: np.ndarray, clip_ids, cfg: EngineConfig,
                 min_valid: float) -> list[ClipResult]:
    out = []
    slices = _clip_slices(ws)
    empty = np.zeros(0, dtype=int)
    up_all = _upright(ws, cfg) if cfg.confirm_s > 0 else None
    for c in clip_ids:
        idx = slices.get(int(c), empty)
        unknown = ws.valid[idx] < min_valid
        evs = run_engine(ws.t_end[idx], p[idx], unknown, cfg,
                         up_all[idx] if up_all is not None else None)
        info = ws.clips[c]
        pk = p[idx][~unknown]
        out.append(ClipResult(info["clip_id"], int(info["label"]), float(info["duration_s"]),
                              [e.t_alert for e in evs], info.get("t_onset"), info.get("t_impact"),
                              info.get("group", ""), info.get("scenario", ""),
                              float(pk.max()) if len(pk) else 0.0, int(len(idx)), int(unknown.sum()),
                              cfg.threshold, cfg.confirm_k))
    return out


def search_engine(ws: WindowSet, p: np.ndarray, val_clips, thetas, ks, min_valid: float,
                  base: EngineConfig, tol: tuple[float, float] = (1.0, 3.0)) -> tuple[EngineConfig, list[dict]]:
    """Quét θ, k trên VALIDATION; chọn F1 sự kiện cao nhất; hòa → ít FP hơn → k lớn hơn → θ cao hơn.
    (Tập val nhỏ thường hòa nhiều cấu hình; chọn cấu hình bảo thủ để hạn chế báo động giả
    trên video âm tính dài mà val không đại diện hết.)"""
    rows = []
    best_key, best_cfg = None, base
    for th in thetas:
        for k in ks:
            cfg = EngineConfig(threshold=th, confirm_k=k, cooldown_s=base.cooldown_s,
                               reset_threshold=min(base.reset_threshold, th), confirm_s=base.confirm_s,
                               upright_angle=base.upright_angle, upright_height=base.upright_height)
            s = event_level(clip_results(ws, p, val_clips, cfg, min_valid), *tol).to_dict()
            rows.append({"threshold": th, "confirm_k": k, **{m: s[m] for m in
                                                              ("f1", "precision", "recall", "fp", "tp", "fn")}})
            key = (round(s["f1"], 6), -s["fp"], k, th)
            if best_key is None or key > best_key:
                best_key, best_cfg = key, cfg
    return best_cfg, rows
