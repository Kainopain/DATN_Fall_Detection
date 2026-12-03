"""Biến chuỗi pose đã cache thành tensor cửa sổ + nhãn (mục 9.1).

Mỗi bộ dữ liệu đầu ra (data/processed/<name>_T<T>_s<stride>.npz) chứa:
    X       [N, T, D]   đặc trưng
    Xf      [N, T, D]   đặc trưng của bản lật ngang (augment cho train)
    y       [N]         nhãn window: 1 fall, 0 non-fall, -1 bỏ qua (mơ hồ / chưa rõ thời điểm)
    clip    [N]         chỉ số clip
    t_end   [N]         thời điểm kết thúc window (giây, theo clip)
    valid   [N]         tỷ lệ frame hợp lệ
và bảng clips (json) với clip_id, label, group, scenario, duration, onset/impact (giây).
"""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from src.common.keypoints import FLIP_INDEX
from src.features.sequence import PoseSequence, resample
from src.features.window import FEATURE_DIM, window_features, window_starts


@dataclass
class ClipInfo:
    clip_id: str
    label: int
    group: str
    scenario: str = ""
    duration_s: float = 0.0
    t_onset: Optional[float] = None
    t_impact: Optional[float] = None
    source: str = ""
    extra: dict = field(default_factory=dict)


def flip_sequence(seq: PoseSequence) -> PoseSequence:
    kp = seq.kp.copy()
    W = seq.width if seq.width > 0 else float(np.nanmax(kp[..., 0]) + 1)
    kp[..., 0] = W - kp[..., 0]
    return PoseSequence(seq.seq_id, kp[:, FLIP_INDEX], seq.conf[:, FLIP_INDEX], seq.t,
                        seq.width, seq.height, seq.meta)


OCCLUSION_GROUPS = {
    "dau": [0, 1, 2, 3, 4],
    "tay_trai": [5, 7, 9],
    "tay_phai": [6, 8, 10],
    "hai_chan": [13, 14, 15, 16],
    "nua_duoi": [11, 12, 13, 14, 15, 16],
    "ben_trai": [1, 3, 5, 7, 9, 11, 13, 15],
}


def occlude_sequence(seq: PoseSequence, seed: int) -> PoseSequence:
    """Che khuất mô phỏng (mục 13.3): xóa một nhóm khớp trong các đoạn 0,3–1,0 s
    (khoảng 1 đoạn / 2 s). Làm trên keypoint GỐC rồi mới tính đặc trưng → đặc trưng phái sinh nhất quán.
    Hạt giống cố định theo seq_id để dữ liệu tái lập được."""
    rng = np.random.default_rng([seed, zlib.crc32(seq.seq_id.encode())])  # hash() của Python bị ngẫu nhiên hóa
    conf = seq.conf.copy()
    kp = seq.kp.copy()
    n = len(seq.t)
    if n < 2:
        return seq
    dt = float(np.median(np.diff(seq.t))) or 1 / 30
    groups = list(OCCLUSION_GROUPS.values())
    for _ in range(max(1, int(round(seq.duration / 2.0)))):
        L = int(rng.uniform(0.3, 1.0) / dt)
        s = int(rng.integers(0, max(1, n - L)))
        g = groups[int(rng.integers(len(groups)))]
        conf[s:s + L, g] = 0.0
        kp[s:s + L, g] = np.nan
    return PoseSequence(seq.seq_id, kp, conf, seq.t, seq.width, seq.height, seq.meta)


def degrade_sequence(seq: PoseSequence, seed: int) -> PoseSequence:
    """Mô phỏng điều kiện xấu khi triển khai (mục 16.4 "FPS dao động, sáng yếu"), làm trên keypoint GỐC:
    - rớt frame: giữ ngẫu nhiên 50–80% frame (giữ timestamp thật → lấy mẫu lại 10 FPS sẽ lặp frame cũ,
      giống camera giật);
    - thiếu sáng: nhân confidence với 0,4–0,8 (nhiều khớp rơi dưới ngưỡng → thành thiếu/nội suy) và
      cộng nhiễu tọa độ ~3% chiều dài thân.
    Mỗi chuỗi chọn ngẫu nhiên 1 trong 3 kiểu: chỉ rớt frame / chỉ thiếu sáng / cả hai.
    Seed cố định theo seq_id → tái lập được."""
    rng = np.random.default_rng([seed, 7, zlib.crc32(seq.seq_id.encode())])
    n = len(seq.t)
    if n < 3:
        return seq
    mode = int(rng.integers(3))  # 0 rớt frame, 1 thiếu sáng, 2 cả hai
    kp, conf, t = seq.kp.copy(), seq.conf.copy(), seq.t.copy()
    if mode in (1, 2):
        conf *= rng.uniform(0.4, 0.8)
        ok = np.isfinite(kp).all(-1) & (conf > 0)
        if ok.any():
            pts = kp[ok]
            scale = float(np.nanmax(pts[:, 1]) - np.nanmin(pts[:, 1])) or 100.0  # ~ chiều cao người
            kp += rng.normal(0, 0.03 * scale / 3, kp.shape).astype(np.float32)  # thân ≈ 1/3 chiều cao
    if mode in (0, 2):
        keep = rng.random(n) < rng.uniform(0.5, 0.8)
        keep[[0, -1]] = True
        kp, conf, t = kp[keep], conf[keep], t[keep]
    return PoseSequence(seq.seq_id, kp, conf, t, seq.width, seq.height, seq.meta)


def window_label(t_start: float, t_end: float, clip: ClipInfo, post_s: float) -> int:
    if clip.label == 0:
        return 0
    if clip.t_impact is None:
        return -1  # chỉ có nhãn clip → dùng MIL
    onset = clip.t_onset if clip.t_onset is not None else clip.t_impact
    if t_start <= clip.t_impact <= t_end and t_end - clip.t_impact <= post_s:
        return 1
    if t_end >= onset and t_start <= clip.t_impact + post_s:
        return -1  # giao vùng ngã nhưng không đủ điều kiện → mơ hồ, bỏ qua
    return 0


def sequence_windows(seq: PoseSequence, fps: float, T: int, stride: int, conf_thr: float,
                     max_gap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trả về (X [N,T,D], t_start [N], t_end [N], valid [N]) — thời gian tương đối đầu clip."""
    r = resample(seq, fps)
    t0 = seq.t[0]
    starts = window_starts(len(r), T, stride)
    X = np.zeros((len(starts), T, FEATURE_DIM), np.float32)
    ts, te, va = [], [], []
    for i, s in enumerate(starts):
        sl = slice(s, s + T)
        wf = window_features(r.kp[sl], r.conf[sl], r.t[sl], conf_thr, max_gap)
        X[i] = wf.x
        ts.append(r.t[s] - t0)
        te.append(r.t[s + T - 1] - t0)
        va.append(wf.valid_ratio)
    return X, np.array(ts), np.array(te), np.array(va, np.float32)


def build_dataset(items: list[tuple[PoseSequence, ClipInfo]], pre: dict, post_s: float,
                  out: Path, occlusion_seed: int = 42) -> dict:
    T, stride, fps = pre["window"], pre["stride"], pre["fps"]
    Xs, Xfs, Xos, Xds, ys, cl, tes, vas = [], [], [], [], [], [], [], []
    clips = []
    for ci, (seq, info) in enumerate(items):
        info.duration_s = seq.duration
        X, ts, te, va = sequence_windows(seq, fps, T, stride, pre["conf_thr"], pre["max_gap"])
        Xf, *_ = sequence_windows(flip_sequence(seq), fps, T, stride, pre["conf_thr"], pre["max_gap"])
        Xo, *_ = sequence_windows(occlude_sequence(seq, occlusion_seed), fps, T, stride, pre["conf_thr"],
                                  pre["max_gap"])
        Xd, *_ = sequence_windows(degrade_sequence(seq, occlusion_seed), fps, T, stride, pre["conf_thr"],
                                  pre["max_gap"])
        if len(Xd) != len(X):  # lưới thời gian giữ nguyên đầu/cuối nên phải khớp; phòng hờ
            Xd = X.copy()
        y = np.array([window_label(a, b, info, post_s) for a, b in zip(ts, te)], np.int8)
        Xs.append(X), Xfs.append(Xf), Xos.append(Xo), Xds.append(Xd), ys.append(y), tes.append(te), vas.append(va)
        cl.append(np.full(len(y), ci, np.int32))
        clips.append(info.__dict__ | {"n_windows": int(len(y))})
    out.parent.mkdir(parents=True, exist_ok=True)
    cat = (lambda a, d=np.float32: np.concatenate(a) if a else np.zeros(0, d))
    np.savez_compressed(
        out,
        X=np.concatenate(Xs) if Xs else np.zeros((0, T, FEATURE_DIM), np.float32),
        Xf=np.concatenate(Xfs) if Xfs else np.zeros((0, T, FEATURE_DIM), np.float32),
        Xo=np.concatenate(Xos) if Xos else np.zeros((0, T, FEATURE_DIM), np.float32),
        Xd=np.concatenate(Xds) if Xds else np.zeros((0, T, FEATURE_DIM), np.float32),
        y=cat(ys, np.int8), clip=cat(cl, np.int32), t_end=cat(tes), valid=cat(vas),
    )
    out.with_suffix(".clips.json").write_text(
        json.dumps({"preprocess": pre, "post_s": post_s, "clips": clips}, indent=1, default=float),
        encoding="utf-8")
    yy = np.concatenate(ys) if ys else np.zeros(0)
    return {"clips": len(clips), "windows": int(len(yy)), "pos": int((yy == 1).sum()),
            "neg": int((yy == 0).sum()), "ignored": int((yy == -1).sum())}


@dataclass
class WindowSet:
    X: np.ndarray
    Xf: np.ndarray
    y: np.ndarray
    clip: np.ndarray
    t_end: np.ndarray
    valid: np.ndarray
    clips: list[dict]
    preprocess: dict
    Xo: Optional[np.ndarray] = None  # bản che khuất (augment), có thể không có ở dữ liệu cũ
    Xd: Optional[np.ndarray] = None  # bản rớt frame / thiếu sáng mô phỏng (augment + đánh giá độ bền)

    @classmethod
    def load(cls, path: Path) -> "WindowSet":
        z = np.load(path)
        meta = json.loads(path.with_suffix(".clips.json").read_text(encoding="utf-8"))
        opt = (lambda k: z[k] if k in z.files else None)
        return cls(z["X"], z["Xf"], z["y"], z["clip"], z["t_end"], z["valid"], meta["clips"],
                   meta["preprocess"], opt("Xo"), opt("Xd"))

    @classmethod
    def merge(cls, a: "WindowSet", b: "WindowSet") -> tuple["WindowSet", int]:
        """Gộp 2 bộ (cùng tiền xử lý). Trả (bộ gộp, offset chỉ số clip của b)."""
        if (a.preprocess["window"], a.preprocess["stride"], a.preprocess["fps"]) != \
                (b.preprocess["window"], b.preprocess["stride"], b.preprocess["fps"]):
            raise ValueError("Hai bộ khác tham số tiền xử lý")
        off = len(a.clips)
        cat = np.concatenate
        both = (lambda u, v: cat([u, v]) if (u is not None and v is not None) else None)
        return cls(cat([a.X, b.X]), cat([a.Xf, b.Xf]), cat([a.y, b.y]), cat([a.clip, b.clip + off]),
                   cat([a.t_end, b.t_end]), cat([a.valid, b.valid]), a.clips + b.clips, a.preprocess,
                   both(a.Xo, b.Xo), both(a.Xd, b.Xd)), off

    def subset_clips(self, clip_idx) -> np.ndarray:
        return np.isin(self.clip, np.asarray(list(clip_idx)))

    @property
    def clip_labels(self) -> np.ndarray:
        return np.array([c["label"] for c in self.clips])

    @property
    def clip_groups(self) -> np.ndarray:
        return np.array([c["group"] for c in self.clips])
