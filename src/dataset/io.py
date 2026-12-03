"""Lưu / đọc cache chuỗi pose (.npz) — trích pose MỘT lần rồi dùng lại."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.features.sequence import PoseSequence


def save_sequence(seq: PoseSequence, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in seq.meta.items() if not isinstance(v, np.ndarray)}
    np.savez_compressed(path, kp=seq.kp, conf=seq.conf, t=seq.t,
                        size=np.array([seq.width, seq.height], dtype=np.float32),
                        meta=json.dumps(meta, default=str), seq_id=seq.seq_id)


def load_sequence(path: Path) -> PoseSequence:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    w, h = z["size"].tolist()
    return PoseSequence(str(z["seq_id"]), z["kp"], z["conf"], z["t"], w, h, meta)
