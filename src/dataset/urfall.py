"""UR Fall Detection Dataset (Kwolek & Kepski) — camera 0 (RGB, 30 FPS).

Nhãn frame trong urfall-cam0-{falls,adls}.csv (cột 3):
    -1 = không nằm, 0 = tư thế tạm thời (đang ngã), 1 = nằm trên sàn.
Quy ước của đồ án (ghi rõ trong báo cáo):
    onset  = frame đầu tiên có nhãn 0 trong chuỗi fall
    impact = frame đầu tiên có nhãn 1 (người đã nằm trên sàn)
Chuỗi ADL không có sự kiện ngã (NON_FALL). Không có subject_id công bố → group = chuỗi.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import pandas as pd

from src.common.config import ROOT

RAW = ROOT / "data" / "raw" / "urfall"
FPS = 30.0
LICENSE = "CC BY-NC-SA 4.0"
URL = "http://fenix.ur.edu.pl/~mkepski/ds/uf.html"


@dataclass
class URFallLabel:
    seq_id: str
    label: int                  # 1 = FALL
    onset_frame: Optional[int]  # 1-based
    impact_frame: Optional[int]
    n_labeled: int


def load_labels(raw: Path = RAW) -> dict[str, URFallLabel]:
    out: dict[str, URFallLabel] = {}
    cols = ["seq", "frame", "label"] + [f"f{i}" for i in range(8)]
    for name, is_fall in (("urfall-cam0-falls.csv", 1), ("urfall-cam0-adls.csv", 0)):
        p = raw / name
        if not p.exists():
            continue
        df = pd.read_csv(p, header=None, names=cols)
        for seq, g in df.groupby("seq"):
            g = g.sort_values("frame")
            onset = impact = None
            if is_fall:
                z = g[g.label == 0]
                o = g[g.label == 1]
                onset = int(z.frame.iloc[0]) if len(z) else None
                impact = int(o.frame.iloc[0]) if len(o) else None
                if onset is None and impact is not None:
                    onset = impact
            out[seq] = URFallLabel(seq, is_fall, onset, impact, len(g))
    return out


def zip_path(seq_id: str, raw: Path = RAW) -> Path:
    return raw / "zips" / f"{seq_id}-cam0-rgb.zip"


def mp4_path(seq_id: str, raw: Path = RAW) -> Path:
    return raw / "mp4" / f"{seq_id}-cam0.mp4"


def _iter_zip(seq_id: str, raw: Path) -> Iterator[tuple[int, np.ndarray]]:
    with zipfile.ZipFile(zip_path(seq_id, raw)) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith(".png"))
        for n in names:
            num = int(Path(n).stem.rsplit("-", 1)[-1])
            img = cv2.imdecode(np.frombuffer(z.read(n), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield num, img


def _iter_mp4(seq_id: str, raw: Path) -> Iterator[tuple[int, np.ndarray]]:
    """MP4 cam0 của tác giả ghép [depth | RGB] theo chiều ngang → lấy nửa phải (RGB)."""
    cap = cv2.VideoCapture(str(mp4_path(seq_id, raw)))
    num = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            num += 1
            yield num, img[:, img.shape[1] // 2:].copy()
    finally:
        cap.release()


def source_kind(seq_id: str, raw: Path = RAW, prefer: str = "mp4") -> str:
    has = {"mp4": mp4_path(seq_id, raw).exists(), "zip": zip_path(seq_id, raw).exists()}
    if has.get(prefer):
        return prefer
    for k, v in has.items():
        if v:
            return k
    raise FileNotFoundError(f"Không có dữ liệu cho {seq_id}")


def iter_frames(seq_id: str, raw: Path = RAW, prefer: str = "mp4") -> Iterator[tuple[int, np.ndarray]]:
    """Duyệt (frame_number 1-based, ảnh BGR RGB-camera). Đọc trực tiếp, không giải nén."""
    kind = source_kind(seq_id, raw, prefer)
    yield from (_iter_mp4 if kind == "mp4" else _iter_zip)(seq_id, raw)


def available_sequences(raw: Path = RAW) -> list[str]:
    names = {p.name.replace("-cam0-rgb.zip", "") for p in (raw / "zips").glob("*-cam0-rgb.zip")}
    names |= {p.name.replace("-cam0.mp4", "") for p in (raw / "mp4").glob("*-cam0.mp4")}
    return sorted(names)


def frames_to_video(seq_id: str, out: Path, raw: Path = RAW, fps: float = FPS) -> Path:
    """Dựng video RGB-only cho demo (MP4 gốc ghép depth|RGB nên app không đọc trực tiếp được).

    Dùng FFV1 (.mkv) KHÔNG MẤT DỮ LIỆU: nén lại bằng mp4v làm thay đổi pose đủ để đảo
    quyết định ở ca sát ngưỡng (fall-17: p 0,85 → 0,58) — xem reports/REPORT.md."""
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for _, img in iter_frames(seq_id, raw):
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
        writer.write(img)
    if writer is not None:
        writer.release()
    return out
