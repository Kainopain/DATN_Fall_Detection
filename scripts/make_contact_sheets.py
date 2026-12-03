"""Bảng ảnh (contact sheet) đánh số frame để gán nhãn onset/impact/end bằng mắt.

    python scripts/make_contact_sheets.py fall-05 adl-02 --step 3
→ reports/labeling_sheets/<clip>_<k>.jpg (mỗi ô = 1 frame, số frame 1-based ở góc)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import ROOT  # noqa: E402
from src.dataset import urfall  # noqa: E402


def sheets(clip: str, step: int, cols: int, per_sheet: int, tile_w: int, start: int = 1,
           end: int = 10 ** 9, tag: str = "") -> list[Path]:
    frames = [(n, im) for n, im in urfall.iter_frames(clip) if start <= n <= end and (n - start) % step == 0]
    out_dir = ROOT / "reports" / "labeling_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(0, len(frames), per_sheet):
        chunk = frames[k:k + per_sheet]
        tiles = []
        for n, im in chunk:
            h, w = im.shape[:2]
            t = cv2.resize(im, (tile_w, int(h * tile_w / w)))
            cv2.rectangle(t, (0, 0), (58, 22), (0, 0, 0), -1)
            cv2.putText(t, str(n), (3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        p = out_dir / f"{clip}{tag}_{k // per_sheet + 1}.jpg"
        cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--per-sheet", type=int, default=48)
    ap.add_argument("--tile", type=int, default=200)
    ap.add_argument("--range", help="đoạn frame chi tiết, vd. 80-140")
    a = ap.parse_args()
    for c in a.clips:
        n = sum(1 for _ in urfall.iter_frames(c))
        s, e = (int(x) for x in a.range.split("-")) if a.range else (1, 10 ** 9)
        ps = sheets(c, a.step, a.cols, a.per_sheet, a.tile, s, e, f"_f{s}-{e}" if a.range else "")
        print(c, n, "frame →", [p.name for p in ps])


if __name__ == "__main__":
    main()
