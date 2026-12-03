"""Rà soát trực quan chuỗi pose FallVision (không có video đi kèm → vẽ skeleton trên nền trống).

    python scripts/audit_fallvision_pose.py   → reports/figures/pose_audit/fallvision/skeleton_strips.png
Mỗi hàng: 1 clip ngẫu nhiên (cố định seed), 6 thời điểm trải đều; 4 clip ngã + 4 clip không ngã.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import ROOT  # noqa: E402
from src.common.draw import draw_pose  # noqa: E402
from src.dataset.io import load_sequence  # noqa: E402

CACHE = ROOT / "data" / "interim" / "fallvision" / "pose"


def main() -> None:
    files = sorted(CACHE.glob("*.npz"))
    rng = random.Random(0)
    falls = rng.sample([f for f in files if f.name.startswith("fv_f_")], 4)
    nfs = rng.sample([f for f in files if f.name.startswith("fv_nf_")], 4)
    rows = []
    for p in falls + nfs:
        s = load_sequence(p)
        valid = s.conf.max(1) > 0
        pts = s.kp[valid].reshape(-1, 2)
        pts = pts[np.isfinite(pts).all(1)]
        lo, hi = pts.min(0), pts.max(0)
        scale = 260 / max(float((hi - lo).max()), 1.0)
        tiles = []
        for i in np.linspace(0, len(s) - 1, 6).astype(int):
            img = np.full((300, 300, 3), 245, np.uint8)
            draw_pose(img, (s.kp[i] - lo) * scale + 20, s.conf[i], color=(200, 90, 30))
            cv2.putText(img, f"{s.seq_id[3:30]}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1)
            cv2.putText(img, f"t={s.t[i]:.1f}s" + ("" if valid[i] else " (khong co nguoi)"), (4, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, (80, 80, 80), 1)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    out = ROOT / "reports" / "figures" / "pose_audit" / "fallvision" / "skeleton_strips.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    print("→", out.relative_to(ROOT), [p.stem for p in falls + nfs])


if __name__ == "__main__":
    main()
