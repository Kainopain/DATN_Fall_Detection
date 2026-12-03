"""Trích pose (YOLO Pose) cho các chuỗi UR Fall đã tải và cache .npz.

    python scripts/extract_pose_urfall.py            # tất cả chuỗi có ZIP
    python scripts/extract_pose_urfall.py --seqs fall-01 adl-01 --video

Đầu ra:
    data/interim/urfall/pose/<seq>.npz         chuỗi pose (kp, conf, t)
    data/interim/urfall/videos/<seq>.mkv       (tùy chọn --video) video RGB lossless cho demo
    reports/figures/pose_audit/urfall/*.jpg    ảnh skeleton để rà soát trực quan
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_yaml, resolve  # noqa: E402
from src.dataset import urfall  # noqa: E402
from src.dataset.io import save_sequence  # noqa: E402
from src.pose.estimator import PoseEstimator  # noqa: E402
from src.pose.offline import extract_sequence  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--video", action="store_true", help="dựng video RGB lossless (.mkv) cho demo")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    cfg = load_yaml("dataset")
    pc = cfg["pose"]
    cache = resolve(cfg["datasets"]["urfall"]["pose_cache"])
    audit = ROOT / "reports" / "figures" / "pose_audit" / "urfall"
    seqs = a.seqs or urfall.available_sequences()
    est = PoseEstimator(pc["weights"], pc["imgsz"], pc["conf"], pc["device"])
    print(f"Pose model: {est.weights_name}; {len(seqs)} chuỗi")

    for s in seqs:
        out = cache / f"{s}.npz"
        if a.video:
            vid = ROOT / "data" / "interim" / "urfall" / "videos" / f"{s}.mkv"
            if not vid.exists():
                urfall.frames_to_video(s, vid)
        if out.exists() and not a.force:
            print(f"[skip] {s}")
            continue
        t0 = time.time()
        frames = ((num / urfall.FPS, img) for num, img in urfall.iter_frames(s))
        seq = extract_sequence(s, frames, est, audit, pc.get("audit_every", 0))
        # lưu số frame gốc (1-based) để đối chiếu nhãn
        seq.meta["frame_numbers_start"] = 1
        seq.meta["source_fps"] = urfall.FPS
        seq.meta["source_kind"] = urfall.source_kind(s)
        save_sequence(seq, out)
        dt = time.time() - t0
        print(f"{s}: {len(seq)} frame, thiếu người {seq.meta['frames_without_person']}, "
              f"{len(seq) / dt:.1f} FPS pose")


if __name__ == "__main__":
    main()
