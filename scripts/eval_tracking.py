"""So sánh tracker IoU (mặc định) với ByteTrack / BoT-SORT của Ultralytics (mục 12.3 — đánh giá ID switch).

Không dataset nào có nhãn danh tính người → dùng thước đo thay thế, nêu rõ trong báo cáo:
  * clip 1 người (11 clip UR Fall tập test): lý tưởng 1 ID suốt clip
  * clip 2 người (chồng mờ 50/50 hai clip, như scripts/robustness_test.py): lý tưởng 2 ID
  ID thừa = max(0, số ID khác nhau − số người) ≈ số lần đứt/đổi ID (fragmentation + ID switch).
Cùng một lượt phát hiện pose cho mọi tracker (ByteTrack/BoT-SORT chạy trên kết quả của model.track).

    python scripts/eval_tracking.py   → reports/metrics/tracking_eval.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_yaml  # noqa: E402
from src.pose.estimator import PoseEstimator  # noqa: E402
from src.pose.offline import video_frames  # noqa: E402
from src.pose.tracker import IoUTracker  # noqa: E402

VID = ROOT / "data" / "interim" / "urfall" / "videos"


def clips():
    sp = json.loads((ROOT / "data" / "splits" / "urfall_split.json").read_text(encoding="utf-8"))["split"]
    test = sorted(g for g, s in sp.items() if s == "test")
    single = [(n, [VID / f"{n}.mkv"], 1) for n in test]
    adls = [n for n in test if n.startswith("adl")]
    pairs = [(f"{a}+{b}", [VID / f"{a}.mkv", VID / f"{b}.mkv"], 2)
             for a, b in zip(test, adls[1:] + adls[:1]) if a != b]
    return single + pairs


def frames(paths, target=10.0):
    seqs = [list(video_frames(p)) for p in paths]
    n = min(len(s) for s in seqs)
    last = -1e9
    for j in range(n):
        t = seqs[0][j][0]
        if t - last < 0.8 / target:
            continue
        last = t
        img = seqs[0][j][1]
        for s in seqs[1:]:
            img = cv2.addWeighted(img, 0.5, cv2.resize(s[j][1], (img.shape[1], img.shape[0])), 0.5, 0)
        yield t, img


def run_clip(pose: PoseEstimator, paths, kind: str) -> tuple[int, float, int]:
    """Trả (số ID khác nhau, tỷ lệ frame có ≥ 1 track, số frame)."""
    ids, cover, n = set(), 0, 0
    iou = IoUTracker()
    for t, img in frames(paths):
        n += 1
        if kind == "iou":
            got = [tid for tid, _ in iou.update(pose(img), t)[0]]
        else:
            got = [tid for tid, _ in pose.track(img, f"{kind}.yaml")]
        ids.update(got)
        cover += int(len(got) > 0)
    return len(ids), cover / max(n, 1), n


def main() -> None:
    pc = load_yaml("dataset")["pose"]
    kinds = ["iou", "bytetrack", "botsort"]
    rows = []
    for name, paths, persons in clips():
        res_ids, res_cov = {}, {}
        for k in kinds:
            # estimator mới cho mỗi (clip, tracker) → trạng thái tracker không lẫn giữa các clip
            pose = PoseEstimator(pc["weights"], pc["imgsz"], pc["conf"], pc["device"])
            res_ids[k], res_cov[k], n = run_clip(pose, paths, k)
        for k in kinds:
            rows.append({"clip": name, "so_nguoi": persons, "tracker": k, "so_id": res_ids[k],
                         "id_thua": max(0, res_ids[k] - persons), "ty_le_frame_co_track": round(res_cov[k], 3),
                         "so_frame": n})
        print(name, {k: (res_ids[k], round(res_cov[k], 2)) for k in kinds}, flush=True)
    out = ROOT / "reports" / "metrics" / "tracking_eval.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    summ = df.groupby(["so_nguoi", "tracker"]).agg(clip=("clip", "count"), id_thua_tb=("id_thua", "mean"),
                                                   id_thua_tong=("id_thua", "sum"),
                                                   phu_frame=("ty_le_frame_co_track", "mean")).round(3)
    summ.to_csv(out.with_name("tracking_eval_summary.csv"), encoding="utf-8")
    print(summ.to_string())
    print("→", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
