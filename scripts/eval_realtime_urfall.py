"""So sánh các model trên 11 clip TẬP TEST UR Fall bằng đúng pipeline realtime của app
(YOLO26 pose → tracker → GRU → máy trạng thái, lấy mẫu ~10 FPS), không dựng video.

    python scripts/eval_realtime_urfall.py --model-dirs models/gru/latest models/gru/y26
→ reports/metrics/realtime_urfall_compare.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.render_demo import test_videos  # noqa: E402
from src.common.config import ROOT, load_yaml  # noqa: E402
from src.inference.pipeline import FallPipeline  # noqa: E402
from src.pose.offline import video_frames  # noqa: E402


def padded(path, pad: float):
    t, img = 0.0, None
    for t, img in video_frames(path):
        yield t, img
    if img is not None:
        for i in range(int(pad * 10)):
            yield t + 0.1 * (i + 1), img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dirs", nargs="+", default=["models/gru/latest"])
    ap.add_argument("--pad", type=float, default=0.0,
                    help="giữ hình cuối thêm ... giây (camera thật quay liên tục, clip UR Fall hết ngay sau cú ngã)")
    ap.add_argument("--out", default="realtime_urfall_compare.csv")
    a = ap.parse_args()
    pose_cfg = load_yaml("dataset")["pose"]
    vids = test_videos()
    rows = []
    for md in a.model_dirs:
        cfg = load_yaml("alerts")
        cfg["model_dir"] = md
        pipe = FallPipeline.from_config(cfg, pose_cfg)
        fps = float(cfg.get("target_fps", 10))
        eng = pipe.engine.cfg
        print(f"== {md}: θ={eng.threshold} k={eng.confirm_k}", flush=True)
        tp = fn = fp_clips = 0
        for v in vids:
            pipe.reset()
            last, n_alerts, first, n_proc, t0 = -1e9, 0, None, 0, time.time()
            for t, img in padded(v, a.pad):
                if t - last < 0.8 / fps:
                    continue
                last = t
                n_proc += 1
                r = pipe.process(img, t)
                if r.events:
                    n_alerts += len(r.events)
                    first = first if first is not None else round(t, 2)
            is_fall = v.stem.startswith("fall")
            outcome = ("TP" if n_alerts else "FN") if is_fall else ("FP" if n_alerts else "TN")
            tp += outcome == "TP"
            fn += outcome == "FN"
            fp_clips += outcome == "FP"
            rows.append({"model_dir": md, "threshold": eng.threshold, "confirm_k": eng.confirm_k, "clip": v.stem,
                         "n_alerts": n_alerts, "first_alert_s": first, "outcome": outcome,
                         "frames_processed": n_proc, "ms_per_frame": round((time.time() - t0) / max(n_proc, 1) * 1000, 1)})
            print(f"   {v.stem}: {n_alerts} cảnh báo → {outcome}", flush=True)
        n_adl = sum(1 for v in vids if not v.stem.startswith("fall"))
        print(f"   TỔNG: bắt {tp}/{tp + fn} ngã, báo nhầm {fp_clips}/{n_adl} ADL", flush=True)
    out = ROOT / "reports" / "metrics" / a.out
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("→", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
