"""Dựng video demo có chú thích từ pipeline realtime (đúng code của app) trên các clip TẬP TEST.

    python scripts/render_demo.py                     # → reports/demo/demo_urfall_test.mp4
    python scripts/render_demo.py --videos a.mp4 b.mp4 --out reports/demo/my_demo.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_yaml  # noqa: E402
from src.common.draw import draw_pose, draw_track, text_scale  # noqa: E402
from src.inference.pipeline import FallPipeline  # noqa: E402
from src.pose.offline import video_frames  # noqa: E402

W_OUT, H_OUT = 960, 720


def test_videos() -> list[Path]:
    sp = json.loads((ROOT / "data" / "splits" / "urfall_split.json").read_text(encoding="utf-8"))["split"]
    names = sorted(g for g, s in sp.items() if s == "test")
    vids = [ROOT / "data" / "interim" / "urfall" / "videos" / f"{n}.mkv" for n in names]
    return [v for v in vids if v.exists()]


def card(text: str, sub: str, n: int = 15) -> list[np.ndarray]:
    img = np.full((H_OUT, W_OUT, 3), 30, np.uint8)
    cv2.putText(img, text, (40, H_OUT // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (40, H_OUT // 2 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 190), 1, cv2.LINE_AA)
    return [img] * n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--out", default="reports/demo/demo_urfall_test.mp4")
    ap.add_argument("--preset", default=None,
                    help="điểm vận hành trong config model (vd. uu_tien_phat_hien); mặc định = engine của model")
    a = ap.parse_args()
    cfg, pose_cfg = load_yaml("alerts"), load_yaml("dataset")["pose"]
    if a.preset:
        import json as _json
        from src.common.config import resolve
        mc = _json.loads((resolve(cfg["model_dir"]) / "config.json").read_text(encoding="utf-8"))
        op = mc["operating_points"][a.preset]
        cfg["engine_override"] = {k: op[k] for k in ("threshold", "confirm_k", "cooldown_s", "reset_threshold")}
    pipe = FallPipeline.from_config(cfg, pose_cfg)
    fps = float(cfg.get("target_fps", 10))
    vids = [Path(v) for v in a.videos] if a.videos else test_videos()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W_OUT, H_OUT))
    eng = pipe.engine.cfg
    for f in card("Demo phat hien te nga - YOLO26n-pose + GRU",
                  f"UR Fall, chi clip TAP TEST | theta={eng.threshold} k={eng.confirm_k}"
                  f"{' (' + a.preset + ')' if a.preset else ''} | {len(vids)} clip", 25):
        wr.write(f)
    summary = []
    for v in vids:
        pipe.reset()
        for f in card(v.stem, "fall = co nga | adl = sinh hoat (khong nga)"):
            wr.write(f)
        last, alert_until, n_alerts = -1e9, -1.0, 0
        for t, img in video_frames(v):
            if t - last < 0.8 / fps:
                continue
            last = t
            r = pipe.process(img, t)
            vis = img.copy()
            for tv in r.tracks:
                draw_pose(vis, tv.kp, tv.kp_conf)
                draw_track(vis, tv.box, tv.track_id, tv.state, tv.p)
            if r.events:
                n_alerts += len(r.events)
                alert_until = t + 1.5
            vis = cv2.resize(vis, (W_OUT, int(vis.shape[0] * W_OUT / vis.shape[1])))
            canvas = np.full((H_OUT, W_OUT, 3), 30, np.uint8)
            canvas[:vis.shape[0]] = vis[:H_OUT]
            fs = text_scale(canvas)
            cv2.putText(canvas, f"{v.stem}  t={t:5.1f}s", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1,
                        cv2.LINE_AA)
            if t <= alert_until:
                cv2.rectangle(canvas, (0, H_OUT - 60), (W_OUT, H_OUT), (40, 40, 220), -1)
                cv2.putText(canvas, "CANH BAO TE NGA", (20, H_OUT - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (255, 255, 255), 2, cv2.LINE_AA)
            wr.write(canvas)
        summary.append((v.stem, n_alerts))
        print(f"{v.stem}: {n_alerts} cảnh báo")
    wr.release()
    print("→", out.relative_to(ROOT), summary)


if __name__ == "__main__":
    main()
