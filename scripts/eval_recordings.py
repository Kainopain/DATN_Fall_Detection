"""Đánh giá mô hình trên clip TỰ QUAY bằng nút "Ghi clip" của app (data/recordings/).

Chạy lại đúng pipeline realtime (YOLO Pose → tracker → GRU → máy trạng thái) trên từng clip, theo timestamp
thật đã ghi (.times.csv), xử lý ~10 FPS giống app. Đếm theo clip:
    FALL   : TP nếu có ≥ 1 ALERT, FN nếu không; ALERT thừa (sau cooldown) tính là FP
    ADL    : mỗi ALERT là 1 FP (động tác dễ nhầm, không ngã)
    NORMAL : mỗi ALERT là 1 FP (sinh hoạt dài) → báo động giả/giờ (mục 3.2)
Báo cáo song song kết quả trực tiếp lúc ghi (alerts_live trong .json).

    python scripts/eval_recordings.py
    python scripts/eval_recordings.py --model-dir models/gru_exp/degrade_B_s42   # so sánh mô hình khác
→ reports/metrics/recordings_eval.csv, recordings_eval.json

Không có nhãn thời điểm impact → không đo độ trễ theo impact; báo thời điểm cảnh báo tính từ đầu clip.
Muốn đo độ trễ: gán nhãn onset/impact cho clip bằng scripts/label_tool.py rồi đối chiếu.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_yaml  # noqa: E402
from src.inference.pipeline import FallPipeline  # noqa: E402

REC = ROOT / "data" / "recordings"
OUT = ROOT / "reports" / "metrics"


def read_times(p: Path, n_fallback: int, fps: float = 30.0) -> np.ndarray:
    if p.exists():
        with open(p, encoding="utf-8") as f:
            t = np.array([float(r["t"]) for r in csv.DictReader(f)])
        if len(t):
            return t
    return np.arange(n_fallback) / fps


def run_clip(pipe: FallPipeline, video: Path, times: np.ndarray, target_fps: float) -> dict:
    pipe.reset()
    cap = cv2.VideoCapture(str(video))
    period = 1.0 / target_fps
    last = -1e9
    alerts, suspects, unknown, n_proc, i = [], 0, 0, 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = float(times[i]) if i < len(times) else (times[-1] + (i - len(times) + 1) / 30.0 if len(times) else i / 30)
        i += 1
        if t - last < period * 0.8:      # giống CameraWorker: giới hạn tần số xử lý
            continue
        last = t
        res = pipe.process(img, t)
        n_proc += 1
        suspects += len(res.suspects)
        unknown += sum(1 for tv in res.tracks if tv.state == "UNKNOWN")
        for ev in res.events:
            alerts.append({"t": round(ev.t_alert, 2), "track_id": ev.track_id, "p": round(ev.risk_score, 3)})
    cap.release()
    return {"alerts": alerts, "n_suspect": suspects, "n_frames_read": i, "n_processed": n_proc,
            "unknown_track_frames": unknown}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="mặc định: model_dir trong configs/alerts.yaml")
    ap.add_argument("--target-fps", type=float, default=None)
    a = ap.parse_args()
    cfg = dict(load_yaml("alerts"))
    if a.model_dir:
        cfg["model_dir"] = a.model_dir
    pose_cfg = load_yaml("dataset")["pose"]
    target_fps = a.target_fps or float(cfg.get("target_fps", 10))
    metas = sorted(REC.glob("*.json")) if REC.exists() else []
    if not metas:
        raise SystemExit(f"Chưa có clip trong {REC.relative_to(ROOT)} — ghi bằng nút “⏺ Ghi clip” trên Dashboard.")
    pipe = FallPipeline.from_config(cfg, pose_cfg)
    print(f"Mô hình: {cfg['model_dir']} · θ={pipe.engine.cfg.threshold} k={pipe.engine.cfg.confirm_k} · "
          f"{len(metas)} clip")
    rows = []
    for mp in metas:
        m = json.loads(mp.read_text(encoding="utf-8"))
        video = REC / f"{mp.stem}.mp4"
        if not video.exists():
            print(f"[bỏ] {mp.stem}: thiếu video")
            continue
        t0 = time.time()
        times = read_times(REC / f"{mp.stem}.times.csv", int(m.get("n_frames", 0)))
        r = run_clip(pipe, video, times, target_fps)
        n_al, n_live = len(r["alerts"]), len(m.get("alerts_live", []))
        lab = m["label"]
        tp = int(lab == "FALL" and n_al > 0)
        fp = max(0, n_al - 1) if lab == "FALL" else n_al
        fp_live = max(0, n_live - 1) if lab == "FALL" else n_live
        row = {"clip": mp.stem, "scenario": m["scenario"], "label": lab, "duration_s": m.get("duration_s"),
               "fps_est": m.get("fps_est"), "alerts": n_al, "tp": tp, "fn": int(lab == "FALL" and n_al == 0),
               "fp": fp, "first_alert_s": r["alerts"][0]["t"] if r["alerts"] else "",
               "max_p": max((x["p"] for x in r["alerts"]), default=""), "suspects": r["n_suspect"],
               "alerts_live": n_live, "fp_live": fp_live, "note": m.get("note", "")}
        rows.append(row)
        ok = ("✓" if tp else "✗ BỎ SÓT") if lab == "FALL" else ("✓" if not fp else f"✗ {fp} báo nhầm")
        print(f"  {mp.stem:40s} {lab:6s} {m.get('duration_s', 0):7.1f}s  ALERT {n_al} (lúc ghi {n_live})  {ok}"
              f"  [{time.time() - t0:.0f}s]", flush=True)

    def summary(key_alert: str, key_fp: str) -> dict:
        fall = [r for r in rows if r["label"] == "FALL"]
        neg = [r for r in rows if r["label"] != "FALL"]
        neg_h = sum(float(r["duration_s"] or 0) for r in neg) / 3600
        fp_all = sum(r[key_fp] for r in rows)
        det = sum(1 for r in fall if r[key_alert] > 0)
        return {"n_fall": len(fall), "fall_detected": det,
                "recall": round(det / len(fall), 3) if fall else None,
                "n_adl": len(neg), "adl_with_fp": sum(1 for r in neg if r[key_fp] > 0),
                "fp_total": fp_all, "neg_hours": round(neg_h, 3),
                "fa_per_hour": round(sum(r[key_fp] for r in neg) / neg_h, 2) if neg_h > 0 else None,
                "precision": round(det / (det + fp_all), 3) if (det + fp_all) else None}

    s_off, s_live = summary("alerts", "fp"), summary("alerts_live", "fp_live")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "recordings_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    res = {"created": dt.datetime.now().isoformat(timespec="seconds"), "model_dir": str(cfg["model_dir"]),
           "engine": {"threshold": pipe.engine.cfg.threshold, "confirm_k": pipe.engine.cfg.confirm_k,
                      "cooldown_s": pipe.engine.cfg.cooldown_s},
           "target_fps": target_fps, "summary": s_off, "summary_live": s_live,
           "note": "FALL: TP nếu ≥1 ALERT trong clip (ALERT thừa = FP). ADL/NORMAL: mỗi ALERT = FP. "
                   "FA/giờ chỉ tính trên clip ADL + NORMAL. Clip tự quay, ít người → chỉ là kiểm thử thực tế, "
                   "không thay tập test chính."}
    if not a.model_dir:  # tab Đánh giá của app đọc tệp này
        (OUT / "recordings_eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        (OUT / f"recordings_eval_{Path(a.model_dir).name}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, s in (("offline (chạy lại)", s_off), ("trực tiếp lúc ghi", s_live)):
        print(f"[{name}] ngã bắt được {s['fall_detected']}/{s['n_fall']} · clip không ngã bị báo "
              f"{s['adl_with_fp']}/{s['n_adl']} · FP {s['fp_total']} · FA/giờ {s['fa_per_hour']} "
              f"trên {s['neg_hours']} giờ")


if __name__ == "__main__":
    main()
