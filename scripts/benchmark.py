"""Đo hiệu năng pipeline REALTIME (đúng code chạy trong web app) trên file video.

    python scripts/benchmark.py                                  # vài video UR Fall
    python scripts/benchmark.py --videos path/a.mp4 path/b.mp4

Báo cáo: FPS xử lý, độ trễ pose / classifier / tổng mỗi frame (mean, P95), sự kiện phát ra,
và so sánh tốc độ classifier PyTorch vs ONNX Runtime. Ghi reports/metrics/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_yaml, resolve  # noqa: E402
from src.inference.pipeline import FallPipeline  # noqa: E402
from src.pose.offline import video_frames  # noqa: E402


def onnx_vs_torch(model_dir: Path) -> dict:
    import torch

    from src.training.common import FallClassifier
    clf = FallClassifier(model_dir)
    x = np.random.default_rng(0).normal(size=(1, clf.window, len(clf.feat_idx))).astype(np.float32)
    out = {}
    with torch.no_grad():
        for _ in range(10):
            clf.model(torch.from_numpy(x))
        t = time.perf_counter()
        for _ in range(200):
            pt = clf.model(torch.from_numpy(x)).numpy()
        out["torch_ms"] = (time.perf_counter() - t) / 200 * 1000
    onnx_p = model_dir / "model.onnx"
    if onnx_p.exists():
        import onnxruntime as ort
        s = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        for _ in range(10):
            s.run(None, {"x": x})
        t = time.perf_counter()
        for _ in range(200):
            po = s.run(None, {"x": x})[0]
        out["onnx_ms"] = (time.perf_counter() - t) / 200 * 1000
        out["max_abs_diff"] = float(np.abs(po - pt).max())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*")
    a = ap.parse_args()
    cfg = load_yaml("alerts")
    pose_cfg = load_yaml("dataset")["pose"]
    vids = [Path(v) for v in a.videos] if a.videos else [
        ROOT / "data" / "interim" / "urfall" / "videos" / f"{n}.mkv"
        for n in ("fall-01", "fall-05", "fall-12", "adl-01", "adl-20", "adl-35")]
    vids = [v for v in vids if v.exists()]
    pipe = FallPipeline.from_config(cfg, pose_cfg)
    target = float(cfg.get("target_fps", 10))
    res = {"machine": {"cpu": platform.processor(), "python": platform.python_version()},
           "pose_model": pose_cfg["weights"], "target_fps": target, "videos": []}
    allpose, allcls, alltot = [], [], []
    # khởi động (warm-up): nạp/biên dịch YOLO lần đầu mất vài giây → không tính vào số đo ổn định
    warm = np.zeros((240, 320, 3), np.uint8)
    for _ in range(5):
        pipe.pose(warm)
    for v in vids:
        pipe.reset()
        last = -1e9
        pose_ms, cls_ms, tot_ms, events = [], [], [], []
        t0 = time.perf_counter()
        n = 0
        for t, img in video_frames(v):
            if t - last < 0.8 / target:   # cùng chính sách lấy mẫu như app
                continue
            last = t
            r = pipe.process(img, t)
            n += 1
            pose_ms.append(r.pose_ms)
            tot_ms.append(r.total_ms)
            if r.cls_ms:
                cls_ms.append(r.cls_ms)
            events += [round(e.t_alert, 2) for e in r.events]
        wall = time.perf_counter() - t0
        res["videos"].append({"video": v.name, "frames_processed": n, "throughput_fps": round(n / wall, 2),
                              "pose_ms_mean": round(float(np.mean(pose_ms)), 1),
                              "total_ms_p95": round(float(np.percentile(tot_ms, 95)), 1),
                              "alerts_at_s": events})
        allpose += pose_ms
        allcls += cls_ms
        alltot += tot_ms
        print(res["videos"][-1])
    res["summary"] = {
        "warmup_excluded": True,
        "max_sustainable_fps": round(1000 / float(np.mean(alltot)), 2),
        "pose_ms_mean": round(float(np.mean(allpose)), 1),
        "pose_ms_median": round(float(np.median(allpose)), 1),
        "pose_ms_p95": round(float(np.percentile(allpose, 95)), 1),
        "classifier_ms_mean": round(float(np.mean(allcls)), 2) if allcls else None,
        "frame_total_ms_mean": round(float(np.mean(alltot)), 1),
        "frame_total_ms_median": round(float(np.median(alltot)), 1),
        "frame_total_ms_p95": round(float(np.percentile(alltot, 95)), 1),
    }
    res["classifier_torch_vs_onnx"] = onnx_vs_torch(resolve(cfg["model_dir"]))
    print(json.dumps(res["summary"], indent=1), res["classifier_torch_vs_onnx"])
    out = ROOT / "reports" / "metrics" / "benchmark.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("→", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
