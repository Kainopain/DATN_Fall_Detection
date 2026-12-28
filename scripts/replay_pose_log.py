"""Phát lại nhật ký khung xương (data/app/pose_log) qua đúng pipeline với cấu hình hiện tại, không cần camera hay YOLO.

    python scripts/replay_pose_log.py                 # tệp mới nhất
    python scripts/replay_pose_log.py --set min_drop_speed=0.6 squat_knee=0
In từng lần nghi ngã và cảnh báo, kèm góc thân và tốc độ hạ vai để biết luật nào chặn.
Độ tin cậy phát hiện người không được lưu nên coi như đủ cao.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import ROOT, load_yaml  # noqa: E402


def replay(path: Path, override: dict | None = None) -> list[tuple]:
    from src.alerts.event_engine import EngineConfig, EventEngine, posture
    from src.features.window import window_features
    from src.inference.pipeline import FallPipeline
    from src.pose.estimator import PoseDetection
    from src.pose.tracker import IoUTracker
    from src.training.common import FallClassifier
    cfg = load_yaml("alerts")
    clf = FallClassifier(ROOT / cfg["model_dir"])
    tr = cfg["tracker"]
    e = {**cfg["engine"], **clf.cfg.get("engine", {}), **(override or {})}
    cur: list = []
    pipe = FallPipeline(clf, lambda _: cur, EventEngine(EngineConfig.from_dict(e)),
                        IoUTracker(tr["iou_thr"], tr["ttl_s"], tr["new_conf"]))
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue        # dòng cuối bị cắt khi tắt máy đột ngột
        cur = [PoseDetection(box=np.array(v["box"], np.float32), score=0.9, kp=np.array(v["kp"], np.float32),
                             kp_conf=np.array(v["conf"], np.float32)) for v in r["tracks"] if max(v["conf"]) > 0]
        res = pipe.process(None, r["t"])
        for kind, evs in (("nghi", res.suspects), ("BÁO", res.events)):
            for ev in evs:
                b = pipe.buffers.get(ev.track_id)
                lying = speed = None
                if b is not None and len(b.t) == pipe.window:
                    wf = window_features(np.stack(b.kp), np.stack(b.conf), np.array(b.t), pipe.conf_thr, pipe.max_gap)
                    lying, speed = posture(wf.x, np.array(b.t), pipe.engine.cfg)
                out.append((r["at"][11:21], kind, lying, speed))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--set", nargs="*", default=[], help="đổi tham số engine, ví dụ min_drop_speed=0.6")
    a = ap.parse_args()
    files = sorted((ROOT / "data/app/pose_log").glob("pose_*.jsonl"))
    if not a.file and not files:
        raise SystemExit("Chưa có nhật ký khung xương. Chạy camera trước.")
    path = Path(a.file) if a.file else files[-1]
    print(path.name)
    for at, kind, lying, speed in replay(path, {k: float(v) for k, v in (x.split("=") for x in a.set)}):
        print(f"  {at}  {kind:5} nằm={lying}  tốc độ hạ vai={'không đo được' if speed is None else f'{speed:.2f}'}")


if __name__ == "__main__":
    main()
