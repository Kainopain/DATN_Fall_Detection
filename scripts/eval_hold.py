"""Chọn thời gian "nằm yên" (lying_hold_s) bằng cách phát lại pose đã lưu qua đúng pipeline realtime (không chạy YOLO).

    python scripts/eval_hold.py --split dev            # train+val: dùng để chọn
    python scripts/eval_hold.py --split test --holds 0 2
Clip công khai thường hết ngay sau cú ngã, nên frame cuối được giữ nguyên thêm --pad giây (giả định người nằm yên).
Mô hình đã train trên một phần train+val: số dev chỉ để so các cấu hình với nhau, không phải kết quả báo cáo.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import ROOT, load_yaml  # noqa: E402

POSE = {"urfall": "data/interim/urfall/pose", "fallvision": "data/interim/fallvision_y26/pose"}


class Replay:
    cur: list = []

    def __call__(self, _):
        return self.cur


def run(job):
    import torch
    torch.set_num_threads(1)
    from src.alerts.event_engine import EngineConfig, EventEngine
    from src.inference.pipeline import FallPipeline
    from src.pose.estimator import PoseDetection
    from src.pose.tracker import IoUTracker
    from src.training.common import FallClassifier
    clips, combos, pad = job
    cfg = load_yaml("alerts")
    clf = FallClassifier(ROOT / cfg["model_dir"])
    tr, out = cfg["tracker"], []
    for src, cid, label in clips:
        z = np.load(ROOT / POSE[src] / f"{cid}.npz", allow_pickle=True)
        kp, conf, ts = z["kp"], z["conf"], z["t"] - z["t"][0]
        n = int(pad * 10)
        dets = []
        for k, c in zip(kp, conf):
            ok = (c > 0.05) & np.isfinite(k).all(1)
            dets.append([] if ok.sum() < 4 else [PoseDetection(
                box=np.r_[k[ok].min(0), k[ok].max(0)].astype(np.float32), score=0.9, kp=k, kp_conf=c)])
        ts = np.r_[ts, ts[-1] + 0.1 * np.arange(1, n + 1)]
        dets += [dets[-1]] * n
        for h, lost in combos:
            e = {**cfg["engine"], **clf.cfg.get("engine", {}), "lying_hold_s": h, "lost_drop_speed": lost}
            pose = Replay()
            pipe = FallPipeline(clf, pose, EventEngine(EngineConfig.from_dict(e)),
                                IoUTracker(tr["iou_thr"], tr["ttl_s"], tr["new_conf"]))
            last, first = -1e9, None
            for t, d in zip(ts, dets):
                if t - last < 0.08:
                    continue
                last, pose.cur = t, d
                r = pipe.process(None, float(t))
                if r.events and first is None:
                    first = float(t)
            out.append((src, cid, label, (h, lost), first))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--holds", nargs="+", type=float, default=[0, 1, 1.5, 2, 3])
    ap.add_argument("--losts", nargs="+", type=float, default=[0, 1.25, 2.0], help="các giá trị lost_drop_speed")
    ap.add_argument("--pad", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=600, help="số clip FallVision mỗi lớp (lấy ngẫu nhiên, seed 0)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    want = {"test"} if a.split == "test" else {"train", "val"}
    rows = [r for r in csv.DictReader(open(ROOT / "data/manifest.csv", encoding="utf-8-sig")) if r["split"] in want]
    combos = [(h, v) for v in a.losts for h in a.holds]
    fv = json.loads((ROOT / "data/splits/fallvision_split.json").read_text(encoding="utf-8"))["split"]
    fv = {g.replace("mask", "raw"): s for g, s in fv.items()}
    rows = [r for r in rows if r["source"] == "urfall"]
    for p in sorted((ROOT / POSE["fallvision"]).glob("fv_*.npz")):      # fv_<archive>_<tên clip>
        g = next((g for g in fv if p.stem.startswith(f"fv_{g}_")), None)
        if g and fv[g] in want:
            rows.append({"source": "fallvision", "id": p.stem, "label": "NON_FALL" if g.startswith("n") else "FALL"})
    clips = []
    for src in POSE:
        for lab in ("FALL", "NON_FALL"):
            c = [(src, r["id"], lab) for r in rows if r["source"] == src and r["label"] == lab
                 and (ROOT / POSE[src] / f"{r['id']}.npz").exists()]
            if src == "fallvision" and len(c) > a.limit:
                c = [c[i] for i in np.random.default_rng(0).permutation(len(c))[:a.limit]]
            clips += c
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for o in ex.map(run, [(clips[i::a.workers * 4], combos, a.pad) for i in range(a.workers * 4)]):
            res += o
    print(f"{'nguồn':11}{'(hold, lost)':>14}{'ngã bắt được':>16}{'báo nhầm':>14}{'trễ thêm TB (s)':>18}")
    base = {(r[0], r[1]): r[4] for r in res if r[3] == combos[0]}
    for src in POSE:
        for h in combos:
            f = [r for r in res if r[0] == src and r[3] == h and r[2] == "FALL"]
            n = [r for r in res if r[0] == src and r[3] == h and r[2] == "NON_FALL"]
            d = [r[4] - base[r[0], r[1]] for r in f if r[4] is not None and base[r[0], r[1]] is not None]
            print(f"{src:11}{str(h):>14}{sum(r[4] is not None for r in f):>9}/{len(f):<6}"
                  f"{sum(r[4] is not None for r in n):>7}/{len(n):<6}{np.median(d) if d else 0:>14.2f}")
    out = ROOT / "reports" / "metrics" / f"hold_{a.split}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "clip", "label", "hold_lost", "first_alert_s"])
        w.writerows(res)


if __name__ == "__main__":
    main()
