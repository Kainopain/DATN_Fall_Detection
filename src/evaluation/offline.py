"""F07 — chạy đánh giá offline mô hình đang triển khai trên một tập dữ liệu/split (gọi từ web app hoặc CLI).

    python -m src.evaluation.offline --dataset urfall --split test --preset uu_tien_phat_hien
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.alerts.event_engine import EngineConfig
from src.common.config import ROOT, resolve
from src.dataset.windows import WindowSet
from src.evaluation.event_eval import clip_results
from src.evaluation.metrics import bootstrap_ci, event_level


@lru_cache(maxsize=2)
def _load(path: str) -> WindowSet:
    return WindowSet.load(Path(path))


def available(model_dir: Path) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    pre = cfg["preprocess"]
    tag = f"T{pre['window']}_s{pre['stride']}{cfg.get('data_suffix', '')}"
    out = {}
    for name in ("fallvision", "urfall"):
        if (ROOT / "data" / "processed" / f"{name}_{tag}.npz").exists():
            out[name] = ["test", "val", "train", "all"]
    presets = {k: {"threshold": v["threshold"], "confirm_k": v["confirm_k"]}
               for k, v in cfg.get("operating_points", {}).items()}
    presets.setdefault("mac_dinh", {"threshold": cfg["engine"]["threshold"], "confirm_k": cfg["engine"]["confirm_k"]})
    return {"datasets": out, "presets": presets, "model_data": cfg.get("data")}


def _used_in_training(model_data: str, dataset: str, split: str) -> Optional[str]:
    """Cảnh báo khi đánh giá trên dữ liệu đã dùng để train/chọn ngưỡng (kết quả sẽ lạc quan)."""
    trained_on = {"fallvision": {"fallvision"}, "urfall": {"urfall"}, "mix": {"fallvision", "urfall"}}.get(
        model_data, set())
    if dataset in trained_on and split in ("train", "val", "all"):
        return (f"Tập {dataset}/{split} đã dùng khi huấn luyện hoặc chọn ngưỡng → kết quả LẠC QUAN, "
                f"không dùng làm kết quả nghiên cứu. Chỉ split 'test' (hoặc dataset chưa train) là khách quan.")
    return None


def run(dataset: str, split: str = "test", threshold: Optional[float] = None, confirm_k: Optional[int] = None,
        preset: Optional[str] = None, model_dir: Optional[str] = None, max_failures: int = 40) -> dict:
    from src.training.common import FallClassifier, predict_proba

    md = resolve(model_dir or "models/gru/latest")
    cfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
    pre = cfg["preprocess"]
    path = ROOT / "data" / "processed" / f"{dataset}_T{pre['window']}_s{pre['stride']}{cfg.get('data_suffix', '')}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có dữ liệu {path.name} — chạy scripts/build_dataset.py")
    ws = _load(str(path))
    if split == "all":
        clips = np.arange(len(ws.clips))
    else:
        sp = json.loads((ROOT / "data" / "splits" / f"{dataset}_split.json").read_text(encoding="utf-8"))["split"]
        clips = np.array([i for i, c in enumerate(ws.clips) if sp.get(c["group"]) == split])
    eng = dict(cfg["engine"])
    if preset and preset in cfg.get("operating_points", {}):
        op = cfg["operating_points"][preset]
        eng.update(threshold=op["threshold"], confirm_k=op["confirm_k"])
    if threshold is not None:
        eng["threshold"] = float(threshold)
    if confirm_k is not None:
        eng["confirm_k"] = int(confirm_k)
    ecfg = EngineConfig.from_dict(eng)
    ecfg.reset_threshold = min(ecfg.reset_threshold, ecfg.threshold)

    clf = FallClassifier(md)
    m = ws.subset_clips(clips)
    p = np.zeros(len(ws.y), np.float32)
    p[m] = predict_proba(clf.model, clf.scaler(ws.X[m][..., clf.feat_idx]))
    min_valid = float(pre.get("min_valid_ratio", 0.6))
    res = clip_results(ws, p, clips, ecfg, min_valid)
    ev = event_level(res).to_dict()
    ev["f1_ci95"] = bootstrap_ci(res, "f1", n=300)

    # PR cấp clip (max p của clip) — luôn có; PR cấp window — chỉ khi có nhãn thời gian
    lab = np.array([r.label for r in res])
    mp = np.array([r.max_p for r in res])
    pr = {}
    if 0 < lab.sum() < len(lab):
        pc, rc, _ = precision_recall_curve(lab, mp)
        step = max(1, len(pc) // 200)
        pr["clip"] = {"precision": pc[::step].round(4).tolist(), "recall": rc[::step].round(4).tolist(),
                      "auprc": float(average_precision_score(lab, mp))}
    wm = m & (ws.valid >= min_valid) & (ws.y >= 0)
    if (ws.y[wm] == 1).any() and (ws.y[wm] == 0).any():
        pc, rc, _ = precision_recall_curve(ws.y[wm], p[wm])
        step = max(1, len(pc) // 200)
        pr["window"] = {"precision": pc[::step].round(4).tolist(), "recall": rc[::step].round(4).tolist(),
                        "auprc": float(average_precision_score(ws.y[wm], p[wm]))}

    fails = []
    for r in res:
        if r.label == 1:
            hit = bool(r.alert_times) if r.t_impact is None else any(
                (r.t_onset or 0) - 1.0 <= a <= r.t_impact + 3.0 for a in r.alert_times)
            if hit:
                continue
            outcome = "FN"
        else:
            if not r.alert_times:
                continue
            outcome = "FP"
        cause = ("clip ngắn hơn cửa sổ" if r.n_windows == 0 else
                 "mọi window UNKNOWN" if r.n_unknown == r.n_windows else
                 f"p max {r.max_p:.2f} < θ" if (outcome == "FN" and r.max_p < ecfg.threshold) else
                 "không đủ k lượt / ngoài dung sai" if outcome == "FN" else f"p max {r.max_p:.2f} ≥ θ")
        fails.append({"clip_id": r.clip_id, "outcome": outcome, "scenario": r.scenario,
                      "duration_s": round(r.duration_s, 2), "max_p": round(r.max_p, 3),
                      "n_windows": r.n_windows, "alerts": len(r.alert_times), "co_che": cause})
    fails.sort(key=lambda f: (f["outcome"], -f["max_p"]))
    return {"dataset": dataset, "split": split, "n_clips": int(len(clips)), "engine": eng,
            "model_data": cfg.get("data"), "warning": _used_in_training(cfg.get("data"), dataset, split),
            "event": ev, "pr": pr, "failures": fails[:max_failures], "n_failures": len(fails)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["fallvision", "urfall"])
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    ap.add_argument("--preset")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--k", type=int)
    a = ap.parse_args()
    r = run(a.dataset, a.split, a.threshold, a.k, a.preset)
    e = r["event"]
    print(json.dumps({k: r[k] for k in ("dataset", "split", "n_clips", "engine", "warning")}, ensure_ascii=False))
    print(f"TP/FN/FP/TN={e['tp']}/{e['fn']}/{e['fp']}/{e['tn']} P={e['precision']:.3f} R={e['recall']:.3f} "
          f"F1={e['f1']:.3f} Spec={e['specificity']:.3f} FA/h={e['false_alarms_per_hour']} "
          f"delay_med={e['delay_median_s']} | {r['n_failures']} ca thất bại")


if __name__ == "__main__":
    main()
