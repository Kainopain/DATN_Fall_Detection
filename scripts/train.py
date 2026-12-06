"""Huấn luyện MODEL TRIỂN KHAI (GRU mặc định) trên split cố định, chọn ngưỡng trên val,
đánh giá MỘT lần trên test (+ external test nếu có), lưu đủ thành phần để tái lập.

    python scripts/train.py                       # theo configs/model.yaml
    python scripts/train.py --model tcn --out models/tcn/latest

Lưu vào <out>/: model.pt, scaler.npz, config.json (preprocess, feature_set, engine,
label_map, phiên bản thư viện, metric), history.csv, model.onnx (nếu export được).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alerts.event_engine import EngineConfig  # noqa: E402
from src.common.config import ROOT, load_yaml, resolve  # noqa: E402
from src.dataset.splits import group_kfold  # noqa: E402
from src.dataset.windows import WindowSet  # noqa: E402
from src.evaluation.event_eval import clip_results, search_engine  # noqa: E402
from src.evaluation.metrics import bootstrap_ci, event_level, window_metrics  # noqa: E402
from src.training.common import predict_proba  # noqa: E402
from src.training.trainer import train_temporal  # noqa: E402


def split_clips(ws: WindowSet, name: str) -> dict[str, np.ndarray]:
    sp = json.loads((ROOT / "data" / "splits" / f"{name}_split.json").read_text(encoding="utf-8"))["split"]
    s = np.array([sp[g] for g in ws.clip_groups])
    idx = np.arange(len(ws.clips))
    return {k: idx[s == k] for k in ("train", "val", "test")}


def evaluate(ws, p, clips, cfg, min_valid) -> dict:
    usable = ws.valid >= min_valid
    m = ws.subset_clips(clips) & usable & (ws.y >= 0)
    res = clip_results(ws, p, clips, cfg, min_valid)
    ev = event_level(res).to_dict()
    ev["f1_ci95"] = bootstrap_ci(res, "f1")
    return {"window": window_metrics(ws.y[m], p[m], cfg.threshold), "event": ev, "n_clips": int(len(clips))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--feature-set")
    ap.add_argument("--out")
    ap.add_argument("--data", default="auto", choices=["auto", "fallvision", "urfall", "mix"],
                    help="auto = FallVision nếu có; mix = FallVision + UR Fall (V2 hard-negative)")
    ap.add_argument("--calibrate-on", default="all", choices=["all", "urfall"],
                    help="chọn θ,k trên OOF của mọi clip dev, hoặc chỉ clip UR Fall (miền triển khai)")
    ap.add_argument("--seed", type=int, help="mặc định: seed trong configs/dataset.yaml")
    ap.add_argument("--degrade", type=float,
                    help="ghi đè augment.degrade (xác suất dùng bản rớt frame/thiếu sáng Xd)")
    ap.add_argument("--data-suffix", default="", help="đọc <dataset>_T<T>_s<stride><suffix>.npz (vd _d có Xd)")
    a = ap.parse_args()
    dcfg, mcfg = load_yaml("dataset"), load_yaml("model")
    if a.seed is not None:
        dcfg["seed"] = a.seed
    if a.degrade is not None:
        mcfg["train"]["augment"]["degrade"] = a.degrade
    pre = dcfg["preprocess"]
    model_name = a.model or mcfg["model"]
    fs = a.feature_set or mcfg["feature_set"]
    out = resolve(a.out or f"models/{model_name}/latest")
    out.mkdir(parents=True, exist_ok=True)
    min_valid = pre["min_valid_ratio"]

    tag = f"T{pre['window']}_s{pre['stride']}{a.data_suffix}"
    has_fv = (ROOT / "data" / "processed" / f"fallvision_{tag}.npz").exists()
    main_ds = a.data if a.data != "auto" else ("fallvision" if has_fv else "urfall")
    subsets: dict[str, np.ndarray] = {}
    if main_ds == "mix":
        # V2 hard-negative: FallVision + UR Fall, giữ nguyên split của từng bộ
        fv = WindowSet.load(ROOT / "data" / "processed" / f"fallvision_{tag}.npz")
        ur = WindowSet.load(ROOT / "data" / "processed" / f"urfall_{tag}.npz")
        sp_fv, sp_ur = split_clips(fv, "fallvision"), split_clips(ur, "urfall")
        ws, off = WindowSet.merge(fv, ur)
        sp = {k: np.concatenate([sp_fv[k], sp_ur[k] + off]) for k in ("train", "val", "test")}
        subsets = {"test_fallvision": sp_fv["test"], "test_urfall": sp_ur["test"] + off}
        ur_clip_ids = np.arange(off, len(ws.clips))
    else:
        ws = WindowSet.load(ROOT / "data" / "processed" / f"{main_ds}_{tag}.npz")
        sp = split_clips(ws, main_ds)
    print(f"Dữ liệu: {main_ds} — clip train/val/test = "
          f"{len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])}")

    base = EngineConfig.from_dict(load_yaml("alerts")["engine"])
    grid = mcfg["threshold_search"]

    # Chọn θ, k bằng dự đoán OUT-OF-FOLD trên train+val (GroupKFold) — ổn định hơn nhiều so với
    # một tập val nhỏ. Tập test không tham gia bước này.
    dev = np.concatenate([sp["train"], sp["val"]])
    groups = ws.clip_groups[dev]
    ug = np.unique(groups)
    glab = np.array([ws.clip_labels[dev][groups == g].max() for g in ug])
    k = dcfg["split"]["cv_folds"]
    folds = group_kfold(ug, glab, k, dcfg["seed"])
    p_oof = np.zeros(len(ws.y), np.float32)
    p_oof_d = np.zeros(len(ws.y), np.float32) if ws.Xd is not None else None  # OOF trên bản rớt frame/thiếu sáng
    for i in range(k):
        te = dev[np.isin(groups, folds[i])]
        va = dev[np.isin(groups, folds[(i + 1) % k])]
        tr = dev[~np.isin(groups, np.concatenate([folds[i], folds[(i + 1) % k]]))]
        ri = train_temporal(ws, tr, va, model_name, fs, mcfg[model_name], mcfg["train"], min_valid,
                            dcfg["seed"] + i)
        pi = predict_proba(ri.model, ri.scaler(ws.X[..., ri.feat_idx]))
        m = ws.subset_clips(te)
        p_oof[m] = pi[m]
        if p_oof_d is not None:
            p_oof_d[m] = predict_proba(ri.model, ri.scaler(ws.Xd[..., ri.feat_idx]))[m]
        print(f"  OOF fold {i + 1}/{k}: {len(te)} clip")
    calib = dev
    if a.calibrate_on == "urfall":
        if main_ds == "mix":
            calib = dev[np.isin(dev, ur_clip_ids)]
        elif main_ds != "urfall":
            raise SystemExit("--calibrate-on urfall cần --data mix hoặc urfall")
    cfg, table = search_engine(ws, p_oof, calib, grid["thetas"], grid["confirm_k"], min_valid, base)
    print(f"Ngưỡng chọn (OOF trên {len(calib)} clip {'UR Fall ' if a.calibrate_on == 'urfall' else ''}"
          f"train+val): θ={cfg.threshold}, k={cfg.confirm_k}")

    r = train_temporal(ws, sp["train"], sp["val"], model_name, fs, mcfg[model_name], mcfg["train"],
                       min_valid, dcfg["seed"], verbose=True)
    p = predict_proba(r.model, r.scaler(ws.X[..., r.feat_idx]))

    metrics = {"dev_oof": evaluate(ws, p_oof, dev, cfg, min_valid),
               **({"dev_oof_degraded": evaluate(ws, p_oof_d, dev, cfg, min_valid)} if p_oof_d is not None else {}),
               "val": evaluate(ws, p, sp["val"], cfg, min_valid),
               "test": evaluate(ws, p, sp["test"], cfg, min_valid)}
    for name, clips in subsets.items():
        metrics[name] = evaluate(ws, p, clips, cfg, min_valid)
    if ws.Xd is not None:  # độ bền: cùng clip test, bản rớt frame/thiếu sáng mô phỏng
        pd_ = predict_proba(r.model, r.scaler(ws.Xd[..., r.feat_idx]))
        for name, clips in {"test": sp["test"], **subsets}.items():
            metrics[f"{name}_degraded"] = evaluate(ws, pd_, clips, cfg, min_valid)
    if main_ds == "fallvision":
        ext_p = ROOT / "data" / "processed" / f"urfall_T{pre['window']}_s{pre['stride']}.npz"
        if ext_p.exists():
            we = WindowSet.load(ext_p)
            pe = predict_proba(r.model, r.scaler(we.X[..., r.feat_idx]))
            metrics["external_urfall"] = evaluate(we, pe, np.arange(len(we.clips)), cfg, min_valid)

    torch.save(r.model.state_dict(), out / "model.pt")
    r.scaler.save(out / "scaler.npz")
    # mục 18.1: models/{pose,gru,scaler} — bản sao scaler theo tên model (model nạp bản nằm cạnh model.pt)
    (ROOT / "models" / "scaler").mkdir(parents=True, exist_ok=True)
    r.scaler.save(ROOT / "models" / "scaler" / f"{out.parent.name}_{out.name}_scaler.npz")
    with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r.history[0].keys()))
        w.writeheader()
        w.writerows(r.history)
    import sklearn
    import ultralytics
    conf = {
        "model": model_name, "feature_set": fs, "in_dim": len(r.feat_idx),
        "model_kw": mcfg[model_name], "train": mcfg["train"], "preprocess": pre,
        "label_map": {"0": "NON_FALL", "1": "FALL"}, "engine": asdict(cfg),
        "engine_selection": f"OOF GroupKFold trên train+val (calibrate_on={a.calibrate_on})", "oof_grid": table,
        "data": main_ds, "data_suffix": a.data_suffix, "best_epoch": r.best_epoch, "n_params": r.n_params, "seed": dcfg["seed"],
        "metrics": metrics, "created": dt.datetime.now().isoformat(timespec="seconds"),
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "sklearn": sklearn.__version__,
                "ultralytics": ultralytics.__version__, "pose_model": dcfg["pose"]["weights"]},
    }
    (out / "config.json").write_text(json.dumps(conf, indent=1, default=float), encoding="utf-8")

    try:
        dummy = torch.zeros(1, pre["window"], len(r.feat_idx))
        torch.onnx.export(r.model, dummy, out / "model.onnx", input_names=["x"], output_names=["logit"],
                          dynamic_axes={"x": {0: "batch"}}, opset_version=17, dynamo=False)
    except Exception as e:  # noqa: BLE001
        print(f"[ONNX] bỏ qua export: {e}")

    for k, v in metrics.items():
        e = v["event"]
        print(f"[{k}] event P={e['precision']:.3f} R={e['recall']:.3f} F1={e['f1']:.3f} "
              f"FP={e['fp']} FA/h={e['false_alarms_per_hour']} delay_med={e['delay_median_s']}")
    print(f"→ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
