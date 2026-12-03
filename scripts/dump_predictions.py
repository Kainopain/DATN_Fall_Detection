"""Lưu xác suất từng window của mô hình triển khai để tinh chỉnh tầng sau (máy trạng thái, bước xác nhận)
mà KHÔNG train lại mô hình triển khai.

- p_oof : dự đoán out-of-fold trên train+val, tái lập đúng quy trình của `train.py --data mix` (cùng seed,
          cùng GroupKFold, cùng cấu hình) → dùng để CHỌN tham số.
- p_dep : dự đoán của chính mô hình đang triển khai (models/gru/latest) trên mọi window → chỉ dùng để
          BÁO CÁO test sau khi đã chốt tham số.

    python scripts/dump_predictions.py            # → models/gru/latest/predictions_T20_s3.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_yaml, resolve  # noqa: E402
from src.dataset.splits import group_kfold  # noqa: E402
from src.dataset.windows import WindowSet  # noqa: E402
from src.training.common import FallClassifier, predict_proba  # noqa: E402
from src.training.trainer import train_temporal  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import split_clips  # noqa: E402


def load_mix(tag: str):
    fv = WindowSet.load(ROOT / "data" / "processed" / f"fallvision_{tag}.npz")
    ur = WindowSet.load(ROOT / "data" / "processed" / f"urfall_{tag}.npz")
    sp_fv, sp_ur = split_clips(fv, "fallvision"), split_clips(ur, "urfall")
    ws, off = WindowSet.merge(fv, ur)
    sp = {k: np.concatenate([sp_fv[k], sp_ur[k] + off]) for k in ("train", "val", "test")}
    return ws, sp, off


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/gru/latest")
    ap.add_argument("--skip-oof", action="store_true", help="chỉ tính p_dep (nhanh)")
    a = ap.parse_args()
    mdir = resolve(a.model_dir)
    conf = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    if conf.get("data") != "mix":
        raise SystemExit("Script này tái lập quy trình --data mix của mô hình triển khai.")
    dcfg, mcfg = load_yaml("dataset"), load_yaml("model")
    dcfg["seed"] = int(conf["seed"])
    pre = conf["preprocess"]
    min_valid = pre["min_valid_ratio"]
    tag = f"T{pre['window']}_s{pre['stride']}"
    ws, sp, off = load_mix(tag)
    out = mdir / f"predictions_{tag}.npz"

    clf = FallClassifier(mdir)
    p_dep = predict_proba(clf.model, clf.scaler(ws.X[..., clf.feat_idx]))

    p_oof = np.full(len(ws.y), np.nan, np.float32)
    if not a.skip_oof:
        model_name, fs = conf["model"], conf["feature_set"]
        train_cfg = dict(mcfg["train"])
        train_cfg["augment"] = conf["train"]["augment"]   # đúng augment của mô hình triển khai
        dev = np.concatenate([sp["train"], sp["val"]])
        groups = ws.clip_groups[dev]
        ug = np.unique(groups)
        glab = np.array([ws.clip_labels[dev][groups == g].max() for g in ug])
        k = dcfg["split"]["cv_folds"]
        folds = group_kfold(ug, glab, k, dcfg["seed"])
        for i in range(k):
            te = dev[np.isin(groups, folds[i])]
            va = dev[np.isin(groups, folds[(i + 1) % k])]
            tr = dev[~np.isin(groups, np.concatenate([folds[i], folds[(i + 1) % k]]))]
            ri = train_temporal(ws, tr, va, model_name, fs, mcfg[model_name], train_cfg, min_valid,
                                dcfg["seed"] + i)
            m = ws.subset_clips(te)
            p_oof[m] = predict_proba(ri.model, ri.scaler(ws.X[..., ri.feat_idx]))[m]
            print(f"  OOF fold {i + 1}/{k}: {len(te)} clip", flush=True)

    np.savez_compressed(out, p_oof=p_oof, p_dep=p_dep, n_windows=len(ws.y), urfall_offset=off,
                        train=sp["train"], val=sp["val"], test=sp["test"])
    print(f"→ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
