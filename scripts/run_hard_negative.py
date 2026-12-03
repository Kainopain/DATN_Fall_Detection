"""Mốc V2 "Hard-negative" (mục 6.4): bổ sung tình huống ngồi/nằm/cúi để giảm báo động giả.

FallVision có clip không ngã phần lớn đứng/ngồi yên → model train FallVision báo nhầm nhiều trên ADL
khó của UR Fall (cúi, ngồi xổm, nằm xuống chủ động). Thí nghiệm này so sánh trên CÙNG các fold UR Fall
(GroupKFold 5 fold theo chuỗi, seed như bản thử UR Fall):

  A. FallVision-only            train FallVision (split train), val FallVision → test fold UR Fall
  B. UR Fall-only               train 3 fold UR Fall, val 1 fold → test fold   (= bản thử)
  C. FallVision + UR Fall (V2)  train FallVision train + 3 fold UR Fall; val FallVision val + 1 fold UR Fall

Mỗi clip UR Fall được test đúng 1 lần, bởi model chưa từng thấy nó. Ngưỡng θ, k chọn trên val của fold.
Kèm theo: F1 cấp clip trên tập test cố định FallVision (ghép bối cảnh) của mô hình C và A.

    python scripts/run_hard_negative.py [--model gru] [--seed 42]
→ reports/metrics/hard_negative.json, reports/hard_negative.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alerts.event_engine import EngineConfig  # noqa: E402
from src.common.config import ROOT, load_yaml  # noqa: E402
from src.dataset.splits import group_kfold  # noqa: E402
from src.dataset.windows import WindowSet  # noqa: E402
from src.evaluation.event_eval import clip_results, search_engine  # noqa: E402
from src.evaluation.metrics import bootstrap_ci, event_level  # noqa: E402
from src.training.common import predict_proba  # noqa: E402
from src.training.trainer import train_temporal  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru")
    ap.add_argument("--feature-set", default="all")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    dcfg, mcfg = load_yaml("dataset"), load_yaml("model")
    seed = a.seed if a.seed is not None else dcfg["seed"]
    pre = dcfg["preprocess"]
    min_valid = pre["min_valid_ratio"]
    grid = mcfg["threshold_search"]
    base = EngineConfig.from_dict(load_yaml("alerts")["engine"])
    tag = f"T{pre['window']}_s{pre['stride']}"
    fv = WindowSet.load(ROOT / "data" / "processed" / f"fallvision_{tag}.npz")
    ur = WindowSet.load(ROOT / "data" / "processed" / f"urfall_{tag}.npz")
    mix, off = WindowSet.merge(fv, ur)

    sp = json.loads((ROOT / "data" / "splits" / "fallvision_split.json").read_text(encoding="utf-8"))["split"]
    s = np.array([sp[g] for g in fv.clip_groups])
    fv_idx = np.arange(len(fv.clips))
    fv_tr, fv_va, fv_te = fv_idx[s == "train"], fv_idx[s == "val"], fv_idx[s == "test"]

    groups, labels = ur.clip_groups, ur.clip_labels
    ug = np.unique(groups)
    glab = np.array([labels[groups == g].max() for g in ug])
    k = dcfg["split"]["cv_folds"]
    folds = group_kfold(ug, glab, k, seed)
    ur_idx = np.arange(len(ur.clips))

    def fit(ws, tr, va):
        r = train_temporal(ws, tr, va, a.model, a.feature_set, mcfg[a.model], mcfg["train"], min_valid, seed)
        return r, (lambda w: predict_proba(r.model, r.scaler(w.X[..., r.feat_idx])))

    # *_urcal: cùng model nhưng θ, k chọn CHỈ trên fold val của UR Fall (hiệu chỉnh theo miền triển khai);
    # val gộp bị FallVision áp đảo (~1 100 vs ~12 clip) nên θ luôn rơi về mức thấp.
    results = {"A_fallvision_only": [], "A2_fallvision_only_urcal": [], "B_urfall_only": [],
               "C_fallvision_plus_urfall": [], "C2_fallvision_plus_urfall_urcal": []}
    fv_test = {"A_fallvision_only": None, "C_fallvision_plus_urfall": [], "C2_fallvision_plus_urfall_urcal": []}
    engines = {kk: [] for kk in results}

    # A: một model duy nhất (không phụ thuộc fold UR Fall) — θ,k chọn trên val FallVision
    t0 = time.time()
    rA, predA = fit(fv, fv_tr, fv_va)
    cfgA, _ = search_engine(fv, predA(fv), fv_va, grid["thetas"], grid["confirm_k"], min_valid, base)
    pA_ur = predA(ur)
    fv_test["A_fallvision_only"] = event_level(clip_results(fv, predA(fv), fv_te, cfgA, min_valid)).to_dict()
    print(f"A xong ({time.time() - t0:.0f}s) θ={cfgA.threshold} k={cfgA.confirm_k}", flush=True)

    for i in range(k):
        te_g, va_g = folds[i], folds[(i + 1) % k]
        te = ur_idx[np.isin(groups, te_g)]
        va = ur_idx[np.isin(groups, va_g)]
        tr = ur_idx[~np.isin(groups, np.concatenate([te_g, va_g]))]

        results["A_fallvision_only"] += clip_results(ur, pA_ur, te, cfgA, min_valid)
        engines["A_fallvision_only"].append(asdict(cfgA))
        cfgA2, _ = search_engine(ur, pA_ur, va, grid["thetas"], grid["confirm_k"], min_valid, base)
        results["A2_fallvision_only_urcal"] += clip_results(ur, pA_ur, te, cfgA2, min_valid)
        engines["A2_fallvision_only_urcal"].append(asdict(cfgA2))

        t0 = time.time()
        rB, predB = fit(ur, tr, va)
        pB = predB(ur)
        cfgB, _ = search_engine(ur, pB, va, grid["thetas"], grid["confirm_k"], min_valid, base)
        results["B_urfall_only"] += clip_results(ur, pB, te, cfgB, min_valid)
        engines["B_urfall_only"].append(asdict(cfgB))

        trC = np.concatenate([fv_tr, tr + off])
        vaC = np.concatenate([fv_va, va + off])
        rC, predC = fit(mix, trC, vaC)
        pC = predC(mix)
        cfgC, _ = search_engine(mix, pC, vaC, grid["thetas"], grid["confirm_k"], min_valid, base)
        pC_ur = pC[len(fv.y):]
        results["C_fallvision_plus_urfall"] += clip_results(ur, pC_ur, te, cfgC, min_valid)
        engines["C_fallvision_plus_urfall"].append(asdict(cfgC))
        fv_test["C_fallvision_plus_urfall"].append(
            event_level(clip_results(fv, pC[:len(fv.y)], fv_te, cfgC, min_valid)).to_dict())
        cfgC2, _ = search_engine(ur, pC_ur, va, grid["thetas"], grid["confirm_k"], min_valid, base)
        results["C2_fallvision_plus_urfall_urcal"] += clip_results(ur, pC_ur, te, cfgC2, min_valid)
        engines["C2_fallvision_plus_urfall_urcal"].append(asdict(cfgC2))
        fv_test["C2_fallvision_plus_urfall_urcal"].append(
            event_level(clip_results(fv, pC[:len(fv.y)], fv_te, cfgC2, min_valid)).to_dict())
        print(f"fold {i + 1}/{k} xong ({time.time() - t0:.0f}s)  θA2={cfgA2.threshold} θB={cfgB.threshold} "
              f"θC={cfgC.threshold} θC2={cfgC2.threshold}", flush=True)

    out = {"model": a.model, "feature_set": a.feature_set, "seed": seed, "preprocess": pre, "variants": {}}
    rows = []
    from run_experiments import write_clip_csv  # cùng định dạng per-clip với ma trận thí nghiệm
    for name, res in results.items():
        write_clip_csv(ROOT / "reports" / "metrics" / f"hard_negative_{name}_clips.csv", res)
        e = event_level(res).to_dict()
        e["f1_ci95"] = bootstrap_ci(res, "f1")
        ok = [r for r in res if r.n_windows > 0]
        ex = event_level(ok).to_dict()
        if isinstance(fv_test.get(name), list):
            fvt = {m: float(np.mean([d[m] for d in fv_test[name]])) for m in ("precision", "recall", "f1")}
        elif fv_test.get(name):
            fvt = {m: fv_test[name][m] for m in ("precision", "recall", "f1")}
        else:
            fvt = {}
        out["variants"][name] = {"urfall_event": e, "urfall_evaluable": ex, "fallvision_test": fvt,
                                 "engines": engines[name]}
        rows.append({"variant": name, "ur_precision": round(e["precision"], 4), "ur_recall": round(e["recall"], 4),
                     "ur_f1": round(e["f1"], 4), "ur_f1_ci95": f"[{e['f1_ci95'][0]:.3f}, {e['f1_ci95'][1]:.3f}]",
                     "tp/fn/fp/tn": f"{e['tp']}/{e['fn']}/{e['fp']}/{e['tn']}", "fp_on_adl": e["fp_neg"],
                     "ur_delay_median_s": e["delay_median_s"],
                     "ur_evaluable_f1": round(ex["f1"], 4),
                     "fv_test_f1": round(fvt["f1"], 4) if fvt else "",
                     "fv_test_recall": round(fvt["recall"], 4) if fvt else ""})
        print(f"{name}: UR Fall P {e['precision']:.3f} R {e['recall']:.3f} F1 {e['f1']:.3f} "
              f"FP {e['fp']} | FallVision test F1 {fvt.get('f1', float('nan')):.3f}")
    (ROOT / "reports" / "metrics" / "hard_negative.json").write_text(
        json.dumps(out, indent=1, default=float), encoding="utf-8")
    with open(ROOT / "reports" / "hard_negative.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("→ reports/hard_negative.csv")


if __name__ == "__main__":
    main()
