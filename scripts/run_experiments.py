"""Ma trận thí nghiệm (mục 14.3): luật vs MLP/RF vs GRU/TCN; tọa độ vs tọa độ+vận tốc;
T=20 vs T=30; split theo nhóm vs split ngẫu nhiên theo window (minh họa rò rỉ).

Chế độ tự chọn theo dữ liệu có sẵn:
  * holdout  — có FallVision: train/val/test theo nhóm FallVision + external test UR Fall
  * cv       — chỉ có UR Fall: GroupKFold theo chuỗi (mỗi fold: 1 fold test, 1 fold val)

    python scripts/run_experiments.py                # toàn bộ ma trận
    python scripts/run_experiments.py --only gru_all_T20 rules_T20

Đầu ra: reports/experiments.csv, reports/metrics/<exp>.json, <exp>_clips.csv, <exp>_windows.npz
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alerts.event_engine import EngineConfig  # noqa: E402
from src.common.config import ROOT, load_yaml  # noqa: E402
from src.dataset.splits import group_kfold  # noqa: E402
from src.dataset.windows import WindowSet  # noqa: E402
from src.evaluation.event_eval import clip_results, search_engine  # noqa: E402
from src.evaluation.metrics import bootstrap_ci, event_level, window_metrics  # noqa: E402
from src.training import baselines as B  # noqa: E402
from src.training.common import predict_proba  # noqa: E402
from src.training.trainer import train_temporal  # noqa: E402

EXPERIMENTS = [
    # name, kind, T, stride, feature_set, split
    ("rules_T20", "rules", 20, 3, "all", "group"),
    ("rules_T30", "rules", 30, 3, "all", "group"),
    ("mlp_T20", "mlp", 20, 3, "all", "group"),
    ("mlp_T30", "mlp", 30, 3, "all", "group"),
    ("rf_T20", "rf", 20, 3, "all", "group"),
    ("gru_all_T20", "gru", 20, 3, "all", "group"),
    ("gru_coords_T20", "gru", 20, 3, "coords", "group"),
    ("gru_novel_T20", "gru", 20, 3, "no_velocity", "group"),
    ("gru_all_T30", "gru", 30, 3, "all", "group"),
    ("tcn_all_T20", "tcn", 20, 3, "all", "group"),
    # mục 9.1/13.1: stride 3 vs 5 — so sánh độ trễ và chất lượng
    ("mlp_T20_s5", "mlp", 20, 5, "all", "group"),
    ("gru_all_T20_s5", "gru", 20, 5, "all", "group"),
    # Minh họa rò rỉ — cả hai chạy trên UR Fall (cần nhãn window) để so sánh cùng dữ liệu
    ("gru_all_T20_urfallcv", "gru", 20, 3, "all", "group_urfall"),
    ("gru_all_T20_randomsplit", "gru", 20, 3, "all", "random_window"),
]

REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
DATA_SUFFIX = ""  # --data-suffix: đọc <dataset>_T<T>_s<stride><suffix>.npz, ghi ra reports/<suffix>/


def ds_path(name: str, T: int, stride: int) -> Path:
    return ROOT / "data" / "processed" / f"{name}_T{T}_s{stride}{DATA_SUFFIX}.npz"


def fit_predict(kind, ws, tr, va, fs, mcfg, min_valid, seed, idx_over=None):
    """Huấn luyện trên tr (clip ids) → (p cho TẤT CẢ window của ws, info, predict(WindowSet khác))."""
    t0 = time.time()
    info = {}
    if kind in ("gru", "tcn"):
        tri, vai = idx_over if idx_over else (None, None)
        r = train_temporal(ws, tr, va, kind, fs, mcfg[kind], mcfg["train"], min_valid, seed,
                           train_idx_override=tri, val_idx_override=vai)
        predict = (lambda w: predict_proba(r.model, r.scaler(w.X[..., r.feat_idx])))
        p = predict(ws)
        info = {"best_epoch": r.best_epoch, "n_params": r.n_params, "history": r.history}
        # độ trễ suy luận 1 window (CPU, batch=1)
        x1 = r.scaler(ws.X[:1][..., r.feat_idx])
        import torch
        with torch.no_grad():
            for _ in range(5):
                r.model(torch.from_numpy(x1))
            t1 = time.perf_counter()
            for _ in range(50):
                r.model(torch.from_numpy(x1))
        info["latency_ms"] = (time.perf_counter() - t1) / 50 * 1000
    else:
        idx, y = B.labeled_train_windows(ws, tr, min_valid)
        if kind == "rules":
            params = B.fit_rules(ws, idx, y)
            predict = (lambda w: B.predict_rules(w, params))
            p = predict(ws)
            info = {"rule_params": params.to_dict(), "n_params": 3}
        else:
            clf = B.fit_sklearn(kind, ws, idx, y, seed)
            predict = (lambda w: B.predict_sklearn(clf, w))
            S = B.stats_matrix(ws.X)
            p = B.predict_sklearn(clf, ws, S)
            t1 = time.perf_counter()
            for _ in range(20):
                clf.predict_proba(S[:1])
            info = {"latency_ms": (time.perf_counter() - t1) / 20 * 1000}
    info["train_time_s"] = time.time() - t0
    return p.astype(np.float32), info, predict


def write_clip_csv(path: Path, results) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "label", "scenario", "duration_s", "t_onset", "t_impact",
                    "n_alerts", "first_alert", "alert_times", "max_p", "n_windows", "n_unknown",
                    "threshold", "confirm_k", "outcome"])
        for r in results:
            if r.label == 1:
                lo = (r.t_onset or 0) - 1.0
                hi = (r.t_impact if r.t_impact is not None else r.duration_s) + 3.0
                hit = any(lo <= a <= hi for a in r.alert_times) if r.t_impact is not None \
                    else bool(r.alert_times)
                outcome = "TP" if hit else "FN"
            else:
                outcome = "FP" if r.alert_times else "TN"
            w.writerow([r.clip_id, r.label, r.scenario, round(r.duration_s, 2), r.t_onset,
                        r.t_impact, len(r.alert_times), r.alert_times[0] if r.alert_times else "",
                        " ".join(f"{a:.2f}" for a in r.alert_times), round(r.max_p, 4),
                        r.n_windows, r.n_unknown, r.threshold, r.confirm_k, outcome])


def external_eval(kind, ws, fs, mcfg, min_valid, seed, T, stride, grid, base,
                  name: str = "", save_details: bool = False) -> dict:
    """Train trên split cố định FallVision (train, early stop + chọn θ/k trên val, KHÔNG nhìn test/UR Fall)
    → đánh giá (a) tập test FallVision ghép bối cảnh, (b) toàn bộ UR Fall (external, không tinh chỉnh)."""
    sp = json.loads((ROOT / "data" / "splits" / "fallvision_split.json").read_text(encoding="utf-8"))["split"]
    s = np.array([sp[g] for g in ws.clip_groups])
    idx = np.arange(len(ws.clips))
    tr, va, te = idx[s == "train"], idx[s == "val"], idx[s == "test"]
    p, info, predict = fit_predict(kind, ws, tr, va, fs, mcfg, min_valid, seed)
    cfg, _ = search_engine(ws, p, va, grid["thetas"], grid["confirm_k"], min_valid, base)
    out = {"fixed_split_engine": asdict(cfg)}
    res_te = clip_results(ws, p, te, cfg, min_valid)
    out["fv_test"] = event_level(res_te).to_dict() | {"n_clips": len(te)}
    ext_p = ds_path("urfall", T, stride)
    if ext_p.exists():
        we = WindowSet.load(ext_p)
        pe = predict(we).astype(np.float32)
        res = clip_results(we, pe, np.arange(len(we.clips)), cfg, min_valid)
        e = event_level(res).to_dict()
        e["f1_ci95"] = bootstrap_ci(res, "f1")
        m = (we.valid >= min_valid) & (we.y >= 0)
        e["window"] = window_metrics(we.y[m], pe[m], cfg.threshold)
        out["external_urfall"] = e | {"n_clips": len(we.clips)}
        if save_details:
            write_clip_csv(METRICS / f"{name}_external_clips.csv", res)
            np.savez_compressed(METRICS / f"{name}_external_windows.npz", y=we.y[m], p=pe[m])
        print(f"   external UR Fall: P {e['precision']:.3f} R {e['recall']:.3f} F1 {e['f1']:.3f} "
              f"FP {e['fp']} trễ {e['delay_median_s']}", flush=True)
    return out


def run_one(spec, dcfg, mcfg, mode, seed, save_details: bool = True) -> dict | None:
    name, kind, T, stride, fs, split = spec
    min_valid = dcfg["preprocess"]["min_valid_ratio"]
    grid = mcfg["threshold_search"]
    base = EngineConfig.from_dict(load_yaml("alerts")["engine"])
    # Thí nghiệm rò rỉ cần nhãn window → luôn chạy trên UR Fall
    main_name = "fallvision" if (mode == "fallvision" and split == "group") else "urfall"
    p_main = ds_path(main_name, T, stride)
    if not p_main.exists():
        print(f"[{name}] thiếu {p_main.name} — chạy build_dataset.py --window {T} --stride {stride}")
        return None
    ws = WindowSet.load(p_main)
    usable = ws.valid >= min_valid
    labels = ws.clip_labels
    groups = ws.clip_groups
    all_clips = np.arange(len(ws.clips))

    folds = []  # (train_clips, val_clips, test_clips, idx_override)
    if split == "random_window":
        # MINH HỌA RÒ RỈ: chia ngẫu nhiên window, bỏ qua clip/người
        rng = np.random.default_rng(seed)
        lab = np.where((ws.y >= 0) & usable)[0]
        perm = rng.permutation(lab)
        k = 5
        parts = np.array_split(perm, k)
        for i in range(k):
            te, va = parts[i], parts[(i + 1) % k]
            tr = np.concatenate([parts[j] for j in range(k) if j not in (i, (i + 1) % k)])
            folds.append((all_clips, all_clips, None, (tr, va, te)))
    else:
        # GroupKFold theo nhóm (UR Fall: chuỗi; FallVision: archive), phân tầng theo nhãn nhóm
        k = dcfg["split"]["cv_folds"]
        ug = np.unique(groups)
        glab = np.array([labels[groups == g].max() for g in ug])
        gf = group_kfold(ug, glab, k, seed)
        for i in range(k):
            te_g, va_g = gf[i], gf[(i + 1) % k]
            te = all_clips[np.isin(groups, te_g)]
            va = all_clips[np.isin(groups, va_g)]
            tr = all_clips[~np.isin(groups, np.concatenate([te_g, va_g]))]
            folds.append((tr, va, te, None))

    test_results, win_y, win_p, fold_infos = [], [], [], []
    for fi, (tr, va, te, over) in enumerate(folds):
        if over is not None:
            p, info, _ = fit_predict(kind, ws, tr, va, fs, mcfg, min_valid, seed, (over[0], over[1]))
            vi = over[1]
            # ngưỡng window chọn theo F1 trên val
            ths = np.linspace(0.05, 0.95, 19)
            f1s = [window_metrics(ws.y[vi], p[vi], t)["f1"] for t in ths]
            th = float(ths[int(np.argmax(f1s))])
            win_y.append(ws.y[over[2]])
            win_p.append(p[over[2]])
            fold_infos.append({**info, "window_threshold": th})
            continue
        p, info, _ = fit_predict(kind, ws, tr, va, fs, mcfg, min_valid, seed + fi)
        cfg, table = search_engine(ws, p, va, grid["thetas"], grid["confirm_k"], min_valid, base)
        print(f"   fold {fi + 1}/{len(folds)}: θ={cfg.threshold} k={cfg.confirm_k} "
              f"({info['train_time_s']:.0f}s)", flush=True)
        test_results += clip_results(ws, p, te, cfg, min_valid)
        tm = ws.subset_clips(te) & usable & (ws.y >= 0)
        win_y.append(ws.y[tm])
        win_p.append(p[tm])
        fold_infos.append({**info, "engine": asdict(cfg), "val_grid": table,
                           "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te))})

    wy, wp = np.concatenate(win_y), np.concatenate(win_p)
    thr_w = float(np.mean([f.get("window_threshold", f.get("engine", {}).get("threshold", 0.5))
                           for f in fold_infos]))
    out = {"name": name, "kind": kind, "T": T, "stride": stride, "feature_set": fs, "split": split,
           "mode": mode, "dataset": main_name, "n_folds": len(folds),
           "window": window_metrics(wy, wp, thr_w) if (wy == 1).any() else
           {"note": "không có nhãn window dương (FallVision chỉ có nhãn clip) → xem clip_auprc"},
           "folds": fold_infos, "created": dt.datetime.now().isoformat(timespec="seconds")}
    if test_results:
        ev = event_level(test_results)
        out["event"] = ev.to_dict()
        out["event"]["f1_ci95"] = bootstrap_ci(test_results, "f1")
        out["event"]["recall_ci95"] = bootstrap_ci(test_results, "recall")
        cl = np.array([r.label for r in test_results])
        cp = np.array([r.max_p for r in test_results])
        if 0 < cl.sum() < len(cl):
            out["event"]["clip_auprc"] = float(average_precision_score(cl, cp))
        # Clip ngắn hơn cửa sổ T không có window nào → luôn FN/TN, không phản ánh mô hình.
        # Báo song song: toàn bộ clip (thận trọng) và clip đánh giá được (≥ 1 window).
        ev_ok = [r for r in test_results if r.n_windows > 0]
        out["event_evaluable"] = event_level(ev_ok).to_dict() | {
            "n_clips": len(ev_ok), "n_clips_without_window": len(test_results) - len(ev_ok)}

    if main_name == "fallvision" and test_results:
        out.update(external_eval(kind, ws, fs, mcfg, min_valid, seed, T, stride, grid, base,
                                 name, save_details))
    if test_results and save_details:
        write_clip_csv(METRICS / f"{name}_clips.csv", test_results)
    if save_details:
        np.savez_compressed(METRICS / f"{name}_windows.npz", y=wy, p=wp)
    return out


def _ext_cols(o: dict) -> dict:
    x, t = o.get("external_urfall", {}), o.get("fv_test", {})
    r = lambda v: "" if v is None or v == "" else round(v, 4)
    return {"ext_precision": r(x.get("precision")), "ext_recall": r(x.get("recall")), "ext_f1": r(x.get("f1")),
            "ext_tp_fn_fp_tn": "/".join(str(x[k]) for k in ("tp", "fn", "fp", "tn")) if x else "",
            "ext_delay_median_s": r(x.get("delay_median_s")),
            "fvtest_precision": r(t.get("precision")), "fvtest_recall": r(t.get("recall")),
            "fvtest_f1": r(t.get("f1"))}


def summarize_row(o: dict) -> dict:
    e = o.get("event", {})
    lat = [f.get("latency_ms") for f in o["folds"] if f.get("latency_ms") is not None]
    return {
        "name": o["name"], "kind": o["kind"], "T": o["T"], "feature_set": o["feature_set"],
        "split": o["split"], "mode": o["mode"], "folds": o["n_folds"],
        **{f"win_{k}": round(o["window"].get(k, float("nan")), 4)
           for k in ("precision", "recall", "f1", "auprc")},
        "ev_precision": round(e.get("precision", float("nan")), 4),
        "ev_recall": round(e.get("recall", float("nan")), 4),
        "ev_f1": round(e.get("f1", float("nan")), 4),
        "ev_f1_ci95": "" if not e else f"[{e['f1_ci95'][0]:.3f}, {e['f1_ci95'][1]:.3f}]",
        "tp": e.get("tp", ""), "fn": e.get("fn", ""), "fp": e.get("fp", ""), "tn": e.get("tn", ""),
        "fa_per_hour": "" if e.get("false_alarms_per_hour") is None else round(e["false_alarms_per_hour"], 2),
        "delay_median_s": "" if e.get("delay_median_s") is None else round(e["delay_median_s"], 3),
        "delay_p95_s": "" if e.get("delay_p95_s") is None else round(e["delay_p95_s"], 3),
        "clip_auprc": round(e.get("clip_auprc", float("nan")), 4),
        "evx_precision": round(o.get("event_evaluable", {}).get("precision", float("nan")), 4),
        "evx_recall": round(o.get("event_evaluable", {}).get("recall", float("nan")), 4),
        "evx_f1": round(o.get("event_evaluable", {}).get("f1", float("nan")), 4),
        "n_clips_no_window": o.get("event_evaluable", {}).get("n_clips_without_window", ""),
        "dataset": o.get("dataset", ""),
        **_ext_cols(o),
        "n_params": o["folds"][0].get("n_params", ""),
        "latency_ms": round(float(np.mean(lat)), 3) if lat else "",
        "created": o["created"],
    }


SEED_NUM_COLS = ["ev_precision", "ev_recall", "ev_f1", "evx_f1", "evx_recall", "win_f1", "win_auprc", "fp",
                 "clip_auprc", "ext_precision", "ext_recall", "ext_f1"]


def run_extra_seeds(only, seeds, dcfg, mcfg) -> None:
    """Chạy thêm seed cho các thí nghiệm đã có; ghi reports/experiments_seeds(_raw).csv.
    Hàng seed gốc lấy từ reports/experiments.csv (không chạy lại, không ghi đè)."""
    import pandas as pd
    mode = "fallvision" if any((ROOT / "data" / "processed").glob("fallvision_T*.npz")) else "cv"
    raw_p = REPORTS / "experiments_seeds_raw.csv"
    done = pd.read_csv(raw_p) if raw_p.exists() else pd.DataFrame()
    base = pd.read_csv(REPORTS / "experiments.csv")
    base["seed"] = dcfg["seed"]
    for spec in EXPERIMENTS:
        if only and spec[0] not in only:
            continue
        for seed in seeds:
            if len(done) and ((done["name"] == spec[0]) & (done["seed"] == seed)).any():
                print(f"[{spec[0]} s{seed}] đã có → bỏ qua")
                continue
            t0 = time.time()
            o = run_one(spec, dcfg, mcfg, mode, seed, save_details=False)
            if o is None:
                continue
            row = summarize_row(o) | {"seed": seed}
            print(f"[{spec[0]} s{seed}] {time.time() - t0:.0f}s  event P/R/F1 {row['ev_precision']}/"
                  f"{row['ev_recall']}/{row['ev_f1']}  FP {row['fp']}", flush=True)
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(raw_p, index=False, encoding="utf-8")  # lưu sau mỗi lượt (chạy lâu)
    names = list(dict.fromkeys(done["name"]))
    df = pd.concat([base[base["name"].isin(names)], done], ignore_index=True)
    df[SEED_NUM_COLS] = df[SEED_NUM_COLS].apply(pd.to_numeric, errors="coerce")
    g = df.groupby("name", sort=False)
    agg = g[SEED_NUM_COLS].agg(["mean", "std"]).round(4)
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.insert(0, "seeds", g["seed"].apply(lambda s: " ".join(str(int(x)) for x in sorted(s))))
    agg.insert(0, "n_seeds", g.size())
    agg.to_csv(REPORTS / "experiments_seeds.csv", encoding="utf-8")
    print(agg[["n_seeds", "ev_f1_mean", "ev_f1_std", "fp_mean", "ext_f1_mean"]].to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="nhiều seed → thêm hàng <tên>@s<seed> và reports/experiments_seeds.csv")
    ap.add_argument("--extra-seeds", action="store_true",
                    help="chỉ chạy thêm seed: KHÔNG ghi đè hàng chính/chi tiết; gộp với hàng seed gốc "
                         "đã có trong reports/experiments.csv khi tính mean/std")
    ap.add_argument("--data-suffix", default="",
                    help="vd _y26 (pose YOLO26): đọc dữ liệu có hậu tố, ghi kết quả riêng vào reports/y26/")
    a = ap.parse_args()
    if a.data_suffix:
        global DATA_SUFFIX, REPORTS, METRICS
        DATA_SUFFIX = a.data_suffix
        REPORTS = ROOT / "reports" / a.data_suffix.strip("_")
        METRICS = REPORTS / "metrics"
        METRICS.mkdir(parents=True, exist_ok=True)
    dcfg, mcfg = load_yaml("dataset"), load_yaml("model")
    seeds = a.seeds or [dcfg["seed"]]
    if a.extra_seeds:
        run_extra_seeds(a.only, seeds, dcfg, mcfg)
        return
    mode = "fallvision" if any((ROOT / "data" / "processed").glob("fallvision_T*.npz")) else "cv"
    print(f"Chế độ đánh giá: {mode}; seeds {seeds}")
    METRICS.mkdir(parents=True, exist_ok=True)
    rows, seed_rows = [], []
    for spec in EXPERIMENTS:
        if a.only and spec[0] not in a.only:
            continue
        for si, seed in enumerate(seeds):
            t0 = time.time()
            o = run_one(spec, dcfg, mcfg, mode, seed, save_details=(si == 0))
            if o is None:
                continue
            row = summarize_row(o)
            row["seed"] = seed
            seed_rows.append(row)
            print(f"[{spec[0]} s{seed}] {time.time() - t0:.0f}s  win F1 {row['win_f1']}  "
                  f"event P/R/F1 {row['ev_precision']}/{row['ev_recall']}/{row['ev_f1']}  FP {row['fp']}")
            if si == 0:  # seed đầu: lưu chi tiết + hàng chính
                (METRICS / f"{spec[0]}.json").write_text(json.dumps(o, indent=1, default=float),
                                                         encoding="utf-8")
                rows.append(row)
    if len(seeds) > 1 and seed_rows:
        import pandas as pd
        df = pd.DataFrame(seed_rows)
        num = ["ev_precision", "ev_recall", "ev_f1", "evx_f1", "evx_recall", "win_f1", "win_auprc", "fp",
               "clip_auprc", "ext_precision", "ext_recall", "ext_f1"]
        df[num] = df[num].apply(pd.to_numeric, errors="coerce")
        agg = df.groupby("name", sort=False)[num].agg(["mean", "std"]).round(4)
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        agg.insert(0, "n_seeds", df.groupby("name", sort=False).size())
        agg.to_csv(REPORTS / "experiments_seeds.csv", encoding="utf-8")
        df.to_csv(REPORTS / "experiments_seeds_raw.csv", index=False, encoding="utf-8")
        print(agg[["n_seeds", "ev_f1_mean", "ev_f1_std", "win_f1_mean"]].to_string())

    out = REPORTS / "experiments.csv"
    existing = []
    if out.exists():
        with open(out, encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if r["name"] not in {x["name"] for x in rows}]
    allrows = existing + rows
    if allrows:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else list(existing[0].keys()))
            w.writeheader()
            for r in allrows:
                w.writerow({k: r.get(k, "") for k in w.fieldnames})
        print(f"→ {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
