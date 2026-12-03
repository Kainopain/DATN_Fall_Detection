"""Chọn θ, k và bước xác nhận sau ngã (confirm_s) cho mô hình triển khai — KHÔNG train lại.
Quy tắc chốt trước: reports/metrics/confirm_gate_protocol.md

    python scripts/dump_predictions.py          # một lần: xác suất OOF + của mô hình triển khai
    python scripts/tune_operating_point.py      # chọn trên OOF dev, báo test sau khi chốt
    python scripts/tune_operating_point.py --apply   # ghi cấu hình đã chọn vào models/gru/latest/config.json

→ reports/metrics/confirm_gate_grid.csv, confirm_gate_result.json
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.alerts.event_engine import EngineConfig  # noqa: E402
from src.common.config import ROOT, load_yaml, resolve  # noqa: E402
from src.evaluation.event_eval import clip_results  # noqa: E402
from src.evaluation.metrics import event_level  # noqa: E402
from dump_predictions import load_mix  # noqa: E402

OUT = ROOT / "reports" / "metrics"
CONFIRM_S = [0.0, 1.0, 1.5]
KS = [1, 2, 3]
MIN_GAIN = 0.02


def summarize(ws, p, clips, cfg, min_valid, ur_mask) -> dict:
    res = clip_results(ws, p, clips, cfg, min_valid)
    is_ur = ur_mask[np.asarray(clips)]
    out = {}
    for name, sel in (("all", np.ones(len(res), bool)), ("fv", ~is_ur), ("ur", is_ur)):
        r = [x for x, s in zip(res, sel) if s]
        e = event_level(r).to_dict()
        ev = event_level([x for x in r if x.n_windows > 0]).to_dict()   # bỏ clip ngắn hơn window
        out[name] = {"tp": e["tp"], "fn": e["fn"], "fp": e["fp"], "recall": e["recall"],
                     "precision": e["precision"], "f1": e["f1"], "recall_evaluable": ev["recall"],
                     "fa_per_hour": e["false_alarms_per_hour"], "delay_median_s": e["delay_median_s"],
                     "delay_p95_s": e.get("delay_p95_s")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/gru/latest")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    mdir = resolve(a.model_dir)
    conf = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    pre = conf["preprocess"]
    tag = f"T{pre['window']}_s{pre['stride']}"
    z = np.load(mdir / f"predictions_{tag}.npz")
    if np.isnan(z["p_oof"]).all():
        raise SystemExit("Chưa có p_oof — chạy scripts/dump_predictions.py (không --skip-oof).")
    ws, sp, off = load_mix(tag)
    assert len(ws.y) == int(z["n_windows"])
    p_oof, p_dep = z["p_oof"], z["p_dep"]
    min_valid = pre["min_valid_ratio"]
    ur_mask = np.zeros(len(ws.clips), bool)
    ur_mask[off:] = True
    dev = np.concatenate([sp["train"], sp["val"]])
    eng0 = conf["engine"]
    b0 = EngineConfig.from_dict({**eng0, "confirm_s": 0.0})
    thetas = load_yaml("model")["threshold_search"]["thetas"]

    base = summarize(ws, p_oof, dev, b0, min_valid, ur_mask)
    print(f"B0 θ={b0.threshold} k={b0.confirm_k}: dev R={base['all']['recall']:.3f} "
          f"FP fv={base['fv']['fp']} ur={base['ur']['fp']} · R ur={base['ur']['recall']:.3f}", flush=True)

    rows, best_key, best = [], None, None
    info90_key, info90 = None, None
    for cs in CONFIRM_S:
        for k in KS:
            for th in thetas:
                cfg = replace(b0, threshold=th, confirm_k=k, confirm_s=cs,
                              reset_threshold=min(b0.reset_threshold, th))
                s = summarize(ws, p_oof, dev, cfg, min_valid, ur_mask)
                ok = (s["ur"]["fp"] <= base["ur"]["fp"] and s["fv"]["fp"] <= base["fv"]["fp"]
                      and s["ur"]["recall"] >= base["ur"]["recall"])
                row = {"threshold": th, "confirm_k": k, "confirm_s": cs, "valid": ok,
                       **{f"{d}_{m}": s[d][m] for d in ("all", "fv", "ur")
                          for m in ("recall", "fp", "precision", "f1", "recall_evaluable")}}
                rows.append(row)
                if ok:
                    key = (round(s["all"]["recall"], 6), -s["all"]["fp"], -cs, k, th)
                    if best_key is None or key > best_key:
                        best_key, best = key, (cfg, s)
                if s["all"]["recall"] >= 0.90:
                    key = (-s["all"]["fp"], -cs, k, th)
                    if info90_key is None or key > info90_key:
                        info90_key, info90 = key, (cfg, s)
            print(f"  confirm_s={cs} k={k} xong", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "confirm_gate_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    chosen_cfg, chosen_s = best
    gain = chosen_s["all"]["recall"] - base["all"]["recall"]
    adopt = gain >= MIN_GAIN and chosen_cfg != b0
    final = chosen_cfg if adopt else b0
    print(f"Ứng viên tốt nhất: θ={chosen_cfg.threshold} k={chosen_cfg.confirm_k} confirm_s={chosen_cfg.confirm_s} "
          f"· dev R {base['all']['recall']:.3f} → {chosen_s['all']['recall']:.3f} (+{gain:.3f}) "
          f"→ {'ĐỔI' if adopt else 'GIỮ B0'}")

    # --- chỉ sau khi đã chốt: báo test ---
    test, sub = sp["test"], {"test_fallvision": sp["test"][~ur_mask[sp["test"]]],
                             "test_urfall": sp["test"][ur_mask[sp["test"]]]}
    report = {}
    for name, cfg in (("B0", b0), ("chosen", chosen_cfg), *((("recall90_info", info90[0]),) if info90 else ())):
        report[name] = {"engine": asdict(cfg),
                        "dev_oof": summarize(ws, p_oof, dev, cfg, min_valid, ur_mask),
                        "test": summarize(ws, p_dep, test, cfg, min_valid, ur_mask)}
    res = {"created": dt.datetime.now().isoformat(timespec="seconds"), "model_dir": str(a.model_dir),
           "protocol": "reports/metrics/confirm_gate_protocol.md", "min_gain": MIN_GAIN,
           "dev_recall_gain": round(gain, 4), "adopt": adopt, "final_engine": asdict(final),
           "configs": report, "test_subsets": {k: int(len(v)) for k, v in sub.items()}}
    (OUT / "confirm_gate_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float),
                                                  encoding="utf-8")
    for name, r in report.items():
        e = r["engine"]
        for split in ("dev_oof", "test"):
            s = r[split]
            print(f"[{name} θ={e['threshold']} k={e['confirm_k']} cs={e['confirm_s']}] {split:7s} "
                  f"ALL R={s['all']['recall']:.3f} P={s['all']['precision']:.3f} F1={s['all']['f1']:.3f} FP={s['all']['fp']} | "
                  f"FV R={s['fv']['recall']:.3f} (eval {s['fv']['recall_evaluable']:.3f}) FP={s['fv']['fp']} | "
                  f"UR TP/FN/FP={s['ur']['tp']}/{s['ur']['fn']}/{s['ur']['fp']} delay={s['ur']['delay_median_s']}")

    if a.apply and adopt:
        bak = mdir / "config.before_confirm_gate.json"
        if not bak.exists():
            shutil.copy2(mdir / "config.json", bak)
        conf["engine"] = asdict(final)
        conf["engine_selection"] += " + bước xác nhận/điểm vận hành chọn bằng scripts/tune_operating_point.py"
        (mdir / "config.json").write_text(json.dumps(conf, indent=1, default=float), encoding="utf-8")
        print(f"Đã ghi engine mới vào {mdir.relative_to(ROOT)}/config.json (bản cũ: {bak.name})")


if __name__ == "__main__":
    main()
