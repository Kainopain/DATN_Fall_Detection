"""Thêm điểm vận hành "ưu tiên phát hiện" cho model triển khai, chọn CHỈ từ bảng OOF (không nhìn test).

Tiêu chí (chốt trước khi đánh giá): recall OOF cao nhất trong các cấu hình có precision OOF ≥ 0,6;
hòa → precision cao hơn → θ cao hơn. Cấu hình mặc định (F1 OOF cao nhất) giữ nguyên trong "engine".

    python scripts/operating_points.py [--model-dir models/gru/latest] [--min-precision 0.6]
Ghi vào config.json: "operating_points" = {"can_bang": ..., "uu_tien_phat_hien": ...} kèm metric test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alerts.event_engine import EngineConfig  # noqa: E402
from src.common.config import ROOT, resolve  # noqa: E402
from src.dataset.windows import WindowSet  # noqa: E402
from src.evaluation.event_eval import clip_results  # noqa: E402
from src.evaluation.metrics import event_level  # noqa: E402
from src.training.common import FallClassifier, predict_proba  # noqa: E402


def test_sets(cfg: dict) -> dict[str, tuple[WindowSet, np.ndarray]]:
    pre = cfg["preprocess"]
    tag = f"T{pre['window']}_s{pre['stride']}{cfg.get('data_suffix', '')}"
    out = {}
    for name in ("fallvision", "urfall"):
        p = ROOT / "data" / "processed" / f"{name}_{tag}.npz"
        sp_p = ROOT / "data" / "splits" / f"{name}_split.json"
        if not p.exists() or not sp_p.exists():
            continue
        if cfg["data"] == "fallvision" and name == "urfall":
            continue  # external: xem config metrics["external_urfall"]
        ws = WindowSet.load(p)
        sp = json.loads(sp_p.read_text(encoding="utf-8"))["split"]
        out[name] = (ws, np.array([i for i, c in enumerate(ws.clips) if sp.get(c["group"]) == "test"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/gru/latest")
    ap.add_argument("--min-precision", type=float, default=0.6)
    a = ap.parse_args()
    d = resolve(a.model_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    grid = cfg.get("oof_grid") or cfg.get("val_grid")
    ok = [r for r in grid if r["precision"] >= a.min_precision]
    hr = max(ok, key=lambda r: (r["recall"], r["precision"], r["threshold"]))
    base = cfg["engine"]
    points = {
        "can_bang": {**base, "mo_ta": "F1 OOF cao nhất (mặc định)"},
        "uu_tien_phat_hien": {**base, "threshold": hr["threshold"], "confirm_k": hr["confirm_k"],
                              "reset_threshold": min(base["reset_threshold"], hr["threshold"]),
                              "mo_ta": f"recall OOF cao nhất với precision OOF ≥ {a.min_precision}",
                              "oof": {k: hr[k] for k in ("precision", "recall", "f1", "fp")}},
    }
    clf = FallClassifier(d)
    min_valid = float(cfg["preprocess"].get("min_valid_ratio", 0.6))
    for name, (ws, te) in test_sets(cfg).items():
        p = predict_proba(clf.model, clf.scaler(ws.X[..., clf.feat_idx]))
        for key, op in points.items():
            e = event_level(clip_results(ws, p, te, EngineConfig.from_dict(op), min_valid)).to_dict()
            op[f"test_{name}"] = {k: e[k] for k in ("tp", "fn", "fp", "tn", "precision", "recall", "f1")}
    cfg["operating_points"] = points
    (d / "config.json").write_text(json.dumps(cfg, indent=1, default=float), encoding="utf-8")
    for k, op in points.items():
        print(k, f"θ={op['threshold']} k={op['confirm_k']}",
              {n: (v["tp"], v["fn"], v["fp"], v["tn"], round(v["recall"], 3), round(v["precision"], 3))
               for n, v in op.items() if n.startswith("test_")})


if __name__ == "__main__":
    main()
