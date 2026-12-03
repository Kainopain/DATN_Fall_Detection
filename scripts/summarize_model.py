"""In tóm tắt model triển khai: cấu hình, metric từng tập, điểm vận hành, lịch sử train, benchmark.

    python scripts/summarize_model.py [models/gru/latest]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    d = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "models/gru/latest")
    c = json.loads((d / "config.json").read_text(encoding="utf-8"))
    print(f"model={c['model']} data={c['data']} params={c['n_params']} best_epoch={c['best_epoch']}")
    print(f"engine={c['engine']}  ({c.get('engine_selection')})")
    for k, v in c["metrics"].items():
        e = v["event"]
        fah = e.get("false_alarms_per_hour")
        print(f"  {k:16s} n={v['n_clips']:5d}  TP/FN/FP/TN={e['tp']}/{e['fn']}/{e['fp']}/{e['tn']}  "
              f"P={e['precision']:.3f} R={e['recall']:.3f} F1={e['f1']:.3f} "
              f"CI=[{e['f1_ci95'][0]:.3f},{e['f1_ci95'][1]:.3f}]  delay={e['delay_median_s']}  "
              f"FA/h={'—' if fah is None else round(fah, 1)} neg_h={e['neg_hours']:.3f}")
    for k, op in c.get("operating_points", {}).items():
        tests = {n: f"{v['tp']}/{v['fn']}/{v['fp']}/{v['tn']} R={v['recall']:.2f} P={v['precision']:.3f}"
                 for n, v in op.items() if n.startswith("test_")}
        print(f"  preset {k}: θ={op['threshold']} k={op['confirm_k']} {op.get('oof', '')} {tests}")
    with open(d / "history.csv", encoding="utf-8") as f:
        h = list(csv.DictReader(f))
    print("  val_metric theo epoch:", [round(float(r["val_metric"]), 3) for r in h])
    b = ROOT / "reports" / "metrics" / "benchmark.json"
    if b.exists():
        bj = json.loads(b.read_text(encoding="utf-8"))
        print("  benchmark:", bj["summary"], bj["classifier_torch_vs_onnx"])


if __name__ == "__main__":
    main()
