"""Khảo sát định dạng thật của CSV keypoint FallVision (long format) trên TOÀN BỘ tệp.

    python scripts/audit_fallvision_csv.py   → reports/metrics/fallvision_csv_audit.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import ROOT  # noqa: E402
from src.dataset.fallvision import list_csvs, parse_archive  # noqa: E402


def main() -> None:
    files = list_csvs()
    names, cols = Counter(), Counter()
    rows_per_frame, gaps, n_frames, spans, first_frames = Counter(), [], [], [], []
    xmax, ymax, bad, dup_frames = [], [], [], 0
    conf_stats = []
    for i, f in enumerate(files):
        try:
            df = pd.read_csv(f)
        except Exception as e:  # noqa: BLE001
            bad.append((str(f), str(e)))
            continue
        cols[tuple(df.columns)] += 1
        if len(df) == 0:
            bad.append((str(f), "rỗng"))
            continue
        names.update(df["Keypoint"].unique().tolist())
        per = df.groupby("Frame").size()
        rows_per_frame.update(per.value_counts().to_dict())
        if (per > 17).any():
            dup_frames += 1
        fr = np.sort(df["Frame"].unique())
        n_frames.append(len(fr))
        spans.append(int(fr[-1] - fr[0] + 1))
        first_frames.append(int(fr[0]))
        gaps.append(int((fr[-1] - fr[0] + 1) - len(fr)))
        xmax.append(float(df["X"].max()))
        ymax.append(float(df["Y"].max()))
        conf_stats.append(float(df["Confidence"].mean()))
        if i % 1000 == 0:
            print(f"{i}/{len(files)}")
    q = lambda a: {p: float(np.percentile(a, p)) for p in (0, 5, 50, 95, 100)}
    labels = Counter(parse_archive(f)["label"] for f in files)
    out = {
        "files": len(files), "unreadable_or_empty": bad[:20], "n_bad": len(bad),
        "label_counts": {str(k): v for k, v in labels.items()},
        "column_sets": {" | ".join(k): v for k, v in cols.items()},
        "keypoint_names": dict(names.most_common()),
        "rows_per_frame_hist": {str(k): v for k, v in sorted(rows_per_frame.items())},
        "files_with_more_than_17_rows_in_a_frame": dup_frames,
        "frames_present": q(n_frames), "frame_span": q(spans), "first_frame": q(first_frames),
        "missing_frames_inside_span": q(gaps),
        "x_max": q(xmax), "y_max": q(ymax), "mean_conf": q(conf_stats),
    }
    p = ROOT / "reports" / "metrics" / "fallvision_csv_audit.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
