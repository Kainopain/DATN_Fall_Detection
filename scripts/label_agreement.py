"""So sánh nhãn của hai người gán, lập danh sách cần xem lại chung, xuất nhãn đồng thuận (mục 8.2).

    python scripts/label_agreement.py                       # tự lấy 2 người trong data/labels/
    python scripts/label_agreement.py --reviewers an binh --tol 5

Quy trình:
  1. Hai người gán độc lập bằng scripts/label_tool.py.
  2. Chạy script này → data/labels/to_review.csv liệt kê các mốc lệch > tol frame,
     nhãn clip khác nhau, số sự kiện khác nhau.
  3. Hai người cùng xem lại các ca đó, ghi kết quả thống nhất vào
     data/labels/resolved_events.csv và resolved_clips.csv (cùng định dạng, reviewer = joint).
     Có thể dùng: python scripts/label_tool.py --reviewer joint --clips <các clip cần xem>
     rồi chép data/labels/joint/events.csv → resolved_events.csv, clips.csv → resolved_clips.csv
     (script tự làm việc này nếu thư mục data/labels/joint/ tồn tại).
  4. Chạy lại script → khi to_review không còn ca chưa xử lý, nhãn đồng thuận đầy đủ.

Đầu ra (data/labels/):
  to_review.csv            các ca cần xem lại chung
  agreement_report.json/.md tỷ lệ thống nhất (báo cáo trong đồ án)
  consensus_clips.csv      nhãn mức clip đã thống nhất (+ FPS gốc, số frame)
  consensus_events.csv     sự kiện đã thống nhất: các cột mục 8.2 + fps, onset_s, impact_s, end_s
  consensus_frames.csv     nhãn mức thời gian từng frame (PRE_FALL/FALLING/IMPACT/POST_FALL/NORMAL)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labels.agreement import MARKS, compare, consensus_rows  # noqa: E402
from src.labels.schema import (CLIP_COLUMNS, EVENT_COLUMNS, LABEL_DIR, ReviewerLabels,  # noqa: E402
                               _write_csv, list_reviewers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewers", nargs=2)
    ap.add_argument("--tol", type=int, default=5, help="ngưỡng lệch (frame) cần xem lại chung — mục 8.2")
    ap.add_argument("--marks", nargs="+", default=list(MARKS), choices=list(MARKS),
                    help="mốc dùng để xét thống nhất (vd. --marks onset impact khi một bên không có mốc end)")
    ap.add_argument("--out-dir", help="thư mục đầu ra khác data/labels/ — dùng cho so sánh tham khảo "
                                      "(vd. nhãn AI vs nhãn tác giả) để KHÔNG ghi đè nhãn đồng thuận thật")
    a = ap.parse_args()
    out_dir = Path(a.out_dir) if a.out_dir else LABEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    revs = a.reviewers or [r for r in list_reviewers() if r != "joint"]
    if len(revs) < 2:
        sys.exit(f"Cần nhãn của 2 người trong {LABEL_DIR} (hiện có: {revs}). "
                 f"Gán bằng: python scripts/label_tool.py --reviewer <tên>")
    if len(revs) > 2:
        sys.exit(f"Có hơn 2 người {revs} — chỉ định bằng --reviewers A B")
    ra, rb = ReviewerLabels.load(revs[0]), ReviewerLabels.load(revs[1])

    # Kết quả xem lại chung
    joint = LABEL_DIR / "joint"
    if out_dir == LABEL_DIR and joint.exists() and (joint / "clips.csv").exists():
        jl = ReviewerLabels.load("joint")
        _write_csv(LABEL_DIR / "resolved_clips.csv", CLIP_COLUMNS, [c.to_row() for c in jl.clips.values()])
        _write_csv(LABEL_DIR / "resolved_events.csv", EVENT_COLUMNS,
                   [e.to_row() for v in jl.events.values() for e in v])
    for name, cols in (("resolved_clips.csv", CLIP_COLUMNS), ("resolved_events.csv", EVENT_COLUMNS)):
        if not (out_dir / name).exists():
            _write_csv(out_dir / name, cols, [])
    resolved = ReviewerLabels.load_files("joint", out_dir / "resolved_clips.csv",
                                         out_dir / "resolved_events.csv")

    res = compare(ra, rb, a.tol, resolved.clips, resolved.events, tuple(a.marks))
    s = res.summary()
    s["only_" + ra.reviewer] = sorted(set(ra.clips) - set(rb.clips))
    s["only_" + rb.reviewer] = sorted(set(rb.clips) - set(ra.clips))
    s["clip_label_disagreements"] = res.clip_disagreements
    s["event_count_mismatch"] = res.event_count_mismatch

    # Danh sách cần xem lại: bỏ các clip đã có kết quả xem lại chung
    done = set(resolved.clips) | set(resolved.events)
    review = [r | {"da_xem_lai": "x" if r["clip_id"] in done else ""} for r in res.to_review]
    cols = ["clip_id", "event", "mark", ra.reviewer, rb.reviewer, "diff_frames", "da_xem_lai"]
    with open(out_dir / "to_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(review)

    clips, events, frames = consensus_rows(res)
    _write_csv(out_dir / "consensus_clips.csv", CLIP_COLUMNS, clips)
    _write_csv(out_dir / "consensus_events.csv", EVENT_COLUMNS + ["fps", "onset_s", "impact_s", "end_s"], events)
    _write_csv(out_dir / "consensus_frames.csv", ["clip_id", "frame", "t_s", "phase"], frames)
    (out_dir / "agreement_report.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")

    pct = lambda v: "—" if v is None else f"{v:.1%}"
    md = [f"# Báo cáo thống nhất nhãn ({ra.reviewer} vs {rb.reviewer})", "",
          f"* Ngưỡng lệch cần xem lại: {a.tol} frame",
          f"* Clip cả hai cùng gán: {s['clips_labeled_by_both']}",
          f"* Thống nhất nhãn clip (FALL/NON_FALL/UNCERTAIN): {pct(s['clip_label_agreement'])}",
          f"* Sự kiện so sánh: {s['events_compared']} — thống nhất mọi mốc {'/'.join(a.marks)} (≤ {a.tol} frame): "
          f"{pct(s['event_agreement_rate'])}", "",
          "| Mốc | n | Lệch TB (frame) | Trung vị | Lớn nhất | Tỷ lệ ≤ ngưỡng |", "|---|---|---|---|---|---|"]
    for m, st in s["abs_diff_frames"].items():
        if st:
            md.append(f"| {m} | {st['n']} | {st['mean']:.2f} | {st['median']:.1f} | {st['max']} | "
                      f"{pct(st[f'pct_le_{a.tol}'])} |")
    md += ["", f"* Ca cần xem lại chung: {len(review)} (đã xử lý: {sum(1 for r in review if r['da_xem_lai'])})",
           f"* Clip đã có nhãn đồng thuận: {s['n_consensus_clips']} — còn chờ xem lại: {s['n_clips_pending']}"]
    (out_dir / "agreement_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
