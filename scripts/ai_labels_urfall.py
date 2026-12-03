"""Nhãn THAM KHẢO do AI (Claude) gán bằng mắt trên contact sheet + nhãn gốc của tác giả UR Fall,
rồi so sánh hai bộ bằng đúng quy trình mục 8.2 (scripts/label_agreement.py).

    python scripts/ai_labels_urfall.py

CẢNH BÁO — KHÔNG phải nhãn của người gán:
  * reviewer `_claude_ai`: Claude xem bảng ảnh reports/labeling_sheets/*.jpg (bước 3–6 frame, 30 FPS)
    và ghi mốc onset/impact/end. Đây là nhãn AI, chưa được người kiểm tra.
  * Claude KHÔNG hoàn toàn "mù" với nhãn tác giả (đã đọc CSV UR Fall khi xây pipeline), nên độ thống
    nhất ở đây chỉ là kiểm tra chéo tham khảo, không thay được hai người gán độc lập (mục 8.2).
  * reviewer `_tac_gia_urfall`: từ urfall-cam0-falls.csv (onset = frame đầu nhãn 0 "đang ngã",
    impact = frame đầu nhãn 1 "nằm"); tác giả không có mốc end → `unknown`.
  * Thư mục bắt đầu bằng "_" nên list_reviewers() bỏ qua; kết quả ghi vào data/labels/_ai_reference/
    nên KHÔNG ghi đè/không đi vào consensus_*.csv dùng để huấn luyện.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT  # noqa: E402
from src.dataset import urfall  # noqa: E402
from src.labels.schema import UNKNOWN, ClipLabel, Event, LABEL_DIR, ReviewerLabels  # noqa: E402

FPS = 30.0
# clip: (n_frames video, nhãn, onset, impact, end, ghi chú) — frame 1-based
AI = {
    "fall-05": (151, "FALL", 88, 101, 133, ""),
    "fall-17": (95, "FALL", 63, 77, UNKNOWN, "người trượt ra mép dưới khung, chỉ còn thấy chân"),
    "fall-24": (60, "FALL", 19, 31, 47, ""),
    "fall-26": (61, "FALL", 24, 33, 47, ""),
    "fall-28": (66, "FALL", 37, 45, 58, ""),
    "adl-02": (180, "NON_FALL", None, None, None, "ngồi xổm, chống tay xuống sàn có kiểm soát"),
    "adl-03": (180, "NON_FALL", None, None, None, "ngồi xổm/cúi người"),
    "adl-09": (150, "NON_FALL", None, None, None, "ngồi xuống giường"),
    "adl-14": (235, "NON_FALL", None, None, None, "thiếu sáng; ngồi xổm rồi đứng dậy"),
    "adl-34": (191, "NON_FALL", None, None, None, "chủ động quỳ/bò xuống sàn (dễ nhầm với ngã)"),
    "adl-39": (270, "NON_FALL", None, None, None, "chủ động quỳ rồi nằm sấp ở mép khung (dễ nhầm)"),
}


def main() -> None:
    ai = ReviewerLabels("_claude_ai")
    for cid, (n, lab, on, im, en, note) in AI.items():
        evs = [Event(cid, on, im, en, notes=note)] if lab == "FALL" else []
        ai.set_clip(ClipLabel(cid, lab, FPS, n, "urfall"), evs)
    ai.save()

    auth = ReviewerLabels("_tac_gia_urfall")
    src = urfall.load_labels()
    for cid, (n, *_r) in AI.items():
        L = src.get(cid)
        if L is None:
            print(f"[bỏ qua] {cid}: không có trong CSV tác giả")
            continue
        if L.label == 1:
            auth.set_clip(ClipLabel(cid, "FALL", FPS, max(n, L.impact_frame or 0), "urfall"),
                          [Event(cid, L.onset_frame, L.impact_frame, UNKNOWN,
                                 notes="CSV tác giả: không có mốc end")])
        else:
            auth.set_clip(ClipLabel(cid, "NON_FALL", FPS, n, "urfall"), [])
    auth.save()

    out = LABEL_DIR / "_ai_reference"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "label_agreement.py"),
                    "--reviewers", "_claude_ai", "_tac_gia_urfall", "--marks", "onset", "impact",
                    "--tol", "5", "--out-dir", str(out)], check=True)
    print(f"→ {out.relative_to(ROOT)}  (nhãn AI tham khảo — KHÔNG dùng làm nhãn đồng thuận)")


if __name__ == "__main__":
    main()
