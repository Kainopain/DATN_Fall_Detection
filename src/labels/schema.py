"""Định dạng nhãn theo mục 8 của tài liệu định hướng.

8.1 Bộ nhãn hai mức
  * Mức clip: FALL (có ≥1 sự kiện ngã đã xác minh) / NON_FALL / UNCERTAIN
    (nguồn/nhãn không rõ — loại khỏi train trước khi rà soát).
  * Mức thời gian: PRE_FALL, FALLING, IMPACT (LANDED), POST_FALL, NORMAL.
    Không tự động dùng POST_FALL làm bằng chứng đã xảy ra ngã.

8.2 Quy tắc gán nhãn thời gian
  * onset  = frame đầu tiên thấy chuyển động mất cân bằng dẫn tới ngã
  * impact = frame đầu tiên chạm nền / vật đỡ rõ ràng
  * end    = frame kết thúc chuyển động rơi (người đã nằm/ngồi yên trên nền)
  * Bị khuất camera → ghi `unknown`, không đoán.
  * Lưu CSV: event_id, clip_id, onset_frame, impact_frame, end_frame, reviewer, notes
  * Frame đánh số từ 1 (frame đầu tiên của clip = 1). Đổi sang giây: (frame − 1) / FPS gốc.

Bố cục thư mục:
  data/labels/<reviewer>/events.csv   — sự kiện (đúng cột 8.2)
  data/labels/<reviewer>/clips.csv    — nhãn mức clip + FPS gốc + số frame
  data/labels/resolved_events.csv     — kết quả xem lại chung các ca lệch (reviewer = "joint")
  data/labels/resolved_clips.csv      — nhãn clip đã thống nhất sau xem lại
  data/labels/consensus_*.csv         — nhãn cuối cùng (sinh bởi scripts/label_agreement.py)
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from src.common.config import ROOT

LABEL_DIR = ROOT / "data" / "labels"
EVENT_COLUMNS = ["event_id", "clip_id", "onset_frame", "impact_frame", "end_frame", "reviewer", "notes"]
CLIP_COLUMNS = ["clip_id", "clip_label", "fps", "n_frames", "source", "reviewer", "notes"]
CLIP_LABELS = ("FALL", "NON_FALL", "UNCERTAIN")
PHASES = ("NORMAL", "PRE_FALL", "FALLING", "IMPACT", "POST_FALL")
UNKNOWN = "unknown"

Frame = Union[int, str, None]  # số frame (1-based), "unknown", hoặc None (chưa đánh)


def parse_frame(v) -> Frame:
    if v is None:
        return None
    s = str(v).strip()
    if s == "":
        return None
    if s.lower() == UNKNOWN:
        return UNKNOWN
    return int(float(s))


def fmt_frame(v: Frame) -> str:
    return "" if v is None else str(v)


@dataclass
class Event:
    clip_id: str
    onset: Frame = None
    impact: Frame = None
    end: Frame = None
    reviewer: str = ""
    notes: str = ""
    event_id: str = ""

    def errors(self, n_frames: Optional[int] = None) -> list[str]:
        """Kiểm tra hợp lệ: đủ 3 mốc (số hoặc unknown), thứ tự onset ≤ impact ≤ end, trong phạm vi clip."""
        err = []
        for name in ("onset", "impact", "end"):
            v = getattr(self, name)
            if v is None:
                err.append(f"thiếu {name} (đánh số frame hoặc unknown)")
            elif isinstance(v, int) and (v < 1 or (n_frames and v > n_frames)):
                err.append(f"{name}={v} ngoài phạm vi 1..{n_frames}")
        nums = [v for v in (self.onset, self.impact, self.end) if isinstance(v, int)]
        if nums != sorted(nums):
            err.append(f"thứ tự phải là onset ≤ impact ≤ end (đang {self.onset}, {self.impact}, {self.end})")
        return err

    def to_row(self) -> dict:
        return {"event_id": self.event_id, "clip_id": self.clip_id, "onset_frame": fmt_frame(self.onset),
                "impact_frame": fmt_frame(self.impact), "end_frame": fmt_frame(self.end),
                "reviewer": self.reviewer, "notes": self.notes}

    @classmethod
    def from_row(cls, r: dict) -> "Event":
        return cls(r["clip_id"], parse_frame(r.get("onset_frame")), parse_frame(r.get("impact_frame")),
                   parse_frame(r.get("end_frame")), r.get("reviewer", ""), r.get("notes", ""), r.get("event_id", ""))


@dataclass
class ClipLabel:
    clip_id: str
    clip_label: str
    fps: float
    n_frames: int
    source: str = ""
    reviewer: str = ""
    notes: str = ""

    def to_row(self) -> dict:
        return {k: getattr(self, k) for k in CLIP_COLUMNS}

    @classmethod
    def from_row(cls, r: dict) -> "ClipLabel":
        return cls(r["clip_id"], r["clip_label"], float(r["fps"]), int(float(r["n_frames"])),
                   r.get("source", ""), r.get("reviewer", ""), r.get("notes", ""))


@dataclass
class ReviewerLabels:
    reviewer: str
    clips: dict[str, ClipLabel] = field(default_factory=dict)
    events: dict[str, list[Event]] = field(default_factory=dict)

    @property
    def folder(self) -> Path:
        return LABEL_DIR / self.reviewer

    def set_clip(self, clip: ClipLabel, events: list[Event]) -> None:
        if clip.clip_label not in CLIP_LABELS:
            raise ValueError(f"Nhãn clip không hợp lệ: {clip.clip_label}")
        if clip.clip_label == "FALL" and not events:
            raise ValueError("Clip FALL phải có ít nhất 1 sự kiện")
        if clip.clip_label == "NON_FALL" and events:
            raise ValueError("Clip NON_FALL không được có sự kiện ngã")
        for e in events:
            errs = e.errors(clip.n_frames)
            if errs:
                raise ValueError(f"{clip.clip_id}: " + "; ".join(errs))
        clip.reviewer = self.reviewer
        self.clips[clip.clip_id] = clip
        ordered = sorted(events, key=lambda e: e.onset if isinstance(e.onset, int) else
                         (e.impact if isinstance(e.impact, int) else 10 ** 9))
        for k, e in enumerate(ordered, 1):
            e.reviewer, e.event_id = self.reviewer, f"{clip.clip_id}_e{k}"
        self.events[clip.clip_id] = ordered

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        _write_csv(self.folder / "clips.csv", CLIP_COLUMNS, [c.to_row() for c in self.clips.values()])
        _write_csv(self.folder / "events.csv", EVENT_COLUMNS,
                   [e.to_row() for cid in self.clips for e in self.events.get(cid, [])])

    @classmethod
    def load(cls, reviewer: str, folder: Optional[Path] = None) -> "ReviewerLabels":
        d = folder or (LABEL_DIR / reviewer)
        return cls.load_files(reviewer, d / "clips.csv", d / "events.csv")

    @classmethod
    def load_files(cls, reviewer: str, clips_csv: Path, events_csv: Path) -> "ReviewerLabels":
        rl = cls(reviewer)
        for r in _read_csv(clips_csv):
            rl.clips[r["clip_id"]] = ClipLabel.from_row(r)
        for r in _read_csv(events_csv):
            rl.events.setdefault(r["clip_id"], []).append(Event.from_row(r))
        return rl


def _write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    """Ghi an toàn: ghi file tạm rồi thay thế (không mất nhãn nếu bị ngắt giữa chừng)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    os.replace(tmp, path)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:  # chấp nhận BOM (file sửa bằng Excel/PowerShell)
        return list(csv.DictReader(f))


def list_reviewers() -> list[str]:
    """Người gán độc lập (bỏ qua _template và joint — joint là kết quả xem lại chung)."""
    if not LABEL_DIR.exists():
        return []
    return sorted(p.name for p in LABEL_DIR.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and p.name != "joint"
                  and (p / "events.csv").exists())


def load_consensus() -> dict[str, tuple[ClipLabel, list[Event]]]:
    """Nhãn đồng thuận (data/labels/consensus_*.csv) → {clip_id: (ClipLabel, [Event])}."""
    rl = ReviewerLabels.load_files("consensus", LABEL_DIR / "consensus_clips.csv",
                                   LABEL_DIR / "consensus_events.csv")
    return {cid: (c, rl.events.get(cid, [])) for cid, c in rl.clips.items()}


def match_clip(consensus: dict, clip_id: str):
    """Khớp clip_id của pipeline với clip_id lúc gán nhãn: trùng khớp, hoặc clip_id pipeline
    kết thúc bằng '_<tên video>' (FallVision: id manifest dạng fv_<archive>_..._<tên file>)."""
    if clip_id in consensus:
        return consensus[clip_id]
    hits = [v for k, v in consensus.items() if clip_id.endswith("_" + k)]
    return hits[0] if len(hits) == 1 else None


def frame_to_seconds(frame: Frame, fps: float) -> Optional[float]:
    return (frame - 1) / fps if isinstance(frame, int) else None


def frame_phases(n_frames: int, events: list[Event], clip_label: str) -> list[str]:
    """Nhãn mức thời gian cho từng frame (1..n_frames) theo mục 8.1.

    NON_FALL → NORMAL. FALL: trước onset = PRE_FALL; [onset, impact) = FALLING;
    [impact, end] = IMPACT (tiếp đất / kết thúc rơi); sau end = POST_FALL.
    Mốc `unknown` → frame liên quan ghi UNKNOWN (không suy đoán). UNCERTAIN → UNKNOWN."""
    if clip_label == "UNCERTAIN":
        return ["UNKNOWN"] * n_frames
    out = ["NORMAL"] * n_frames
    if clip_label != "FALL":
        return out
    for e in events:
        on, im, en = e.onset, e.impact, e.end
        if not all(isinstance(v, int) for v in (on, im, en)):
            # có mốc unknown: chỉ ghi được phần chắc chắn
            known = [v for v in (on, im, en) if isinstance(v, int)]
            lo = min(known) if known else 1
            hi = max(known) if known else n_frames
            for f in range(lo, hi + 1):
                out[f - 1] = "UNKNOWN"
            if isinstance(on, int):
                for f in range(1, on):
                    out[f - 1] = "PRE_FALL"
            continue
        for f in range(1, n_frames + 1):
            if f < on:
                if out[f - 1] == "NORMAL":
                    out[f - 1] = "PRE_FALL"
            elif f < im:
                out[f - 1] = "FALLING"
            elif f <= en:
                out[f - 1] = "IMPACT"
            else:
                out[f - 1] = "POST_FALL"
    return out
