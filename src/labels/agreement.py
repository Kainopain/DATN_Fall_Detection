"""So sánh nhãn của hai người (mục 8.2): lệch > tol frame → cùng xem lại; báo tỷ lệ thống nhất.

Ghép sự kiện theo (clip_id, thứ tự sự kiện trong clip). Mốc được coi là THỐNG NHẤT khi
cả hai là số và |chênh| ≤ tol, hoặc cả hai là `unknown`. Sự kiện thống nhất khi cả 3 mốc thống nhất.
Nhãn đồng thuận cho mốc thống nhất = trung bình hai người (làm tròn); ca lệch lấy từ
data/labels/resolved_events.csv sau khi hai người xem lại chung.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.labels.schema import (UNKNOWN, ClipLabel, Event, Frame, ReviewerLabels, frame_phases,
                               frame_to_seconds)

MARKS = ("onset", "impact", "end")


def mark_agrees(a: Frame, b: Frame, tol: int) -> bool:
    if a == UNKNOWN and b == UNKNOWN:
        return True
    if isinstance(a, int) and isinstance(b, int):
        return abs(a - b) <= tol
    return False


def merge_mark(a: Frame, b: Frame) -> Frame:
    if isinstance(a, int) and isinstance(b, int):
        return int(round((a + b) / 2))
    return UNKNOWN


@dataclass
class AgreementResult:
    reviewers: tuple[str, str]
    tol: int
    clips_both: int = 0
    clip_label_agree: int = 0
    clip_disagreements: list[dict] = field(default_factory=list)
    events_compared: int = 0
    events_agree: int = 0
    event_count_mismatch: list[dict] = field(default_factory=list)
    to_review: list[dict] = field(default_factory=list)
    abs_diff: dict[str, list[int]] = field(default_factory=lambda: {m: [] for m in MARKS})
    consensus_clips: dict[str, ClipLabel] = field(default_factory=dict)
    consensus_events: dict[str, list[Event]] = field(default_factory=dict)
    pending: set = field(default_factory=set)  # clip còn chờ xem lại chung

    def summary(self) -> dict:
        def stats(v):
            if not v:
                return None
            a = np.array(v)
            return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
                    "max": int(a.max()), f"pct_le_{self.tol}": float((a <= self.tol).mean())}
        return {
            "reviewers": list(self.reviewers), "tolerance_frames": self.tol,
            "clips_labeled_by_both": self.clips_both,
            "clip_label_agreement": (self.clip_label_agree / self.clips_both) if self.clips_both else None,
            "events_compared": self.events_compared,
            "event_agreement_rate": (self.events_agree / self.events_compared) if self.events_compared else None,
            "abs_diff_frames": {m: stats(v) for m, v in self.abs_diff.items()},
            "n_to_review": len(self.to_review),
            "n_clips_pending": len(self.pending),
            "n_consensus_clips": len(self.consensus_clips),
        }


def compare(a: ReviewerLabels, b: ReviewerLabels, tol: int = 5,
            resolved_clips: Optional[dict[str, ClipLabel]] = None,
            resolved_events: Optional[dict[str, list[Event]]] = None,
            marks: tuple[str, ...] = MARKS) -> AgreementResult:
    """`marks`: các mốc dùng để xét thống nhất (vd. chỉ onset+impact khi một bên không có mốc end)."""
    resolved_clips = resolved_clips or {}
    resolved_events = resolved_events or {}
    res = AgreementResult((a.reviewer, b.reviewer), tol)
    for cid in sorted(set(a.clips) & set(b.clips)):
        ca, cb = a.clips[cid], b.clips[cid]
        res.clips_both += 1
        if ca.clip_label == cb.clip_label:
            res.clip_label_agree += 1
            label = ca.clip_label
        else:
            res.clip_disagreements.append({"clip_id": cid, a.reviewer: ca.clip_label, b.reviewer: cb.clip_label})
            res.to_review.append({"clip_id": cid, "event": "", "mark": "clip_label",
                                  a.reviewer: ca.clip_label, b.reviewer: cb.clip_label, "diff_frames": ""})
            label = None
        if cid in resolved_clips:
            label = resolved_clips[cid].clip_label

        ea, eb = a.events.get(cid, []), b.events.get(cid, [])
        events_ok = True
        merged: list[Event] = []
        if len(ea) != len(eb):
            res.event_count_mismatch.append({"clip_id": cid, a.reviewer: len(ea), b.reviewer: len(eb)})
            res.to_review.append({"clip_id": cid, "event": "", "mark": "so_su_kien",
                                  a.reviewer: len(ea), b.reviewer: len(eb), "diff_frames": ""})
            events_ok = False
        for k, (x, y) in enumerate(zip(ea, eb), 1):
            res.events_compared += 1
            ok_all = True
            for m in marks:
                va, vb = getattr(x, m), getattr(y, m)
                if isinstance(va, int) and isinstance(vb, int):
                    res.abs_diff[m].append(abs(va - vb))
                if not mark_agrees(va, vb, tol):
                    ok_all = False
                    res.to_review.append({
                        "clip_id": cid, "event": k, "mark": m, a.reviewer: va, b.reviewer: vb,
                        "diff_frames": abs(va - vb) if isinstance(va, int) and isinstance(vb, int) else ""})
            res.events_agree += int(ok_all)
            events_ok &= ok_all
            merged.append(Event(cid, merge_mark(x.onset, y.onset), merge_mark(x.impact, y.impact),
                                merge_mark(x.end, y.end), "consensus",
                                "; ".join(n for n in (x.notes, y.notes) if n), f"{cid}_e{k}"))
        # Kết quả xem lại chung (reviewer = joint) ưu tiên hơn nhãn của từng người
        if cid in resolved_clips:
            label = resolved_clips[cid].clip_label
        if cid in resolved_events:
            merged, events_ok = resolved_events[cid], True
        elif label in ("NON_FALL", "UNCERTAIN"):
            merged, events_ok = [], True
        if label is not None and events_ok:
            res.consensus_clips[cid] = ClipLabel(cid, label, ca.fps, ca.n_frames, ca.source, "consensus")
            res.consensus_events[cid] = merged if label == "FALL" else []
        else:
            res.pending.add(cid)
    return res


def consensus_rows(res: AgreementResult) -> tuple[list[dict], list[dict], list[dict]]:
    """(clips, events kèm giây + FPS gốc, nhãn pha từng frame)."""
    clips, events, frames = [], [], []
    for cid, c in res.consensus_clips.items():
        clips.append(c.to_row())
        evs = res.consensus_events.get(cid, [])
        for e in evs:
            r = e.to_row()
            r.update({"fps": c.fps, "onset_s": frame_to_seconds(e.onset, c.fps),
                      "impact_s": frame_to_seconds(e.impact, c.fps), "end_s": frame_to_seconds(e.end, c.fps)})
            events.append(r)
        for f, ph in enumerate(frame_phases(c.n_frames, evs, c.clip_label), 1):
            frames.append({"clip_id": cid, "frame": f, "t_s": round((f - 1) / c.fps, 4), "phase": ph})
    return clips, events, frames
