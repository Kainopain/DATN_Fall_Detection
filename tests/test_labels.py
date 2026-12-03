"""Nhãn mục 8: định dạng CSV 8.2, kiểm tra hợp lệ, so sánh 2 người (lệch > 5 frame), đồng thuận, pha 8.1."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import src.labels.schema as S
from src.labels.agreement import compare, consensus_rows
from src.labels.schema import UNKNOWN, ClipLabel, Event, ReviewerLabels, frame_phases

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def label_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "LABEL_DIR", tmp_path)
    return tmp_path


def clip(cid, label="FALL", n=160, fps=30.0):
    return ClipLabel(cid, label, fps, n, "urfall")


def test_event_validation():
    assert Event("c", 10, 20, 30).errors(160) == []
    assert Event("c", 10, UNKNOWN, 30).errors(160) == []          # unknown hợp lệ
    assert any("thứ tự" in e for e in Event("c", 30, 20, 40).errors(160))
    assert any("ngoài phạm vi" in e for e in Event("c", 10, 20, 999).errors(160))
    assert any("thiếu end" in e for e in Event("c", 10, 20, None).errors(160))


def test_clip_rules_and_csv_roundtrip(label_dir):
    rl = ReviewerLabels("an")
    with pytest.raises(ValueError):
        rl.set_clip(clip("fall-01"), [])                         # FALL phải có sự kiện
    with pytest.raises(ValueError):
        rl.set_clip(clip("adl-01", "NON_FALL"), [Event("adl-01", 1, 2, 3)])
    rl.set_clip(clip("fall-01"), [Event("fall-01", 90, 120, UNKNOWN, notes="end bị khuất"),
                                  Event("fall-01", 10, 20, 25)])
    rl.set_clip(clip("adl-01", "NON_FALL"), [])
    rl.save()
    with open(label_dir / "an" / "events.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == ["event_id", "clip_id", "onset_frame", "impact_frame", "end_frame",
                                    "reviewer", "notes"]                       # đúng cột mục 8.2
    assert [r["event_id"] for r in rows] == ["fall-01_e1", "fall-01_e2"]       # sắp theo onset
    assert rows[1]["end_frame"] == "unknown"
    back = ReviewerLabels.load("an")
    assert back.events["fall-01"][1].end == UNKNOWN and back.clips["adl-01"].clip_label == "NON_FALL"
    assert S.list_reviewers() == ["an"]


def _two(label_dir, ev_a, ev_b, la="FALL", lb="FALL"):
    a, b = ReviewerLabels("an"), ReviewerLabels("binh")
    a.set_clip(clip("fall-01", la), ev_a if la == "FALL" else [])
    b.set_clip(clip("fall-01", lb), ev_b if lb == "FALL" else [])
    return a, b


def test_agreement_within_tolerance_gives_consensus(label_dir):
    a, b = _two(label_dir, [Event("fall-01", 80, 110, 130)], [Event("fall-01", 84, 113, 125)])
    r = compare(a, b, tol=5)
    s = r.summary()
    assert s["event_agreement_rate"] == 1.0 and not r.to_review
    e = r.consensus_events["fall-01"][0]
    assert (e.onset, e.impact, e.end) == (82, 112, 128)   # trung bình làm tròn (111.5 → 112)
    clips, events, frames = consensus_rows(r)
    assert events[0]["impact_s"] == pytest.approx((112 - 1) / 30)      # (frame − 1) / FPS gốc
    assert events[0]["fps"] == 30.0 and len(frames) == 160


def test_disagreement_over_5_frames_goes_to_review(label_dir):
    a, b = _two(label_dir, [Event("fall-01", 80, 110, 130)], [Event("fall-01", 80, 117, 130)])
    r = compare(a, b, tol=5)
    assert r.summary()["event_agreement_rate"] == 0.0
    assert [(x["mark"], x["diff_frames"]) for x in r.to_review] == [("impact", 7)]
    assert "fall-01" in r.pending and "fall-01" not in r.consensus_clips


def test_unknown_vs_number_needs_review_but_both_unknown_agree(label_dir):
    a, b = _two(label_dir, [Event("fall-01", 80, 110, UNKNOWN)], [Event("fall-01", 80, 110, 128)])
    assert [x["mark"] for x in compare(a, b).to_review] == ["end"]
    a, b = _two(label_dir, [Event("fall-01", 80, 110, UNKNOWN)], [Event("fall-01", 81, 111, UNKNOWN)])
    r = compare(a, b)
    assert not r.to_review and r.consensus_events["fall-01"][0].end == UNKNOWN


def test_marks_subset_ignores_end(label_dir):
    """--marks onset impact: một bên không có mốc end (nhãn tác giả UR Fall) vẫn được coi là thống nhất."""
    a, b = _two(label_dir, [Event("fall-01", 80, 110, 128)], [Event("fall-01", 81, 112, UNKNOWN)])
    assert [x["mark"] for x in compare(a, b).to_review] == ["end"]
    r = compare(a, b, marks=("onset", "impact"))
    assert not r.to_review and r.summary()["event_agreement_rate"] == 1.0
    assert r.summary()["abs_diff_frames"]["end"] is None


def test_underscore_reviewers_are_hidden(label_dir):
    for name in ("an", "_claude_ai"):
        rl = ReviewerLabels(name)
        rl.set_clip(clip("adl-01", "NON_FALL"), [])
        rl.save()
    assert S.list_reviewers() == ["an"]     # nhãn AI tham khảo không lẫn vào người gán


def test_clip_label_disagreement_and_joint_resolution(label_dir):
    a, b = _two(label_dir, [Event("fall-01", 80, 110, 130)], [], la="FALL", lb="NON_FALL")
    r = compare(a, b)
    marks = {x["mark"] for x in r.to_review}
    assert {"clip_label", "so_su_kien"} <= marks and "fall-01" in r.pending
    # Hai người xem lại chung → kết luận FALL với mốc thống nhất
    joint_c = {"fall-01": clip("fall-01")}
    joint_e = {"fall-01": [Event("fall-01", 81, 111, 129, "joint")]}
    r2 = compare(a, b, resolved_clips=joint_c, resolved_events=joint_e)
    assert r2.consensus_clips["fall-01"].clip_label == "FALL"
    assert r2.consensus_events["fall-01"][0].impact == 111


def test_frame_phases_8_1():
    ph = frame_phases(10, [Event("c", 4, 6, 8)], "FALL")
    assert ph == ["PRE_FALL"] * 3 + ["FALLING"] * 2 + ["IMPACT"] * 3 + ["POST_FALL"] * 2
    assert frame_phases(5, [], "NON_FALL") == ["NORMAL"] * 5
    assert frame_phases(3, [], "UNCERTAIN") == ["UNKNOWN"] * 3
    ph = frame_phases(10, [Event("c", 4, UNKNOWN, 8)], "FALL")   # không suy đoán phần bị khuất
    assert ph[:3] == ["PRE_FALL"] * 3 and set(ph[3:8]) == {"UNKNOWN"}


def test_build_dataset_applies_consensus_and_drops_uncertain():
    spec = importlib.util.spec_from_file_location("build_dataset", ROOT / "scripts" / "build_dataset.py")
    bd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bd)
    from src.dataset.windows import ClipInfo
    from src.features.sequence import PoseSequence
    seq = PoseSequence("x", np.zeros((60, 17, 2)), np.ones((60, 17)), np.arange(60) / 30)
    items = [(seq, ClipInfo("fall-01", 1, "fall-01", t_onset=2.0, t_impact=3.0, source="urfall")),
             (seq, ClipInfo("adl-07", 0, "adl-07", source="urfall")),
             (seq, ClipInfo("fv_f_mask_b_1_x_clip9", 1, "f_mask_b_1", source="fallvision")),
             (seq, ClipInfo("adl-09", 0, "adl-09", source="urfall"))]
    cons = {"fall-01": (clip("fall-01"), [Event("fall-01", 31, 46, 50)]),
            "adl-07": (clip("adl-07", "UNCERTAIN"), []),
            "clip9": (clip("clip9", fps=25.0), [Event("clip9", UNKNOWN, 26, 30)])}
    out = {i.clip_id: i for _, i in bd.apply_consensus_labels(items, cons)}
    assert "adl-07" not in out                                          # UNCERTAIN bị loại
    assert out["fall-01"].t_onset == pytest.approx(1.0) and out["fall-01"].t_impact == pytest.approx(1.5)
    assert out["fall-01"].extra["label_source"] == "dong_thuan"
    fv = out["fv_f_mask_b_1_x_clip9"]                                  # khớp theo tên video
    assert fv.t_impact == pytest.approx(1.0) and fv.t_onset == pytest.approx(1.0)  # onset unknown → impact
    assert out["adl-09"].extra["label_source"] == "tac_gia"
