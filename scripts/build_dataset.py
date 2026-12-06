"""Tạo manifest.csv, split theo nhóm và tensor cửa sổ từ cache pose.

    python scripts/build_dataset.py                 # T, stride theo configs/dataset.yaml
    python scripts/build_dataset.py --window 30 --stride 5

Đầu ra:
    data/manifest.csv
    data/splits/<dataset>_split.json
    data/processed/<dataset>_T<T>_s<stride>.npz (+ .clips.json)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_yaml, resolve  # noqa: E402
from src.dataset import fallvision, urfall  # noqa: E402
from src.dataset.io import load_sequence  # noqa: E402
from src.dataset.splits import group_split, scenario_matched_split  # noqa: E402
from src.dataset.windows import ClipInfo, build_dataset  # noqa: E402
from src.labels.schema import frame_to_seconds, load_consensus, match_clip  # noqa: E402


def _sha_map(raw: Path) -> dict[str, str]:
    log = raw / "download_log.csv"
    if not log.exists():
        return {}
    with open(log, encoding="utf-8") as f:
        return {Path(r["path"]).name: r["sha256"] for r in csv.DictReader(f)}


def urfall_items(cfg: dict) -> list:
    labels = urfall.load_labels()
    cache = resolve(cfg["datasets"]["urfall"]["pose_cache"])
    items = []
    for p in sorted(cache.glob("*.npz")):
        seq = load_sequence(p)
        lab = labels.get(seq.seq_id)
        if lab is None:
            print(f"[cảnh báo] {seq.seq_id} không có nhãn → bỏ")
            continue
        t0 = seq.t[0]
        to_t = (lambda f: None if f is None else (f / urfall.FPS) - t0)
        info = ClipInfo(seq.seq_id, lab.label, group=seq.seq_id,
                        scenario="FALL" if lab.label else "ADL",
                        t_onset=to_t(lab.onset_frame), t_impact=to_t(lab.impact_frame),
                        source="urfall")
        items.append((seq, info))
    return items


def fallvision_items(cfg: dict) -> list:
    cache = resolve(cfg["datasets"]["fallvision"]["pose_cache"])
    items = []
    for p in sorted(cache.glob("*.npz")):
        seq = load_sequence(p)
        m = seq.meta
        if m.get("label", -1) not in (0, 1):
            continue
        # Không có subject_id → nhóm theo archive (thận trọng, chống rò rỉ)
        info = ClipInfo(seq.seq_id, int(m["label"]), group=m["archive"], scenario=m["scenario"],
                        source="fallvision", extra={"relpath": m.get("relpath")})
        items.append((seq, info))
    return items


FV_Y26_CACHE = "data/interim/fallvision_y26/pose"


def fallvision_y26_items(cfg: dict) -> list:
    """Pose YOLO26 trích lại từ video raw (scripts/extract_pose_fallvision.py).
    Chỉ giữ clip có bản tương ứng trong cache YOLOv7 đã làm sạch (cùng bộ lọc rỗng/bản sao/quá ngắn),
    và mang clip_id + nhóm (archive mask) của bản đó → dùng lại đúng split, nhãn đồng thuận, so sánh 1–1."""
    old = {}
    for p in sorted(resolve(cfg["datasets"]["fallvision"]["pose_cache"]).glob("*.npz")):
        s = load_sequence(p)
        old[s.seq_id] = s.meta
    items, n_skip = [], 0
    for p in sorted(resolve(FV_Y26_CACHE).glob("*.npz")):
        seq = load_sequence(p)
        mid = seq.meta.get("mask_clip_id")
        om = old.get(mid)
        if om is None or om.get("label", -1) not in (0, 1):
            n_skip += 1
            continue
        if int(seq.meta["label"]) != int(om["label"]):
            raise ValueError(f"{seq.seq_id}: nhãn khác bản mask {mid}")
        seq.meta.update(raw_clip_id=seq.seq_id, relpath=om.get("relpath"), scenario=om["scenario"],
                        archive_raw=seq.meta["archive"], archive=om["archive"])
        seq.seq_id = mid
        info = ClipInfo(mid, int(om["label"]), group=om["archive"], scenario=om["scenario"],
                        source="fallvision", extra={"relpath": om.get("relpath"), "raw_clip_id": seq.meta["raw_clip_id"]})
        items.append((seq, info))
    print(f"[fallvision y26] {len(items)} clip khớp bản YOLOv7 đã làm sạch; bỏ {n_skip} clip không có bản tương ứng")
    return items


def apply_consensus_labels(items: list, consensus: dict) -> list:
    """Ưu tiên nhãn tự gán đã thống nhất (mục 8): đổi nhãn clip + onset/impact;
    UNCERTAIN → loại khỏi dữ liệu (không train/test trước khi rà soát)."""
    out = []
    for seq, info in items:
        hit = match_clip(consensus, info.clip_id)
        if hit is None:
            info.extra["label_source"] = "tac_gia" if info.source == "urfall" else "nhan_clip_tac_gia"
            out.append((seq, info))
            continue
        clip, events = hit
        if clip.clip_label == "UNCERTAIN":
            print(f"[nhãn] {info.clip_id}: UNCERTAIN → loại khỏi dữ liệu")
            continue
        info.label = 1 if clip.clip_label == "FALL" else 0
        info.t_onset = info.t_impact = None
        if events:
            e = events[0]  # ClipInfo dùng sự kiện đầu tiên; clip nhiều lần ngã ghi trong notes
            info.t_onset = frame_to_seconds(e.onset, clip.fps)
            info.t_impact = frame_to_seconds(e.impact, clip.fps)
            if info.t_onset is None and info.t_impact is not None:
                info.t_onset = info.t_impact
            if len(events) > 1:
                info.extra["n_events"] = len(events)
        info.extra["label_source"] = "dong_thuan"
        out.append((seq, info))
    return out


def motion_qc(seq) -> dict:
    """Mục 7.2 "khớp nhãn: video fall lại là đứng yên → đánh dấu cần rà soát; không đoán".
    Đo biên độ hạ hông (theo chiều dài thân) và góc thân lớn nhất; clip ngã có cả hai rất nhỏ → gắn cờ."""
    from src.common.keypoints import L_HIP, L_SHO, R_HIP, R_SHO
    c = seq.conf >= 0.3
    ok = c[:, [L_HIP, R_HIP, L_SHO, R_SHO]].all(1) & np.isfinite(seq.kp).all((1, 2))
    if ok.sum() < 3:
        return {"hip_drop": None, "max_trunk_deg": None, "still": False, "ly_do": "không đủ pose để đo"}
    kp = seq.kp[ok]
    hip = kp[:, [L_HIP, R_HIP]].mean(1)
    sho = kp[:, [L_SHO, R_SHO]].mean(1)
    torso = float(np.median(np.linalg.norm(sho - hip, axis=1))) or 1.0
    hip_drop = float((hip[:, 1].max() - hip[:, 1].min()) / torso)
    v = sho - hip
    ang = np.degrees(np.abs(np.arctan2(v[:, 0], -v[:, 1])))
    max_ang = float(ang.max())
    still = hip_drop < 0.5 and max_ang < 30
    return {"hip_drop": round(hip_drop, 3), "max_trunk_deg": round(max_ang, 1), "still": still,
            "ly_do": "hông hạ < 0,5 thân và thân nghiêng < 30° — gần như đứng yên" if still else ""}


def write_manifest(rows: list[dict]) -> None:
    out = ROOT / "data" / "manifest.csv"
    # mục 7.1.5 + 5.2.2: id, original_url, license, subject, scenario, label, duration_s, fps, sha256, split,
    # notes + source_id, participant_id, file_video, file_keypoints
    cols = ["id", "source", "source_id", "original_url", "license", "subject", "participant_id", "group_id",
            "scenario", "label", "label_source", "duration_s", "fps", "n_frames", "frames_without_person",
            "file_video", "file_keypoints", "sha256", "split", "qc_flag", "notes"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    print(f"manifest: {out.relative_to(ROOT)} ({len(rows)} dòng)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int)
    ap.add_argument("--stride", type=int)
    ap.add_argument("--suffix", default="",
                    help="ghi ra <dataset>_T<T>_s<stride><suffix>.npz, không ghi lại manifest/QC "
                         "(dựng bản mới khi bản cũ đang được tiến trình khác đọc)")
    ap.add_argument("--fv-pose", default="yolov7", choices=["yolov7", "y26"],
                    help="yolov7 = keypoint CSV của tác giả; y26 = pose YOLO26 trích lại từ video raw "
                         "(bắt buộc kèm --suffix, vd _y26)")
    a = ap.parse_args()
    if a.fv_pose == "y26" and not a.suffix:
        ap.error("--fv-pose y26 cần --suffix (vd _y26) để không ghi đè dữ liệu YOLOv7")
    cfg = load_yaml("dataset")
    pre = dict(cfg["preprocess"])
    if a.window:
        pre["window"] = a.window
    if a.stride:
        pre["stride"] = a.stride
    post_s = cfg["labels"]["post_s"]
    sp = cfg["split"]

    manifest = []
    qc_rows: list[dict] = []
    sha_ur = _sha_map(urfall.RAW)
    consensus = load_consensus()
    for name, items_fn, url, lic in (
        ("urfall", urfall_items, urfall.URL, urfall.LICENSE),
        ("fallvision", fallvision_y26_items if a.fv_pose == "y26" else fallvision_items,
         fallvision.URL, fallvision.LICENSE),
    ):
        items = items_fn(cfg)
        if not items:
            print(f"[{name}] chưa có cache pose → bỏ qua")
            continue
        groups = sorted({i.group for _, i in items})
        split_path = ROOT / "data" / "splits" / f"{name}_split.json"
        old = json.loads(split_path.read_text(encoding="utf-8"))["split"] if split_path.exists() else {}
        if old and set(groups) <= set(old):
            split = old  # split đã khóa (mục 13.2) — không chia lại khi nhãn thay đổi
        else:
            # chia theo nhãn GỐC, trước khi áp nhãn tự gán / loại UNCERTAIN → split không dao động
            glabel = {g: max(i.label for _, i in items if i.group == g) for g in groups}
            if name == "fallvision":
                # archive mang 1 lớp + 1 bối cảnh → ghép val/test theo bối cảnh để không lẫn lớp với bối cảnh
                gscen = {g: next(i.scenario for _, i in items if i.group == g) for g in groups}
                split = scenario_matched_split(groups, [glabel[g] for g in groups],
                                               [gscen[g] for g in groups], cfg["seed"])
            else:
                split = group_split(groups, [glabel[g] for g in groups], sp["train"], sp["val"], cfg["seed"])
            split_path.parent.mkdir(parents=True, exist_ok=True)
            split_path.write_text(json.dumps({"seed": cfg["seed"], "unit": "group", "split": split},
                                             indent=1), encoding="utf-8")
        items = apply_consensus_labels(items, consensus)
        n_c = sum(1 for _, i in items if i.extra.get("label_source") == "dong_thuan")
        if n_c:
            print(f"[{name}] {n_c} clip dùng nhãn đồng thuận (data/labels/consensus_*.csv)")
        for seq, info in items:
            m = seq.meta
            qc = motion_qc(seq) if info.label == 1 else {"still": False}
            if qc.get("still"):
                qc_rows.append({"id": info.clip_id, "source": name, **qc})
            if name == "urfall":
                kind = m.get("source_kind", "mp4")
                file_video = (f"data/raw/urfall/mp4/{info.clip_id}-cam0.mp4" if kind == "mp4"
                              else f"data/raw/urfall/zips/{info.clip_id}-cam0-rgb.zip")
                file_kp = f"{cfg['datasets']['urfall']['pose_cache']}/{info.clip_id}.npz"
                sha = sha_ur.get(Path(file_video).name, "")
                fps = m.get("source_fps", urfall.FPS)
                source_id = info.clip_id
            else:
                arch = m.get("archive", "")
                stem = Path(m.get("relpath", "")).stem.replace("_keypoints", "")
                # video tương ứng nằm trong archive bản mask (chưa tải — chỉ dùng keypoint)
                file_video = f"(chưa tải) {arch}.rar/{stem}.mp4"
                file_kp = f"data/raw/fallvision/keypoints/{m.get('relpath', '')}".replace("\\", "/")
                sha = m.get("sha256", "")
                fps = m.get("assumed_fps", 30)
                source_id = arch
            manifest.append({
                "id": info.clip_id, "source": name, "source_id": source_id, "original_url": url,
                "license": lic, "subject": "", "participant_id": "", "group_id": info.group,
                "scenario": info.scenario, "label": "FALL" if info.label else "NON_FALL",
                "label_source": info.extra.get("label_source", ""), "duration_s": round(seq.duration, 3),
                "fps": fps, "n_frames": len(seq),
                "frames_without_person": int((seq.conf.max(1) == 0).sum()),
                "file_video": file_video, "file_keypoints": file_kp, "sha256": sha,
                "split": split[info.group], "qc_flag": "can_ra_soat" if qc.get("still") else "",
                "notes": ("subject_id không công bố; group=" + ("chuỗi" if name == "urfall" else "archive")
                          + ("" if name == "urfall" else "; FPS giả định 30; sha256 = tệp CSV keypoint")),
            })
        out = ROOT / "data" / "processed" / f"{name}_T{pre['window']}_s{pre['stride']}{a.suffix}.npz"
        stats = build_dataset(items, pre, post_s, out)
        n_split = {k: sum(1 for v in split.values() if v == k) for k in ("train", "val", "test")}
        print(f"[{name}] {stats} | nhóm theo split {n_split} → {out.relative_to(ROOT)}")
    if a.suffix:
        return
    write_manifest(manifest)
    qc_out = ROOT / "reports" / "metrics" / "qc_flags.csv"
    qc_out.parent.mkdir(parents=True, exist_ok=True)
    with open(qc_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "source", "hip_drop", "max_trunk_deg", "still", "ly_do"])
        w.writeheader()
        w.writerows(qc_rows)
    print(f"QC 7.2: {len(qc_rows)} clip ngã gần như đứng yên → gắn cờ can_ra_soat ({qc_out.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
