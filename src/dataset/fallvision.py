"""FallVision (Data in Brief 2025, DOI 10.7910/DVN/75QPKK, CC0) — CSV keypoint.

Dataverse yêu cầu tải qua trình duyệt (có xác minh JavaScript). Tải 20 file
*_keypoints_csv.rar / *_ketpoints_csv.rar (≈ 340 MB tổng) vào
    data/raw/fallvision/keypoints_rar/
rồi chạy:
    python -m src.dataset.fallvision verify    # ghi sha256 (+ đối chiếu metadata nếu Dataverse cho phép)
    python -m src.dataset.fallvision extract   # kiểm tra CRC (7z t) rồi giải nén → data/raw/fallvision/keypoints/
    python -m src.dataset.fallvision inspect   # in schema thực tế của vài CSV
    python -m src.dataset.fallvision convert   # CSV → cache PoseSequence .npz (bỏ trùng, chọn chủ thể)

ĐỊNH DẠNG THẬT (khảo sát 5 864 tệp ngày 05/11/2026 — scripts/audit_fallvision_csv.py):
    long format, cột: Frame, Keypoint, X, Y, Confidence — mỗi dòng 1 khớp, tên khớp COCO
    ("Nose", "Left Eye", …, "Right Ankle"), tọa độ pixel sau letterbox của YOLOv7-pose.
    KHÔNG có ID người: frame có k người → 17·k dòng liên tiếp theo thứ tự khớp (3 605 tệp có ≥ 2 người).
    Frame không phát hiện người bị bỏ khỏi tệp (frame bắt đầu có thể > 1). 12 tệp rỗng.
    152 nhóm tệp nội dung y hệt (386 tệp), 1 nhóm trùng nội dung nhưng khác nhãn fall/no-fall.
Theo bài báo: video ≥ 30 FPS (720p/1080p), 58 tình nguyện viên 22–27 tuổi, 6 góc quay;
không công bố subject_id → group = archive (thận trọng). FPS từng clip không có trong CSV → giả định 30.
Tên archive: {f|nf}_mask_{b|c|s}_{k} → FALL/NON_FALL, bối cảnh BED/CHAIR/STANDING.
Chỉ dùng keypoint của bản mask (một dạng đầu vào) để tránh trùng cảnh raw/mask.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.common.config import ROOT, load_yaml, resolve
from src.common.keypoints import COCO_KEYPOINTS, NUM_KP
from src.features.sequence import PoseSequence

RAW = ROOT / "data" / "raw" / "fallvision"
LICENSE = "CC0 1.0"
URL = "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/75QPKK"
SCEN = {"b": "BED", "c": "CHAIR", "s": "STANDING"}
ARCHIVE_RE = re.compile(r"(?P<cls>nf|f)_mask_(?P<scn>[bcs])_(?P<part>\d+)", re.I)


def _find_7z() -> Optional[list[str]]:
    for exe in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe"):
        if exe and Path(exe).exists():
            return [exe, "x", "-y"]
    for exe in (shutil.which("unrar"), r"C:\Program Files\WinRAR\UnRAR.exe"):
        if exe and Path(exe).exists():
            return [exe, "x", "-o+"]
    return None


def extract_archives(raw: Path = RAW) -> None:
    tool = _find_7z()
    if tool is None:
        sys.exit("Cần 7-Zip hoặc WinRAR để giải nén .rar")
    src = raw / "keypoints_rar"
    files = sorted(src.glob("*.rar"))
    if not files:
        sys.exit(f"Không thấy .rar trong {src}. Xem hướng dẫn tải ở đầu file này.")
    for f in files:
        m = ARCHIVE_RE.search(f.name)
        dest = raw / "keypoints" / (m.group(0).lower() if m else f.stem)
        if dest.exists() and any(dest.rglob("*.csv")):
            print(f"[skip] {f.name}")
            continue
        if "7z" in tool[0].lower():  # kiểm tra toàn vẹn archive (CRC) trước khi giải nén
            t = subprocess.run([tool[0], "t", str(f)], capture_output=True, text=True)
            if t.returncode != 0:
                sys.exit(f"Archive hỏng: {f.name} — tải lại.\n{t.stdout[-500:]}")
        dest.mkdir(parents=True, exist_ok=True)
        cmd = tool + ([str(f), f"-o{dest}"] if "7z" in tool[0].lower() else [str(f), str(dest) + "\\"])
        print(" ".join(cmd))
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def verify_archives(raw: Path = RAW) -> None:
    """Đối chiếu tệp đã tải thủ công với metadata Dataverse (kích thước + MD5), ghi download_log.csv."""
    import csv as _csv
    import datetime as dt
    import hashlib
    import json
    import urllib.request

    url = ("https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId="
           "doi:10.7910/DVN/75QPKK")
    meta_path = raw / "dataset_metadata.json"
    official: dict = {}
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            meta = json.load(r)
        meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    except Exception as e:  # noqa: BLE001 — Dataverse có thể yêu cầu xác minh trình duyệt
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        print(f"[cảnh báo] Không lấy được metadata Dataverse ({e}); "
              f"{'dùng bản đã lưu' if meta else 'bỏ qua đối chiếu checksum — kiểm tra bằng 7z t khi extract'}")
    if meta:
        v = meta["data"]["latestVersion"]
        official = {f["dataFile"]["filename"]: f["dataFile"] for f in v["files"]}
        print(f"Dataverse v{v.get('versionNumber')}.{v.get('versionMinorNumber')} — "
              f"license {v.get('license', {}).get('name')}")
    rows, bad = [], 0
    for p in sorted((raw / "keypoints_rar").glob("*.rar")):
        data = p.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        if official:
            d = official.get(p.name)
            ref = (d or {}).get("checksum", {}).get("value") or (d or {}).get("md5")
            ok = d is not None and d["filesize"] == len(data) and (ref is None or ref == md5)
            bad += not ok
            print(f"{'OK ' if ok else 'SAI'} {p.name}  {len(data):>10}  md5 {'khớp' if ref == md5 else ref}")
        else:
            d = None
            print(f"--  {p.name}  {len(data):>10}  md5 {md5}")
        rows.append([f"https://dataverse.harvard.edu/api/access/datafile/{d['id'] if d else ''}",
                     p.relative_to(ROOT).as_posix(), len(data), hashlib.sha256(data).hexdigest(),
                     dt.datetime.now().isoformat(timespec="seconds")])
    with open(raw / "download_log.csv", "w", newline="", encoding="utf-8") as f:
        w = _csv.writer(f)
        w.writerow(["url", "path", "bytes", "sha256", "downloaded_at"])
        w.writerows(rows)
    expected = [n for n in official if "csv" in n.lower()] if official else []
    missing = sorted(set(expected) - {Path(r[1]).name for r in rows})
    if not official and len(rows) != 20:
        print(f"[cảnh báo] cần 20 tệp keypoint, đang có {len(rows)}")
    print(f"{len(rows)} tệp, {bad} không khớp, thiếu: {missing or 'không'}")
    if bad or missing:
        sys.exit(1)


def list_csvs(raw: Path = RAW) -> list[Path]:
    return sorted((raw / "keypoints").rglob("*.csv"))


def parse_archive(path: Path) -> dict:
    for part in path.parts[::-1]:
        m = ARCHIVE_RE.search(part)
        if m:
            return {"archive": m.group(0).lower(), "label": 0 if m.group("cls").lower() == "nf" else 1,
                    "scenario": SCEN[m.group("scn").lower()]}
    return {"archive": "unknown", "label": -1, "scenario": ""}


# ---------- Đọc CSV long format (định dạng thật của FallVision) ----------

LONG_COLUMNS = ["Frame", "Keypoint", "X", "Y", "Confidence"]
# "left_eye" → "Left Eye" — tên khớp trong CSV FallVision
KP_INDEX = {n.replace("_", " ").title(): j for j, n in enumerate(COCO_KEYPOINTS)}


def _candidates(arr: np.ndarray, conf_thr: float = 0.3) -> list:
    """arr [P,17,3] (x,y,conf) của một frame → danh sách PoseDetection (bbox từ khớp tin cậy)."""
    from src.pose.estimator import PoseDetection
    out = []
    for p in arr:
        kp, c = p[:, :2].astype(np.float32), np.nan_to_num(p[:, 2]).astype(np.float32)
        m = (c >= conf_thr) & np.isfinite(kp).all(1)
        if m.sum() < 2:
            m = np.isfinite(kp).all(1) & (c > 0)
        if m.sum() < 2:
            continue
        box = np.r_[kp[m].min(0), kp[m].max(0)].astype(np.float32)
        out.append(PoseDetection(box, float(c[m].mean()), kp, c))
    return out


def read_long_csv(path: Path, fps: float, frame_size: tuple[float, float]) -> PoseSequence:
    """Đọc CSV long format; tách người theo khối 17 dòng; chọn chủ thể chính bằng IoU qua thời gian.

    Frame vắng mặt trong tệp (không phát hiện người) → giữ trên trục thời gian với conf = 0."""
    from src.pose.offline import _pick

    df = pd.read_csv(path)
    if list(df.columns) != LONG_COLUMNS:
        raise ValueError(f"cột không đúng định dạng long: {list(df.columns)}")
    if df.empty:
        raise ValueError("tệp rỗng")
    j = df["Keypoint"].map(KP_INDEX)
    if j.isna().any():
        raise ValueError(f"tên khớp lạ: {sorted(set(df.Keypoint[j.isna()]))[:5]}")
    df = df.assign(j=j.astype(int))
    # khớp j xuất hiện lần thứ k trong cùng frame → thuộc người thứ k (khối 17 dòng nối tiếp)
    df["person"] = df.groupby(["Frame", "j"]).cumcount()
    f0, f1 = int(df.Frame.min()), int(df.Frame.max())
    n, P = f1 - f0 + 1, int(df.person.max()) + 1
    arr = np.full((n, P, NUM_KP, 3), np.nan, np.float32)
    arr[df.Frame.to_numpy() - f0, df.person.to_numpy(), df.j.to_numpy()] = df[["X", "Y", "Confidence"]].to_numpy()

    kp = np.full((n, NUM_KP, 2), np.nan, np.float32)
    conf = np.zeros((n, NUM_KP), np.float32)
    prev = None
    multi = 0
    for i in range(n):
        cands = _candidates(arr[i])
        multi += len(cands) > 1
        d = _pick(cands, prev)
        if d is None:
            continue
        prev = d.box
        kp[i], conf[i] = d.kp, np.clip(d.kp_conf, 0, 1)
    missing = ~np.isfinite(kp).all(-1)
    conf[missing] = 0
    W, H = frame_size
    return PoseSequence(path.stem, kp, conf, np.arange(n) / fps, W, H, {
        "csv_format": "long", "first_frame": f0, "max_persons": P, "frames_multi_person": int(multi),
        "frames_absent_in_csv": int(n - df.Frame.nunique()), "assumed_fps": fps})


def inspect(n: int = 3) -> None:
    files = list_csvs()
    print(f"{len(files)} CSV trong {RAW / 'keypoints'}")
    by_arch: dict[str, list[Path]] = {}
    for f in files:
        by_arch.setdefault(parse_archive(f)["archive"], []).append(f)
    for arch, fs in sorted(by_arch.items()):
        print(f"  {arch}: {len(fs)} file")
    for f in files[:n]:
        df = pd.read_csv(f)
        print(f"\n== {f.relative_to(ROOT)}  shape={df.shape}")
        print("cột:", list(df.columns)[:60])
        print(df.head(3).to_string()[:1500])
        fmt = "long (đúng định dạng FallVision)" if list(df.columns) == LONG_COLUMNS else "KHÔNG NHẬN RA"
        print("định dạng:", fmt)


def clip_id_for(rel: Path) -> str:
    """fv_<archive>_<tên tệp không đuôi> — duy nhất (tên tệp trùng giữa archive fall và no-fall)."""
    stem = re.sub(r"_keypoints$", "", rel.stem)
    return "fv_" + re.sub(r"[^A-Za-z0-9]+", "_", f"{rel.parts[0]}_{stem}")


def convert() -> None:
    """CSV → cache .npz. Bỏ tệp rỗng, bỏ bản sao nội dung y hệt (giữ 1), bỏ cả nhóm trùng nội dung
    nhưng khác nhãn. Ghi lý do từng tệp vào reports/metrics/fallvision_convert_log.csv."""
    import csv as _csv
    import hashlib

    from src.dataset.io import save_sequence

    cfg = load_yaml("dataset")["datasets"]["fallvision"]
    cache = resolve(cfg["pose_cache"])
    if cache.exists():
        for p in cache.glob("*.npz"):
            p.unlink()  # dựng lại toàn bộ để không sót cache cũ
    size = tuple(cfg["assumed_frame_size"])
    fps = float(cfg["assumed_fps"])
    min_frames = int(cfg.get("min_frames", 10))
    files = list_csvs()
    digest = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    labels_by_hash: dict[str, set] = {}
    for f in files:
        labels_by_hash.setdefault(digest[f], set()).add(parse_archive(f)["label"])
    seen: dict[str, str] = {}
    log, counts = [], {}
    for f in files:
        info = parse_archive(f)
        rel = f.relative_to(RAW / "keypoints")
        cid = clip_id_for(rel)
        h = digest[f]
        status, detail = "ok", ""
        if f.stat().st_size == 0 or f.read_bytes().strip().count(b"\n") < 1:
            status = "rong"
        elif len(labels_by_hash[h]) > 1:
            status, detail = "xung_dot_nhan", "cùng nội dung với tệp mang nhãn khác"
        elif h in seen:
            status, detail = "ban_sao", seen[h]
        else:
            try:
                seq = read_long_csv(f, fps, size)
                if len(seq) < min_frames:
                    status, detail = "qua_ngan", f"{len(seq)} frame"
                else:
                    seq.seq_id = cid
                    seq.meta.update(info, relpath=str(rel), sha256=h)
                    save_sequence(seq, cache / f"{cid}.npz")
                    seen[h] = cid
                    detail = f"{len(seq)} frame, tối đa {seq.meta['max_persons']} người"
            except Exception as e:  # noqa: BLE001
                status, detail = "loi", str(e)
        counts[status] = counts.get(status, 0) + 1
        log.append({"clip_id": cid, "relpath": str(rel), "archive": info["archive"], "label": info["label"],
                    "sha256": h, "status": status, "detail": detail})
    out = ROOT / "reports" / "metrics" / "fallvision_convert_log.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    print(f"Kết quả chuyển đổi: {counts} → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "extract", "inspect", "convert"])
    a = ap.parse_args()
    {"verify": verify_archives, "extract": extract_archives, "inspect": inspect, "convert": convert}[a.cmd]()
