"""Tải dữ liệu công khai cho đồ án (chỉ dùng thư viện chuẩn).

Ví dụ:
    python scripts/download_data.py fallvision-keypoints
    python scripts/download_data.py urfall --falls 1-30 --adls 1-40
    python scripts/download_data.py urfall-labels

Dữ liệu gốc được lưu vào data/raw/<nguồn>/ và KHÔNG chỉnh sửa sau khi tải.
Mỗi lần tải ghi thêm 1 dòng vào data/raw/<nguồn>/download_log.csv
(url, đường dẫn, kích thước, sha256, thời điểm) để tái lập được.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

DATAVERSE_API = "https://dataverse.harvard.edu/api"
FALLVISION_DOI = "doi:10.7910/DVN/75QPKK"
URFALL_BASE = "http://fenix.ur.edu.pl/~mkepski/ds/data"


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.relative_to(ROOT)}")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fall-detection-thesis/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r  {dest.name}: {done / total:6.1%}", end="", flush=True)
            print()
            tmp.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            print(f"\n[retry {attempt}/{retries}] {url}: {e}", file=sys.stderr)
            time.sleep(3 * attempt)
    raise RuntimeError(f"Không tải được {url}")


def log_download(source_dir: Path, url: str, path: Path) -> None:
    log = source_dir / "download_log.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["url", "path", "bytes", "sha256", "downloaded_at"])
        w.writerow([url, path.relative_to(ROOT).as_posix(), path.stat().st_size, sha256sum(path),
                    dt.datetime.now().isoformat(timespec="seconds")])


def parse_range(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def fallvision_keypoints() -> None:
    """Lưu metadata (API công khai) và thử tải CSV keypoint. Nếu Dataverse trả 403
    (xác minh trình duyệt), hãy tải thủ công các file *keypoints_csv.rar vào
    data/raw/fallvision/keypoints_rar/ — danh sách file in ra bên dưới."""
    out_dir = RAW / "fallvision"
    meta_url = f"{DATAVERSE_API}/datasets/:persistentId/?persistentId={FALLVISION_DOI}"
    with urllib.request.urlopen(meta_url, timeout=60) as r:
        meta = json.load(r)
    version = meta["data"]["latestVersion"]
    (out_dir).mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    files = [f for f in version["files"] if "csv" in f["dataFile"]["filename"].lower()]
    print(f"FallVision v{version.get('versionNumber')}.{version.get('versionMinorNumber')} - "
          f"license {version.get('license', {}).get('name')} - {len(files)} file keypoint")
    for f in files:
        df = f["dataFile"]
        url = f"{DATAVERSE_API}/access/datafile/{df['id']}"
        dest = out_dir / "keypoints_rar" / df["filename"]
        existed = dest.exists()
        download(url, dest)
        if not existed:
            log_download(out_dir, url, dest)


def urfall(falls: list[int], adls: list[int], rgb_zip: bool = False) -> None:
    """Mặc định tải MP4 cam0 (depth|RGB ghép ngang, RGB 320x240, ~1-3 MB/chuỗi).
    --rgb-zip: tải PNG gốc 640x480 (~50 MB/chuỗi, máy chủ chậm)."""
    out_dir = RAW / "urfall"
    names = [f"fall-{i:02d}" for i in falls] + [f"adl-{i:02d}" for i in adls]
    for n in names:
        if rgb_zip:
            url, dest = f"{URFALL_BASE}/{n}-cam0-rgb.zip", out_dir / "zips" / f"{n}-cam0-rgb.zip"
        else:
            url, dest = f"{URFALL_BASE}/{n}-cam0.mp4", out_dir / "mp4" / f"{n}-cam0.mp4"
        existed = dest.exists()
        download(url, dest)
        if not existed:
            log_download(out_dir, url, dest)


def urfall_labels() -> None:
    out_dir = RAW / "urfall"
    for name in ["urfall-cam0-falls.csv", "urfall-cam0-adls.csv"]:
        url = f"{URFALL_BASE}/{name}"
        dest = out_dir / name
        existed = dest.exists()
        download(url, dest)
        if not existed:
            log_download(out_dir, url, dest)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fallvision-keypoints")
    u = sub.add_parser("urfall")
    u.add_argument("--falls", default="1-30")
    u.add_argument("--adls", default="1-40")
    u.add_argument("--rgb-zip", action="store_true")
    sub.add_parser("urfall-labels")
    a = p.parse_args()
    if a.cmd == "fallvision-keypoints":
        fallvision_keypoints()
    elif a.cmd == "urfall":
        urfall_labels()
        urfall(parse_range(a.falls), parse_range(a.adls), a.rgb_zip)
    elif a.cmd == "urfall-labels":
        urfall_labels()


if __name__ == "__main__":
    main()
