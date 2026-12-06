"""Trích lại pose FallVision bằng YOLO26 từ video GỐC (bản raw), để pose lúc train và lúc chạy thật đồng nhất.

    python scripts/extract_pose_fallvision.py --archives f_raw_b_3 nf_raw_b_2    # chạy thử
    python scripts/extract_pose_fallvision.py                                     # cả 20 archive raw
    python scripts/extract_pose_fallvision.py --workers 6 --threads 4

Đầu vào : data/raw/fallvision/videos_rar/*_raw_*.rar (đã đối chiếu MD5 với Dataverse, chỉ đọc).
Đầu ra  : data/interim/fallvision_y26/pose/<clip_id>.npz      (cùng định dạng cache với UR Fall)
          reports/metrics/fallvision_y26_extract_log.csv      (một dòng mỗi clip)
Mỗi archive được giải nén vào thư mục tạm, trích pose, rồi XÓA thư mục tạm (tiết kiệm ổ đĩa).
Chạy lại được: clip đã có .npz thì bỏ qua.

Chỉ chạy pose ở tần số phân tích của pipeline (preprocess.fps = 10), theo timestamp,
vì build_dataset cũng lấy mẫu lại ở 10 FPS. clip_id = fv_<archive raw>_<tên tệp>;
meta.mask_clip_id trỏ tới clip tương ứng của bản keypoint YOLOv7 (bản mask) để đối chiếu.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_yaml  # noqa: E402

RAR_DIR = ROOT / "data" / "raw" / "fallvision" / "videos_rar"
OUT_ROOT = ROOT / "data" / "interim" / "fallvision_y26"
CACHE = OUT_ROOT / "pose"
TMP = OUT_ROOT / "_tmp"
LOG = ROOT / "reports" / "metrics" / "fallvision_y26_extract_log.csv"
LOG_FIELDS = ["clip_id", "mask_clip_id", "archive", "label", "status", "src_fps", "src_frames",
              "pose_frames", "frames_without_person", "width", "height", "seconds"]
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
SEVEN_Z = [shutil.which("7z") or r"C:\Program Files\7-Zip\7z.exe"]

_est = None  # PoseEstimator riêng cho từng tiến trình con


def _init_worker(threads: int) -> None:
    global _est
    import cv2
    import torch

    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    from src.pose.estimator import PoseEstimator

    pc = load_yaml("dataset")["pose"]
    _est = PoseEstimator(pc["weights"], pc["imgsz"], pc["conf"], pc["device"])


def _sampled_frames(path: Path, target_fps: float, info: dict):
    """Duyệt video, chỉ giải mã đầy đủ những frame cần cho lưới target_fps (theo timestamp)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Không mở được video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    info["src_fps"] = round(fps, 3)
    step = 1.0 / target_fps
    next_t = 0.0
    i = 0
    try:
        while cap.grab():
            t = i / fps
            i += 1
            if t + 1e-6 < next_t:
                continue
            ok, img = cap.retrieve()
            if not ok:
                break
            next_t += step
            while next_t <= t:  # timestamp nhảy cóc → không dồn frame
                next_t += step
            yield t, img
    finally:
        info["src_frames"] = i
        cap.release()


def _process(job: tuple[str, str, str, int, float]) -> dict:
    video, clip_id, archive, label, target_fps = job
    from src.dataset.io import save_sequence
    from src.pose.offline import extract_sequence

    stem = Path(video).stem
    row = {"clip_id": clip_id, "mask_clip_id": f"fv_{archive.replace('_raw_', '_mask_')}_{stem}",
           "archive": archive, "label": label}
    info: dict = {}
    t0 = time.time()
    try:
        seq = extract_sequence(clip_id, _sampled_frames(Path(video), target_fps, info), _est)
        seq.meta.update({"source_fps": info.get("src_fps"), "source_frames": info.get("src_frames"),
                         "sampled_fps": target_fps, "archive": archive, "label": label,
                         "mask_clip_id": row["mask_clip_id"], "source_file": f"{archive}/{Path(video).name}"})
        save_sequence(seq, CACHE / f"{clip_id}.npz")
        row.update(status="ok", pose_frames=len(seq), frames_without_person=seq.meta["frames_without_person"],
                   width=seq.width, height=seq.height)
    except Exception as e:  # noqa: BLE001 — ghi lỗi từng clip, không dừng cả lượt
        row.update(status=f"error: {type(e).__name__}: {e}")
    row.update(src_fps=info.get("src_fps"), src_frames=info.get("src_frames"),
               seconds=round(time.time() - t0, 1))
    return row


def _append_log(rows: list[dict]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", nargs="*", help="tên archive (không .rar); mặc định: cả 20 bản raw")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4, help="số luồng torch mỗi tiến trình")
    ap.add_argument("--limit", type=int, default=0, help="chỉ xử lý N video đầu mỗi archive (đo tốc độ)")
    a = ap.parse_args()

    target_fps = float(load_yaml("dataset")["preprocess"]["fps"])
    names = a.archives or sorted(p.stem for p in RAR_DIR.glob("*_raw_*.rar"))
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"{len(names)} archive · {a.workers} tiến trình × {a.threads} luồng · lấy mẫu {target_fps:g} FPS",
          flush=True)

    ctx = get_context("spawn")
    t_all = time.time()
    n_done = 0
    with ctx.Pool(a.workers, initializer=_init_worker, initargs=(a.threads,)) as pool:
        for k, name in enumerate(names, 1):
            rar = RAR_DIR / f"{name}.rar"
            label = 0 if name.startswith("nf_") else 1
            tmp = TMP / name
            t0 = time.time()
            if tmp.exists():
                shutil.rmtree(tmp)
            r = subprocess.run(SEVEN_Z + ["x", "-y", "-bso0", "-bsp0", str(rar), f"-o{tmp}"])
            if r.returncode != 0:
                print(f"[{k}/{len(names)}] {name}: LỖI giải nén (mã {r.returncode})", flush=True)
                continue
            videos = sorted(p for p in tmp.rglob("*") if p.suffix.lower() in VIDEO_EXT)
            if a.limit:
                videos = videos[: a.limit]
            jobs = [(str(v), f"fv_{name}_{v.stem}", name, label, target_fps) for v in videos
                    if not (CACHE / f"fv_{name}_{v.stem}.npz").exists()]
            rows = list(pool.imap_unordered(_process, jobs, chunksize=1))
            _append_log(rows)
            shutil.rmtree(tmp, ignore_errors=True)
            ok = sum(r["status"] == "ok" for r in rows)
            n_done += ok
            dt = time.time() - t0
            print(f"[{k}/{len(names)}] {name}: {len(videos)} video, mới {ok}/{len(jobs)} ok, "
                  f"{dt / 60:.1f} phút · tổng {(time.time() - t_all) / 60:.1f} phút", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"Xong: {n_done} clip mới trong {(time.time() - t_all) / 60:.1f} phút. Log: {LOG}", flush=True)


if __name__ == "__main__":
    main()
