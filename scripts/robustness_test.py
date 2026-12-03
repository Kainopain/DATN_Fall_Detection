"""Kiểm thử các tình huống lỗi mục 16.4 — hệ thống phải chuyển trạng thái rõ ràng, không tạo ngã "tưởng tượng".

A. Lỗi nguồn (CameraWorker thật): RTSP không tới được, webcam không tồn tại, tệp codec hỏng,
   video kết thúc → phải ra SYSTEM_ERROR/ENDED, không crash, không sinh sự kiện.
B. Biến đổi hình ảnh (pipeline realtime trên 11 clip UR Fall tập test: 5 ngã, 6 ADL), mỗi điều kiện
   chạy với 2 preset (cân bằng / ưu tiên phát hiện):
     goc            — không biến đổi (đối chứng)
     thieu_sang     — giảm sáng (gamma 2,5 × 0,35) + nhiễu
     nghieng_15     — camera nghiêng 15°
     nghieng_30     — camera nghiêng 30°
     fps_dao_dong   — bỏ ngẫu nhiên 40% frame, giữ đúng timestamp
     ra_khoi_khung  — che đen nửa trái khung hình từ giữa clip (người ra khỏi vùng nhìn)
     canh_tinh      — chỉ nền, không có người (frame đầu bị làm mờ mạnh, lặp 8 s)
     hai_nguoi      — chồng mờ 50/50 hai clip (ngã + ADL; ADL + ADL khác) → 2 người, có lúc chồng lấn
→ reports/metrics/robustness.csv, robustness.json

    python scripts/robustness_test.py
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.alerts.event_engine import EngineConfig, run_engine  # noqa: E402
from src.common.config import ROOT, load_yaml, resolve  # noqa: E402
from src.inference.pipeline import FallPipeline  # noqa: E402
from src.pose.offline import video_frames  # noqa: E402

VID = ROOT / "data" / "interim" / "urfall" / "videos"
OUT = ROOT / "reports" / "metrics"


# ---------------------------------------------------------------- A. lỗi nguồn
def source_failures() -> list[dict]:
    from app.camera import CameraWorker
    from app.db import Database
    tmp = Path(tempfile.mkdtemp(prefix="robust_"))
    bad = tmp / "hong.mp4"
    bad.write_bytes(np.random.default_rng(0).integers(0, 255, 200_000, dtype=np.uint8).tobytes())
    db = Database(tmp / "t.db")
    msgs: list[dict] = []
    cfg, pose_cfg = load_yaml("alerts"), load_yaml("dataset")["pose"]
    shared = {"pipe": None}

    def factory():
        if shared["pipe"] is None:
            shared["pipe"] = FallPipeline.from_config(cfg, pose_cfg)
        return shared["pipe"]

    cases = [("rtsp_khong_toi_duoc", "rtsp://127.0.0.1:9/khongco", 6),
             ("webcam_khong_ton_tai", "9", 6),
             ("tep_codec_hong", str(bad), 6),
             ("video_ket_thuc", str(VID / "adl-03.mkv"), 25)]
    rows = []
    for name, src, wait in cases:
        msgs.clear()
        w = CameraWorker("cam_test", factory, db, tmp / "media", {"save_thumbnail": False}, {}, 10.0, 960,
                         msgs.append)
        t0 = time.time()
        crashed = ""
        try:
            w.start(src, loop=False)
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            crashed = repr(e)
        st = w.status_dict()
        w.stop()
        n_ev = db.list_events()[1]
        rows.append({"tinh_huong": name, "trang_thai": st["state"], "loi": (st.get("error") or "")[:80],
                     "thong_bao_ws": ",".join(sorted({m.get("state", m["type"]) for m in msgs})),
                     "su_kien_nga": n_ev, "crash": crashed or "không", "thoi_gian_s": round(time.time() - t0, 1)})
        print(rows[-1])
    return rows


# ---------------------------------------------------------------- B. biến đổi hình ảnh
def tf_dark(img, rng):
    x = (img.astype(np.float32) / 255.0) ** 2.5 * 0.35 * 255
    x += rng.normal(0, 4, img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def tf_rotate(deg):
    def f(img, rng):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return f


def frames_of(v: Path):
    return list(video_frames(v))


def make_condition(name: str, v: Path, rng, partner: Path | None = None):
    fr = frames_of(v)
    if name == "goc":
        return fr
    if name == "thieu_sang":
        return [(t, tf_dark(i, rng)) for t, i in fr]
    if name.startswith("nghieng_"):
        f = tf_rotate(int(name.split("_")[1]))
        return [(t, f(i, rng)) for t, i in fr]
    if name == "fps_dao_dong":
        keep = rng.random(len(fr)) > 0.4
        keep[0] = True
        return [x for x, k in zip(fr, keep) if k]
    if name == "ra_khoi_khung":
        out = []
        for j, (t, i) in enumerate(fr):
            i = i.copy()
            if j > len(fr) // 2:
                i[:, : i.shape[1] // 2] = 0
            out.append((t, i))
        return out
    if name == "canh_tinh":
        bg = cv2.GaussianBlur(fr[0][1], (0, 0), 25)
        fps = 30.0
        return [(k / fps, bg.copy()) for k in range(int(8 * fps))]
    if name == "hai_nguoi" and partner is not None:
        # chồng mờ 50/50 hai clip → hai người cùng xuất hiện, có lúc chồng lấn
        pf = frames_of(partner)
        n = min(len(fr), len(pf))
        out = []
        for j in range(n):
            a, b = fr[j][1], pf[j][1]
            b = cv2.resize(b, (a.shape[1], a.shape[0]))
            out.append((fr[j][0], cv2.addWeighted(a, 0.5, b, 0.5, 0)))
        return out
    return fr


def run_pipeline(pipe: FallPipeline, frames, target: float) -> tuple[list, float]:
    """Chạy pipeline thật; ghi log mọi lượt suy luận (track, t, p, unknown) để thay preset không cần chạy lại pose."""
    log: list[tuple[int, float, float | None, bool]] = []
    orig = pipe.engine.update

    def spy(tid, t, p, unknown=False):
        log.append((tid, t, p, unknown))
        return orig(tid, t, p, unknown)
    pipe.engine.update = spy
    pipe.reset()
    last = -1e9
    n_unknown_frames = n_frames = 0
    try:
        for t, img in frames:
            if t - last < 0.8 / target:
                continue
            last = t
            r = pipe.process(img, t)
            n_frames += 1
            n_unknown_frames += int(any(tv.state == "UNKNOWN" for tv in r.tracks))
    finally:
        pipe.engine.update = orig
    return log, n_unknown_frames / max(n_frames, 1)


def alerts_for(log, cfg: EngineConfig) -> int:
    by: dict[int, list] = {}
    for tid, t, p, u in log:
        by.setdefault(tid, []).append((t, p, u))
    n = 0
    for seq in by.values():
        ts = [s[0] for s in seq]
        ps = [0.0 if s[1] is None else s[1] for s in seq]
        un = [s[2] or s[1] is None for s in seq]
        n += len(run_engine(ts, ps, un, cfg))
    return n


def image_conditions() -> list[dict]:
    cfg, pose_cfg = load_yaml("alerts"), load_yaml("dataset")["pose"]
    pipe = FallPipeline.from_config(cfg, pose_cfg)
    mc = json.loads((resolve(cfg["model_dir"]) / "config.json").read_text(encoding="utf-8"))
    presets = {k: EngineConfig.from_dict({**mc["engine"], "threshold": v["threshold"], "confirm_k": v["confirm_k"],
                                          "reset_threshold": min(mc["engine"]["reset_threshold"], v["threshold"])})
               for k, v in mc.get("operating_points", {"mac_dinh": mc["engine"]}).items()}
    sp = json.loads((ROOT / "data" / "splits" / "urfall_split.json").read_text(encoding="utf-8"))["split"]
    test = sorted(g for g, s in sp.items() if s == "test")
    falls = [VID / f"{n}.mkv" for n in test if n.startswith("fall")]
    adls = [VID / f"{n}.mkv" for n in test if n.startswith("adl")]
    target = float(cfg.get("target_fps", 10))
    rows = []
    for cond in ("goc", "thieu_sang", "nghieng_15", "nghieng_30", "fps_dao_dong", "ra_khoi_khung",
                 "canh_tinh", "hai_nguoi"):
        rng = np.random.default_rng(0)
        res = {k: {"fall_hit": 0, "adl_alarm": 0} for k in presets}
        unk, crashed = [], ""
        t0 = time.time()
        try:
            clips = ([(v, 1) for v in falls] + [(v, 0) for v in adls]) if cond != "canh_tinh" else \
                [(v, 0) for v in falls + adls]
            for j, (v, lab) in enumerate(clips):
                # ngã + ADL → vẫn là clip ngã; ADL + ADL khác → vẫn là clip không ngã
                partner = (adls[j % len(adls)] if lab == 1 else adls[(j + 1) % len(adls)]) \
                    if cond == "hai_nguoi" else None
                frames = make_condition(cond, v, rng, partner)
                lab_eff = lab
                log, u = run_pipeline(pipe, frames, target)
                unk.append(u)
                for k, ec in presets.items():
                    a = alerts_for(log, ec)
                    if lab_eff == 1:
                        res[k]["fall_hit"] += int(a > 0)
                    else:
                        res[k]["adl_alarm"] += int(a > 0)
        except Exception as e:  # noqa: BLE001
            crashed = repr(e)
        n_fall = 0 if cond == "canh_tinh" else len(falls)
        n_neg = len(falls) + len(adls) if cond == "canh_tinh" else len(adls)
        for k, r in res.items():
            rows.append({"dieu_kien": cond, "preset": k, "nga_bat_duoc": f"{r['fall_hit']}/{n_fall}",
                         "adl_bao_nham": f"{r['adl_alarm']}/{n_neg}" if n_neg else "—",
                         "ty_le_frame_unknown": round(float(np.mean(unk)) if unk else 0, 3),
                         "crash": crashed or "không", "thoi_gian_s": round(time.time() - t0, 1)})
            print(rows[-1], flush=True)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = source_failures()
    b = image_conditions()
    (OUT / "robustness.json").write_text(json.dumps({"nguon": a, "hinh_anh": b}, indent=1, ensure_ascii=False),
                                         encoding="utf-8")
    with open(OUT / "robustness.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b[0].keys()))
        w.writeheader()
        w.writerows(b)
    with open(OUT / "robustness_sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(a[0].keys()))
        w.writeheader()
        w.writerows(a)
    print("→ reports/metrics/robustness*.csv")


if __name__ == "__main__":
    main()
