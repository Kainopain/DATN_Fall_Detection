"""Công cụ gán nhãn thời gian té ngã (mục 8.1–8.2 tài liệu định hướng).

Mỗi người gán nhãn ĐỘC LẬP với tên riêng; KHÔNG hiển thị nhãn của tác giả dataset hay
dự đoán của mô hình (tránh thiên lệch). Kết quả: data/labels/<reviewer>/{events,clips}.csv

    python scripts/label_tool.py --reviewer an                  # các clip UR Fall thuộc tập test
    python scripts/label_tool.py --reviewer binh --split all    # toàn bộ 70 clip UR Fall
    python scripts/label_tool.py --reviewer an --clips fall-05 adl-02
    python scripts/label_tool.py --reviewer an --videos D:/fallvision/f_raw_b_1/*.mp4

Phím tắt (cửa sổ video phải đang được chọn):
    A / ←   lùi 1 frame         D / →   tiến 1 frame
    J       lùi 10 frame        L       tiến 10 frame          SPACE  phát / dừng
    O       onset  = frame hiện tại     Shift+O  onset  = unknown (bị khuất)
    I       impact = frame hiện tại     Shift+I  impact = unknown
    E       end    = frame hiện tại     Shift+E  end    = unknown
    X       xóa các mốc của sự kiện đang đánh
    N       chốt sự kiện đang đánh và đánh sự kiện ngã tiếp theo (clip có nhiều lần ngã)
    1 / 2 / 3   nhãn clip FALL / NON_FALL / UNCERTAIN
    T       nhập ghi chú (gõ ở cửa sổ terminal)
    S       lưu clip này (kiểm tra hợp lệ) và sang clip tiếp theo
    B       quay lại clip trước          Q / Esc  lưu (nếu hợp lệ) và thoát
    H       in lại hướng dẫn

Quy tắc (mục 8.2): onset = frame đầu tiên thấy chuyển động mất cân bằng dẫn tới ngã;
impact = frame đầu tiên chạm nền/vật đỡ rõ ràng; end = frame kết thúc chuyển động rơi.
Bị khuất → unknown, không đoán.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT  # noqa: E402
from src.dataset import urfall  # noqa: E402
from src.labels.schema import (UNKNOWN, ClipLabel, Event, ReviewerLabels,  # noqa: E402
                               frame_to_seconds)

WIN = "Gan nhan te nga"
KEY_LEFT, KEY_RIGHT = (2424832, 65361), (2555904, 65363)
DISPLAY_H = 600
COLORS = {"onset": (0, 220, 255), "impact": (40, 40, 230), "end": (230, 160, 40)}


@dataclass
class ClipSource:
    clip_id: str
    source: str           # "urfall" hoặc đường dẫn video
    frames: list = field(default_factory=list)
    fps: float = 30.0

    def load(self) -> None:
        if self.frames:
            return
        if self.source == "urfall":
            self.frames = [img for _, img in urfall.iter_frames(self.clip_id)]
            self.fps = urfall.FPS
        else:
            cap = cv2.VideoCapture(self.source)
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                self.frames.append(img)
            cap.release()
        if not self.frames:
            raise IOError(f"Không đọc được frame nào từ {self.clip_id}")


@dataclass
class EditState:
    clip_label: Optional[str] = None
    done: list[Event] = field(default_factory=list)
    onset: object = None
    impact: object = None
    end: object = None
    notes: str = ""

    def current_event(self, clip_id: str) -> Optional[Event]:
        if self.onset is None and self.impact is None and self.end is None:
            return None
        return Event(clip_id, self.onset, self.impact, self.end, notes=self.notes)

    def clear_current(self) -> None:
        self.onset = self.impact = self.end = None


def clip_list(a) -> list[ClipSource]:
    if a.videos:
        paths = [p for pat in a.videos for p in (glob.glob(pat) or [pat])]
        return [ClipSource(Path(p).stem, str(Path(p).resolve())) for p in sorted(paths)]
    if a.clips:
        return [ClipSource(c, "urfall") for c in a.clips]
    seqs = urfall.available_sequences()
    if a.split != "all":
        sp = json.loads((ROOT / "data" / "splits" / "urfall_split.json").read_text(encoding="utf-8"))["split"]
        seqs = [s for s in seqs if sp.get(s) == a.split]
    # Trộn thứ tự cố định (seed 0) để fall/adl xen kẽ, người gán không đoán trước được lớp → giảm thiên lệch
    random.Random(0).shuffle(seqs)
    return [ClipSource(s, "urfall") for s in seqs]


def render(clip: ClipSource, k: int, st: EditState, idx: int, total: int, msg: str) -> np.ndarray:
    img = clip.frames[k]
    h, w = img.shape[:2]
    scale = DISPLAY_H / h
    view = cv2.resize(img, (int(w * scale), DISPLAY_H), interpolation=cv2.INTER_LINEAR)
    W = view.shape[1]
    panel = np.full((150, W, 3), 28, np.uint8)
    n = len(clip.frames)
    f = k + 1
    put = lambda txt, y, c=(235, 235, 235), s=0.55: cv2.putText(panel, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, s,
                                                                 c, 1, cv2.LINE_AA)
    put(f"[{idx + 1}/{total}] {clip.clip_id}   frame {f}/{n}   t={(f - 1) / clip.fps:.2f}s   fps={clip.fps:g}", 22)
    put(f"Nhan clip: {st.clip_label or '-- (1=FALL 2=NON_FALL 3=UNCERTAIN)'}   "
        f"So su kien da chot: {len(st.done)}", 46)
    put(f"Su kien dang danh:  onset={st.onset}  impact={st.impact}  end={st.end}", 70,
        (0, 220, 255) if st.current_event(clip.clip_id) else (160, 160, 160))
    if st.notes:
        put(f"Ghi chu: {st.notes[:90]}", 92, (180, 180, 180), 0.45)
    if msg:
        put(msg[:110], 114, (80, 80, 255) if msg.startswith("LOI") else (120, 220, 120), 0.5)
    # timeline
    y0, x0, x1 = 128, 10, W - 10
    cv2.line(panel, (x0, y0), (x1, y0), (110, 110, 110), 2)
    xf = lambda fr: int(x0 + (fr - 1) / max(n - 1, 1) * (x1 - x0))
    for ev in st.done:
        for m in ("onset", "impact", "end"):
            v = getattr(ev, m)
            if isinstance(v, int):
                cv2.line(panel, (xf(v), y0 - 7), (xf(v), y0 + 7), (150, 150, 150), 2)
    for m in ("onset", "impact", "end"):
        v = getattr(st, m)
        if isinstance(v, int):
            cv2.line(panel, (xf(v), y0 - 10), (xf(v), y0 + 10), COLORS[m], 3)
    cv2.circle(panel, (xf(f), y0), 6, (255, 255, 255), -1)
    return np.vstack([view, panel])


def load_existing(rl: ReviewerLabels, clip_id: str) -> EditState:
    st = EditState()
    if clip_id in rl.clips:
        st.clip_label = rl.clips[clip_id].clip_label
        st.notes = rl.clips[clip_id].notes
        st.done = [Event(e.clip_id, e.onset, e.impact, e.end, notes=e.notes)
                   for e in rl.events.get(clip_id, [])]
    return st


def try_save(rl: ReviewerLabels, clip: ClipSource, st: EditState) -> str:
    if st.clip_label is None:
        return "LOI: chua chon nhan clip (1/2/3)"
    events = list(st.done)
    cur = st.current_event(clip.clip_id)
    if cur is not None:
        events.append(cur)
    cl = ClipLabel(clip.clip_id, st.clip_label, clip.fps, len(clip.frames), clip.source, notes=st.notes)
    try:
        rl.set_clip(cl, events)
    except ValueError as e:
        return f"LOI: {e}"
    rl.save()
    return ""


HELP = __doc__[__doc__.index("Phím tắt"):]


def main() -> None:
    ap = argparse.ArgumentParser(description="Gán nhãn onset/impact/end (mục 8.2)")
    ap.add_argument("--reviewer", required=True, help="tên người gán nhãn (không dấu, không khoảng trắng)")
    ap.add_argument("--split", default="test", choices=["test", "val", "train", "all"])
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--videos", nargs="*", help="đường dẫn/glob video (clip_id = tên file)")
    ap.add_argument("--skip-done", action="store_true", help="bỏ qua clip đã gán")
    a = ap.parse_args()
    if not a.reviewer.replace("_", "").replace("-", "").isalnum():
        sys.exit("Tên reviewer chỉ gồm chữ/số/_/-")

    rl = ReviewerLabels.load(a.reviewer)
    clips = clip_list(a)
    if a.skip_done:
        clips = [c for c in clips if c.clip_id not in rl.clips]
    if not clips:
        sys.exit("Không còn clip nào cần gán.")
    print(f"Người gán: {a.reviewer} — {len(clips)} clip — lưu tại {rl.folder}")
    print(HELP)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    idx = 0
    while 0 <= idx < len(clips):
        clip = clips[idx]
        clip.load()
        st = load_existing(rl, clip.clip_id)
        k, playing, msg = 0, False, ("Da co nhan truoc do - dang sua" if clip.clip_id in rl.clips else "")
        nxt = None
        while nxt is None:
            cv2.imshow(WIN, render(clip, k, st, idx, len(clips), msg))
            key = cv2.waitKeyEx(int(1000 / clip.fps) if playing else 0)
            if key == -1:
                if playing:
                    k = min(k + 1, len(clip.frames) - 1)
                    playing = k < len(clip.frames) - 1
                continue
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")
            ch = chr(key) if 0 <= key < 256 else ""  # giữ chữ hoa (Shift+O/I/E = unknown)
            n = len(clip.frames)
            f = k + 1
            msg = ""
            if key in KEY_LEFT or ch == "a":
                k = max(k - 1, 0)
            elif key in KEY_RIGHT or ch == "d":
                k = min(k + 1, n - 1)
            elif ch == "j":
                k = max(k - 10, 0)
            elif ch == "l":
                k = min(k + 10, n - 1)
            elif ch == " ":
                playing = not playing
            elif ch in ("o", "i", "e"):
                setattr(st, {"o": "onset", "i": "impact", "e": "end"}[ch], f)
            elif ch in ("O", "I", "E"):
                setattr(st, {"O": "onset", "I": "impact", "E": "end"}[ch], UNKNOWN)
            elif ch == "x":
                st.clear_current()
            elif ch == "n":
                cur = st.current_event(clip.clip_id)
                errs = cur.errors(n) if cur else ["chua danh moc nao"]
                if errs:
                    msg = "LOI: " + "; ".join(errs)
                else:
                    st.done.append(cur)
                    st.clear_current()
                    msg = f"Da chot su kien {len(st.done)}"
            elif ch in ("1", "2", "3"):
                st.clip_label = {"1": "FALL", "2": "NON_FALL", "3": "UNCERTAIN"}[ch]
            elif ch == "t":
                print(f"\n[{clip.clip_id}] Nhập ghi chú (Enter để giữ nguyên '{st.notes}'): ", end="", flush=True)
                txt = input().strip()
                if txt:
                    st.notes = txt
            elif ch == "h":
                print(HELP)
            elif ch in ("s", "b", "q") or key == 27:
                if ch == "b":
                    nxt = idx - 1
                    break
                err = try_save(rl, clip, st)
                if err and ch == "s":
                    msg = err
                    print(err)
                    continue
                if err:  # thoát khi clip chưa hợp lệ → không lưu clip này
                    print(f"Clip {clip.clip_id} chưa lưu: {err}")
                else:
                    evs = rl.events.get(clip.clip_id, [])
                    desc = ", ".join(f"onset={e.onset} impact={e.impact} end={e.end} "
                                     f"(impact {frame_to_seconds(e.impact, clip.fps)} s)" for e in evs)
                    print(f"✓ {clip.clip_id}: {st.clip_label} {desc}")
                nxt = idx + 1 if ch == "s" else len(clips)
        idx = nxt
        clip.frames = []  # giải phóng bộ nhớ
    cv2.destroyAllWindows()
    print(f"Đã lưu: {rl.folder / 'events.csv'} ({sum(len(v) for v in rl.events.values())} sự kiện, "
          f"{len(rl.clips)} clip)")


if __name__ == "__main__":
    main()
