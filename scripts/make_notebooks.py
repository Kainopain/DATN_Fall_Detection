"""Sinh và chạy 3 notebook (kết quả được nhúng sẵn để đọc không cần chạy lại):

    notebooks/01_eda.ipynb          thống kê dữ liệu, thời lượng, tỷ lệ mất pose, phân bố nhãn window
    notebooks/02_pose_audit.ipynb   ảnh skeleton lúc đứng / ngã / nằm, confidence theo khớp
    notebooks/03_results.ipynb      bảng thí nghiệm, nhiều seed, mô hình triển khai, lỗi

    python scripts/make_notebooks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'axes.grid': True,
                     'grid.color': '#e1e0d9', 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE = '#2a78d6', '#eb6834'
pd.set_option('display.width', 160)"""

EDA = [
    ("md", "# 01 — EDA dữ liệu\nThống kê các clip đã chuẩn hóa trong `data/manifest.csv` (FallVision + UR Fall) và "
           "tensor cửa sổ `data/processed/`. Mục tiêu: hiểu quy mô, cân bằng lớp, chất lượng pose trước khi huấn luyện."),
    ("code", SETUP),
    ("code", "m = pd.read_csv(ROOT / 'data/manifest.csv')\n"
             "print(m.groupby(['source', 'label']).agg(clips=('id', 'count'), giay=('duration_s', 'sum'),"
             " tb_giay=('duration_s', 'mean')).round(1))\n"
             "print('\\nSplit theo nhóm:'); print(pd.crosstab(m.split, m.label))"),
    ("code", "m['ti_le_mat_pose'] = m.frames_without_person / m.n_frames\n"
             "srcs = [s for s in ('fallvision', 'urfall') if (m.source == s).any()]\n"
             "fig, ax = plt.subplots(len(srcs), 2, figsize=(10, 3.2 * len(srcs)), squeeze=False)\n"
             "for r, s in enumerate(srcs):\n"
             "    d = m[m.source == s]\n"
             "    for lab, c in [('FALL', ORANGE), ('NON_FALL', BLUE)]:\n"
             "        ax[r, 0].hist(d[d.label == lab].duration_s.clip(upper=15), bins=30, alpha=.75, color=c, label=lab)\n"
             "        ax[r, 1].hist(d[d.label == lab].ti_le_mat_pose, bins=20, alpha=.75, color=c, label=lab)\n"
             "    ax[r, 0].axvline(2.0, color='#52514e', ls='--', lw=1); ax[r, 0].text(2.05, ax[r, 0].get_ylim()[1]*.9, 'cửa sổ 2 s', fontsize=8)\n"
             "    ax[r, 0].set_title(f'{s}: thời lượng clip (giây, cắt ở 15)'); ax[r, 1].set_title(f'{s}: tỷ lệ frame không có người')\n"
             "    ax[r, 0].legend()\n"
             "plt.tight_layout()\n"
             "for s in srcs:\n"
             "    d = m[m.source == s]; T = 2.0\n"
             "    print(s, 'clip ngắn hơn cửa sổ 2 s:', int((d.duration_s < T - 0.1).sum()), '/', len(d))"),
    ("md", "**Nhận xét.** *FallVision*: clip rất ngắn (trung vị ngã ≈ 2,9 s, không ngã ≈ 3,8 s) — khoảng 12% clip "
           "ngắn hơn cửa sổ 2 s nên không thể đánh giá bằng mô hình theo cửa sổ. *UR Fall*: clip ngã trung bình "
           "3,3 s; ADL tổng ≈ 4,9 phút — quá ít để đo báo động giả/giờ. Nhiều clip ngã UR Fall mất pose sau khi "
           "chạm sàn (người nằm sát mép dưới khung)."),
    ("code", "cv = pd.read_csv(ROOT / 'reports/metrics/fallvision_convert_log.csv')\n"
             "print('FallVision — kết quả làm sạch:'); print(cv.status.value_counts())\n"
             "audit = json.loads((ROOT / 'reports/metrics/fallvision_csv_audit.json').read_text(encoding='utf-8'))\n"
             "rpf = {int(k) // 17: v for k, v in audit['rows_per_frame_hist'].items()}\n"
             "print('\\nSố người trong một frame (theo số frame):', rpf)\n"
             "print('Tệp có frame ≥ 2 người:', audit['files_with_more_than_17_rows_in_a_frame'], '/', audit['files'])"),
    ("code", "from src.dataset.windows import WindowSet\n"
             "for ds in ('fallvision', 'urfall'):\n"
             "  for T in (20, 30):\n"
             "    p = ROOT / f'data/processed/{ds}_T{T}_s3.npz'\n"
             "    if not p.exists(): continue\n"
             "    ws = WindowSet.load(p)\n"
             "    u = ws.valid >= 0.6\n"
             "    print(f'{ds} T={T}: {len(ws.y)} window | dương {int((ws.y==1).sum())} | âm {int((ws.y==0).sum())} | '\n"
             "          f'chỉ nhãn clip/bỏ qua {int((ws.y==-1).sum())} | UNKNOWN (valid<0.6) {int((~u).sum())}')"),
    ("md", "Hai đặc trưng động học chính trên UR Fall (có nhãn window theo onset/impact):"),
    ("code", "ws = WindowSet.load(ROOT / 'data/processed/urfall_T20_s3.npz')\n"
             "from src.features.window import SCALAR_IDX\n"
             "u = ws.valid >= 0.6\n"
             "vy = ws.X[..., SCALAR_IDX['v_hip_y']].max(1)\n"
             "from src.models.rules import angle_from_features\n"
             "ang = angle_from_features(ws.X)[:, -1]\n"
             "fig, ax = plt.subplots(figsize=(6, 4))\n"
             "for lab, c, name in [(0, BLUE, 'window âm'), (1, ORANGE, 'window ngã')]:\n"
             "    k = u & (ws.y == lab)\n"
             "    ax.scatter(vy[k], ang[k], s=12, alpha=.6, color=c, label=name)\n"
             "ax.set_xlabel('Vận tốc hông đi xuống lớn nhất (thân/giây)'); ax.set_ylabel('Góc thân cuối window (độ)')\n"
             "ax.legend(); ax.set_title('Hai đặc trưng động học chính tách lớp khá rõ nhưng có chồng lấn')"),
]

AUDIT = [
    ("md", "# 02 — Rà soát chất lượng pose\nUR Fall: YOLO26n-pose trích từ video — kiểm tra skeleton ở các pha đứng / "
           "đang ngã / sau ngã, và confidence theo khớp (ảnh audit: `reports/figures/pose_audit/urfall/`). "
           "FallVision: keypoint YOLOv7-pose có sẵn, không có video → xem dải skeleton cuối notebook."),
    ("code", SETUP + "\nimport cv2\nfrom src.dataset import urfall\nfrom src.dataset.io import load_sequence\n"
             "from src.common.draw import draw_pose\nfrom src.common.keypoints import COCO_KEYPOINTS"),
    ("code", "labels = urfall.load_labels()\n"
             "def show(seq_id, frames):\n"
             "    s = load_sequence(ROOT / f'data/interim/urfall/pose/{seq_id}.npz')\n"
             "    frames = [min(n, len(s)) for n in frames]\n"
             "    imgs = {n: im for n, im in urfall.iter_frames(seq_id) if n in frames}\n"
             "    fig, ax = plt.subplots(1, len(frames), figsize=(3.2 * len(frames), 2.8))\n"
             "    for a, n in zip(ax, frames):\n"
             "        im = imgs[n].copy(); draw_pose(im, s.kp[n - 1], s.conf[n - 1])\n"
             "        a.imshow(im[..., ::-1]); a.axis('off')\n"
             "        a.set_title(f'{seq_id} #{n} conf={s.conf[n-1].mean():.2f}', fontsize=8)\n"
             "    plt.tight_layout()\n"
             "for sid in ('fall-01', 'fall-10', 'fall-20'):\n"
             "    l = labels[sid]\n"
             "    show(sid, [max(1, l.onset_frame - 20), l.onset_frame, l.impact_frame, min(l.impact_frame + 20, l.n_labeled)])"),
    ("code", "show('adl-01', [10, 60, 110, 160])"),
    ("code", "rows = []\n"
             "for p in sorted((ROOT / 'data/interim/urfall/pose').glob('*.npz')):\n"
             "    s = load_sequence(p); l = labels[s.seq_id]\n"
             "    if l.label == 1 and l.impact_frame:\n"
             "        pre, post = s.conf[: l.onset_frame - 1], s.conf[l.impact_frame - 1:]\n"
             "        rows.append({'seq': s.seq_id, 'conf_truoc_nga': pre.mean(), 'conf_sau_cham_san': post.mean(),\n"
             "                     'mat_nguoi_sau_cham_san': float((post.max(1) == 0).mean())})\n"
             "d = pd.DataFrame(rows); print(d.describe().round(3))"),
    ("md", "**Nhận xét.** Confidence trung bình giảm từ ≈ 0,91 (trước ngã) xuống ≈ 0,33 sau khi chạm sàn; "
           "trung bình ≈ 49% frame sau chạm sàn không phát hiện được người — đây là "
           "nguyên nhân chính của FN (window thành UNKNOWN). Hướng cải thiện: góc camera cao hơn, "
           "checkpoint pose lớn hơn (yolo26m bắt được 16/38 frame nằm so với 8/38 của bản n, nhưng chậm 4×), "
           "hoặc fine-tune pose trên ảnh người nằm."),
    ("code", "allc = np.concatenate([load_sequence(p).conf for p in (ROOT / 'data/interim/urfall/pose').glob('*.npz')])\n"
             "allc = allc[allc.max(1) > 0]\n"
             "fig, ax = plt.subplots(figsize=(8, 3))\n"
             "ax.bar(range(17), allc.mean(0), color=BLUE)\n"
             "ax.set_xticks(range(17), COCO_KEYPOINTS, rotation=60, ha='right', fontsize=8)\n"
             "ax.set_title('Confidence trung bình theo khớp (frame có người)'); plt.tight_layout()"),
    ("md", "### FallVision — skeleton theo thời gian (4 clip ngã, 4 clip không ngã, chọn ngẫu nhiên seed 0)\n"
           "Kiểm tra: trục y đúng chiều (đầu ở trên), bám đúng một người. Nhận xét: clip không ngã phần lớn "
           "đứng/ngồi gần như yên — âm tính \"dễ\", khác ADL của UR Fall (cúi, ngồi xổm, nằm xuống)."),
    ("code", "from IPython.display import Image, display\n"
             "p = ROOT / 'reports/figures/pose_audit/fallvision/skeleton_strips.png'\n"
             "display(Image(filename=str(p), width=900)) if p.exists() else print('chạy scripts/audit_fallvision_pose.py')"),
]

RESULTS = [
    ("md", "# 03 — Kết quả thí nghiệm\nTất cả số liệu đọc từ `reports/` (sinh bởi `scripts/run_experiments.py`, "
           "`scripts/train.py`, `scripts/benchmark.py`). Không có số nào được nhập tay."),
    ("code", SETUP),
    ("code", "e = pd.read_csv(ROOT / 'reports/experiments.csv')\n"
             "cols = ['name','ev_precision','ev_recall','ev_f1','ev_f1_ci95','tp','fn','fp','tn','fa_per_hour',"
             "'delay_median_s','win_f1','win_auprc','n_params','latency_ms']\n"
             "e[cols]"),
    ("code", "e[['name','dataset','evx_f1','clip_auprc','ext_precision','ext_recall','ext_f1','ext_tp_fn_fp_tn','fvtest_f1']]"),
    ("md", "### V2 hard-negative (mục 6.4) — test UR Fall, CV 5 fold theo chuỗi"),
    ("code", "p = ROOT / 'reports/hard_negative.csv'\npd.read_csv(p) if p.exists() else 'chưa chạy'"),
    ("code", "cfg = json.loads((ROOT / 'models/gru/latest/config.json').read_text(encoding='utf-8'))\n"
             "print('Ngưỡng triển khai:', cfg['engine'], '| chọn bằng:', cfg.get('engine_selection'))\n"
             "pd.DataFrame({k: v['event'] for k, v in cfg['metrics'].items()}).T[['tp','fn','fp','tn','precision','recall','f1','false_alarms_per_hour','delay_median_s']]"),
    ("code", "b = ROOT / 'reports/metrics/benchmark.json'\n"
             "json.loads(b.read_text(encoding='utf-8'))['summary'] if b.exists() else 'chưa benchmark'"),
    ("code", "f = ROOT / 'reports/error_analysis.csv'\npd.read_csv(f) if f.exists() else None"),
    ("code", "from IPython.display import Image, display\n"
             "for p in sorted((ROOT / 'reports/figures').glob('*.png')):\n"
             "    print(p.name); display(Image(filename=str(p), width=640))"),
]


def build(name: str, cells) -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    NB.mkdir(exist_ok=True)
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB)}})
    nbf.write(nb, NB / name)
    print("→", (NB / name).relative_to(ROOT))


if __name__ == "__main__":
    which = sys.argv[1:] or ["01", "02", "03"]
    if "01" in which:
        build("01_eda.ipynb", EDA)
    if "02" in which:
        build("02_pose_audit.ipynb", AUDIT)
    if "03" in which:
        build("03_results.ipynb", RESULTS)
