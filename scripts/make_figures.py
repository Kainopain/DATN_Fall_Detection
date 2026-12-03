"""Vẽ biểu đồ cho báo cáo từ reports/metrics + models/<model>/latest.

    python scripts/make_figures.py

Đầu ra: reports/figures/*.png và reports/error_analysis.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import ROOT, load_yaml, resolve  # noqa: E402

REP = ROOT / "reports"
FIG = REP / "figures"
MET = REP / "metrics"

# Bảng màu tham chiếu (light) — thứ tự cố định, không xoay vòng
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})

LABELS = {
    "rules_T20": "B0 Luật (T=20)", "rules_T30": "B0 Luật (T=30)", "mlp_T20": "B1 MLP (T=20)",
    "mlp_T30": "B1 MLP (T=30)", "rf_T20": "B1 RF (T=20)", "gru_all_T20": "M1 GRU (T=20)",
    "gru_coords_T20": "GRU chỉ tọa độ", "gru_novel_T20": "GRU bỏ vận tốc", "gru_all_T30": "M1 GRU (T=30)",
    "tcn_all_T20": "M2 TCN (T=20)", "gru_all_T20_s5": "M1 GRU (T=20, stride 5)",
    "mlp_T20_s5": "B1 MLP (T=20, stride 5)", "gru_all_T20_randomsplit": "GRU split ngẫu nhiên (rò rỉ)",
}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_rows() -> list[dict]:
    p = REP / "experiments.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_event_f1(rows, col="ev_f1", ci_col="ev_f1_ci95", fname="01_event_f1_comparison.png", title=None):
    rows = [r for r in rows if r["split"] == "group" and not np.isnan(_f(r.get(col)))]
    if not rows:
        return
    rows.sort(key=lambda r: _f(r[col]))
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.2))
    y = np.arange(len(rows))
    f1 = np.array([_f(r[col]) for r in rows])
    lo, hi = [], []
    for r, v in zip(rows, f1):
        ci = (r.get(ci_col) or "").strip("[]").split(",") if ci_col else []
        if len(ci) != 2 and col == "ext_f1":  # KTC external nằm trong JSON chi tiết
            jp = MET / f"{r['name']}.json"
            if jp.exists():
                ci = json.loads(jp.read_text(encoding="utf-8")).get("external_urfall", {}).get("f1_ci95", [])
        a, b = (_f(ci[0]), _f(ci[1])) if len(ci) == 2 else (v, v)
        lo.append(max(v - a, 0))
        hi.append(max(b - v, 0))
    ax.barh(y, f1, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    if any(h > 0 for h in hi):
        ax.errorbar(f1, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for yi, v, h in zip(y, f1, hi):
        ax.text(v + h + 0.015, yi, f"{v:.2f}", va="center", ha="left", color=INK2, fontsize=9)
    ax.set_yticks(y, [LABELS.get(r["name"], r["name"]) for r in rows])
    ax.set_xlim(0, 1.12)
    has_ci = any(h > 0 for h in hi)
    ax.set_xlabel("F1 cấp sự kiện" + (" (thanh lỗi = KTC 95% bootstrap theo clip)" if has_ci else ""))
    if title is None:
        ds = rows[0].get("dataset") or ("urfall" if rows[0].get("mode") == "cv" else "")
        title = ("So sánh mô hình — F1 (UR Fall, CV 5 fold theo chuỗi)" if ds == "urfall" else
                 "So sánh mô hình — F1 cấp clip (FallVision, CV 5 fold theo archive)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def detail(name: str, suffix: str) -> Path:
    """Ưu tiên kết quả external UR Fall (khi model train trên FallVision) — nơi có nhãn thời gian."""
    ext = MET / f"{name}_external_{suffix}"
    return ext if ext.exists() else MET / f"{name}_{suffix}"


def is_external() -> bool:
    return (MET / "gru_all_T20_external_clips.csv").exists()


def failure_source() -> tuple[Path, str, str]:
    """Nguồn per-clip cho phân tích lỗi — ưu tiên cách tiếp cận đang triển khai (C2: FallVision + UR Fall,
    θ hiệu chỉnh UR Fall; mỗi clip UR Fall test 1 lần trong CV theo chuỗi)."""
    c2 = MET / "hard_negative_C2_fallvision_plus_urfall_urcal_clips.csv"
    if c2.exists():
        return c2, "c2", "C2 FallVision+UR Fall, θ hiệu chỉnh — test UR Fall CV theo chuỗi"
    p = detail("gru_all_T20", "clips.csv")
    return p, ("external" if "external" in p.name else "cv"), \
        ("GRU train FallVision — external UR Fall" if "external" in p.name else "GRU CV")


def fig_pr(rows):
    from sklearn.metrics import average_precision_score
    names = [n for n in ("rules_T20", "mlp_T20", "rf_T20", "gru_all_T20", "tcn_all_T20")
             if detail(n, "windows.npz").exists()]
    if not names:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for i, n in enumerate(names):
        z = np.load(detail(n, "windows.npz"))
        y, p = z["y"].astype(int), z["p"]
        if y.sum() == 0:
            continue
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, color=SERIES[i], label=f"{LABELS[n]}  AUPRC={average_precision_score(y, p):.2f}")
    base = float(np.mean(y))
    ax.axhline(base, color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.99, base + 0.02, f"tỷ lệ dương = {base:.2f}", color=MUTED, fontsize=8, ha="right")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision–Recall cấp window" + (" — external UR Fall (train FallVision)"
                                                      if is_external() else " (hỗ trợ)"))
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.16), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "02_pr_curves_window.png", dpi=150)
    plt.close(fig)


def fig_confusion(final: dict):
    if not final:
        return
    keys = [k for k in ("test_fallvision", "test_urfall", "external_urfall") if k in final] or \
        [k for k in ("test",) if k in final]
    fig, axes = plt.subplots(1, len(keys), figsize=(max(5.6, 4.2 * len(keys)), 4.0), squeeze=False)
    for ax, k in zip(axes[0], keys):
        e = final[k]["event"]
        m = np.array([[e["tn"], e["fp_neg"]], [e["fn"], e["tp"]]])
        ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", SEQ[:5]))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=16, fontweight="bold",
                        color="#ffffff" if m[i, j] > m.max() * 0.6 else INK)
        ax.set_xticks([0, 1], ["Không cảnh báo", "Có cảnh báo"])
        ax.set_yticks([0, 1], ["Clip không ngã", "Clip ngã"])
        ax.grid(False)
        n = final[k].get("n_clips", "")
        ax.set_title({"test": "Tập test", "external_urfall": "External test (UR Fall)",
                      "test_fallvision": "Test FallVision", "test_urfall": "Test UR Fall"}[k] + f" ({n} clip)")
    fig.suptitle("Ma trận nhầm lẫn cấp clip — mô hình triển khai", x=0.02, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "03_confusion_matrix.png", dpi=150)
    plt.close(fig)


def fig_training(model_dir: Path):
    p = model_dir / "history.csv"
    if not p.exists():
        return
    with open(p, encoding="utf-8") as f:
        h = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in h]
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(ep, [_f(r["train_loss"]) for r in h], color=SERIES[0])
    axes[0].set_title("Train loss")
    axes[0].set_xlabel("Epoch")
    by_f1 = "val_event_f1" in h[0] and cfg.get("train", {}).get("checkpoint_metric") == "event_f1"
    if by_f1:
        axes[1].plot(ep, [_f(r["val_event_f1"]) for r in h], color=SERIES[0], label="F1 sự kiện (chọn checkpoint)")
        axes[1].plot(ep, [_f(r["val_auprc"]) for r in h], color=SERIES[1], linestyle="--", label="AUPRC")
        axes[1].legend(loc="center right", fontsize=8, frameon=False)
        axes[1].set_title("Validation: F1 sự kiện và AUPRC")
    else:
        axes[1].plot(ep, [_f(r["val_metric"]) for r in h], color=SERIES[0])
        axes[1].set_title("AUPRC trên validation (early stopping)")
    be = cfg.get("best_epoch")
    if be:
        axes[1].axvline(be, color=MUTED, linestyle="--", linewidth=1)
        axes[1].text(be, 0.02, f" epoch tốt nhất = {be}", color=INK2, fontsize=8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(FIG / "04_training_curves.png", dpi=150)
    plt.close(fig)


def fig_delay():
    p = detail("gru_all_T20", "clips.csv")
    if not p.exists():
        return
    with open(p, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["outcome"] == "TP" and r["t_impact"] not in ("", "None")]
    d = np.array([_f(r["first_alert"]) - _f(r["t_impact"]) for r in rows])
    d = d[np.isfinite(d)]
    if not len(d):
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.hist(d, bins=np.arange(np.floor(d.min() * 2) / 2 - 0.25, d.max() + 0.5, 0.25), color=SERIES[0],
            edgecolor=SURFACE, linewidth=2)
    med = float(np.median(d))
    top = ax.get_ylim()[1] * 1.18
    ax.set_ylim(0, top)
    ax.set_xlim(min(-0.75, d.min() - 0.3), max(2.6, d.max() + 0.3))
    ax.axvline(med, color=INK2, linestyle="--", linewidth=1)
    ax.text(med, top * 0.95, f" trung vị {med:.2f} s", color=INK2, fontsize=9, va="top")
    ax.axvline(2.0, color=MUTED, linewidth=1)
    ax.text(2.0, top * 0.95, " mục tiêu ≤ 2 s", color=MUTED, fontsize=8, va="top")
    ax.set_xlabel("Độ trễ cảnh báo t_alert − t_impact (giây; âm = trước khi chạm sàn)")
    ax.set_ylabel("Số sự kiện")
    ax.set_title(f"Phân bố độ trễ phát hiện — GRU (n={len(d)} sự kiện TP" +
                 (", external UR Fall)" if is_external() else ")"))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "05_detection_delay.png", dpi=150)
    plt.close(fig)


def fig_leakage(rows):
    # so sánh trên CÙNG dữ liệu UR Fall: CV theo chuỗi vs chia ngẫu nhiên theo window
    g = next((r for r in rows if r["name"] == "gru_all_T20_urfallcv"), None) or \
        next((r for r in rows if r["name"] == "gru_all_T20" and r.get("dataset", "urfall") == "urfall"), None)
    rnd = next((r for r in rows if r["name"] == "gru_all_T20_randomsplit"), None)
    if not g or not rnd:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    labels = ["Split theo nhóm\n(đúng)", "Split ngẫu nhiên\ntheo window (rò rỉ)"]
    vals = [_f(g["win_f1"]), _f(rnd["win_f1"])]
    ax.bar(labels, vals, width=0.5, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", color=INK2)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 cấp window")
    ax.set_title("Ảnh hưởng của rò rỉ dữ liệu khi chia tập")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "06_leakage_split.png", dpi=150)
    plt.close(fig)


def fig_timelines(model_dir: Path):
    """Xác suất theo thời gian cho vài clip test (ví dụ minh họa máy trạng thái)."""
    from src.dataset.windows import WindowSet
    from src.training.common import FallClassifier, predict_proba

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    pre = cfg["preprocess"]
    ds = ROOT / "data" / "processed" / f"urfall_T{pre['window']}_s{pre['stride']}.npz"
    if not ds.exists():
        return
    ws = WindowSet.load(ds)
    clf = FallClassifier(model_dir)
    p = predict_proba(clf.model, clf.scaler(ws.X[..., clf.feat_idx]))
    th = cfg["engine"]["threshold"]
    # CHỈ minh họa trên clip mô hình CHƯA thấy: train FallVision → mọi clip UR Fall (external);
    # train UR Fall → clip thuộc tập test
    if cfg.get("data") == "fallvision":
        test = list(range(len(ws.clips)))
        tag = "external (chưa thấy khi train)"
    else:  # "urfall" hoặc "mix" (FallVision + UR Fall) → clip UR Fall thuộc tập test
        sp = json.loads((ROOT / "data" / "splits" / "urfall_split.json").read_text(encoding="utf-8"))["split"]
        test = [i for i, c in enumerate(ws.clips) if sp.get(c["group"]) == "test"]
        tag = "clip tập test"
    falls = [i for i in test if ws.clips[i]["label"] == 1][:2]
    adls = [i for i in test if ws.clips[i]["label"] == 0][:2]
    picks = falls + adls
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 1, figsize=(7.5, 1.8 * len(picks)), sharex=False)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, picks):
        m = ws.clip == c
        t, pp, v = ws.t_end[m], p[m], ws.valid[m]
        unk = v < pre.get("min_valid_ratio", 0.6)
        ax.plot(t, np.where(unk, np.nan, pp), color=SERIES[0], marker="o", markersize=3)
        if unk.any():
            ax.scatter(t[unk], np.zeros(unk.sum()) + 0.02, marker="x", color=MUTED, s=18, label="UNKNOWN")
        ax.axhline(th, color=SERIES[7], linewidth=1, linestyle="--")
        info = ws.clips[c]
        if info.get("t_impact") is not None:
            ax.axvspan(info["t_onset"], info["t_impact"], color=GRID, alpha=0.8, linewidth=0)
            ax.text(info["t_onset"], 1.05, "onset→impact", fontsize=7, color=INK2)
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{info['clip_id']} ({'FALL' if info['label'] else 'ADL'}) — {tag}", fontsize=9)
        ax.set_ylabel("p(fall)")
    axes[-1].set_xlabel("Thời gian (giây) — đường đỏ: ngưỡng θ")
    fig.tight_layout()
    fig.savefig(FIG / "07_probability_timelines.png", dpi=150)
    plt.close(fig)


HN_LABELS = {
    "A_fallvision_only": "A. Chỉ FallVision",
    "A2_fallvision_only_urcal": "A2. Chỉ FallVision, θ hiệu chỉnh UR Fall",
    "B_urfall_only": "B. Chỉ UR Fall",
    "C_fallvision_plus_urfall": "C. FallVision + UR Fall",
    "C2_fallvision_plus_urfall_urcal": "C2. FallVision + UR Fall, θ hiệu chỉnh",
}


def fig_hard_negative():
    p = REP / "hard_negative.csv"
    if not p.exists():
        return
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[::-1]
    names = [HN_LABELS.get(r["variant"], r["variant"]) for r in rows]
    f1 = np.array([_f(r["ur_f1"]) for r in rows])
    ci = [r["ur_f1_ci95"].strip("[]").split(",") for r in rows]
    lo = [max(v - _f(c[0]), 0) for v, c in zip(f1, ci)]
    hi = [max(_f(c[1]) - v, 0) for v, c in zip(f1, ci)]
    fp = np.array([_f(r["fp_on_adl"]) for r in rows])
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(rows) + 1.6), sharey=True)
    axes[0].barh(y, f1, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    axes[0].errorbar(f1, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for yi, v, h in zip(y, f1, hi):
        axes[0].text(v + h + 0.015, yi, f"{v:.2f}", va="center", color=INK2, fontsize=9)
    axes[0].set_xlim(0, 1.1)
    axes[0].set_title("F1 sự kiện trên UR Fall (KTC 95%)")
    axes[1].barh(y, fp, height=0.6, color=SERIES[1], edgecolor=SURFACE, linewidth=2)
    for yi, v in zip(y, fp):
        axes[1].text(v + 0.5, yi, f"{int(v)}/40", va="center", color=INK2, fontsize=9)
    axes[1].set_xlim(0, 44)
    axes[1].set_title("Số clip ADL bị báo nhầm (trên 40)")
    axes[0].set_yticks(y, names)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.suptitle("V2 hard-negative — test UR Fall, CV 5 fold theo chuỗi (mỗi clip test 1 lần)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "09_hard_negative.png", dpi=150)
    plt.close(fig)


def fig_failure_cases():
    """Ảnh skeleton tại thời điểm then chốt của từng ca thất bại (FP: lúc cảnh báo; FN: lúc impact)."""
    import cv2

    from src.common.draw import draw_pose
    from src.dataset import urfall
    from src.dataset.io import load_sequence
    p, _, src_label = failure_source()
    if not p.exists():
        return
    with open(p, encoding="utf-8") as f:
        fails = [r for r in csv.DictReader(f) if r["outcome"] in ("FN", "FP")
                 and (ROOT / "data" / "interim" / "urfall" / "pose" / f"{r['clip_id']}.npz").exists()]
    if not fails:
        return
    n = len(fails)
    cols = 5
    rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.0 * cols, 2.6 * rows_))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, r in zip(axes, fails):
        t_key = _f(r["first_alert"]) if r["outcome"] == "FP" else _f(r["t_impact"])
        cache = ROOT / "data" / "interim" / "urfall" / "pose" / f"{r['clip_id']}.npz"
        if not cache.exists() or not np.isfinite(t_key):
            continue
        s = load_sequence(cache)
        num = int(round(t_key * urfall.FPS)) + 1
        num = min(max(num, 1), len(s))
        img = next((im for k, im in urfall.iter_frames(r["clip_id"]) if k == num), None)
        if img is None:
            continue
        img = img.copy()
        draw_pose(img, s.kp[num - 1], s.conf[num - 1])
        ax.imshow(img[..., ::-1])
        ax.set_title(f"{r['clip_id']} {r['outcome']}  t={t_key:.1f}s  maxp={_f(r['max_p']):.2f}", fontsize=8)
    fig.suptitle(f"Ca thất bại — {src_label} — FP: frame lúc cảnh báo; FN: frame lúc impact",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "08_failure_cases.png", dpi=130)
    plt.close(fig)


def error_analysis(model_dir: Path, rows):
    """Liệt kê tình huống thất bại (FN/FP) của GRU, cơ chế xác định từ dữ liệu + ghi chú rà soát thủ công.

    Ghi chú thủ công gắn với NGUỒN kết quả: reports/manual_review_notes_<external|cv>.csv —
    không dùng lẫn ghi chú của lần chạy khác (clip thất bại khác nhau)."""
    p, src, src_label = failure_source()
    if not p.exists():
        return
    import pandas as pd
    clips = pd.read_csv(p)
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    clips = clips.merge(manifest[["id", "frames_without_person", "n_frames"]], left_on="clip_id",
                        right_on="id", how="left")
    fail = clips[clips.outcome.isin(["FN", "FP"])].copy()
    pos = clips[clips.outcome == "TP"]

    def mechanism(r):
        """Cơ chế xác định từ dữ liệu (không suy đoán)."""
        if r.outcome == "FN":
            if r.n_windows == 0:
                return "Clip ngắn hơn cửa sổ T → không có window"
            if r.n_unknown == r.n_windows:
                return "Mọi window UNKNOWN (mất pose)"
            if isinstance(r.alert_times, str) and r.alert_times.strip():
                return "Có cảnh báo nhưng ngoài khoảng dung sai quanh onset/impact"
            if r.max_p < r.threshold:
                return f"p cao nhất {r.max_p:.2f} < θ={r.threshold:g}"
            return f"p ≥ θ nhưng không đủ k={int(r.confirm_k)} lượt liên tiếp"
        return f"p={r.max_p:.2f} ≥ θ={r.threshold:g} trên clip không ngã"
    fail["co_che"] = fail.apply(mechanism, axis=1)
    fail["ti_le_mat_pose"] = (fail.frames_without_person / fail.n_frames).round(3)
    notes = REP / f"manual_review_notes_{src}.csv"
    if notes.exists():
        fail = fail.merge(pd.read_csv(notes), on="clip_id", how="left")
    else:
        fail["quan_sat_thu_cong"] = ""
    fail["nguon"] = src_label
    cols = ["clip_id", "nguon", "outcome", "duration_s", "t_impact", "alert_times", "max_p", "n_windows",
            "n_unknown", "threshold", "confirm_k", "ti_le_mat_pose", "co_che", "quan_sat_thu_cong"]
    fail[cols].to_csv(REP / "error_analysis.csv", index=False, encoding="utf-8")
    print(f"error_analysis.csv: {len(fail)} tình huống thất bại (TP={len(pos)})")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    md = resolve(load_yaml("alerts")["model_dir"])
    final = json.loads((md / "config.json").read_text(encoding="utf-8"))["metrics"] \
        if (md / "config.json").exists() else None
    fig_event_f1(rows)
    if any(r.get("ext_f1") not in (None, "") for r in rows):
        fig_event_f1(rows, "ext_f1", "", "01b_external_urfall_f1.png",
                     "External test UR Fall\n(train FallVision, không tinh chỉnh)")
    fig_pr(rows)
    fig_confusion(final)
    fig_training(md)
    fig_delay()
    fig_leakage(rows)
    if (md / "model.pt").exists():
        fig_timelines(md)
    fig_hard_negative()
    fig_failure_cases()
    error_analysis(md, rows)
    print("→", FIG.relative_to(ROOT))


if __name__ == "__main__":
    main()
