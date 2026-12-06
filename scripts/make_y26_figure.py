"""Hình so sánh F1 sự kiện (CV 5 fold FallVision, seed 42): keypoint YOLOv7 so với pose YOLO26 trích lại.

    python scripts/make_y26_figure.py   → reports/figures/12_yolo26_vs_yolov7.png
Nguồn: reports/experiments.csv (YOLOv7) và reports/y26/experiments.csv (YOLO26).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAMES = [("gru_all_T20", "GRU"), ("tcn_all_T20", "TCN"), ("gru_novel_T20", "GRU bỏ vận tốc"),
         ("rf_T20", "RF"), ("mlp_T20", "MLP"), ("gru_coords_T20", "GRU chỉ tọa độ"), ("rules_T20", "Luật")]
C_OLD, C_NEW = "#f47230", "#257de0"          # slot 2, slot 1 (đã kiểm tra bằng validate_palette)
TEXT, TEXT2, GRID, LINK = "#1f1f1f", "#5c5c5c", "#e7e7e7", "#c4c4c4"


def main() -> None:
    old = pd.read_csv(ROOT / "reports" / "experiments.csv").set_index("name")
    new = pd.read_csv(ROOT / "reports" / "y26" / "experiments.csv").set_index("name")
    rows = [(lab, float(old.loc[k, "ev_f1"]), float(new.loc[k, "ev_f1"])) for k, lab in NAMES]
    rows = rows[::-1]  # GRU ở trên cùng

    plt.rcParams.update({"font.family": "Arial", "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=200)
    for i, (lab, a, b) in enumerate(rows):
        ax.plot([a, b], [i, i], color=LINK, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([a], [i], s=70, color=C_OLD, edgecolor="white", linewidth=2, zorder=3)
        ax.scatter([b], [i], s=70, color=C_NEW, edgecolor="white", linewidth=2, zorder=3)
        ax.text(a - 0.006, i, f"{a:.2f}".replace(".", ","), ha="right", va="center", color=TEXT2, fontsize=9)
        ax.text(b + 0.006, i, f"{b:.2f}".replace(".", ","), ha="left", va="center", color=TEXT, fontsize=9,
                fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
    ax.set_xlim(0.70, 0.92)
    ax.set_xlabel("F1 sự kiện (CV 5 fold theo archive, FallVision)", color=TEXT2)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=TEXT2)
    ax.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90], ["0,70", "0,75", "0,80", "0,85", "0,90"])
    h_old = ax.scatter([], [], s=70, color=C_OLD, label="Keypoint YOLOv7 (FPS giả định 30)")
    h_new = ax.scatter([], [], s=70, color=C_NEW, label="Pose YOLO26 từ video gốc (FPS thật)")
    ax.legend(handles=[h_old, h_new], loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)
    ax.set_title("Trích lại pose đúng thời gian: F1 tăng ở cả 7 mô hình", loc="left", color=TEXT,
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out = ROOT / "reports" / "figures" / "12_yolo26_vs_yolov7.png"
    fig.savefig(out, facecolor="white")
    print("→", out.relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(main())
