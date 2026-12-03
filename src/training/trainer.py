"""Huấn luyện mô hình theo thời gian (GRU/TCN) — theo mục 13 tài liệu định hướng.

Loss = BCE(window có nhãn 0/1, pos_weight) + λ · BCE(max-logit của túi, 1)
Túi (MIL) = các window của một clip FALL chỉ có nhãn clip (không biết thời điểm ngã):
"trong clip có ít nhất một window là ngã". Window của clip NON_FALL đều là âm tính.

Chọn checkpoint (mục 13.1 "F1 event … trên val"): mỗi epoch quét θ × k của máy trạng thái trên
TOÀN BỘ clip val, lấy F1 cấp sự kiện cao nhất (hòa → AUPRC). Early stopping theo chỉ số này.
Mỗi epoch ghi: train loss, val loss, val AUPRC, val precision/recall/F1 sự kiện, θ/k tốt nhất.
Augment chỉ ở train (mục 13.3): lật ngang (đổi trái/phải), nhiễu tọa độ, che khuất (Xo dựng sẵn
từ keypoint gốc bằng cách xóa một nhóm khớp trong một đoạn thời gian), và (tùy chọn, augment.degrade)
bản rớt frame / thiếu sáng mô phỏng Xd.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from src.dataset.windows import WindowSet
from src.models.feature_sets import FEATURE_SETS
from src.models.temporal import build_model, count_params
from src.training.common import Standardizer, set_seed


@dataclass
class TrainResult:
    model: nn.Module
    scaler: Standardizer
    feat_idx: list[int]
    history: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    n_params: int = 0


@dataclass
class SelectConfig:
    """Tiêu chí chọn checkpoint. metric: "event_f1" (mặc định theo README) hoặc "auprc"."""
    thetas: list
    ks: list
    base: object  # EngineConfig
    metric: str = "event_f1"


def _bags(ws: WindowSet, clip_ids, usable: np.ndarray) -> list[np.ndarray]:
    from src.evaluation.event_eval import _clip_slices
    sl = _clip_slices(ws)
    bags = []
    for c in clip_ids:
        if ws.clips[c]["label"] != 1:
            continue
        idx = sl.get(int(c), np.zeros(0, int))
        idx = idx[usable[idx]]
        if len(idx) and not (ws.y[idx] == 1).any():
            bags.append(idx)
    return bags


def clip_max_scores(p: np.ndarray, ws: WindowSet, usable: np.ndarray, clip_ids) -> np.ndarray:
    from src.evaluation.event_eval import _clip_slices
    sl = _clip_slices(ws)
    out = []
    for c in clip_ids:
        idx = sl.get(int(c), np.zeros(0, int))
        idx = idx[usable[idx]]
        out.append(float(p[idx].max()) if len(idx) else 0.0)
    return np.array(out)


@torch.no_grad()
def _logits(model: nn.Module, X: np.ndarray, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(X[i:i + batch])).numpy() for i in range(0, len(X), batch)]
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def train_temporal(ws: WindowSet, train_clips: np.ndarray, val_clips: np.ndarray, model_name: str,
                   feature_set: str, model_kw: dict, tcfg: dict, min_valid: float, seed: int = 42,
                   verbose: bool = False, train_idx_override: np.ndarray | None = None,
                   val_idx_override: np.ndarray | None = None,
                   select: Optional[SelectConfig] = None) -> TrainResult:
    set_seed(seed)
    feat_idx = FEATURE_SETS[feature_set]
    usable = ws.valid >= min_valid
    if select is None and tcfg.get("checkpoint_metric", "auprc") == "event_f1":
        # mặc định cho mọi nơi gọi: lưới θ×k và cấu hình máy trạng thái từ configs/
        from src.alerts.event_engine import EngineConfig
        from src.common.config import load_yaml
        grid = load_yaml("model")["threshold_search"]
        select = SelectConfig(grid["thetas"], grid["confirm_k"],
                              EngineConfig.from_dict(load_yaml("alerts")["engine"]))

    tr_mask = ws.subset_clips(train_clips) & usable
    if train_idx_override is not None:
        tr_mask = np.zeros(len(ws.y), bool)
        tr_mask[train_idx_override] = True
        tr_mask &= usable
    lab_idx = np.where(tr_mask & (ws.y >= 0))[0]
    bags = [] if train_idx_override is not None else _bags(ws, train_clips, usable)

    scaler = Standardizer.fit(ws.X[np.where(tr_mask)[0]][..., feat_idx])
    X = scaler(ws.X[..., feat_idx])
    Xf = scaler(ws.Xf[..., feat_idx])
    Xo = scaler(ws.Xo[..., feat_idx]) if getattr(ws, "Xo", None) is not None else None
    Xd = scaler(ws.Xd[..., feat_idx]) if getattr(ws, "Xd", None) is not None else None
    y = ws.y.astype(np.float32)

    n_pos, n_neg = int((y[lab_idx] == 1).sum()), int((y[lab_idx] == 0).sum())
    pw = tcfg.get("pos_weight", "auto")
    pos_weight = min(10.0, n_neg / max(n_pos, 1)) if pw == "auto" else float(pw)

    model = build_model(model_name, len(feat_idx), **model_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    bce_bag = nn.BCEWithLogitsLoss()
    lam = tcfg.get("bag_loss_weight", 1.0)
    aug = tcfg.get("augment", {})
    hflip, jitter = aug.get("hflip", 0.5), aug.get("coord_jitter", 0.0)
    p_occ = aug.get("occlusion", 0.0) if Xo is not None else 0.0
    p_deg = aug.get("degrade", 0.0)
    if p_deg and Xd is None:
        raise ValueError("augment.degrade > 0 nhưng dữ liệu không có Xd — dựng lại bằng build_dataset.py")
    coord_cols = [i for i, f in enumerate(feat_idx) if f < 34]  # 34 cột đầu = tọa độ khớp
    rng = np.random.default_rng(seed)

    def augmented(idx: np.ndarray) -> np.ndarray:
        r = rng.random(len(idx))
        xb = np.where((r < hflip)[:, None, None], Xf[idx], X[idx])
        if p_occ:
            occ = rng.random(len(idx)) < p_occ
            xb = np.where(occ[:, None, None], Xo[idx], xb)
        if p_deg:  # rớt frame / thiếu sáng mô phỏng (không lật — bản Xd dựng từ chuỗi gốc)
            deg = rng.random(len(idx)) < p_deg
            xb = np.where(deg[:, None, None], Xd[idx], xb)
        if jitter and coord_cols:
            noise = rng.normal(0, 1, (len(idx), xb.shape[1], len(coord_cols))).astype(np.float32)
            xb[:, :, coord_cols] += noise * (jitter / scaler.std[coord_cols])
        return xb

    # validation
    if val_idx_override is not None:
        val_win = val_idx_override[usable[val_idx_override]]
        val_mode = "window"
    else:
        val_win = np.where(ws.subset_clips(val_clips) & usable)[0]
        val_mode = "clip"
    val_bags = [] if val_mode == "window" else _bags(ws, val_clips, usable)
    pos_in_val = np.full(len(ws.y), -1, np.int64)
    pos_in_val[val_win] = np.arange(len(val_win))
    labels = np.array([ws.clips[c]["label"] for c in val_clips]) if val_mode == "clip" else None
    has_clip_only = val_mode == "clip" and any(
        ws.clips[c]["label"] == 1 and ws.clips[c].get("t_impact") is None for c in val_clips)

    best_key, best_state, best_ep, bad = None, None, 0, 0
    hist = []
    bs = tcfg["batch_size"]
    for ep in range(1, tcfg["max_epochs"] + 1):
        model.train()
        perm = rng.permutation(lab_idx)
        n_steps = max(1, int(np.ceil(len(perm) / bs)))
        bag_order = rng.permutation(len(bags)) if bags else np.zeros(0, int)
        bags_per_step = int(np.ceil(len(bags) / n_steps)) if bags else 0
        tot = 0.0
        for s in range(n_steps):
            b = perm[s * bs:(s + 1) * bs]
            logits = model(torch.from_numpy(augmented(b)))
            loss = bce(logits, torch.from_numpy(y[b]))
            if bags_per_step:
                sel = bag_order[s * bags_per_step:(s + 1) * bags_per_step]
                if len(sel):
                    # gộp mọi túi của bước vào MỘT lần forward, rồi max theo từng đoạn
                    idx = np.concatenate([bags[k] for k in sel])
                    lg = model(torch.from_numpy(augmented(idx)))
                    bl = torch.stack([seg.max() for seg in torch.split(lg, [len(bags[k]) for k in sel])])
                    loss = loss + lam * bce_bag(bl, torch.ones_like(bl))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()

        # ---- validation (không augment)
        lv = _logits(model, X[val_win])
        pv = 1.0 / (1.0 + np.exp(-lv))
        wy = ws.y[val_win]
        wm = wy >= 0
        with torch.no_grad():
            vloss = float(bce(torch.from_numpy(lv[wm]), torch.from_numpy(wy[wm].astype(np.float32)))) \
                if wm.any() else 0.0
            if val_bags:
                bl = torch.tensor([lv[pos_in_val[bg]].max() for bg in val_bags])
                vloss += lam * float(bce_bag(bl, torch.ones_like(bl)))
        rec = {"epoch": ep, "train_loss": tot / n_steps, "val_loss": vloss}
        if val_mode == "clip":
            pfull = np.zeros(len(ws.y), np.float32)
            pfull[val_win] = pv
            scores = clip_max_scores(pfull, ws, usable, val_clips)
            w_ap = average_precision_score(wy[wm], pv[wm]) if 0 < (wy[wm] == 1).sum() < wm.sum() else None
            c_ap = average_precision_score(labels, scores) if 0 < labels.sum() < len(labels) else 0.0
            # có clip chỉ mang nhãn clip (FallVision) → AUPRC cấp clip trên toàn bộ val
            auprc = c_ap if (has_clip_only or w_ap is None) else w_ap
            rec.update(val_clip_auprc=c_ap, val_window_auprc=w_ap, val_auprc=float(auprc))
            if select is not None and select.metric == "event_f1":
                from src.evaluation.event_eval import search_engine
                cfg, table = search_engine(ws, pfull, val_clips, select.thetas, select.ks, min_valid, select.base)
                row = next(r for r in table if r["threshold"] == cfg.threshold and r["confirm_k"] == cfg.confirm_k)
                rec.update(val_event_f1=row["f1"], val_precision=row["precision"], val_recall=row["recall"],
                           val_theta=cfg.threshold, val_k=cfg.confirm_k)
                key = (round(row["f1"], 6), round(float(auprc), 6))
            else:
                key = (round(float(auprc), 6),)
        else:
            auprc = average_precision_score(wy[wm], pv[wm]) if (wy[wm] == 1).any() else 0.0
            rec.update(val_auprc=float(auprc))
            key = (round(float(auprc), 6),)
        rec["val_metric"] = float(key[0])
        hist.append(rec)
        if verbose:
            extra = f" F1sk {rec['val_event_f1']:.4f} (θ={rec['val_theta']} k={rec['val_k']})" \
                if "val_event_f1" in rec else ""
            print(f"  ep {ep:3d} loss {rec['train_loss']:.4f} vloss {vloss:.4f} AUPRC {rec['val_auprc']:.4f}{extra}",
                  flush=True)
        if best_key is None or key > best_key:
            best_key, best_ep, bad = key, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model, scaler, feat_idx, hist, best_ep, count_params(model))
