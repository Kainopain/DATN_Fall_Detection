"""Trích đặc trưng cho một cửa sổ T mẫu.

Đặc trưng được tính TRONG từng cửa sổ (chỉ dùng dữ liệu quá khứ của cửa sổ đó),
nên cách tính offline và realtime là một. Thang đo s = trung vị chiều dài thân
(vai-giữa → hông-giữa) trong cửa sổ: bất biến theo khoảng cách camera và gần
như bất biến khi người xoay trong mặt phẳng ảnh (khác với chiều cao bbox).

Mỗi frame (D = 62):
    [0:34]   17 × (x, y) tương đối hông-giữa, chia cho s
    [34:51]  mask 17 khớp (1 = quan sát/nội suy được)
    [51:53]  dịch chuyển hông-giữa so với frame hợp lệ đầu cửa sổ (dx, dy)/s
    [53:55]  sin, cos góc thân so với phương thẳng đứng (thẳng đứng → sin=0, cos=1)
    [55]     log(cao/rộng) của bbox keypoint
    [56]     chiều cao bbox / s
    [57:59]  vận tốc hông-giữa (vx, vy) theo s/giây (vy > 0 = đi xuống)
    [59]     vận tốc góc thân (rad/giây)
    [60]     tốc độ thay đổi chiều cao bbox (s/giây)
    [61]     cờ frame hợp lệ (đủ vai + hông)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.common.keypoints import L_HIP, L_SHO, NUM_KP, R_HIP, R_SHO
from src.features.sequence import clean_keypoints

FEATURE_DIM = 62
FEATURE_NAMES = (
    [f"kp{j}_{a}" for j in range(NUM_KP) for a in ("x", "y")]
    + [f"mask{j}" for j in range(NUM_KP)]
    + ["disp_x", "disp_y", "trunk_sin", "trunk_cos", "log_aspect", "bbox_h",
       "v_hip_x", "v_hip_y", "v_angle", "v_bbox_h", "frame_valid"]
)
assert len(FEATURE_NAMES) == FEATURE_DIM

# Các kênh vô hướng dùng cho baseline luật / thống kê
SCALAR_IDX = {n: FEATURE_NAMES.index(n) for n in FEATURE_NAMES[51:]}
COORD_SLICE = slice(0, 51)       # tọa độ + mask
KINEMATIC_SLICE = slice(51, 62)  # hình học + động học


@dataclass
class WindowFeatures:
    x: np.ndarray          # [T, D]
    valid_ratio: float     # tỷ lệ frame hợp lệ
    angle_deg: np.ndarray  # [T] góc thân (độ, 0 = đứng thẳng) — để hiển thị/luật

    @property
    def unknown(self) -> bool:
        return self.valid_ratio < 0.6


def _pair_mid(kp: np.ndarray, mask: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    pa, pb = kp[:, a], kp[:, b]
    ma, mb = mask[:, a] > 0, mask[:, b] > 0
    mid = np.full((len(kp), 2), np.nan, dtype=np.float32)
    both = ma & mb
    mid[both] = (pa[both] + pb[both]) / 2
    only_a = ma & ~mb
    mid[only_a] = pa[only_a]
    only_b = mb & ~ma
    mid[only_b] = pb[only_b]
    return mid, ma | mb


def _fill_nan_rows(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Forward-fill rồi backward-fill các hàng không hợp lệ."""
    x = x.copy()
    if not ok.any():
        return np.zeros_like(x)
    first = int(np.argmax(ok))
    x[:first] = x[first]
    last = x[first]
    for i in range(first, len(x)):
        if ok[i]:
            last = x[i]
        else:
            x[i] = last
    return x


def _diff(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    dt = np.diff(t)
    med = float(np.median(dt)) if len(dt) else 0.1
    dt = np.where(dt > 1e-6, dt, max(med, 1e-3))
    d = np.diff(x, axis=0) / dt.reshape(-1, *([1] * (x.ndim - 1)))
    return np.concatenate([np.zeros_like(x[:1]), d], axis=0)


def window_features(kp: np.ndarray, conf: np.ndarray, t: np.ndarray,
                    conf_thr: float = 0.3, max_gap: int = 3) -> WindowFeatures:
    T = len(t)
    kp_f, mask = clean_keypoints(kp, conf, conf_thr, max_gap)

    hip, hip_ok = _pair_mid(kp_f, mask, L_HIP, R_HIP)
    sho, sho_ok = _pair_mid(kp_f, mask, L_SHO, R_SHO)
    core_ok = hip_ok & sho_ok
    valid_ratio = float(core_ok.mean()) if T else 0.0

    hip = _fill_nan_rows(hip, core_ok)
    sho = _fill_nan_rows(sho, core_ok)

    # Thang đo người
    torso = np.linalg.norm(sho - hip, axis=1)
    if core_ok.any():
        s = float(np.median(torso[core_ok]))
    else:
        s = 0.0
    if not np.isfinite(s) or s < 1e-3:
        pts = kp_f[mask > 0]
        s = float(np.ptp(pts[:, 1]) / 3) if len(pts) > 1 else 1.0
        s = max(s, 1e-3)

    rel = (kp_f - hip[:, None, :]) / s
    rel = np.where(mask[..., None] > 0, rel, 0.0)
    rel = np.clip(np.nan_to_num(rel), -5, 5)

    first_valid = int(np.argmax(core_ok)) if core_ok.any() else 0
    disp = np.clip((hip - hip[first_valid]) / s, -10, 10)

    v = sho - hip
    theta = np.arctan2(v[:, 0], -v[:, 1])  # 0 = thân thẳng đứng, ±pi/2 = nằm ngang
    sin_t, cos_t = np.sin(theta), np.cos(theta)

    # bbox từ khớp hợp lệ
    bw = np.zeros(T, dtype=np.float32)
    bh = np.zeros(T, dtype=np.float32)
    box_ok = np.zeros(T, dtype=bool)
    for i in range(T):
        m = mask[i] > 0
        if m.sum() >= 3:
            p = kp_f[i, m]
            bw[i], bh[i] = np.ptp(p[:, 0]), np.ptp(p[:, 1])
            box_ok[i] = True
    bw = _fill_nan_rows(bw[:, None], box_ok)[:, 0]
    bh = _fill_nan_rows(bh[:, None], box_ok)[:, 0]
    log_aspect = np.clip(np.log((bh + 1e-3 * s) / (bw + 1e-3 * s)), -3, 3)
    bh_n = np.clip(bh / s, 0, 10)

    v_hip = np.clip(_diff(hip / s, t), -20, 20)
    dtheta = np.angle(np.exp(1j * np.diff(theta)))  # bọc góc về (-pi, pi]
    dt = np.diff(t)
    dt = np.where(dt > 1e-6, dt, 0.1)
    omega = np.concatenate([[0.0], dtheta / dt]) if T > 1 else np.zeros(T)
    omega = np.clip(omega, -30, 30)
    v_bh = np.clip(_diff(bh_n, t), -20, 20)

    x = np.concatenate([
        rel.reshape(T, -1), mask,
        disp, sin_t[:, None], cos_t[:, None], log_aspect[:, None], bh_n[:, None],
        v_hip, omega[:, None], v_bh[:, None], core_ok[:, None].astype(np.float32),
    ], axis=1).astype(np.float32)
    x = np.nan_to_num(x)
    return WindowFeatures(x=x, valid_ratio=valid_ratio, angle_deg=np.degrees(np.abs(theta)))


def window_starts(n: int, T: int, stride: int) -> list[int]:
    if n < T:
        return []
    return list(range(0, n - T + 1, stride))


def window_stats(x: np.ndarray) -> np.ndarray:
    """Đặc trưng thống kê cho baseline B1 (MLP / Random Forest): mất thứ tự thời gian."""
    sc = x[:, KINEMATIC_SLICE]
    stats = [sc.mean(0), sc.std(0), sc.min(0), sc.max(0), sc[-1] - sc[0]]
    return np.concatenate(stats).astype(np.float32)


STATS_DIM = 5 * (KINEMATIC_SLICE.stop - KINEMATIC_SLICE.start)
