"""Kiểm tra tiền xử lý: lấy mẫu theo timestamp, khớp thiếu, nhãn window, chia tập không rò rỉ."""
import numpy as np

from src.dataset.splits import group_kfold, group_split
from src.dataset.windows import ClipInfo, flip_sequence, window_label
from src.features.sequence import PoseSequence, clean_keypoints, resample, resample_indices


def test_resample_uses_timestamps_not_every_nth():
    t30 = np.arange(0, 3, 1 / 30)
    idx, grid = resample_indices(t30, 10)
    assert np.allclose(np.diff(grid), 0.1)
    assert np.abs(t30[idx] - grid).max() < 1 / 60 + 1e-9
    # nguồn 25 FPS cũng cho lưới 10 FPS cùng độ dài thời gian
    t25 = np.arange(0, 3, 1 / 25)
    _, g25 = resample_indices(t25, 10)
    assert abs(len(g25) - len(grid)) <= 1


def test_resample_keeps_variable_fps_timing():
    t = np.cumsum(np.r_[0, np.random.default_rng(0).uniform(0.02, 0.05, 200)])
    seq = PoseSequence("x", np.zeros((len(t), 17, 2)), np.ones((len(t), 17)), t)
    r = resample(seq, 10)
    assert np.allclose(np.diff(r.t), 0.1)


def test_short_gap_interpolated_long_gap_masked():
    T = 12
    kp = np.tile(np.arange(T, dtype=np.float32)[:, None, None], (1, 17, 2))
    conf = np.ones((T, 17), np.float32)
    conf[3:5, 0] = 0.0      # gap 2 → nội suy
    conf[6:11, 1] = 0.0     # gap 5 → giữ thiếu
    out, mask = clean_keypoints(kp, conf, 0.3, max_gap=3)
    assert mask[3:5, 0].all() and np.allclose(out[3:5, 0, 0], [3, 4])
    assert not mask[6:11, 1].any() and np.isnan(out[6:11, 1]).all()


def test_missing_joint_is_not_zero_filled():
    kp = np.full((5, 17, 2), 100.0, np.float32)
    conf = np.ones((5, 17), np.float32)
    conf[:, 3] = 0
    out, mask = clean_keypoints(kp, conf)
    assert np.isnan(out[:, 3]).all() and (mask[:, 3] == 0).all()


def test_window_label_rules():
    fall = ClipInfo("f", 1, "g", t_onset=2.0, t_impact=3.0)
    assert window_label(1.5, 3.4, fall, 1.5) == 1   # chứa impact, kết thúc sớm
    assert window_label(0.0, 1.9, fall, 1.5) == 0   # trước onset
    assert window_label(1.0, 2.9, fall, 1.5) == -1  # giao vùng ngã nhưng chưa tới impact
    assert window_label(3.0, 5.0, fall, 1.5) == -1  # kết thúc quá xa impact (mơ hồ)
    assert window_label(6.0, 8.0, fall, 1.5) == 0   # nằm yên sau ngã lâu → không dùng làm bằng chứng ngã
    adl = ClipInfo("a", 0, "g")
    assert window_label(0, 2, adl, 1.5) == 0
    clip_only = ClipInfo("c", 1, "g")
    assert window_label(0, 2, clip_only, 1.5) == -1  # chỉ nhãn clip → MIL


def test_group_split_no_leakage_and_stratified():
    groups = [f"g{i}" for i in range(40)]
    labels = [i % 2 for i in range(40)]
    s = group_split(groups, labels, 0.7, 0.15, seed=1)
    assert set(s) == set(groups)  # mỗi nhóm thuộc đúng 1 split
    for part in ("train", "val", "test"):
        labs = [l for g, l in zip(groups, labels) if s[g] == part]
        assert 0 in labs and 1 in labs


def test_group_kfold_disjoint():
    g = np.array([f"g{i}" for i in range(23)])
    folds = group_kfold(g, np.arange(23) % 2, 5)
    allg = np.concatenate(folds)
    assert len(allg) == len(set(allg)) == 23


def test_fallvision_long_csv_multi_person_and_missing_frames(tmp_path):
    """Định dạng thật FallVision: Frame,Keypoint,X,Y,Confidence; nhiều người = khối 17 dòng nối tiếp,
    không có ID; frame không có người bị bỏ khỏi tệp. Bộ đọc phải bám đúng chủ thể chính theo thời gian."""
    import pandas as pd

    from src.common.keypoints import COCO_KEYPOINTS
    from src.dataset.fallvision import clip_id_for, parse_archive, read_long_csv
    from tests.conftest import standing_pose
    names = [k.replace("_", " ").title() for k in COCO_KEYPOINTS]
    rows = []
    main = standing_pose(cx=200)          # chủ thể chính (to) — trôi dần sang phải
    other = standing_pose(cx=520, h=120)  # người phụ nhỏ xuất hiện ở frame 6..8, đứng TRƯỚC trong tệp
    for fr in range(5, 15):               # frame bắt đầu ở 5
        if fr in (10, 11):                # 2 frame không phát hiện người → vắng mặt trong tệp
            continue
        people = ([other] if 6 <= fr <= 8 else []) + [main + [3 * (fr - 5), 0]]
        for kp in people:
            for j in range(17):
                rows.append([fr, names[j], kp[j, 0], kp[j, 1], 0.9])
    p = tmp_path / "keypoints" / "f_mask_c_2" / "f_mask_c_2_keypoints_csv" / "C_N_71_resized_keypoints.csv"
    p.parent.mkdir(parents=True)
    pd.DataFrame(rows, columns=["Frame", "Keypoint", "X", "Y", "Confidence"]).to_csv(p, index=False)
    s = read_long_csv(p, 30.0, (640, 640))
    assert len(s) == 10 and s.meta["first_frame"] == 5 and s.meta["max_persons"] == 2
    assert s.meta["frames_absent_in_csv"] == 2
    assert np.allclose(s.t, np.arange(10) / 30)                       # trục thời gian giữ frame vắng
    assert (s.conf[5:7] == 0).all() and np.isnan(s.kp[5:7]).all()      # frame 10, 11 → thiếu
    assert np.allclose(s.kp[:, 0, 0][[0, 1, 2, 3, 4, 7, 8, 9]],         # luôn bám người chính (mũi x ≈ 200 + 3t)
                       200 + 3 * np.array([0, 1, 2, 3, 4, 7, 8, 9]), atol=1e-4)
    rel = p.relative_to(tmp_path / "keypoints")
    assert clip_id_for(rel) == "fv_f_mask_c_2_C_N_71_resized"
    assert parse_archive(p) == {"archive": "f_mask_c_2", "label": 1, "scenario": "CHAIR"}


def test_flip_swaps_left_right():
    from tests.conftest import standing_pose
    kp = standing_pose()[None]
    seq = PoseSequence("s", kp, np.ones((1, 17)), np.zeros(1), 640, 480)
    f = flip_sequence(seq)
    # sau khi lật, vai trái (index 5) nằm ở vị trí đối xứng của vai phải cũ
    assert np.isclose(f.kp[0, 5, 0], 640 - kp[0, 6, 0])
