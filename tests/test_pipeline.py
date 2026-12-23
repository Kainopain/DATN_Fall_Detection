"""Kiểm tra đặc trưng, mô hình, chỉ số và pipeline realtime (pose giả lập)."""
import numpy as np
import torch

from src.evaluation.metrics import ClipResult, event_level
from src.features.window import FEATURE_DIM, SCALAR_IDX, window_features, window_stats
from src.models.feature_sets import FEATURE_SETS
from src.models.rules import RuleParams, angle_from_features, rule_score
from src.models.temporal import build_model


def test_feature_shape_and_finite(fall_seq):
    kp, conf, t = fall_seq
    wf = window_features(kp[:20], conf[:20], t[:20])
    assert wf.x.shape == (20, FEATURE_DIM)
    assert np.isfinite(wf.x).all()
    assert wf.valid_ratio == 1.0


def test_features_scale_and_translation_invariant(fall_seq):
    kp, conf, t = fall_seq
    a = window_features(kp[5:25], conf[5:25], t[5:25]).x
    b = window_features(kp[5:25] * 0.5 + 37.0, conf[5:25], t[5:25]).x
    assert np.allclose(a, b, atol=1e-3)


def test_fall_kinematics_detected(fall_seq, static_seq):
    kp, conf, t = fall_seq
    x = window_features(kp[10:30], conf[10:30], t[10:30])
    assert x.angle_deg[-1] > 80                       # nằm ngang
    assert x.x[:, SCALAR_IDX["v_hip_y"]].max() > 0.5  # hông đi xuống
    ks, cs, ts = static_seq
    s = window_features(ks[:20], cs[:20], ts[:20])
    assert s.angle_deg.max() < 5
    assert abs(s.x[:, SCALAR_IDX["v_hip_y"]]).max() < 1e-3


def test_unknown_when_core_joints_missing(static_seq):
    kp, conf, t = static_seq
    conf = conf.copy()
    conf[:12, 5:7] = 0  # mất vai 12/20 frame
    wf = window_features(kp[:20], conf[:20], t[:20])
    assert wf.unknown


def test_rule_baseline_separates(fall_seq, static_seq):
    kp, conf, t = fall_seq
    p = RuleParams(v_thr=0.5, angle_thr=60, drop_thr=0.3)
    wf = window_features(kp[10:30], conf[10:30], t[10:30])
    assert rule_score(wf.x, wf.angle_deg, p) >= 0.5
    ks, cs, ts = static_seq
    ws = window_features(ks[:20], cs[:20], ts[:20])
    assert rule_score(ws.x, ws.angle_deg, p) < 0.5
    assert np.allclose(angle_from_features(wf.x[None])[0], wf.angle_deg, atol=1e-3)


def test_window_stats_dim(fall_seq):
    kp, conf, t = fall_seq
    assert window_stats(window_features(kp[:20], conf[:20], t[:20]).x).shape == (55,)


def test_models_forward_and_causal_tcn():
    for name in ("gru", "tcn"):
        for fs in FEATURE_SETS.values():
            m = build_model(name, len(fs))
            assert m(torch.zeros(3, 20, len(fs))).shape == (3,)
    # TCN causal: thay đổi frame đầu không được ảnh hưởng... ngược lại thay đổi frame CUỐI phải ảnh hưởng
    m = build_model("tcn", 8).eval()
    x = torch.randn(1, 20, 8)
    y0 = m(x)
    x2 = x.clone()
    x2[:, -1] += 5
    assert not torch.allclose(y0, m(x2))


def test_event_level_metrics():
    res = [
        ClipResult("f1", 1, 10, [3.2], t_onset=2.5, t_impact=3.0),   # TP, trễ 0.2s
        ClipResult("f2", 1, 10, [], t_onset=2.5, t_impact=3.0),      # FN
        ClipResult("f3", 1, 10, [9.5], t_onset=2.0, t_impact=3.0),   # FN + FP (ngoài khoảng)
        ClipResult("a1", 0, 3600, [100.0]),                          # FP, 1 giờ âm tính
        ClipResult("a2", 0, 1800, []),                               # TN
    ]
    s = event_level(res, 1.0, 3.0).to_dict()
    assert (s["tp"], s["fn"], s["fp"], s["tn"]) == (1, 2, 2, 1)
    assert abs(s["false_alarms_per_hour"] - 1 / 1.5) < 1e-9  # chỉ 1 FP trên clip âm tính / 1.5 giờ
    assert abs(s["delay_median_s"] - 0.2) < 1e-9
    assert abs(s["recall"] - 1 / 3) < 1e-9


def test_mil_training_path_with_clip_only_labels(tmp_path):
    """Nhánh FallVision: clip FALL chỉ có nhãn clip → túi MIL; clip NON_FALL → window âm."""
    from src.dataset.windows import ClipInfo, WindowSet, build_dataset
    from src.evaluation.event_eval import clip_results
    from src.alerts.event_engine import EngineConfig
    from src.features.sequence import PoseSequence
    from src.training.common import predict_proba
    from src.training.trainer import train_temporal
    from tests.conftest import fall_sequence, static_sequence

    items = []
    for i in range(8):
        kp, cf, t = fall_sequence(n=90, fps=30, fall_start=40 + i, fall_len=10) if i % 2 == 0 \
            else static_sequence(n=90, fps=30)
        lab = int(i % 2 == 0)
        items.append((PoseSequence(f"c{i}", kp, cf, t, 640, 480), ClipInfo(f"c{i}", lab, f"g{i}")))
    pre = {"fps": 10, "window": 20, "stride": 3, "conf_thr": 0.3, "max_gap": 3}
    out = tmp_path / "syn_T20_s3.npz"
    stats = build_dataset(items, pre, 1.5, out)
    assert stats["pos"] == 0 and stats["ignored"] > 0   # clip FALL không có thời điểm → -1
    ws = WindowSet.load(out)
    tcfg = {"lr": 1e-2, "weight_decay": 0, "batch_size": 16, "max_epochs": 3, "patience": 5,
            "augment": {"hflip": 0.5, "coord_jitter": 0.0}}
    r = train_temporal(ws, np.arange(6), np.arange(6, 8), "gru", "all", {"hidden": 16, "proj_dim": 16},
                       tcfg, 0.6, seed=0)
    assert len(r.history) >= 1
    p = predict_proba(r.model, r.scaler(ws.X[..., r.feat_idx]))
    res = clip_results(ws, p, range(8), EngineConfig(threshold=0.5, confirm_k=1), 0.6)
    assert len(res) == 8 and all(c.n_windows > 0 for c in res)
    # nhánh README 13.1: chọn checkpoint theo F1 sự kiện + augment che khuất
    assert ws.Xo is not None and ws.Xo.shape == ws.X.shape and not np.allclose(ws.Xo, ws.X)
    t2 = dict(tcfg, checkpoint_metric="event_f1", augment={"hflip": 0.5, "occlusion": 0.5})
    r2 = train_temporal(ws, np.arange(6), np.arange(6, 8), "gru", "all", {"hidden": 16, "proj_dim": 16},
                        t2, 0.6, seed=0)
    h = r2.history[0]
    assert {"val_loss", "val_event_f1", "val_precision", "val_recall", "val_theta", "val_k"} <= set(h)


def test_external_id_tracker_ttl():
    from src.pose.estimator import PoseDetection
    from src.pose.tracker import ExternalIdTracker
    d = PoseDetection(np.array([0, 0, 10, 10], np.float32), 0.9, np.zeros((17, 2), np.float32),
                      np.ones(17, np.float32))
    tr = ExternalIdTracker(ttl_s=1.0)
    a, rem = tr.update_ids([(7, d)], 0.0)
    assert [t for t, _ in a] == [7] and rem == []
    _, rem = tr.update_ids([], 0.5)
    assert rem == [] and 7 in tr.tracks          # còn trong TTL
    _, rem = tr.update_ids([], 1.6)
    assert rem == [7] and 7 not in tr.tracks     # quá TTL → xóa


def test_offline_evaluation_if_data_present():
    import pytest
    from src.common.config import ROOT
    if not (ROOT / "models" / "gru" / "latest" / "config.json").exists() or \
            not (ROOT / "data" / "splits" / "urfall_split.json").exists():
        pytest.skip("chưa có model/dữ liệu")
    from src.evaluation import offline
    try:
        r = offline.run("urfall", "test", preset="uu_tien_phat_hien")
    except FileNotFoundError:
        pytest.skip("chưa có tensor cửa sổ")
    e = r["event"]
    assert r["n_clips"] > 0 and e["tp"] + e["fn"] + e["tn"] > 0 and r["warning"] is None
    assert offline.run("urfall", "train")["warning"]   # dùng tập đã train → phải cảnh báo


def test_resolve_source_droidcam():
    import pytest
    from src.inference.capture import VideoSource, resolve_source
    assert resolve_source("0") == 0 and resolve_source(1) == 1
    assert resolve_source("droidcam:192.168.1.5") == "http://192.168.1.5:4747/video"
    assert resolve_source(" DroidCam:192.168.1.5:4848 ") == "http://192.168.1.5:4848/video"
    assert resolve_source("rtsp://a/b") == "rtsp://a/b" and resolve_source("x.mp4") == "x.mp4"
    for bad in ("droidcam:", "droidcam:1.2.3.4:abc", "droidcam:a b"):
        with pytest.raises(ValueError):
            resolve_source(bad)
    assert not VideoSource("droidcam:10.0.0.2").is_file
    img = np.zeros((540, 960, 3), np.uint8)
    img[0, -1] = 255                                            # điểm ở góc trên-phải
    out = VideoSource("x.mp4", rotate=90, max_width=0)._resize(img)
    assert out.shape == (960, 540, 3) and out[-1, -1].any()     # xoay 90° kim đồng hồ: trên-phải → dưới-phải
    assert VideoSource("x.mp4", rotate=0, max_width=0)._resize(img).shape == img.shape
    with pytest.raises(ValueError):
        VideoSource("x.mp4", rotate=45)


def test_occlusion_reproducible():
    from src.dataset.windows import occlude_sequence
    from src.features.sequence import PoseSequence
    from tests.conftest import fall_sequence
    kp, cf, t = fall_sequence(n=90, fps=30)
    s = PoseSequence("clip-x", kp, cf, t)
    a, b = occlude_sequence(s, 42), occlude_sequence(s, 42)
    assert np.array_equal(a.conf, b.conf)                      # cùng seed → cùng kết quả
    assert (a.conf == 0).any() and (s.conf > 0).all()          # có che, không sửa bản gốc
    assert not np.array_equal(occlude_sequence(s, 7).conf, a.conf)


class _FakePose:
    """Pose giả: trả 1 người theo kịch bản ngã tổng hợp."""
    weights_name = "fake"

    def __init__(self, kp_seq):
        self.kp_seq, self.i = kp_seq, 0

    def __call__(self, frame):
        from src.pose.estimator import PoseDetection
        kp = self.kp_seq[min(self.i, len(self.kp_seq) - 1)]
        self.i += 1
        x1, y1 = kp.min(0) - 10
        x2, y2 = kp.max(0) + 10
        return [PoseDetection(np.array([x1, y1, x2, y2], np.float32), 0.9, kp, np.full(17, 0.9, np.float32))]


class _FakeClassifier:
    window, stride, fps, min_valid = 20, 3, 10.0, 0.6
    last_latency_ms = 0.1
    cfg = {"preprocess": {"conf_thr": 0.3, "max_gap": 3}}

    def __call__(self, x):
        # "mô hình" = luật: góc thân cuối window lớn + hông đi xuống
        ang = angle_from_features(x[None])[0]
        return 0.95 if ang[-1] > 60 and x[:, SCALAR_IDX["v_hip_y"]].max() > 0.5 else 0.05


def test_realtime_pipeline_emits_single_event():
    from src.alerts.event_engine import EngineConfig, EventEngine
    from src.inference.pipeline import FallPipeline
    from tests.conftest import fall_sequence

    kp, _, _ = fall_sequence(n=120, fps=30, fall_start=60, fall_len=12)
    pipe = FallPipeline(_FakeClassifier(), _FakePose(kp),
                        EventEngine(EngineConfig(threshold=0.75, confirm_k=2, cooldown_s=10)))
    events, states, suspects, levels = [], [], [], []
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(120):
        r = pipe.process(frame, i / 30)
        events += r.events
        suspects += r.suspects
        states.append(r.tracks[0].state)
        levels.append(r.tracks[0].level)
    assert len(events) == 1                      # đúng 1 sự kiện, không lặp
    assert len(suspects) == 1 and suspects[0].t < events[0].t_alert   # k=2 → qua SUSPECT trước ALERT
    assert levels[0] == "INFO" and "SUSPECT" in levels and "ALERT" in levels   # mức hiển thị mục 16.1
    assert states[0] == "OBSERVING"              # chưa đủ T mẫu thì chỉ quan sát
    assert "COOLDOWN" in states
    assert 2.0 <= events[0].t_alert <= 3.5       # ngã bắt đầu ở 2.0s


def test_port_probe_detects_free_and_busy():
    """Bấm đúp .bat khi cổng bận không được làm app chết."""
    import socket
    from app.main import _probe
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert _probe("127.0.0.1", port) == "busy"
    assert _probe("127.0.0.1", port) == "free"
