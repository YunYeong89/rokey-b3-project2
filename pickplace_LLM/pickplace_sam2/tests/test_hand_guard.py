"""손 감지 판정 (vision/hand_guard.py) — 가짜 손 스켈레톤 + 만든 깊이 사진 (MediaPipe · 카메라 · ROS 없이)
  cd pickplace_sam2 && python3 -m pytest tests/test_hand_guard.py -q"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config                                                      # noqa: E402
from vision import hand_guard                                      # noqa: E402
from vision.hand_guard import Hand, HandGuard                      # noqa: E402

W, H = 320, 240
BG = 600                                                           # 뒤 물체(매대) 깊이 mm


def hand_points(cx=160, cy=120, s=40):
    """손 21점 비슷한 배치 (손목 아래, 손가락 다섯 줄 위로)"""
    pts = [(cx, cy + s)]
    for f in range(5):
        x = cx - s + f * s / 2
        pts += [(x, cy + s * (0.5 - 0.35 * k)) for k in range(4)]
    return np.array(pts, float)


def scene(color_level=128, texture=True):
    rng = np.random.default_rng(0)
    color = np.full((H, W, 3), color_level, np.uint8)
    if texture:
        color = np.clip(color.astype(int) + rng.integers(-60, 60, (H, W, 1)), 0, 255).astype(np.uint8)
    depth = np.full((H, W), BG, np.uint16)
    return color, depth


def paint_hand(depth, pts, z, tilt=0.0):
    """관절점 둘레를 깊이 z 로 (tilt: 손가락 끝으로 갈수록 더해지는 깊이 mm — 입체적인 손)"""
    for i, (x, y) in enumerate(pts):
        depth[int(y) - 3:int(y) + 4, int(x) - 3:int(x) + 4] = z + tilt * (i % 4) / 3
    return depth


class Fake:
    def __init__(self, hands):
        self.hands = hands

    def detect(self, bgr, t_ms):
        return self.hands


def one(hands, color, depth, depth_ok=True):
    g = HandGuard(Fake(hands), now=-100.0)
    g.deb.enter = 1
    return g.process(color, depth, now=0.0, depth_ok=depth_ok)


def test_near_hand_stops():
    color, depth = scene()
    pts = hand_points()
    r = one([Hand(pts, 0.9)], color, paint_hand(depth, pts, 300, tilt=30))
    assert r.present and r.reason == "hand"
    h = r.hands[0]
    assert h.counted and h.real and h.near_mm == pytest.approx(300, abs=15)
    assert h.gap_mm > config.HAND_GAP_MM


def test_far_hand_ignored():
    color, depth = scene()
    depth[:] = 1500
    pts = hand_points()
    r = one([Hand(pts, 0.9)], color, paint_hand(depth, pts, 900, tilt=30))
    assert not r.present and r.hands[0].why == "far"
    assert r.nearest_mm == pytest.approx(900, abs=15)


def test_printed_flat_hand_ignored():
    """상품 포장에 인쇄된 손: 배경과 같은 깊이, 평평함"""
    color, depth = scene()
    depth[:] = 350
    pts = hand_points()
    r = one([Hand(pts, 0.9)], color, depth)
    assert not r.present
    assert not r.hands[0].real and "flat" in r.hands[0].why


def test_flat_hand_counts_when_filter_off(monkeypatch):
    monkeypatch.setattr(config, "HAND_IGNORE_FLAT", False)
    color, depth = scene()
    depth[:] = 350
    r = one([Hand(hand_points(), 0.9)], color, depth)
    assert r.present


def test_flat_but_floating_hand_is_real():
    """손바닥을 카메라 쪽으로 편 진짜 손: 평평하지만 배경보다 떠 있음"""
    color, depth = scene()
    pts = hand_points()
    r = one([Hand(pts, 0.9)], color, paint_hand(depth, pts, 400))
    assert r.present and r.hands[0].real and r.hands[0].spread_mm < config.HAND_SPREAD_MM


def test_no_depth_means_too_close():
    """최소 거리 안: 스켈레톤은 잡히는데 깊이가 0"""
    color, depth = scene()
    pts = hand_points()
    paint_hand(depth, pts, 0)
    r = one([Hand(pts, 0.9)], color, depth)
    assert r.present and r.hands[0].near_mm == 0.0 and "no depth" in r.hands[0].why


def test_depth_not_synced_counts_hand():
    color, _ = scene()
    r = one([Hand(hand_points(), 0.9)], color, None, depth_ok=False)
    assert r.present and not r.depth_ok and r.blocked_frac is None


def test_low_score_ignored():
    color, depth = scene()
    pts = hand_points()
    r = one([Hand(pts, 0.2)], color, paint_hand(depth, pts, 300, tilt=30))
    assert not r.present and "low score" in r.hands[0].why


def test_ignore_region(monkeypatch):
    """그리퍼 손가락이 보이는 아래쪽 영역의 '손' 은 무시"""
    monkeypatch.setattr(config, "HAND_IGNORE_REGIONS", [[(0, 0.6), (1, 0.6), (1, 1), (0, 1)]])
    color, depth = scene()
    pts = hand_points(cy=200, s=20)
    r = one([Hand(pts, 0.9)], color, paint_hand(depth, pts, 300, tilt=30))
    assert not r.present and not r.hands


def test_points_outside_image_dropped():
    color, depth = scene()
    pts = hand_points() + [500, 0]
    r = one([Hand(pts, 0.9)], color, depth)
    assert not r.hands and not r.present


def test_lens_blocked_dark():
    color, depth = scene(color_level=15, texture=False)
    depth[:] = 0
    r = one([], color, depth)
    assert r.present and r.reason == "lens_blocked" and r.blocked_frac == pytest.approx(1.0)


def test_close_textured_product_not_blocked():
    """쥐려고 다가가 상품이 최소 거리 안 — 깊이는 없지만 밝고 무늬가 있음 → 가림 아님"""
    color, depth = scene(color_level=140, texture=True)
    depth[:] = 0
    r = one([], color, depth)
    assert not r.blocked and not r.present


def test_debounce_and_clear_time():
    color, depth = scene()
    pts = hand_points()
    hand_depth = paint_hand(depth.copy(), pts, 300, tilt=30)
    fake = Fake([Hand(pts, 0.9)])
    g = HandGuard(fake, now=-100.0)
    t = 0.0
    states = []
    for _ in range(config.HAND_ENTER_FRAMES):              # 들어옴: ENTER_FRAMES 번째에 present
        states.append(g.process(color, hand_depth, now=t).present)
        t += 1 / 30
    assert states == [False] * (config.HAND_ENTER_FRAMES - 1) + [True]
    fake.hands = []
    last_hit = t - 1 / 30
    for k in range(config.HAND_EXIT_FRAMES):                # 나감: EXIT_FRAMES 동안은 아직 present
        r = g.process(color, depth, now=t)
        assert r.present == (k < config.HAND_EXIT_FRAMES - 1)
        if r.present:
            assert r.reason == "hand"
        t += 1 / 30
    r = g.process(color, depth, now=last_hit + config.HAND_CLEAR_SEC + 0.01)
    assert not r.present and r.clear_sec >= config.HAND_CLEAR_SEC


def test_single_frame_blip_resets_clear_timer():
    """한 프레임만 잡혀도 (present 는 안 켜져도) 재개 시간은 처음부터"""
    color, depth = scene()
    pts = hand_points()
    fake = Fake([])
    g = HandGuard(fake, now=-100.0)
    assert g.process(color, depth, now=0.0).clear_sec > 50
    fake.hands = [Hand(pts, 0.9)]
    r = g.process(color, paint_hand(depth.copy(), pts, 300, tilt=30), now=1.0)
    assert not r.present and r.raw
    fake.hands = []
    assert g.process(color, depth, now=1.5).clear_sec == pytest.approx(0.5)


def test_stale_forces_present_and_resets_clear():
    color, depth = scene()
    g = HandGuard(Fake([]), now=-100.0)
    r = g.stale(now=5.0)
    assert r.present and r.reason == "camera_stale"
    r = g.process(color, depth, now=5.2)
    assert r.present and r.reason == "camera_stale"        # 디바운스 해제 전에는 이유 유지
    assert r.clear_sec == pytest.approx(0.2)


def test_report_json_roundtrip_and_draw():
    color, depth = scene()
    pts = hand_points()
    r = one([Hand(pts, 0.9)], color, paint_hand(depth, pts, 300, tilt=30))
    d = json.loads(r.to_json())
    assert d["present"] and d["hands"][0]["counted"] and d["reason"] == "hand"
    img = hand_guard.draw(color, r)
    assert img.shape == color.shape and not np.array_equal(img, color)


def test_hand_clear_ignores_lens_blocked():
    """상품이 렌즈 앞이라 계속 lens_blocked 여도, 손만 본 clear 시간은 늘어남 (로봇이 쥔 단계에서 재개 판단용)"""
    color, depth = scene(color_level=15, texture=False)
    depth[:] = 0
    g = HandGuard(Fake([]), now=-100.0)
    r = None
    for k in range(5):
        r = g.process(color, depth, now=float(k))
    assert r.present and r.reason == "lens_blocked" and r.clear_sec == 0.0
    assert r.hand_clear_sec > 100
    assert json.loads(r.to_json())["hand_clear_sec"] > 100
