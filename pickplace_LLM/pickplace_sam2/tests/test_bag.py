"""봉투 인식 (vision/bag.py) — 구겨진 가상 봉투를 RealSense 처럼 찍어서 (SAM 은 가짜 마스크, 로봇 · 카메라 없이)
  cd pickplace_sam2 && python3 -m pytest tests -q"""
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config                                                      # noqa: E402
from vision import bag, geometry                                   # noqa: E402

W, H = 320, 240                                                    # (빠르게 — RealSense 640x480 (f 615) 의 절반)
INTR = {"fx": 307.5, "fy": 307.5, "ppx": W / 2, "ppy": H / 2}
HOME = [605.0, -53.0, 0.0, 0.0, 180.0, -90.0]


def view_posx(cx=605.0, cy=-53.0, h=760.0, tilt=0.0):
    """카메라가 (cx, cy) 위 h 에서 (조금 기울여) 내려다보는 로봇 자세"""
    T = np.eye(4)
    T[:3, :3] = (Rotation.from_euler("x", 180, degrees=True) * Rotation.from_euler("x", tilt, degrees=True)).as_matrix()
    T[:3, 3] = [cx, cy - h * math.tan(math.radians(tilt)), h]
    M = T @ np.linalg.inv(geometry._GRIPPER2CAM)
    return [float(v) for v in M[:3, 3]] + [float(v) for v in Rotation.from_matrix(M[:3, :3]).as_euler("ZYZ", degrees=True)]


def make_bag(cx, cy, yaw, long=330.0, short=240.0, seed=0, handles=True, rough=0.06):
    """→ inside(x, y), height(x, y): 울퉁불퉁한 봉투 (가장자리 높고 가운데 낮음) + 손잡이 · 꼬리"""
    rng = np.random.default_rng(seed)
    ph, am = rng.uniform(0, 2 * np.pi, 6), rng.uniform(0.3, 1.0, 6)
    a = math.radians(yaw)

    def local(x, y):
        return (x - cx) * math.cos(a) + (y - cy) * math.sin(a), -(x - cx) * math.sin(a) + (y - cy) * math.cos(a)

    def rad(x, y):
        u, v = local(x, y)
        t = np.arctan2(v / short, u / long)
        wob = 1 + rough * sum(k * np.cos((i + 3) * t + p) for i, (k, p) in enumerate(zip(am, ph))) / 2
        return ((np.abs(u) / (long / 2)) ** 4 + (np.abs(v) / (short / 2)) ** 4) ** 0.25 / wob

    def inside(x, y):
        m = rad(x, y) <= 1
        if handles:
            u, v = local(x, y)
            m |= (np.abs(v - 20) < 14) & (u > 0) & (u < long / 2 + 90)          # 한쪽으로 길게 나온 손잡이
            m |= (np.abs(u + 60) < 12) & (v < 0) & (v > -short / 2 - 70)         # 꼬리
        return m

    def height(x, y):
        r = rad(x, y)
        h = np.where(r > 1, 12.0, np.where(r > 0.8, 110 + 40 * np.sin(5 * np.arctan2(y - cy, x - cx) + ph[0]), 25.0))
        return np.where(inside(x, y), h, 0.0)
    return inside, height


def shoot(scene, posx, rng, missing=0.25, noise=4.0):
    """(컬러, 깊이 mm, 내부값), 마스크"""
    inside, height = scene
    T = geometry.pose_matrix(posx) @ geometry._GRIPPER2CAM
    vv, uu = np.mgrid[0:H, 0:W]
    D = np.stack([(uu - INTR["ppx"]) / INTR["fx"], (vv - INTR["ppy"]) / INTR["fy"], np.ones_like(uu, float)], -1) @ T[:3, :3].T
    C = T[:3, 3]
    depth, mask, done = np.zeros(uu.shape), np.zeros(uu.shape, bool), np.zeros(uu.shape, bool)
    for z in np.arange(156.0, -1, -6.0):                           # 위에서부터 높이면과 만나는 곳
        s = (z - C[2]) / D[..., 2]
        x, y = C[0] + D[..., 0] * s, C[1] + D[..., 1] * s
        hit = ~done & (height(x, y) >= z)
        depth[hit], mask[hit] = s[hit], inside(x, y)[hit]
        done |= hit
    depth += rng.normal(0, noise, depth.shape)
    hole = rng.random(depth.shape) < missing * 0.3
    for _ in range(int(mask.sum() / 350)):                                         # 반사로 덩어리째 빈 깊이
        ys, xs = np.where(mask)
        k = rng.integers(len(ys))
        hole |= ((vv - ys[k]) ** 2 + (uu - xs[k]) ** 2 < rng.uniform(3, 10) ** 2)
    depth[hole & mask] = 0
    return (np.full((H, W, 3), 120, np.uint8), depth.astype(np.uint16), INTR), mask


@pytest.fixture(autouse=True)
def _cfg(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BASKET_CENTER", list(HOME))
    monkeypatch.setattr(config, "BASKET_YAW", 90.0)
    monkeypatch.setattr(config, "BAG_LONG", 250.0)
    monkeypatch.setattr(config, "BAG_SHORT", 150.0)
    monkeypatch.setattr(config, "BASKET_SIZE", (200.0, 200.0))
    monkeypatch.setattr(config, "BAG_RECT_FILE", str(tmp_path / "bag_rect.json"))
    monkeypatch.setattr(config, "LAST_BAG_IMAGE", str(tmp_path / "last_bag.jpg"))


class FakeMasker:
    def __init__(self):
        self.mask = None

    def masks(self, bgr, hint=None):
        return [(0.97, self.mask)] if self.mask is not None else []


def run(scene_fn, posx=None, **kw):
    posx, rng, mk = posx or view_posx(), np.random.default_rng(1), FakeMasker()
    n = iter(range(99))

    def capture():
        shot, mk.mask = shoot(scene_fn(next(n)), posx, rng, **kw)
        return shot
    return bag.BagFinder(masker=mk).locate(capture, posx)


def yaw_err(a, b):
    return abs((a - b + 90) % 180 - 90)


def true_center(*a, **k):
    """손잡이 · 꼬리를 뺀 실제 봉투 모양의 넓이 중심 (정답)"""
    inside, _ = make_bag(*a, **dict(k, handles=False))
    x, y = np.meshgrid(np.arange(a[0] - 300, a[0] + 300, 2.0), np.arange(a[1] - 300, a[1] + 300, 2.0))
    m = inside(x, y)
    return x[m].mean(), y[m].mean()


@pytest.mark.parametrize("seed,yaw,dx,dy,tilt", [(0, 90, 0, 0, 0), (1, 70, 30, -40, 0), (2, 25, -50, 20, 0), (3, -35, 20, 60, 0),
                                                 (4, 100, -30, -30, 12), (5, 0, 40, 10, 15)])
def test_crumpled_bag_becomes_rectangle(seed, yaw, dx, dy, tilt):
    cx, cy = HOME[0] + dx, HOME[1] + dy
    r = run(lambda k: make_bag(cx, cy, yaw, seed=seed), posx=view_posx(tilt=tilt))
    tx, ty = true_center(cx, cy, yaw, seed=seed)
    print("ERR", seed, round(math.hypot(r.x - tx, r.y - ty), 1), "mm", round(yaw_err(r.yaw, yaw), 1), "deg")
    assert math.hypot(r.x - tx, r.y - ty) < 12 and yaw_err(r.yaw, yaw) < 8
    assert (r.long, r.short) == (250.0, 150.0) and r.cover > 0.95
    d = [np.linalg.norm(np.subtract(a, b)) for a, b in zip(r.corners(), r.corners()[1:])]
    assert d == pytest.approx([250, 150, 250])


def test_handle_does_not_pull_center():
    a = run(lambda k: make_bag(605, -53, 60, handles=False))
    b = run(lambda k: make_bag(605, -53, 60, handles=True))
    assert math.hypot(a.x - b.x, a.y - b.y) < 8 and yaw_err(a.yaw, b.yaw) < 4


def test_saved_and_applied():
    r = run(lambda k: make_bag(620, -40, 80))
    d = json.load(open(config.BAG_RECT_FILE, encoding="utf-8"))
    assert d["long"] == 250 and len(d["corners"]) == 4 and os.path.exists(config.LAST_BAG_IMAGE)
    bag.apply_rect(r)
    assert config.BASKET_SIZE == (250.0, 150.0) and config.BASKET_CENTER[2:] == HOME[2:] and config.BASKET_YAW == r.yaw
    from logic.basket import BasketMap
    assert BasketMap(np.zeros((0, 3))).nu == 50                    # 봉투 지도도 이 크기로


def test_round_bag_keeps_taught_direction():
    r = run(lambda k: make_bag(605, -53, 30, long=300, short=295, rough=0.0, handles=False))
    assert r.yaw == 90.0


@pytest.mark.parametrize("scene,word", [
    (lambda k: make_bag(605, -53, 90, long=190, short=130, handles=False), "넓이"),               # 덜 펼쳐짐
    (lambda k: make_bag(605, -53, 90, long=460, short=100, handles=False, rough=0.0), "들어감"),   # 너무 가늘게
    (lambda k: make_bag(605 + 8 * k * (-1) ** k, -53 + 14 * k, 90, handles=False), "다르게"),      # 찍을 때마다 움직임
])
def test_bad_bag_is_refused(scene, word):
    with pytest.raises(bag.BagError, match=word):
        run(scene)


def test_far_from_taught_place_is_refused():
    with pytest.raises(bag.BagError, match="넘게 떨어짐"):
        run(lambda k: make_bag(850, -53, 90), posx=view_posx(cx=800))


def test_cut_by_photo_edge_is_refused():
    with pytest.raises(bag.BagError, match="사진 밖"):
        run(lambda k: make_bag(605, 40, 90, handles=False), posx=view_posx(h=560))
    run(lambda k: make_bag(605, -53, 0), posx=view_posx(cx=500, h=700))   # 손잡이만 나간 것은 괜찮음


def test_no_mask_or_no_depth_is_refused():
    with pytest.raises(bag.BagError, match="보이지 않음"):
        bag.BagFinder(masker=FakeMasker()).locate(lambda: shoot(make_bag(605, -53, 90), view_posx(), np.random.default_rng(0))[0], view_posx())
    with pytest.raises(bag.BagError, match="깊이"):
        posx, mk = view_posx(), FakeMasker()

        def capture():
            (c, d, i), mk.mask = shoot(make_bag(605, -53, 90), posx, np.random.default_rng(0))
            return c, d * 0, i
        bag.BagFinder(masker=mk).locate(capture, posx)


# ------------------------------------------------------------ PickPlace 흐름: 집기 전에, 봉투마다 한 번
def fake_pp(monkeypatch, scene, reach=True):
    from logic import pick_place as PP
    posx, rng, mk = view_posx(), np.random.default_rng(2), FakeMasker()
    log = []

    def capture(_):
        log.append("찍기")
        shot, mk.mask = shoot(scene(), posx, rng)
        return shot
    monkeypatch.setattr(config, "SETTLE_SEC", 0.0)
    monkeypatch.setattr(config, "BAG_DETECT", True)
    monkeypatch.setattr(config, "PICK_PRIORITY", "weight")
    arm = SimpleNamespace(movej=lambda q, **k: log.append("봉투촬영" if list(q) == list(config.BASKET_VIEW_POSE) else "이동"), rclpy=None,
                          current_posx=lambda: posx, ik_nearest=lambda p: [0] * 6 if reach else None, home=lambda: log.append("대기"))
    pp = PP.PickPlace(arm, SimpleNamespace(capture=capture), None, PP.load_products())
    pp.bag_finder = bag.BagFinder(masker=mk)
    pp.run_sequence = lambda seq: log.append(f"담기 {config.BASKET_SIZE[0]:.0f}x{config.BASKET_SIZE[1]:.0f}") or {}
    return pp, log


def test_detects_before_picking_once_per_bag(monkeypatch):
    pos = [(610, -60)]
    pp, log = fake_pp(monkeypatch, lambda: make_bag(*pos[0], 90))
    pp.run_order({"cola": 1})
    assert log == ["봉투촬영", "찍기", "찍기", "찍기", "담기 250x150"]
    log.clear()
    pp.run_order({"cola": 1})                                       # 같은 봉투 → 다시 찍지 않음
    assert log == ["담기 250x150"]
    pos[0] = (560, -20)
    pp.new_bag()
    pp.run_order({"cola": 1})                                       # 새 봉투 → 다시 인식
    assert log[1] == "봉투촬영" and abs(config.BASKET_CENTER[0] - 560) < 15


def test_failure_stops_before_picking(monkeypatch):
    pp, log = fake_pp(monkeypatch, lambda: make_bag(605, -53, 90, long=190, short=130, handles=False))
    with pytest.raises(bag.BagError):
        pp.run_order({"cola": 1})
    assert not any(s.startswith("담기") for s in log) and config.BASKET_CENTER == HOME and pp.bag_rect is None


def test_out_of_reach_restores_taught_place(monkeypatch):
    pp, log = fake_pp(monkeypatch, lambda: make_bag(640, -53, 90), reach=False)
    with pytest.raises(bag.BagError, match="닿지 않습니다"):
        pp.run_order({"cola": 1})
    assert config.BASKET_CENTER == HOME and config.BASKET_SIZE == (200.0, 200.0)


def test_no_camera_or_turned_off_uses_taught_place(monkeypatch):
    pp, log = fake_pp(monkeypatch, lambda: make_bag(605, -53, 90))
    monkeypatch.setattr(config, "BAG_DETECT", False)
    pp.run_order({"cola": 1})
    assert log == ["담기 200x200"]


def write_record(x, y, yaw):
    r = bag.BagRect(x, y, yaw, config.BAG_LONG, config.BAG_SHORT, 1.0, config.BAG_LONG, config.BAG_SHORT, 0.0)
    with open(config.BAG_RECT_FILE, "w", encoding="utf-8") as f:
        json.dump({**bag.asdict(r), "floor_z": 0.0}, f)


def test_turned_off_uses_record_without_looking(monkeypatch):
    pp, log = fake_pp(monkeypatch, lambda: make_bag(605, -53, 90))
    monkeypatch.setattr(config, "BAG_DETECT", False)
    write_record(615.0, -40.0, 80.0)
    pp.run_order({"cola": 1})
    assert log == ["담기 250x150"]                                   # 찍지 않고 기록한 자리 · 크기
    assert config.BASKET_CENTER[:2] == [615.0, -40.0] and config.BASKET_YAW == 80.0 and config.BASKET_CENTER[2:] == HOME[2:]


def test_record_far_from_taught_is_ignored(monkeypatch):
    pp, log = fake_pp(monkeypatch, lambda: make_bag(605, -53, 90))
    monkeypatch.setattr(config, "BAG_DETECT", False)
    write_record(605.0 + config.BAG_MAX_SHIFT + 50, -53.0, 90.0)
    pp.run_order({"cola": 1})
    assert log == ["담기 200x200"] and config.BASKET_CENTER == HOME
