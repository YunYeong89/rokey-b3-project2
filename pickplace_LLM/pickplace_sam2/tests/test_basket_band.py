"""상자 벽 쪽 비닐 옆면 무시 (logic/basket.py BAG_SIDE_BAND) — 깊이 대신 상자 벽 기준 · 넣은 기록
  cd pickplace_sam2 && python3 -m pytest tests -q"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config                                                      # noqa: E402
from logic.basket import BasketMap, Item, Placed                   # noqa: E402

SPAM = Item("spam_can", 340, 92, 54, 56)


def to_xy(u, v):
    cx, cy = config.BASKET_CENTER[:2]
    c, s = math.cos(math.radians(config.BASKET_YAW)), math.sin(math.radians(config.BASKET_YAW))
    return cx + u * c - v * s, cy + u * s + v * c


def bag_points(center_item=False):
    """상자 바닥 + 벽 쪽 15mm 에 늘어진 비닐 옆면 (0~180mm) (+ 가운데 세운 콜라)"""
    fz = config.BASKET_CENTER[2]
    L, W = config.BASKET_SIZE
    out = []
    for u in np.arange(-L / 2 + 1, L / 2, 3):
        for v in np.arange(-W / 2 + 1, W / 2, 3):
            d = min(L / 2 - abs(u), W / 2 - abs(v))
            z = fz + (180 * (1 - d / 15) if d < 15 else 0)
            if center_item and abs(u - 20) < 33 and abs(v) < 33:
                z = fz + 122
            out.append((*to_xy(u, v), z))
    return np.array(out)


@pytest.fixture
def band(monkeypatch):
    monkeypatch.setattr(config, "BAG_SIDE_BAND", 20.0)


def uv(x, y):
    cx, cy = config.BASKET_CENTER[:2]
    c, s = math.cos(math.radians(config.BASKET_YAW)), math.sin(math.radians(config.BASKET_YAW))
    return (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c


def test_bag_sides_are_not_objects(band):
    bm = BasketMap(bag_points())
    assert bm.objects == []
    assert bm.find_spot(SPAM) is not None


def test_wall_items_come_from_record(band):
    can = Placed("cola", *to_xy(-config.BASKET_SIZE[0] / 2 + 33, 0), 66, 122, 0, 66, 380, False)
    bm = BasketMap(bag_points(), placed=[can])
    assert len(bm.objects) == 1 and abs(bm.objects[0].top - 66) < 1
    spot = bm.find_spot(SPAM)
    su, sv = uv(spot.x, spot.y)
    cu, cv = uv(can.x, can.y)
    assert abs(su - cu) >= (spot.du + can.du) / 2 - 1 or abs(sv - cv) >= (spot.dv + can.dv) / 2 - 1     # 캔과 안 겹침


def test_centre_still_uses_depth(band):
    bm = BasketMap(bag_points(center_item=True))
    assert len(bm.objects) == 1 and abs(bm.objects[0].top - 122) < 1


def test_band_off_is_old_behaviour(monkeypatch):
    monkeypatch.setattr(config, "BAG_SIDE_BAND", 0.0)
    bm = BasketMap(bag_points())
    assert len(bm.objects) == 1                                    # 비닐 옆면이 물건으로 보임 (예전)


# ------------------------------------------------------------------ 깊이를 못 읽은 칸 (UNKNOWN_AS_EMPTY)
def without(P, cu, cv, r):
    """(cu, cv) 둘레 r 안의 점을 뺌 (반사로 깊이를 못 읽은 곳)"""
    u, v = np.array([uv(x, y) for x, y in P[:, :2]]).T
    return P[np.hypot(u - cu, v - cv) > r]


def test_unread_floor_is_empty(band):
    P = without(bag_points(), -40, 0, 30)
    bm = BasketMap(P)
    assert bm.filled > 0 and bm.objects == [] and not bm.unknown.any()
    assert bm.find_spot(SPAM) is not None


def test_unread_hole_in_item_keeps_item_height(band):
    P = without(bag_points(center_item=True), 20, 0, 12)             # 가운데 콜라 윗면 한가운데가 안 읽힘
    bm = BasketMap(P)
    assert len(bm.objects) == 1
    i = int((20 + config.BASKET_SIZE[0] / 2) // config.GRID_CELL)
    j = int((0 + config.BASKET_SIZE[1] / 2) // config.GRID_CELL)
    assert abs(bm.height_grid()[i, j] - 122) < 1                      # 구멍도 콜라 높이


def test_unread_spot_with_record_is_occupied(band):
    can = Placed("cola", *to_xy(40, 0), 66, 66, 0, 122, 380, False)
    P = without(bag_points(), 40, 0, 45)                              # 넣은 콜라 자리가 통째로 안 읽힘
    bm = BasketMap(P, placed=[can])
    assert len(bm.objects) == 1 and abs(bm.objects[0].top - 122) < 1


# ------------------------------------------------------------------ 상자를 찍을 때 여러 장 합치기 (vision/geometry.merge_depth)
def test_merge_depth_fills_flicker_and_drops_outliers():
    from vision import geometry
    rng = np.random.default_rng(0)
    truth = np.full((40, 60), 600.0)
    truth[10:30, 20:40] = 480.0                                     # 물건
    frames = []
    for _ in range(10):
        f = truth + rng.normal(0, 3.0, truth.shape)
        f[rng.random(truth.shape) < 0.35] = 0                       # 깜빡이는 반사 구멍
        f[rng.random(truth.shape) < 0.02] += 150                    # 튀는 값
        f[5, 5] = 0                                                  # 늘 같은 반사
        frames.append(f.astype(np.uint16))
    one, merged = frames[0], geometry.merge_depth(frames, 0.5)
    assert (merged > 0).mean() > (one > 0).mean() + 0.2              # 더 많이 읽힘
    ok = merged > 0
    assert np.abs(merged[ok].astype(float) - truth[ok]).max() < 20   # 튀는 값이 남지 않음
    assert merged[5, 5] == 0 and merged.dtype == one.dtype
