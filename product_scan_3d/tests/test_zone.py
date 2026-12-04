"""Finding the one object in the scan zone (ported from the voice scan, project2)."""

from pathlib import Path

import numpy as np
import pytest

from product_scan.settings import load_settings
from product_scan.zone import (
    ZoneError,
    find_object,
    min_area_rect,
    recentred_roi,
    write_scan_config,
)

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "config/scan.toml"
_SCAN, _ = load_settings(CONFIG)
# The voice scan zone: X 275..575, Y -225..225 mm.
from dataclasses import replace  # noqa: E402

SCAN = replace(_SCAN, roi_min_m=[0.275, -0.225, _SCAN.roi_min_m[2]],
               roi_max_m=[0.575, 0.225, _SCAN.roi_max_m[2]])

def table(step=0.004):
    x, y = np.meshgrid(np.arange(0.2, 0.7, step), np.arange(-0.25, 0.25, step))
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def cylinder(centre, diameter, height, step=0.003):
    r = diameter / 2
    a = np.arange(0, 2 * np.pi, step / r)
    z = np.arange(0, height, step)
    side = np.c_[
        np.repeat(centre[0] + r * np.cos(a), len(z)),
        np.repeat(centre[1] + r * np.sin(a), len(z)),
        np.tile(z, len(a)),
    ]
    rr, aa = np.meshgrid(np.arange(0, r, step), a)
    top = np.c_[centre[0] + (rr * np.cos(aa)).ravel(), centre[1] + (rr * np.sin(aa)).ravel(),
                np.full(rr.size, height)]
    return np.r_[side, top]


def box(centre, width, depth, height, yaw_deg=0.0, step=0.003):
    u = np.arange(-width / 2, width / 2, step)
    v = np.arange(-depth / 2, depth / 2, step)
    z = np.arange(0, height, step)
    faces = [np.array(np.meshgrid(u, v, [height])).reshape(3, -1).T]
    for x in (-width / 2, width / 2):
        faces.append(np.array(np.meshgrid([x], v, z)).reshape(3, -1).T)
    for y in (-depth / 2, depth / 2):
        faces.append(np.array(np.meshgrid(u, [y], z)).reshape(3, -1).T)
    p = np.concatenate(faces)
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    p[:, :2] = p[:, :2] @ np.array([[c, s], [-s, c]])
    return p + [centre[0], centre[1], 0]


def test_finds_a_can_centre_height_and_round_shape():
    found = find_object(np.r_[table(), cylinder((0.42, 0.03), 0.066, 0.124)], SCAN)
    assert found.centre_xy == pytest.approx((0.42, 0.03), abs=0.003)
    assert found.height_m == pytest.approx(0.124, abs=0.004)
    assert found.diameter_m == pytest.approx(0.066, abs=0.006)
    assert found.shape == "round"


def test_finds_a_turned_box():
    found = find_object(np.r_[table(), box((0.45, -0.04), 0.088, 0.024, 0.163, 30)], SCAN)
    assert found.shape == "rect"
    assert (found.width_m, found.depth_m) == pytest.approx((0.088, 0.024), abs=0.004)
    assert found.yaw_deg == pytest.approx(30, abs=3)
    assert found.centre_xy == pytest.approx((0.45, -0.04), abs=0.003)


def test_one_product_with_a_gap_in_depth_is_still_one_object():
    can = cylinder((0.42, 0.0), 0.066, 0.124)
    can = can[(can[:, 2] < 0.045) | (can[:, 2] > 0.07)]  # a shiny label without depth
    assert find_object(np.r_[table(), can], SCAN).height_m == pytest.approx(0.124, abs=0.004)


@pytest.mark.parametrize(
    "objects, speech, code",
    [
        ([], "보이지 않아요", "empty"),
        ([cylinder((0.35, -0.08), 0.06, 0.1), cylinder((0.52, 0.08), 0.06, 0.1)], "여러 개", "several"),
        ([cylinder((0.29, 0.0), 0.06, 0.1)], "가장자리", "edge"),
    ],
)
def test_problems_are_spoken(objects, speech, code):
    with pytest.raises(ZoneError) as error:
        find_object(np.concatenate([table(), *objects]), SCAN)
    assert speech in error.value.speech and error.value.code == code


def test_min_area_rect_of_a_square_turned_45():
    xy = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], float)
    w, d, _, centre = min_area_rect(xy)
    assert (w, d) == pytest.approx((np.sqrt(2), np.sqrt(2)))
    assert centre == pytest.approx((0, 0), abs=1e-9)


def test_recentred_config_is_a_valid_scan_config(tmp_path):
    found = find_object(np.r_[table(), cylinder((0.42, 0.03), 0.066, 0.124)], SCAN)
    lo, hi = recentred_roi(found, SCAN)
    path = tmp_path / "scan.toml"
    path.write_text(write_scan_config(CONFIG.read_text(), lo, hi, [0.066, 0.066, 0.124]))
    scan, _ = load_settings(path)
    assert scan.roi_min_m[:2] == pytest.approx([0.42 - 0.073, 0.03 - 0.073], abs=0.006)
    assert scan.roi_min_m[2] == SCAN.roi_min_m[2]
    assert scan.expected_size_m == pytest.approx([0.066, 0.066, 0.124])
