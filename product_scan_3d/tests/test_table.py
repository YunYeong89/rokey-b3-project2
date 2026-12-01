import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from product_scan.cli import main
from product_scan.reconstruction import build_model
from product_scan.session import open_session, read_views, save_view
from product_scan.settings import load_settings
from product_scan.table import isolate_product, seen_twice

CONFIG = Path(__file__).parents[1] / "config/scan.example.toml"
SCAN, _ = load_settings(CONFIG)
SIZE = np.asarray(SCAN.expected_size_m)
ORIGIN = np.array([0.45, 0, SCAN.support_z_m])


def surface(size=SIZE, step=0.002):
    axes = [np.arange(-s / 2, s / 2 + 1e-9, step) for s in size[:2]]
    axes.append(np.arange(0.0, size[2] + 1e-9, step))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    edge = np.zeros(grid.shape[:3], dtype=bool)
    edge[[0, -1]] = edge[:, [0, -1]] = True
    edge[:, :, -1] = True
    return grid[edge] + ORIGIN


def make_session(tmp_path, extra=None, tilt=0.4, heave=0.004, body=None):
    """Views with a small pose error, a table, and optional extra points per view."""
    folder = open_session(tmp_path / "session", SCAN)
    rng = np.random.default_rng(0)
    x, y = np.meshgrid(np.arange(0.28, 0.62, 0.003), np.arange(-0.17, 0.17, 0.003))
    table = np.c_[x.ravel(), y.ravel(), np.full(x.size, SCAN.support_z_m)]
    outside = (np.abs(table[:, :2] - ORIGIN[:2]) > SIZE[:2] / 2).any(axis=1)
    table = table[outside]
    places = [(0.8, 0, 0.18), (0.1, 0, 0.18), (0.45, 0.4, 0.18)]
    places += [(0.45, -0.4, 0.18), (0.45, 0, 0.60)]
    for i, place in enumerate(places):
        parts = [table, surface() if body is None else body]
        if extra is not None:
            parts.append(extra(i))
        points = np.vstack(parts)
        points = points + rng.normal(0, 0.0002, points.shape)
        error = np.eye(4)
        error[:3, :3] = Rotation.from_euler("x", (i - 2) * tilt / 2, True).as_matrix()
        error[:3, 3] = ORIGIN - error[:3, :3] @ ORIGIN + [0, 0, (i - 2) * heave / 2]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", i * 33, degrees=True).as_matrix()
        pose[:3, 3] = place
        save_view(
            folder,
            (points - place) @ pose[:3, :3],
            error @ pose,
            i + 1,
            "optical",
            SCAN,
        )
    return folder


def test_table_is_removed_and_size_is_right(tmp_path):
    folder = make_session(tmp_path)
    with pytest.raises(ValueError, match="disagree"):
        build_model(folder, SCAN)
    model = build_model(folder, SCAN, remove_table=True)
    assert np.allclose(model.size_m, SIZE, atol=0.003)
    assert model.volume_m3 == pytest.approx(np.prod(SIZE), rel=0.06)


def test_residue_touching_the_foot_is_removed(tmp_path):
    def residue(_):
        x, y = np.meshgrid(np.arange(0, 0.06, 0.002), np.arange(-0.01, 0.01, 0.002))
        start = ORIGIN + [SIZE[0] / 2, 0, 0.005]
        return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)] + start

    model = build_model(make_session(tmp_path, residue), SCAN, remove_table=True)
    assert np.allclose(model.size_m, SIZE, atol=0.004)


def test_points_of_a_single_view_are_dropped(tmp_path):
    def flying(i):
        line = np.linspace(0, 0.03, 30)[:, None] * [1, 0, 0]
        return line + ORIGIN + [SIZE[0] / 2, 0, 0.06] if i == 0 else np.empty((0, 3))

    model = build_model(make_session(tmp_path, flying), SCAN, remove_table=True)
    assert np.allclose(model.size_m, SIZE, atol=0.005)


def test_seen_twice():
    a, b = np.array([[0.0, 0, 0], [1, 0, 0]]), np.array([[0.001, 0, 0]])
    out = seen_twice([a, b], 0.004)
    assert len(out[0]) == 1 and len(out[1]) == 1


def test_second_object_is_rejected():
    points = np.vstack([surface(), surface() + [0, 0.1, 0]])
    with pytest.raises(ValueError, match="more than one"):
        isolate_product(points, vars(SCAN), SCAN.voxel_m)


def test_product_cut_by_roi_is_rejected():
    points = surface() + [-0.14, 0, 0]
    points = points[points[:, 0] >= SCAN.roi_min_m[0]]
    with pytest.raises(ValueError, match="cut by the ROI"):
        isolate_product(points, vars(SCAN), SCAN.voxel_m)


def test_size_can_be_corrected_after_capture_but_not_the_roi(tmp_path):
    folder = make_session(tmp_path)
    changed = replace(SCAN, expected_size_m=[0.1, 0.1, 0.1])
    assert len(read_views(folder, changed)[0]) == 5
    with pytest.raises(ValueError, match="disagree"):
        build_model(folder, changed, remove_table=True)
    build_model(folder, changed, remove_table=True, check_size=False)
    with pytest.raises(ValueError, match="mismatch"):
        read_views(folder, replace(SCAN, roi_max_m=[0.6, 0.1, 0.35]))


def test_preview_records_the_skipped_check(tmp_path):
    folder = make_session(tmp_path)
    output = tmp_path / "preview"
    arguments = ["preview", "--config", str(CONFIG), "--session", str(folder)]
    arguments += ["--output", str(output), "--remove-table", "--skip-size-check"]
    assert main(arguments) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["table_removed"] and summary["size_checked"] is False
    with pytest.raises(SystemExit):
        main(
            ["register", *arguments[1:5], "--db", str(tmp_path / "x.db")]
            + ["--sku", "a", "--version", "1", "--skip-size-check"]
        )
