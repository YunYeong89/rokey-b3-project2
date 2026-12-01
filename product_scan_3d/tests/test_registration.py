import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from product_scan.cli import main
from product_scan.database import fetch
from product_scan.grasp import generate_grasps
from product_scan.reconstruction import build_model, convex_geometry
from product_scan.session import open_session, save_view
from product_scan.settings import load_settings


CONFIG = Path(__file__).parents[1] / "config/scan.example.toml"


def make_session(tmp_path, count=5):
    scan, gripper = load_settings(CONFIG)
    folder = open_session(tmp_path / "session", scan)
    size = np.asarray(scan.expected_size_m)
    origin = np.array([0.45, 0, scan.support_z_m])
    positions = [(0.8, 0, 0.18), (0.1, 0, 0.18), (0.45, 0.4, 0.18),
                 (0.45, -0.4, 0.18), (0.45, 0, 0.60)]
    for i, position in enumerate(positions[:count]):
        axis = (0, 0, 1, 1, 2)[i]
        fixed = (size[0] / 2, -size[0] / 2, size[1] / 2, -size[1] / 2, size[2])[i]
        bounds = [(-size[0] / 2, size[0] / 2), (-size[1] / 2, size[1] / 2), (0.002, size[2])]
        xyz = [np.array([fixed]) if a == axis else np.linspace(*bounds[a], 35) for a in range(3)]
        points_base = np.stack(np.meshgrid(*xyz, indexing="ij"), axis=-1).reshape(-1, 3) + origin
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", i * 33, degrees=True).as_matrix()
        pose[:3, 3] = position
        camera_points = (points_base - pose[:3, 3]) @ pose[:3, :3]
        save_view(folder, camera_points, pose, i + 1, "optical", scan)
    return folder, scan, gripper


def test_cube_volume_centroid():
    points = np.array([[x, y, z] for x in (2, 5) for y in (3, 7) for z in (1, 6)], float)
    vertices, faces, _, center, volume = convex_geometry(points)
    assert np.allclose(center, [3.5, 5, 3.5])
    assert volume == pytest.approx(60)
    assert np.all(faces >= 0) and np.max(faces) < len(vertices)


def test_end_to_end(tmp_path):
    session, scan, gripper = make_session(tmp_path)
    model = build_model(session, scan)
    assert np.allclose(model.center_m, [0, 0, 0.06], atol=0.002)
    assert model.volume_m3 == pytest.approx(np.prod(scan.expected_size_m), rel=0.04)
    candidates = generate_grasps(model, gripper)
    assert candidates and candidates[0]["mode"].startswith("side")
    for candidate in candidates:
        rotation = np.array(candidate["rotation_object_from_grasp"])
        assert np.isclose(np.linalg.det(rotation), 1)
        assert candidate["opening_m"] <= gripper.max_open_m
        assert candidate["insertion_m"] <= gripper.finger_reach_m - gripper.palm_margin_m + 1e-9
        assert candidate["validated"] is False
    db = tmp_path / "products.sqlite3"
    common = ["--config", str(CONFIG), "--session", str(session)]
    preview = tmp_path / "preview"
    assert main(["preview", *common, "--output", str(preview)]) == 0
    assert (preview / "cloud.ply").exists()
    db_args = ["--db", str(db), "--sku", "BOX-1", "--version", "1"]
    assert main(["register", *common, *db_args]) == 0
    metadata, saved, cloud, mesh = fetch(db, "BOX-1", "1")
    assert np.allclose(metadata["center_m"], model.center_m)
    assert len(saved) == len(candidates) and cloud.startswith(b"ply") and mesh.startswith(b"ply")
    with pytest.raises(SystemExit) as error:
        main(["register", *common, *db_args])
    assert error.value.code == 1
    output = tmp_path / "export"
    assert main(["export", *db_args, "--output", str(output)]) == 0
    assert json.loads((output / "model.json").read_text()) == metadata
    assert (output / "mesh.ply").read_bytes() == mesh


def test_incomplete_scan(tmp_path):
    session, scan, _ = make_session(tmp_path, count=4)
    with pytest.raises(ValueError, match="at least"):
        build_model(session, scan)


def test_too_wide(tmp_path):
    session, scan, gripper = make_session(tmp_path)
    model = build_model(session, scan)
    assert not generate_grasps(model, replace(gripper, max_open_m=0.040))


def test_asymmetric_tetrahedron():
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 4, 0], [0, 0, 6]], float)
    _, _, _, center, volume = convex_geometry(points)
    assert np.allclose(center, [0.5, 1, 1.5])
    assert volume == pytest.approx(8)
