import json
from dataclasses import asdict

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from product_scan import view_registration as vr
from product_scan.correction import load_correction
from product_scan.session import read_views
from product_scan.settings import ScanSettings

FRAME = "camera_depth_optical_frame"
ERROR = vr.correction_matrix(np.r_[np.deg2rad([0.8, -0.2, 0.1]), -0.011, -0.015, 0.002])
SCAN = ScanSettings(
    topic="t",
    base_frame="base_link",
    camera_frame="",
    roi_min_m=[0.3, -0.15, 0.002],
    roi_max_m=[0.6, 0.15, 0.35],
    front_yaw_deg=0.0,
    support_z_m=0.0,
    expected_size_m=[0.05, 0.07, 0.1],
    size_tolerance_m=0.006,
    voxel_m=0.002,
    min_points_per_view=10,
)
CENTRE = np.array([0.45, 0.0])
SIZE = np.array([0.05, 0.07, 0.10])


def box_faces(yaw, step=0.0015):
    """Faces of an upright box (no bottom) with their outward normals, in BASE."""
    half = SIZE / 2
    faces = []
    for axis in range(3):
        for sign in (-1, 1) if axis < 2 else (1,):
            u, v = [a for a in range(3) if a != axis]
            gu = np.arange(-half[u], half[u], step) + step / 2
            gv = np.arange(-half[v], half[v], step) + step / 2
            a, b = np.meshgrid(gu, gv)
            points = np.zeros((a.size, 3))
            points[:, u], points[:, v] = a.ravel(), b.ravel()
            points[:, axis] = sign * half[axis]
            normal = np.zeros(3)
            normal[axis] = sign
            faces.append((points, normal))
    turn = Rotation.from_euler("z", yaw).as_matrix()
    shift = np.r_[CENTRE, SIZE[2] / 2]
    return [(p @ turn.T + shift, turn @ n) for p, n in faces]


def table_points(step=0.003):
    x, y = np.meshgrid(np.arange(0.33, 0.57, step), np.arange(-0.12, 0.12, step))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    inside = (np.abs(points[:, :2] - CENTRE) < SIZE[:2].max() / 2 + 0.002).all(axis=1)
    return points[~inside]


def camera_pose(azimuth, elevation, distance=0.32):
    """Optical frame (z forward) looking at the box centre."""
    target = np.r_[CENTRE, SIZE[2] / 2]
    direction = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    eye = target + distance * direction
    z = (target - eye) / distance
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.c_[x, np.cross(z, x), z]
    pose[:3, 3] = eye
    return pose


def make_session(
    folder,
    error=ERROR,
    count=12,
    seed=0,
    yaw=0.3,
    same_pose=False,
    frame=FRAME,
    finger=False,
):
    folder.mkdir()
    (folder / "session.json").write_text(
        json.dumps({"scan": asdict(SCAN), "format": 1})
    )
    rng = np.random.default_rng(seed)
    faces, table = box_faces(yaw), table_points()
    for i in range(count):
        azimuth = 0.0 if same_pose else 2 * np.pi * i / count + seed
        elevation = np.deg2rad(50.0 if same_pose else (60, 50, 40)[i % 3])
        true = camera_pose(azimuth, elevation)
        eye = true[:3, 3]
        seen = [table]
        for points, normal in faces:
            if normal @ (eye - points.mean(axis=0)) > 0:
                seen.append(points)
        points = np.vstack(seen)
        points = points + rng.normal(0, 0.0003, points.shape)
        camera = (points - true[:3, 3]) @ true[:3, :3]
        if finger:  # a flat plate rigid with the camera, close to the lens
            u, v = np.meshgrid(
                np.arange(-0.04, 0.04, 0.0015), np.arange(0.03, 0.07, 0.0015)
            )
            plate = np.c_[u.ravel(), v.ravel(), np.full(u.size, 0.12)]
            camera = np.vstack([camera, plate])
        np.savez_compressed(
            folder / f"view-{seed:04d}{i:016d}-test.npz",
            points_camera_m=camera,
            base_from_camera=true @ np.linalg.inv(error),
            stamp_ns=seed * 1000 + i,
            camera_frame=frame,
        )
    return folder


def box_extents(folder, matrix):
    """Box size along its own axes, from the corrected product points."""
    views = vr.read_session(folder)[0]
    points = np.vstack([vr.to_base(v, matrix)[0] for v in views])
    points = points[points[:, 2] > 0.008]
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    _, _, axes = np.linalg.svd(xy, full_matrices=False)
    along = xy @ axes.T
    width = np.sort(
        np.percentile(along, 99.5, axis=0) - np.percentile(along, 0.5, axis=0)
    )
    return np.r_[width, np.percentile(points[:, 2], 99.5)]


@pytest.fixture(scope="module")
def two_sessions(tmp_path_factory):
    root = tmp_path_factory.mktemp("views")
    up = make_session(root / "up", seed=0, yaw=0.3)
    down = make_session(root / "down", seed=1, yaw=1.1)
    return up, down, vr.build([up, down])


def test_known_mount_error_is_removed(two_sessions):
    up, down, result = two_sessions
    for session in result["sessions"]:
        assert session["role"] == "fit"
        assert session["after"]["median_mm"] < 0.5
        assert session["after"]["p90_mm"] < 0.4 * session["before"]["p90_mm"]
    size = box_extents(up, np.asarray(result["matrix"]))
    assert np.allclose(size, [0.05, 0.07, 0.10], atol=0.0015)
    assert result["heldout_worse_median_mm"] < vr.MAX_HELDOUT_MEDIAN_MM


def test_uncorrected_box_is_blurred(two_sessions):
    up, _, _ = two_sessions
    assert not np.allclose(box_extents(up, np.eye(4)), [0.05, 0.07, 0.10], atol=0.003)


def test_result_is_a_camera_correction_file(two_sessions, tmp_path):
    up, _, result = two_sessions
    path = tmp_path / "correction.json"
    path.write_text(json.dumps(result))
    correction = load_correction(path)
    _, raw = read_views(up, SCAN)
    _, fixed = read_views(up, SCAN, correction)
    assert np.allclose(fixed, raw @ np.asarray(result["matrix"]))
    assert result["method"] == "view_consistency"


def test_validation_session_is_checked_but_not_fitted(tmp_path):
    fit = make_session(tmp_path / "a", count=9)
    other = make_session(tmp_path / "b", seed=1, yaw=1.1, count=9)
    result = vr.build([fit], [other])
    roles = {s["name"]: s["role"] for s in result["sessions"]}
    assert roles == {"a": "fit", "b": "validation"}
    assert result["sessions"][1]["after"]["median_mm"] < 0.6


def test_points_close_to_the_camera_are_dropped(tmp_path):
    # Fingers or a bracket in sight move with the camera; they say nothing about the mount.
    folder = make_session(tmp_path / "a", count=8, finger=True)
    views = vr.read_session(folder)[0]
    assert all(np.linalg.norm(v.points, axis=1).min() > vr.MIN_RANGE_M for v in views)
    assert sum(len(v.points) for v in views) > 8 * 1000


def test_one_viewpoint_cannot_reveal_the_mount(tmp_path):
    folder = make_session(tmp_path / "a", count=9, same_pose=True)
    with pytest.raises(ValueError, match="줄지 않았습니다|불안정"):
        vr.build([folder])


def test_unstable_estimate_is_refused(tmp_path, monkeypatch):
    folder = make_session(tmp_path / "a", count=9)
    monkeypatch.setattr(vr, "MAX_HELDOUT_MEDIAN_MM", -1.0)
    with pytest.raises(ValueError, match="불안정"):
        vr.build([folder])


def test_too_large_correction_is_refused(tmp_path):
    error = vr.correction_matrix(np.r_[0, 0, 0, 0.05, 0, 0])
    folder = make_session(tmp_path / "a", error=error, count=9)
    with pytest.raises(ValueError):
        vr.build([folder])


def test_too_few_views(tmp_path):
    folder = make_session(tmp_path / "a", count=5)
    with pytest.raises(ValueError, match="최소"):
        vr.build([folder])


def test_mixed_camera_frames(tmp_path):
    a = make_session(tmp_path / "a", count=8)
    b = make_session(tmp_path / "b", seed=1, count=8, frame="other_frame")
    with pytest.raises(ValueError, match="카메라 프레임"):
        vr.build([a], [b])


def test_same_files_twice(tmp_path):
    a = make_session(tmp_path / "a", count=8)
    with pytest.raises(ValueError, match="두 번"):
        vr.build([a, a])


def test_cli_never_overwrites(tmp_path, capsys):
    folder = make_session(tmp_path / "a", count=8)
    output = tmp_path / "out.json"
    output.write_text("{}")
    assert vr.main(["--session", str(folder), "--output", str(output)]) == 1
    assert output.read_text() == "{}"
    assert "오류" in capsys.readouterr().err
