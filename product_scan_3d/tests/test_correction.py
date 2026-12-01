import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from product_scan import calibration
from product_scan.correction import load_correction
from product_scan.session import read_views
from product_scan.settings import ScanSettings

ERROR = calibration.correction_matrix(
    np.r_[np.deg2rad([0.9, -0.1, 0.1]), -0.013, -0.015, 0.001]
)
FRAME = "camera_depth_optical_frame"
SCAN = ScanSettings(
    topic="t",
    base_frame="base_link",
    camera_frame="",
    roi_min_m=[0.3, -0.15, 0.002],
    roi_max_m=[0.6, 0.15, 0.35],
    front_yaw_deg=0.0,
    support_z_m=0.0,
    expected_size_m=[0.06, 0.06, 0.1],
    size_tolerance_m=0.006,
    voxel_m=0.002,
    min_points_per_view=10,
)


def make_session(folder, error=ERROR, count=12, seed=0, varied=True, frame=FRAME):
    """A table and a box seen by poses that are recorded with a mounting error."""
    from dataclasses import asdict

    folder.mkdir()
    (folder / "session.json").write_text(
        json.dumps({"scan": asdict(SCAN), "format": 1})
    )
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(0.25, 0.65, 0.005), np.arange(-0.2, 0.2, 0.005))
    table = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    box = rng.uniform([0.42, -0.03, 0.02], [0.48, 0.03, 0.1], (400, 3))
    for i in range(count):
        azimuth = 2 * np.pi * i / count if varied else 0.0
        tilt = np.deg2rad(15 + 15 * (i % 4)) if varied else 0.0
        rotation = Rotation.from_euler("zx", [azimuth, np.pi - tilt]).as_matrix()
        true = np.eye(4)
        true[:3, :3] = rotation
        true[:3, 3] = [0.45, 0, 0.05] - rotation[:, 2] * 0.4
        points = np.vstack([table, box]) + rng.normal(0, 0.0003, (x.size + 400, 3))
        np.savez_compressed(
            folder / f"view-{seed:04d}{i:016d}-test.npz",
            points_camera_m=(points - true[:3, 3]) @ true[:3, :3],
            base_from_camera=true @ np.linalg.inv(error),
            stamp_ns=seed * 1000 + i,
            camera_frame=frame,
        )
    return folder


def write(tmp_path, result):
    path = tmp_path / "correction.json"
    path.write_text(json.dumps(result))
    return load_correction(path)


def test_known_error_is_recovered_and_validated(tmp_path):
    fit = make_session(tmp_path / "a")
    other = make_session(tmp_path / "b", seed=1)
    result = calibration.build(fit, [other])
    delta = np.linalg.inv(ERROR) @ np.asarray(result["matrix"])
    assert np.linalg.norm(delta[:3, 3]) < 0.0015
    assert np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec()) < 0.004
    assert [s["role"] for s in result["sessions"]] == ["fit", "validation"]
    _, raw = read_views(fit, SCAN)
    _, fixed = read_views(fit, SCAN, write(tmp_path, result))
    assert np.allclose(fixed, raw @ np.asarray(result["matrix"]))


def test_recalibrated_session_fails_validation(tmp_path):
    fit = make_session(tmp_path / "a")
    good = make_session(tmp_path / "b", error=np.eye(4), seed=1)
    with pytest.raises(ValueError, match="편차"):
        calibration.build(fit, [good])


def test_new_capture_is_never_corrected(tmp_path):
    correction = write(tmp_path, calibration.build(make_session(tmp_path / "a"), []))
    with pytest.raises(ValueError, match="new captures"):
        read_views(make_session(tmp_path / "b", seed=1), SCAN, correction)


def test_other_camera_frame_is_rejected(tmp_path):
    fit = make_session(tmp_path / "a")
    correction = write(tmp_path, calibration.build(fit, []))
    name = next(iter(correction.files))
    with pytest.raises(ValueError, match="frame"):
        correction.apply(np.eye(4), name, "camera_color_optical_frame")
    other = make_session(tmp_path / "b", seed=1, frame="other")
    with pytest.raises(ValueError, match="프레임"):
        calibration.build(fit, [other])


def test_monotonous_views_are_rejected(tmp_path):
    fit = make_session(tmp_path / "a", varied=False)
    with pytest.raises(ValueError):
        calibration.build(fit, [])


def test_oversized_error_is_rejected(tmp_path):
    error = ERROR.copy()
    error[:3, 3] = [0.04, 0, 0]
    with pytest.raises(ValueError, match="너무 큽니다"):
        calibration.build(make_session(tmp_path / "a", error=error), [])
