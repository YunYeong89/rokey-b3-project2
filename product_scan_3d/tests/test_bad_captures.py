import json

import numpy as np
import pytest

from product_scan.capture import check_product
from product_scan.planar import register_frames
from product_scan.session import crop, product_surface_count, transform_points
from product_scan.viewer import main
from round_scan import CAN, SCAN, make_session

REGISTER = ["--all", "--remove-table", "--align-table", "--register", "--info"]


def view(path):
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def spoil(path, keep):
    """Remove the product but keep the table, like a camera that was too close."""
    data = view(path)
    base = transform_points(data["points_camera_m"], data["base_from_camera"])
    high = base[:, 2] > 0.018
    data["points_camera_m"] = data["points_camera_m"][~high | (keep & high)]
    np.savez_compressed(path, **data)


def session(tmp_path, bad=(14,)):
    folder = make_session(tmp_path / "s", CAN, seed=5)
    files = sorted(folder.glob("view-*.npz"))
    for i in bad:
        spoil(files[i], False)
    return folder, files


def run(folder, tmp_path, *extra):
    arguments = ["--session", str(folder), *REGISTER, "--output", "out.ply"]
    return main([*arguments, "--registration-report", "r.json", *extra], root=tmp_path)


def test_one_bad_capture_does_not_stop_registration(tmp_path, capsys):
    folder, files = session(tmp_path)
    assert run(folder, tmp_path) == 0
    assert (tmp_path / "out.ply").exists()
    frames = json.loads((tmp_path / "r.json").read_text())["frames"]
    assert [f["index"] for f in frames if f["status"] == "skipped"] == [14]
    assert frames[14]["excluded"] and frames[14]["file"] == files[14].name
    captured = capsys.readouterr()
    assert "[14]" in captured.err and "건너뛰" in captured.err
    assert "표시 18개" in captured.out


def test_skipped_capture_is_not_merged_or_used_as_target():
    rng = np.random.default_rng(0)
    angle, z = rng.uniform(0, 6.28, (4, 4000)), rng.uniform(0.0, 0.1, (4, 4000))
    good = [np.c_[0.03 * np.cos(a), 0.03 * np.sin(a), h] for a, h in zip(angle, z)]
    stray = rng.uniform([-0.05, -0.05, 0.03], [0.05, 0.05, 0.04], (40, 3))
    _, clean = register_frames(good)
    _, mixed = register_frames([*good, stray])
    assert mixed[4]["status"] == "skipped"
    for a, b in zip(clean, mixed):
        assert a["before"] == b["before"] and a["shift_xy_mm"] == b["shift_xy_mm"]


def test_capture_without_any_product_point_is_skipped(tmp_path):
    folder, files = session(tmp_path, bad=())
    data = view(files[3])
    data["points_camera_m"] = data["points_camera_m"][:5]
    np.savez_compressed(files[3], **data)
    assert run(folder, tmp_path) == 0
    frames = json.loads((tmp_path / "r.json").read_text())["frames"]
    assert frames[3]["status"] == "skipped"


def test_bad_reference_is_an_error(tmp_path, capsys):
    folder, _ = session(tmp_path, bad=(0,))
    assert run(folder, tmp_path) == 1
    assert "--reference" in capsys.readouterr().err
    assert not (tmp_path / "out.ply").exists()
    assert run(folder, tmp_path, "--reference", "1") == 0


def test_mostly_bad_session_is_an_error(tmp_path, capsys):
    folder, _ = session(tmp_path, bad=range(1, 12))
    assert run(folder, tmp_path) == 1
    assert "ROI" in capsys.readouterr().err


def test_correction_for_other_captures_is_still_fatal(tmp_path):
    folder, files = session(tmp_path, bad=())
    correction = {
        "format": 1,
        "kind": "camera_correction",
        "camera_frame": "optical",
        "matrix": np.eye(4).tolist(),
        "sessions": [{"files": [p.name for p in files if p != files[14]]}],
    }
    path = tmp_path / "c.json"
    path.write_text(json.dumps(correction))
    assert run(folder, tmp_path, "--camera-correction", str(path)) == 1
    assert not (tmp_path / "out.ply").exists()


def test_capture_counts_the_product_and_not_the_table(tmp_path):
    folder, files = session(tmp_path, bad=(14,))
    good, bad = view(files[0]), view(files[14])
    pose = bad["base_from_camera"]
    pose = pose.copy()
    pose[2, 3] += 0.015  # the table rises into the ROI, as with a wrong TF
    table = crop(transform_points(bad["points_camera_m"], pose), SCAN)
    assert len(table) > 10 * SCAN.min_points_per_view
    assert product_surface_count(bad["points_camera_m"], pose, SCAN) < 100
    with pytest.raises(ValueError, match="Move the camera back"):
        check_product(bad["points_camera_m"], pose, SCAN)
    assert check_product(good["points_camera_m"], good["base_from_camera"], SCAN) > 500


def test_capture_works_when_no_table_is_visible(tmp_path):
    _, files = session(tmp_path, bad=())
    data = view(files[0])
    base = transform_points(data["points_camera_m"], data["base_from_camera"])
    only = data["points_camera_m"][base[:, 2] > 0.06]
    assert check_product(only, data["base_from_camera"], SCAN) > 100
