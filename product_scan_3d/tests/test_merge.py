import json

import numpy as np
import pytest

from product_scan import merge
from product_scan.cli import main
from product_scan.merge import (
    Profile,
    fill_gaps,
    flip,
    lathe,
    load_scan,
    make_profile,
    merge_profiles,
    merge_sessions,
    mesh_volume,
)
from round_scan import CAN, CONE, CUP, SCAN, cameras, make_session, volume

# Shapes and seeds that were not used while developing the method.
SMALL_CUP = [
    (0, 0),
    (0.03, 0),
    (0.042, 0.12),
    (0.045, 0.12),
    (0.045, 0.126),
    (0, 0.126),
]
JAR = [(0, 0), (0.04, 0), (0.04, 0.07), (0.028, 0.085), (0.028, 0.1), (0, 0.1)]


def profile(outline, height=None, seed=None):
    height = height or outline[-1][1]
    z = (np.arange(int(np.ceil(height / 0.002))) + 0.5) * 0.002
    wall = [p for p in outline if p[0] > 0]
    radius = np.interp(z, [p[1] for p in wall], [p[0] for p in wall])
    radius[z < merge.FOOT_M] = np.nan
    return Profile(np.zeros((1, 3)), radius, height, 0.0, 0.002)


def turned(outline):
    height = outline[-1][1]
    return [(r, height - z) for r, z in reversed(outline)]


@pytest.mark.parametrize("outline", [SMALL_CUP, JAR, CAN])
def test_end_to_end_accuracy(tmp_path, outline):
    up = make_session(tmp_path / "up", outline, seed=11)
    down = make_session(tmp_path / "down", outline, True, seed=12, shift=(0.01, 0.02))
    model = merge_sessions(up, down, SCAN)
    q = model.quality
    assert model.volume_m3 == pytest.approx(volume(outline), rel=0.03)
    assert q["height_m"] == pytest.approx(outline[-1][1], abs=0.0015)
    widest = 2 * max(r for r, _ in outline)
    assert q["max_diameter_m"] == pytest.approx(widest, abs=0.002)
    assert q["bottom_diameter_m"] == pytest.approx(2 * outline[1][0], abs=0.003)
    assert q["problems"] == []


def test_mesh_is_watertight_and_outward():
    vertices, faces = lathe(np.array([0, 0.05, 0.1]), np.array([0.03, 0.04, 0.035]))
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    forward = {tuple(e) for e in edges}
    assert len(forward) == len(edges)
    assert all((b, a) in forward for a, b in forward)
    frustum = (
        np.pi
        * 0.05
        / 3
        * ((0.03**2 + 0.03 * 0.04 + 0.04**2) + (0.04**2 + 0.04 * 0.035 + 0.035**2))
    )
    assert mesh_volume(vertices, faces) == pytest.approx(frustum, rel=0.002)


def test_flip_is_a_rotation_not_a_mirror():
    axes = flip(np.eye(3), 0.0) - flip(np.zeros((3, 3)), 0.0)
    assert np.linalg.det(axes) == pytest.approx(1)
    assert np.allclose(flip(np.array([[0, 0, 0.02]]), 0.1), [[0, 0, 0.08]])


def test_lower_and_upper_ends_come_from_the_other_scan():
    up, down = profile(CONE), profile(turned(CONE))
    model = merge_profiles(up, down)
    expected = np.interp(model.z, [0, 0.09], [0.030, 0.045])
    assert np.allclose(model.radius, expected, atol=3e-4)
    assert model.quality["interpolated_bins"] == 0


def test_second_scan_that_was_not_flipped_is_rejected_even_when_forced():
    for force in (False, True):
        with pytest.raises(ValueError, match="flipped"):
            merge_profiles(profile(CONE), profile(CONE), allow_mismatch=force)


def near_table_error(outline, depth=0.002, below=0.5):
    """Profile whose wall reads `depth` too far inward on the half near the table."""
    result = profile(outline)
    radius = result.radius.copy()
    radius[result.z < below * result.height_m] -= depth
    return Profile(result.points, radius, result.height_m, 0.0, 0.002)


def test_assume_flipped_skips_only_the_flip_check():
    # The same pose twice: with the flip taken on trust, the radius check still holds.
    with pytest.raises(ValueError, match="radius differs"):
        merge_profiles(profile(CONE), profile(CONE), assume_flipped=True)
    model = merge_profiles(
        profile(CONE), profile(CONE), allow_mismatch=True, assume_flipped=True
    )
    assert any("flip confirmed by the user" in p for p in model.quality["problems"])


def test_shared_near_table_error_is_mostly_averaged_out_when_flip_is_confirmed():
    # Both scans read their own lower half 2 mm inward: it looks unflipped.
    up, down = near_table_error(CAN), near_table_error(CAN)
    with pytest.raises(ValueError, match="assume-flipped"):
        merge_profiles(up, down, allow_mismatch=True)
    model = merge_profiles(up, down, allow_mismatch=True, assume_flipped=True)
    body = (model.z > 0.015) & (model.z < 0.105)
    # Each scan counts most far from its own table: less than half the error remains.
    assert np.abs(model.radius[body] - 0.033).max() < 0.001


def test_assume_flipped_changes_nothing_for_a_normal_pair():
    up, down = profile(CONE), profile(turned(CONE))
    plain, trusted = merge_profiles(up, down), merge_profiles(
        up, down, assume_flipped=True
    )
    assert np.array_equal(plain.radius, trusted.radius)
    assert trusted.quality["problems"] == []


def test_different_height_is_rejected():
    taller = turned([(0, 0), (0.030, 0), (0.045, 0.097), (0, 0.097)])
    with pytest.raises(ValueError, match="height differs"):
        merge_profiles(profile(CONE), profile(taller))


def test_different_radius_is_rejected_and_recorded_when_forced():
    wider = [(r * 1.08, z) for r, z in CONE]
    with pytest.raises(ValueError, match="radius differs"):
        merge_profiles(profile(CONE), profile(turned(wider)))
    model = merge_profiles(profile(CONE), profile(turned(wider)), allow_mismatch=True)
    assert model.quality["problems"]
    assert model.quality["radius_bias_up_minus_down_m"] < -0.002


def test_bias_shared_by_both_scans_is_not_detectable(tmp_path):
    """Documents the limit: only a reference object can reveal a scale error."""
    up = make_session(tmp_path / "up", CONE, seed=21, scale=1.04)
    down = make_session(tmp_path / "down", CONE, True, seed=22, scale=1.04)
    model = merge_sessions(up, down, SCAN)
    assert model.quality["problems"] == []
    assert model.volume_m3 > 1.08 * volume(CONE)


def test_square_like_product_is_rejected(tmp_path):
    folder = make_session(tmp_path / "up", CAN, squash=0.75)
    with pytest.raises(ValueError, match="not round"):
        make_profile(*load_scan(folder, SCAN), SCAN.voxel_m)


def test_one_sided_views_are_rejected(tmp_path):
    views = [c for c in cameras() if c[0] > 0.2 and abs(c[1]) < 0.25]
    folder = make_session(tmp_path / "up", CAN, views=views)
    with pytest.raises(ValueError):
        make_profile(*load_scan(folder, SCAN), SCAN.voxel_m)


@pytest.mark.parametrize("start", [0, 7, 18, 30])
def test_coverage_does_not_depend_on_the_start_angle(start):
    ring = np.ones(36, dtype=bool)
    ring[:12] = False
    assert merge.covered(np.roll(ring, start))
    ring[:13] = False
    assert not merge.covered(np.roll(ring, start))


def test_rim_hidden_in_the_top_face_is_estimated(tmp_path, monkeypatch):
    original = merge.normals

    def blurred(points, toward, radius):
        normal = original(points, toward, radius)
        normal[points[:, 2] > points[:, 2].max() - 0.009] = [0, 0, 1]
        return normal

    monkeypatch.setattr(merge, "normals", blurred)
    up = make_session(tmp_path / "up", SMALL_CUP, seed=41)
    down = make_session(tmp_path / "down", SMALL_CUP, True, seed=42)
    q = merge_sessions(up, down, SCAN).quality
    assert q["outline_estimated_bins"] > 0
    assert q["max_diameter_m"] == pytest.approx(0.09, abs=0.003)


def test_top_only_views_are_rejected(tmp_path):
    views = list(cameras(low=80))[:10]
    folder = make_session(tmp_path / "up", CAN, views=views)
    with pytest.raises(ValueError):
        make_profile(*load_scan(folder, SCAN), SCAN.voxel_m)


def test_wide_unobserved_band_is_rejected():
    up, down = profile(CONE), profile(turned(CONE))
    hole = (up.z > 0.04) & (up.z < 0.052)
    up.radius[hole] = np.nan
    down.radius[(0.09 - down.z > 0.04) & (0.09 - down.z < 0.052)] = np.nan
    with pytest.raises(ValueError, match="consecutive"):
        merge_profiles(up, down)


def test_fill_gaps_counts_and_interpolates():
    filled, count = fill_gaps(np.arange(4.0), np.array([1, np.nan, 3, 4.0]))
    assert count == 1 and np.allclose(filled, [1, 2, 3, 4])


def test_same_session_twice_is_rejected(tmp_path):
    folder = make_session(tmp_path / "up", CAN)
    with pytest.raises(ValueError, match="same captures"):
        merge_sessions(folder, folder, SCAN)


def test_command_line(tmp_path):
    config = tmp_path / "scan.toml"
    fields = {k: v for k, v in vars(SCAN).items()}
    lines = [f"{k} = {json.dumps(v)}" for k, v in fields.items()]
    gripper = dict(max_open_m=0.1, min_open_m=0.0, finger_reach_m=0.05)
    gripper.update(pad_length_m=0.018, pad_width_m=0.012, open_margin_m=0.005)
    gripper.update(palm_margin_m=0.005, contact_gap_m=0.003, floor_margin_m=0.005)
    gripper.update(grip_force_n=15.0)
    lines += ["[gripper]", 'model = "rg2"', *(f"{k} = {v}" for k, v in gripper.items())]
    config.write_text("\n".join(["[scan]", *lines]))
    up = make_session(tmp_path / "up", CUP, seed=31)
    down = make_session(tmp_path / "down", CUP, True, seed=32)
    arguments = [
        "merge",
        "--method",
        "round",
        "--config",
        str(config),
        "--up",
        str(up),
        "--down",
        str(down),
    ]
    output = tmp_path / "merged"
    assert main([*arguments, "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["volume_m3"] == pytest.approx(volume(CUP), rel=0.03)
    assert "not detected" in summary["note"]
    assert (output / "mesh.ply").read_bytes().startswith(b"ply")
    assert (output / "cloud.ply").exists() and (output / "profile.csv").exists()
    with pytest.raises(SystemExit):
        main([*arguments, "--output", str(output)])
    surface = [*arguments, "--output", str(tmp_path / "s"), "--assume-flipped"]
    surface[2] = "surface"
    with pytest.raises(SystemExit):
        main(surface)
    trusted = tmp_path / "trusted"
    assert main([*arguments, "--output", str(trusted), "--assume-flipped"]) == 0
    assert json.loads((trusted / "summary.json").read_text())["problems"] == []


# A base recessed inside a thin foot ring; not used while choosing the method.
RECESSED = [
    (0, 0.008),
    (0.027, 0.008),
    (0.030, 0),
    (0.034, 0),
    (0.046, 0.095),
    (0, 0.095),
]


@pytest.mark.parametrize("noise", [0.0005, 0.0009])
def test_thin_foot_ring_of_a_recessed_base_is_measured(tmp_path, noise):
    up = make_session(tmp_path / "up", RECESSED, seed=51, noise=noise)
    down = make_session(tmp_path / "down", RECESSED, True, seed=52, noise=noise)
    q = merge_sessions(up, down, SCAN).quality
    assert q["height_flipped_m"] == pytest.approx(0.095, abs=0.0015)
    assert q["height_upright_m"] == pytest.approx(0.095, abs=0.0015)
    assert q["problems"] == []


def test_failure_names_the_session_and_the_missing_correction(tmp_path):
    views = list(cameras(low=80))[:10]
    up = make_session(tmp_path / "up", CAN, seed=61)
    down = make_session(tmp_path / "down", CAN, True, seed=62, views=views)
    with pytest.raises(ValueError, match="flipped session .*no camera correction"):
        merge_sessions(up, down, SCAN)
