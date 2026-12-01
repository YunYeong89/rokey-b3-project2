import numpy as np
import pytest

from product_scan import merge
from product_scan.merge import Face, end_ring, measure_face, mesh_volume, revolve
from product_scan.merge import merge_sessions
from round_scan import CAN, CONE, SCAN, make_session, volume

# Shapes that were not used while developing the method.
BASE = [(0, 0.007), (0.030, 0.007), (0.032, 0), (0.035, 0), (0.044, 0.09), (0, 0.09)]
LID = [(0, 0), (0.037, 0), (0.037, 0.11), (0.033, 0.11), (0.031, 0.104), (0, 0.104)]


def merged(tmp_path, outline, cavity=None, noise=0.0007, **options):
    up = make_session(tmp_path / "up", outline, seed=71, noise=noise, cavity=cavity)
    down = make_session(
        tmp_path / "down", outline, True, seed=72, noise=noise, cavity=cavity
    )
    return merge_sessions(up, down, SCAN, **options)


def test_recessed_base_is_modelled_at_the_lower_end(tmp_path):
    model = merged(tmp_path, BASE, (True, 0.007, 0.031))
    q = model.quality
    assert (q["top_face"], q["bottom_face"]) == ("flat", "recessed")
    assert q["bottom_recess_depth_m"] == pytest.approx(0.007, abs=0.0015)
    assert model.volume_m3 == pytest.approx(volume(BASE), rel=0.025)
    axis = model.vertices[np.hypot(*model.vertices[:, :2].T) < 1e-9, 2]
    assert axis.min() == pytest.approx(0.007, abs=0.0015)
    assert model.vertices[:, 2].min() == 0


def test_recessed_lid_is_modelled_at_the_upper_end(tmp_path):
    model = merged(tmp_path, LID, (False, 0.006, 0.032))
    q = model.quality
    assert (q["top_face"], q["bottom_face"]) == ("recessed", "flat")
    assert q["top_recess_depth_m"] == pytest.approx(0.006, abs=0.0015)
    assert model.volume_m3 == pytest.approx(volume(LID), rel=0.025)


@pytest.mark.parametrize("outline", [CAN, CONE])
@pytest.mark.parametrize("noise", [0.0005, 0.0012])
def test_flat_ends_do_not_become_recessed(tmp_path, outline, noise):
    q = merged(tmp_path, outline, noise=noise).quality
    assert (q["top_face"], q["bottom_face"]) == ("flat", "flat")
    assert q["recess_volume_m3"] == 0


def watertight(faces):
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    forward = {tuple(e) for e in edges}
    return len(forward) == len(edges) and all((b, a) in forward for a, b in forward)


def test_recess_is_subtracted_and_the_mesh_stays_closed():
    cavity = [(0, 0.01), (0.02, 0.01), (0.03, 0), (0.03, 0.1), (0, 0.1)]
    vertices, faces = revolve(cavity)
    assert watertight(faces)
    cone = np.pi * 0.01 / 3 * (0.02**2 + 0.02 * 0.03 + 0.03**2)
    expected = np.pi * 0.03**2 * 0.1 - cone
    assert mesh_volume(vertices, faces) == pytest.approx(expected, rel=0.003)


def face_points(depth, spread=0.0, inner=0.02, keep=1.0, edge=0.03):
    """Points of an end face at height 0.1 with a recess inside a ring."""
    rng = np.random.default_rng(0)
    r, a = edge * np.sqrt(rng.random(12000)), rng.uniform(0, 2 * np.pi, 12000)
    z = 0.1 - np.where(r < inner, depth, 0)
    sector = (a / (2 * np.pi) * merge.SECTORS).astype(int)
    z = z + spread * rng.choice([-1, 1], merge.SECTORS)[sector]
    use = (r > 0.02) | (rng.random(len(r)) < keep)
    points = np.c_[r * np.cos(a), r * np.sin(a), z][use]
    normal = np.tile([0, 0, 1.0], (len(points), 1))
    return points, normal, sector[use], 0.1, edge, 0.002


def test_clean_recess_is_accepted():
    face = measure_face(*face_points(0.006, inner=0.024))
    assert face.recessed and np.median(face.depth) == pytest.approx(0.006, abs=5e-4)


def test_depth_within_the_height_error_stays_flat():
    assert measure_face(*face_points(0.0017, inner=0.024)).state == "flat"


def test_noisy_face_stays_flat_and_says_so():
    assert measure_face(*face_points(0.006, spread=0.003, inner=0.024)).state == "noisy"


def test_unseen_face_stays_flat_and_says_so():
    assert measure_face(*face_points(0.006, keep=0.0)).state == "not observed"


def test_wall_points_are_not_taken_for_the_face():
    points, normal, *rest = face_points(0.006)
    normal[:] = [1, 0, 0]
    assert measure_face(points, normal, *rest).state == "not observed"


def test_unusable_face_is_closed_flat():
    for state in ("flat", "noisy", "not observed"):
        ring = end_ring(Face(state, np.ones(3), np.ones(3)), 0.03, lambda d: d)
        assert ring == [(0.0, 0.0)]


def test_recess_never_reaches_outside_the_wall():
    face = Face("recessed", np.array([0.001, 0.01, 0.05]), np.full(3, 0.004))
    assert max(r for r, _ in end_ring(face, 0.03, lambda d: d)) < 0.03


# Not used while choosing the method. The smear reproduces the ring of a real scan.
RING = [(0, 0.008), (0.029, 0.008), (0.032, 0), (0.036, 0), (0.046, 0.1), (0, 0.1)]
REAL_NOISE = dict(jitter=0.0015, pose_error=(0.0008, 0.003))


@pytest.mark.parametrize("seed", [81, 82])
def test_foot_ring_keeps_its_width_in_realistic_noise(tmp_path, seed):
    folder = make_session(
        tmp_path / "down",
        RING,
        True,
        seed=seed,
        noise=0.0006,
        cavity=(True, 0.008, 0.0305),
        **REAL_NOISE,
    )
    scan = merge.load_scan(folder, SCAN)
    face = merge.make_profile(*scan, SCAN.voxel_m).face
    assert face.recessed
    ring = face.depth[(face.radius > 0.0325) & (face.radius < 0.035)]
    assert np.median(ring) < 0.0015
    floor = face.depth[face.radius < 0.02]
    assert np.median(floor) == pytest.approx(0.008, abs=0.001)


def test_ring_shared_with_wall_points_is_not_cut():
    points, normal, sector, *rest = face_points(0.008, inner=0.024)
    rng = np.random.default_rng(1)
    wall = rng.uniform(0.024, 0.029, 8000), rng.uniform(0, 2 * np.pi, 8000)
    low = np.c_[
        wall[0] * np.cos(wall[1]),
        wall[0] * np.sin(wall[1]),
        rng.uniform(0.085, 0.099, 8000),
    ]
    points = np.vstack([points, low])
    normal = np.vstack([normal, np.tile([0, 0, 1.0], (8000, 1))])
    extra = (wall[1] / (2 * np.pi) * merge.SECTORS).astype(int)
    face = measure_face(points, normal, np.r_[sector, extra], *rest)
    ring = face.depth[(face.radius > 0.0255) & (face.radius < 0.029)]
    assert np.median(ring) < 0.003
