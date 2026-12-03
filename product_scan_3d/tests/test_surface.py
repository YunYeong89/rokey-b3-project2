import numpy as np
import pytest
from scipy.spatial import ConvexHull

from product_scan.reconstruction import remove_outliers, voxel_average
from product_scan.surface import refine_surface, supported

VOXEL = 0.002


def box(size, rng, count=8000):
    points = []
    for axis in range(3):
        for side in (0, 1):
            face = rng.uniform(0, 1, (count, 3))
            face[:, axis] = side
            points.append(face * size)
    return np.vstack(points)


def cup(rng, count=30000):
    """Tapered wall with a projecting rim: the rim is real and must survive."""
    angle, height = rng.uniform(0, 2 * np.pi, count), rng.uniform(0, 0.1, count)
    radius = 0.036 + 0.12 * height
    wall = np.c_[radius * np.cos(angle), radius * np.sin(angle), height]
    angle = rng.uniform(0, 2 * np.pi, count // 4)
    height = rng.uniform(0.1, 0.108, count // 4)
    rim = np.c_[0.0515 * np.cos(angle), 0.0515 * np.sin(angle), height]
    radius = 0.0515 * np.sqrt(rng.random(count // 2))
    angle = rng.uniform(0, 2 * np.pi, count // 2)
    top = np.c_[
        radius * np.cos(angle), radius * np.sin(angle), np.full(len(angle), 0.108)
    ]
    radius = 0.036 * np.sqrt(rng.random(count // 4))
    angle = rng.uniform(0, 2 * np.pi, count // 4)
    base = np.c_[radius * np.cos(angle), radius * np.sin(angle), np.zeros(len(angle))]
    return np.vstack([wall, rim, top, base])


def observe(make, rng, views=12, noise=0.0008, offset=0.0005):
    return [
        p + rng.normal(0, noise, p.shape) + rng.normal(0, offset, 3)
        for p in (make(rng) for _ in range(views))
    ]


def fuse(frames):
    return remove_outliers(voxel_average(np.concatenate(frames), VOXEL), VOXEL)


@pytest.mark.parametrize("noise", [0.0004, 0.0008])
@pytest.mark.parametrize("size", [(0.055, 0.065, 0.12), (0.09, 0.09, 0.06)])
def test_box_volume_bias_is_reduced(size, noise):
    rng = np.random.default_rng(1)
    frames = observe(lambda r: box(np.array(size), r), rng, noise=noise)
    raw = fuse(frames)
    fixed = refine_surface(raw, frames, VOXEL)
    truth = np.prod(size)
    before = ConvexHull(raw).volume / truth - 1
    after = ConvexHull(fixed).volume / truth - 1
    assert before > 0.08
    assert abs(after) < 0.06 and abs(after) < before / 2


def test_real_rim_is_kept_while_bias_is_reduced():
    rng = np.random.default_rng(2)
    frames = observe(cup, rng)
    raw, truth = fuse(frames), cup(rng)
    fixed = refine_surface(raw, frames, VOXEL)
    target = ConvexHull(truth).volume
    assert abs(ConvexHull(fixed).volume / target - 1) < 0.06
    assert ConvexHull(fixed).volume < ConvexHull(raw).volume
    assert np.allclose(np.ptp(fixed, axis=0), np.ptp(truth, axis=0), atol=0.004)


def test_side_seen_by_few_views_survives():
    rng = np.random.default_rng(3)
    size = np.array([0.06, 0.06, 0.1])
    frames = observe(lambda r: box(size, r), rng)
    # Only two of the twelve captures see the lower half.
    frames = [f if i < 2 else f[f[:, 2] > 0.05] for i, f in enumerate(frames)]
    fixed = refine_surface(fuse(frames), frames, VOXEL)
    low = fixed[fixed[:, 2] < 0.04]
    assert len(low) > 500
    assert fixed[:, 2].min() < 0.004


def test_locally_unsupported_points_are_dropped():
    rng = np.random.default_rng(4)
    frames = observe(lambda r: box(np.array([0.06, 0.06, 0.1]), r), rng)
    stray = np.array([[0.066, 0.03, 0.05]])
    frames[0] = np.vstack([frames[0], stray])
    kept = supported(np.vstack([fuse(frames), stray]), frames, VOXEL)
    assert np.linalg.norm(kept - stray, axis=1).min() > 0.001


def test_erasing_part_of_the_product_is_an_error(monkeypatch):
    rng = np.random.default_rng(5)
    frames = observe(lambda r: box(np.array([0.06, 0.06, 0.1]), r), rng)
    monkeypatch.setattr(
        "product_scan.surface.supported", lambda p, f, v: p[p[:, 2] > 0.05]
    )
    with pytest.raises(ValueError, match="erase"):
        refine_surface(fuse(frames), frames, VOXEL)
