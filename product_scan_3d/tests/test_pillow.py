import numpy as np
import pytest

from product_scan import pillow
from product_scan.catalog import Product, add_product, from_snapshot, read_catalog
from product_scan.cli import main
from product_scan.mass_center import prepare
from product_scan.product_model import fit_reference, geometry

DIMS = np.array([0.120, 0.050, 0.180])


def surface_samples(dims, count=4000, seed=3, seal=pillow.DEFAULT_SEAL_M):
    rng = np.random.default_rng(seed)
    v, f = pillow.mesh(dims, seal)
    tri = v[f]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    pick = rng.choice(len(f), count, p=area / area.sum())
    uv = rng.random((count, 2))
    uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    t = tri[pick]
    points = t[:, 0] + uv[:, :1] * (t[:, 1] - t[:, 0]) + uv[:, 1:] * (t[:, 2] - t[:, 0])
    return points, normal[pick] / area[pick, None]


def test_mesh_is_closed_and_symmetric():
    v, f = pillow.mesh(DIMS)
    mesh = prepare(v, f)
    assert mesh.notes == ()  # already outward
    volume, centre = pillow.volume_centroid(v, f)
    assert 0 < volume < np.prod(DIMS)
    assert np.allclose(centre, 0, atol=1e-9)
    assert np.allclose(np.ptp(v, axis=0), [0.120, 0.050, 0.180], atol=1e-4)


def test_seals_are_flat_and_full_width_and_the_middle_is_puffed_and_narrower():
    a, b = pillow.section(np.array([0.0, 0.085, 0.090]), DIMS)
    assert 2 * a[1:] == pytest.approx(0.120, abs=1e-4)
    assert 2 * b[1:] == pytest.approx(pillow.SEAL_THICKNESS_M)
    assert 2 * b[0] == pytest.approx(0.050)
    assert 2 * a[0] < 0.105  # the film used by the puff


def test_film_length_is_the_same_at_every_height():
    a, b = pillow.section(np.linspace(-0.09, 0.09, 41), DIMS)
    assert pillow.perimeter(a, b) == pytest.approx(0.240, rel=1e-6)


def test_too_deep_for_the_film_becomes_a_round_tube_not_an_error():
    a, b = pillow.section(np.array([0.0]), [0.06, 0.06, 0.1])
    assert a[0] == pytest.approx(b[0], rel=0.01)  # 0.12 m of film: a circle
    assert 2 * b[0] < 0.12 / np.pi


def body_samples(seed):
    # Near the 2 mm seal fins an offset of a few mm reaches the other side.
    points, normals = surface_samples(DIMS, seed=seed)
    body = np.abs(points[:, 2]) < 0.07
    offset = np.random.default_rng(seed).uniform(-0.004, 0.004, body.sum())
    return points[body], points[body] + normals[body] * offset[:, None], offset


def test_projection_lands_on_the_mesh_and_stays_there():
    _, moved, offset = body_samples(1)
    on = pillow.project(moved, DIMS)
    distance = np.linalg.norm(moved - on, axis=1)
    # Never farther than the face the point was pushed from; at the waist (concave)
    # a neighbouring face can be a little closer.
    assert (distance <= np.abs(offset) + 1e-9).all()
    assert np.median(np.abs(offset) - distance) < 1e-9
    assert np.abs(pillow.project(on, DIMS) - on).max() < 1e-9
    points, _ = surface_samples(DIMS, seed=2)  # everywhere, seals included
    assert np.abs(pillow.project(points, DIMS) - points).max() < 1e-9


def test_fitting_distance_agrees_with_the_mesh_on_the_body():
    _, moved, offset = body_samples(5)
    d = pillow.signed_distance(moved, DIMS)
    clear = np.abs(offset) > 2e-4
    assert np.array_equal(np.sign(d[clear]), np.sign(offset[clear]))
    assert np.percentile(np.abs(d - offset), 90) < 1e-4


def test_lying_bag_rests_on_its_puff():
    lying = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    assert pillow.support_height(DIMS, np.eye(3)) == pytest.approx(0.090)
    assert pillow.support_height(DIMS, lying) == pytest.approx(0.025, abs=2e-4)


def bag(**changes):
    values = dict(
        dimensions={"width": 120.0, "depth": 50.0, "height": 180.0},
        slack={"width": 15.0, "depth": 10.0, "height": 20.0},
        seal=None,
    )
    values.update(changes)
    return Product(
        "chips",
        "chips",
        "bag",
        values["dimensions"],
        values["slack"],
        seal_mm=values["seal"],
    )


def test_seal_has_a_default_and_is_kept_in_the_snapshot_and_catalog(tmp_path):
    p = bag()
    assert p.seal_mm == 10.0 and p.seal_m == pytest.approx(0.010)
    assert p.model == "pillow" and p.snapshot()["seal_mm"] == 10.0
    assert from_snapshot(bag(seal=14.0).snapshot()).seal_mm == 14.0
    path = tmp_path / "products.toml"
    add_product(path, bag(seal=14.0))
    assert read_catalog(path)["chips"].seal_mm == 14.0
    can = Product("c", "c", "can", {"diameter": 53.0, "height": 134.0}, {})
    assert can.seal_mm is None and "seal_mm" not in can.snapshot()


@pytest.mark.parametrize(
    "changes",
    [
        {"seal": 1.0},
        {"seal": 41.0},  # a quarter of the smallest height is 40
        {"seal": float("nan")},
        {
            "dimensions": {"width": 80.0, "depth": 45.0, "height": 180.0}
        },  # rounder than a tube
        {
            "dimensions": {"width": 120.0, "depth": 11.0, "height": 180.0}
        },  # thinner than the seal
    ],
)
def test_impossible_bags_are_rejected(changes):
    with pytest.raises(ValueError):
        bag(**changes)


def test_seal_is_only_for_bags():
    with pytest.raises(ValueError, match="only for bags"):
        Product("c", "c", "can", {"diameter": 53.0, "height": 134.0}, {}, seal_mm=10.0)


def test_command_adds_a_bag_with_its_seal(tmp_path, capsys):
    path = tmp_path / "products.toml"
    args = [
        "products",
        "add",
        "chips",
        "--catalog",
        str(path),
        "--name",
        "chips",
        "--family",
        "bag",
        "--dimensions-mm",
        "120",
        "50",
        "180",
        "--slack-mm",
        "15",
        "10",
        "20",
        "--seal-mm",
        "12",
    ]
    assert main(args) == 0
    assert read_catalog(path)["chips"].seal_mm == 12.0


def test_fit_finds_the_size_of_a_bag_that_puffed_less():
    p = bag()
    actual = p.dimensions_m + [0.006, -0.008, 0.010]
    v, f, _, _ = geometry("bag", actual, p.seal_m)
    points, _ = surface_samples(actual, count=2500, seed=11)
    points = points + [0.40, 0.02, actual[2] / 2]
    points += np.random.default_rng(4).normal(0, 0.0003, points.shape)
    fit = fit_reference(points, p, 0.0, 0.002)
    assert fit.quality["status"] == "reference_consistent"
    assert fit.dimensions == pytest.approx(actual, abs=0.002)
    assert fit.quality["observed_to_reference_p90_mm"] < 1.5
