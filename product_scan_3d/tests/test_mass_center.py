import json

import numpy as np
import pytest
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

from product_scan import mass_center as mc
from product_scan.mass_center import centre_of_mass, hull, prepare


def box(x=0.04, y=0.06, z=0.1):
    v = np.array([[a, b, c] for a in (0, x) for b in (0, y) for c in (0, z)], float)
    h = hull(v)
    return h.vertices, h.faces


def revolve(outline, n=720):
    """Closed solid of revolution from (r, z), bottom axis point to top axis point."""
    (_, z0), *rings, (_, z1) = outline
    a = np.arange(n) * 2 * np.pi / n
    v = [[r * np.cos(t), r * np.sin(t), z] for r, z in rings for t in a]
    v += [[0, 0, z0], [0, 0, z1]]
    f, low, high = [], len(v) - 2, len(v) - 1
    for i in range(n):
        j = (i + 1) % n
        f.append([low, j, i])
        f.append([high, (len(rings) - 1) * n + i, (len(rings) - 1) * n + j])
        for m in range(len(rings) - 1):
            p, q, r, s = m * n + i, m * n + j, m * n + n + i, m * n + n + j
            f += [[p, q, s], [p, s, r]]
    return np.array(v), np.array(f)


CYLINDER = [(0, 0), (0.0265, 0), (0.0265, 0.134), (0, 0.134)]
CONE = [(0, 0), (0.05, 0), (1e-6, 0.12), (0, 0.12)]
FRUSTUM = [(0, 0), (0.036, 0), (0.05, 0.107), (0, 0.107)]
RECESS = [(0, 0.009), (0.03, 0.009), (0.03, 0), (0.036, 0), (0.036, 0.1), (0, 0.1)]


def z_of(outline, **options):
    return centre_of_mass(prepare(*revolve(outline)), **options)["centre_of_mass_m"][2]


def test_known_solids():
    assert z_of(CYLINDER) == pytest.approx(0.067, abs=1e-6)
    assert z_of(CONE) == pytest.approx(0.03, abs=1e-5)
    r, s, h = 0.036, 0.05, 0.107
    expected = h / 4 * (r * r + 2 * r * s + 3 * s * s) / (r * r + r * s + s * s)
    assert z_of(FRUSTUM) == pytest.approx(expected, abs=1e-6)


def test_recess_moves_the_centre_up():
    full, hole = 0.036**2 * 0.1, 0.03**2 * 0.009
    expected = (full * 0.05 - hole * 0.0045) / (full - hole)
    assert z_of(RECESS) == pytest.approx(expected, abs=1e-5)


def test_known_shells():
    assert z_of(CYLINDER, model="shell") == pytest.approx(0.067, abs=1e-6)
    r, h = 0.05, 0.12
    slant = np.pi * r * np.hypot(r, h)
    expected = slant * h / 3 / (slant + np.pi * r * r)
    assert z_of(CONE, model="shell") == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("fill", [0.1, 0.5, 0.9, 1.0])
def test_contents_of_a_partly_filled_cylinder(fill):
    z = z_of(CYLINDER, model="container", fill=fill, shell_mass_g=0, content_mass_g=1)
    assert z == pytest.approx(0.134 * fill / 2, abs=1e-6)


def test_container_combines_both_masses():
    z = z_of(CYLINDER, model="container", fill=0.5, shell_mass_g=30, content_mass_g=90)
    assert z == pytest.approx((30 * 0.067 + 90 * 0.0335) / 120, abs=1e-6)


@pytest.mark.parametrize("fill", [0.05, 0.3, 0.77])
def test_contents_of_a_cone(fill):
    """Below the cut: the cone minus its similar tip."""
    level, left = 0.12 * fill, 1 - fill
    tip = left**3
    expected = (0.03 - tip * (level + 0.03 * left)) / (1 - tip)
    z = z_of(CONE, model="container", fill=fill, shell_mass_g=0, content_mass_g=1)
    assert z == pytest.approx(expected, abs=1e-5)


def test_cut_through_a_recess_matches_monte_carlo():
    mesh = prepare(*revolve(RECESS))
    rng = np.random.default_rng(0)
    p = rng.uniform([-0.036, -0.036, 0], [0.036, 0.036, 0.1], (2_000_000, 3))
    r = np.hypot(p[:, 0], p[:, 1])
    inside = (r < 0.036) & ~((r < 0.03) & (p[:, 2] < 0.009)) & (p[:, 2] < 0.006)
    volume, centre = mc.below(mesh, 0.006, np.array([0, 0, 1.0]))
    assert volume == pytest.approx(inside.mean() * 0.072**2 * 0.1, rel=0.01)
    assert centre[2] == pytest.approx(p[inside, 2].mean(), abs=3e-5)


def test_irregular_body_matches_monte_carlo():
    rng = np.random.default_rng(1)
    cloud = rng.normal(size=(40, 3)) * [0.05, 0.03, 0.04] + [0.4, -0.1, 0.2]
    mesh = hull(cloud)
    p = rng.uniform(cloud.min(axis=0), cloud.max(axis=0), (400_000, 3))
    inside = p[Delaunay(cloud).find_simplex(p) >= 0]
    centre = centre_of_mass(mesh)["centre_of_mass_m"]
    assert centre == pytest.approx(inside.mean(axis=0), abs=4e-4)
    up = np.array([1.0, 2, 2]) / 3
    level = inside @ up
    cut = level.min() + 0.4 * np.ptp(level)
    _, part = mc.below(mesh, cut, up)
    assert part == pytest.approx(inside[level < cut].mean(axis=0), abs=8e-4)


@pytest.mark.parametrize("model", ["solid", "shell", "container"])
def test_result_moves_with_the_body(model):
    options = dict(model=model)
    if model == "container":
        options.update(fill=0.35, shell_mass_g=20, content_mass_g=50)
    v, f = revolve(FRUSTUM, 90)
    turn = Rotation.from_euler("xyz", [0.7, -0.4, 1.1]).as_matrix()
    here = centre_of_mass(prepare(v, f), **options)
    moved = prepare(v @ turn.T + [3, -2, 5], f)
    there = centre_of_mass(moved, up=turn @ [0, 0, 1], **options)
    expected = turn @ here["centre_of_mass_m"] + [3, -2, 5]
    assert there["centre_of_mass_m"] == pytest.approx(expected, abs=1e-8)
    assert there["height_ratio"] == pytest.approx(here["height_ratio"], abs=1e-6)


def test_height_and_offset_are_relative_to_the_body():
    v, f = box()
    result = centre_of_mass(prepare(v + [1, 2, 3], f))
    assert result["height_above_bottom_m"] == pytest.approx(0.05)
    assert result["height_ratio"] == pytest.approx(0.5)
    assert result["offset_from_box_centre_m"] == pytest.approx([0, 0, 0], abs=1e-12)
    assert result["volume_m3"] == pytest.approx(0.04 * 0.06 * 0.1)


def test_unused_vertices_do_not_change_anything():
    v, f = box()
    more = np.vstack([v, [[9, 9, 9], [-9, 0, 0]]])
    a, b = centre_of_mass(prepare(v, f)), centre_of_mass(prepare(more, f))
    for key in ("centre_of_mass_m", "size_m", "height_above_bottom_m"):
        assert a[key] == pytest.approx(b[key])


def test_reversed_triangles_are_turned():
    v, f = box()
    mesh = prepare(v, f[:, ::-1])
    assert mc.solid(mesh)[0] > 0 and "reversed" in mesh.notes[0]


def test_triangle_soup_is_welded():
    v, f = box()
    soup = v[f].reshape(-1, 3)
    mesh = prepare(soup, np.arange(len(soup)).reshape(-1, 3))
    assert len(mesh.vertices) == 8


def test_meshes_without_a_defined_inside_are_refused():
    v, f = box()
    with pytest.raises(ValueError, match="open"):
        prepare(v, f[1:])
    flipped = f.copy()
    flipped[0] = flipped[0][::-1]
    with pytest.raises(ValueError, match="oriented"):
        prepare(v, flipped)
    with pytest.raises(ValueError, match="more than two"):
        prepare(np.vstack([v, [[1, 1, 1]]]), np.vstack([f, f[:1], f[:1]]))
    two = np.vstack([v, v + 1]), np.vstack([f, f + 8])
    with pytest.raises(ValueError, match="2 separate parts"):
        prepare(*two)
    with pytest.raises(ValueError, match="finite"):
        prepare(np.where(v == v.max(), np.nan, v), f)
    with pytest.raises(ValueError, match="missing"):
        prepare(v, f + 1)
    with pytest.raises(ValueError, match="no volume"):
        prepare(v * [1, 1, 1e-9 + 0], np.vstack([[0, 1, 2], [0, 2, 1]] * 2))


@pytest.mark.parametrize(
    "options",
    [
        dict(model="other"),
        dict(up=(0, 0, 0)),
        dict(up=(0, 0, float("nan"))),
        dict(fill=0.5),
        dict(model="shell", content_mass_g=5),
        dict(model="container"),
        dict(model="container", fill=0.5, shell_mass_g=10),
        dict(model="container", fill=0, shell_mass_g=1, content_mass_g=1),
        dict(model="container", fill=1.2, shell_mass_g=1, content_mass_g=1),
        dict(model="container", fill=float("nan"), shell_mass_g=1, content_mass_g=1),
        dict(model="container", fill=0.5, shell_mass_g=-1, content_mass_g=2),
        dict(model="container", fill=0.5, shell_mass_g=0, content_mass_g=0),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        centre_of_mass(prepare(*box()), **options)


# --- command line ---------------------------------------------------------


def write(path, v, f):
    o3d = pytest.importorskip("open3d")
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f)
    )
    assert o3d.io.write_triangle_mesh(str(path), mesh)
    return str(path)


def test_command_writes_result_and_marker(tmp_path, capsys):
    mesh = write(tmp_path / "m.ply", *revolve(CYLINDER, 90))
    out, ball = tmp_path / "r.json", tmp_path / "ball.ply"
    args = ["--mesh", mesh, "--output", str(out), "--marker", str(ball)]
    assert mc.main(args) == 0
    result = json.loads(out.read_text())
    assert result["centre_of_mass_m"] == pytest.approx([0, 0, 0.067], abs=1e-6)
    marker = mc.load(ball)
    assert mc.solid(marker)[1] == pytest.approx([0, 0, 0.067], abs=1e-6)
    before = out.read_text()
    assert mc.main(args) == 1 and out.read_text() == before
    assert "already exists" in capsys.readouterr().err


def test_open_mesh_needs_explicit_hull_and_says_so(tmp_path, capsys):
    v, f = box()
    mesh = write(tmp_path / "m.ply", v, f[1:])
    assert mc.main(["--mesh", mesh]) == 1
    capsys.readouterr()
    assert mc.main(["--mesh", mesh, "--allow-hull"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert any("convex hull" in note for note in result["notes"])
    assert result["centre_of_mass_m"] == pytest.approx([0.02, 0.03, 0.05], abs=1e-6)


def test_closed_mesh_is_not_replaced_by_its_hull(tmp_path):
    path = write(tmp_path / "m.ply", *revolve(RECESS, 90))
    a, b = mc.load(path), mc.load(path, allow_hull=True)
    assert mc.solid(a)[0] == pytest.approx(mc.solid(b)[0]) and not b.notes


def test_point_cloud_and_missing_file_are_refused(tmp_path, capsys):
    o3d = pytest.importorskip("open3d")
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.eye(3)))
    o3d.io.write_point_cloud(str(tmp_path / "c.ply"), cloud)
    for name in ("c.ply", "none.ply"):
        assert mc.main(["--mesh", str(tmp_path / name)]) == 1
        assert "Error" in capsys.readouterr().err
