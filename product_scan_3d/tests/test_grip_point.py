import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from product_scan import grip_point as gp
from product_scan.catalog import Product
from product_scan.grip_point import Gripper, Search, grip_point, reference_mesh
from product_scan.mass_center import Mesh, hull, prepare

GENERIC = Gripper(
    max_open_m=0.100,
    min_open_m=0.0,
    finger_reach_m=0.050,
    pad_length_m=0.018,
    pad_width_m=0.012,
    open_margin_m=0.005,
    palm_margin_m=0.005,
    contact_gap_m=0.003,
    floor_margin_m=0.005,
)


def product(family, **dimensions):
    return reference_mesh(Product("p", "p", family, dimensions, {}))


def revolve(outline, n=256):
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
    return prepare(np.array(v), np.array(f))


def run(mesh, **options):
    return grip_point(mesh, options.pop("gripper", GENERIC), **options)


# --- results on simple shapes -----------------------------------------------


def test_can_is_held_at_the_diameter_5_mm_above_the_centre():
    r = run(product("can", diameter=53.0, height=134.0))
    assert r["grasp"] == "front_horizontal" and r["side_of_cm"] == "above"
    assert r["cm"] == pytest.approx([0, 0, 67.0], abs=0.01)
    assert r["grip_point"] == pytest.approx([0, 0, 72.0], abs=0.1)
    assert r["offset_from_cm"] == pytest.approx(5.0)
    assert r["grip_width"] == pytest.approx(53.0, abs=0.05)
    assert r["insertion"] == pytest.approx(26.5 + 9.0, abs=0.1)
    assert r["closing_axis"] == [0, 1, 0] and r["approach"] == [-1, 0, 0]


@pytest.mark.parametrize("above", [0.0, 5.0, 12.0])
def test_margin_above_the_cm_is_a_setting(above):
    r = run(product("can", diameter=53.0, height=134.0), search=Search(above, 15.0))
    assert r["offset_from_cm"] == pytest.approx(above, abs=0.01)


def test_narrow_box_is_held_from_the_front_near_the_front_face():
    r = run(product("box", width=40.0, depth=25.0, height=150.0))
    assert r["grasp"] == "front_horizontal"
    assert r["grip_width"] == pytest.approx(40.0, abs=0.01)
    # Flat sides: the whole pad on the side, as far forward as possible.
    assert r["grip_point"][0] == pytest.approx(12.5 - 9.0, abs=0.01)
    assert r["insertion"] == pytest.approx(18.0, abs=0.01)


def test_wide_box_is_held_from_the_top_across_its_thin_side():
    r = run(product("box", width=120.0, depth=25.0, height=150.0))
    assert r["grasp"] == "top_vertical"
    assert r["closing_axis"] == [1, 0, 0] and r["approach"] == [0, 0, -1]
    assert r["grip_width"] == pytest.approx(25.0, abs=0.01)
    assert r["grip_height"] == pytest.approx(150 - 3 - 9, abs=0.01)
    assert r["side_of_cm"] == "above"
    assert "front grasp impossible" in r["reason"]


def test_front_only_refuses_the_top_grasp():
    r = run(product("box", width=120.0, depth=25.0, height=150.0), allow_top=False)
    assert r["grasp"] == "none" and "grip_point" not in r
    assert r["rejected_heights"]["too wide"] > 0


def test_box_too_big_both_ways_is_not_held():
    r = run(product("box", width=120.0, depth=110.0, height=150.0))
    assert r["grasp"] == "none"
    assert "too thick front to back" in r["reason"]


def test_widest_point_too_deep_for_the_fingers():
    wide = product("can", diameter=86.0, height=100.0)
    r = run(wide, allow_top=False)
    assert r["grasp"] == "none"
    assert "contact too deep" in json.dumps(r["rejected_heights"])
    # From the top the diameter fits the opening, and the fingers reach the pad band.
    assert run(wide)["grasp"] == "top_vertical"
    longer = Gripper(**{**vars(GENERIC), "finger_reach_m": 0.060})
    assert run(wide, gripper=longer)["grasp"] == "front_horizontal"


def test_search_goes_up_past_a_part_that_is_too_wide():
    """A bulge just above the CM is skipped; the first good height above it is used."""
    mesh = revolve(
        [
            (0, 0),
            (0.025, 0),
            (0.025, 0.052),
            (0.06, 0.054),
            (0.06, 0.070),
            (0.025, 0.072),
            (0.025, 0.14),
            (0, 0.14),
        ]
    )
    r = run(mesh)
    cm = r["cm"][2]
    assert 50 < cm < 72
    assert r["side_of_cm"] == "above" and r["grip_height"] >= 72 + 6 - 0.02
    assert r["grip_width"] == pytest.approx(50.0, abs=0.1)


def test_falls_back_below_the_cm_only_a_little():
    """Too wide everywhere above the CM; narrow just below."""
    mesh = revolve(
        [(0, 0), (0.025, 0), (0.025, 0.06), (0.07, 0.062), (0.07, 0.12), (0, 0.12)]
    )
    cm = run(mesh, search=Search(5.0, 60.0))["cm"][2]
    near = run(mesh, search=Search(5.0, 60.0))
    assert near["side_of_cm"] == "below" and near["grip_height"] <= 60 - 6 + 0.01
    assert near["grip_height"] == pytest.approx(54.0, abs=0.6)
    assert near["reason"].endswith("only below the CM")
    short = cm - 54.0 - 1.0
    assert run(mesh, search=Search(5.0, short), allow_top=False)["grasp"] == "none"


def test_slanted_side_is_refused():
    cone = revolve([(0, 0), (0.045, 0), (0.005, 0.12), (0, 0.12)])
    r = run(cone, allow_top=False)
    assert r["grasp"] == "none"
    assert "slanted" in json.dumps(r["rejected_heights"])
    gentle = revolve([(0, 0), (0.03, 0), (0.025, 0.12), (0, 0.12)])
    assert run(gentle)["grasp"] == "front_horizontal"


def test_short_product_keeps_the_pad_off_the_table():
    r = run(product("can", diameter=53.0, height=14.0), allow_top=False)
    if r["grasp"] != "none":
        assert r["grip_height"] - 6 >= 5 - 1e-6 and r["grip_height"] + 6 <= 14 + 1e-6
    tiny = run(product("can", diameter=53.0, height=10.0))
    assert tiny["grasp"] == "none"


def test_result_does_not_depend_on_where_the_mesh_lies():
    base = product("box", width=40.0, depth=25.0, height=150.0)
    turn = Rotation.from_euler("xyz", [0.6, -0.3, 1.2]).as_matrix()
    moved = Mesh(base.vertices @ turn.T + [0.4, -0.1, 0.3], base.faces)
    a = run(base)
    b = run(moved, front=turn @ [1, 0, 0], up=turn @ [0, 0, 1])
    for key in ("grasp", "grip_point", "grip_width", "cm", "size"):
        assert a[key] == pytest.approx(b[key], abs=0.02)
    frame = b["product_frame_in_mesh"]
    point = np.array(frame["origin_m"]) + np.array([frame[k] for k in "xyz"]).T @ (
        np.array(b["grip_point"]) / 1000
    )
    expected = turn @ (np.array(a["grip_point"]) / 1000) + [0.4, -0.1, 0.3]
    expected += turn @ np.array([0, 0, 0])
    assert point == pytest.approx(expected, abs=2e-5)


def test_front_direction_chooses_the_closing_axis():
    box = product("box", width=40.0, depth=25.0, height=150.0)
    a = run(box)
    b = run(box, front=(0, 1, 0))
    assert a["grip_width"] == pytest.approx(40.0, abs=0.01)
    assert b["grip_width"] == pytest.approx(25.0, abs=0.01)


def test_product_frame_origin_is_the_bottom_centre():
    box = product("box", width=40.0, depth=25.0, height=150.0)
    moved = Mesh(box.vertices + [0.4, 0.02, 0.01], box.faces)
    r = run(moved)
    assert r["product_frame_in_mesh"]["origin_m"] == pytest.approx([0.4, 0.02, 0.01])
    assert r["cm"] == pytest.approx([0, 0, 75.0], abs=0.01)


@pytest.mark.parametrize(
    "values",
    [
        dict(max_open_m=0.01),
        dict(pad_width_m=0.0),
        dict(finger_reach_m=0.004),
        dict(open_margin_m=-0.001),
        dict(max_open_m=float("nan")),
    ],
)
def test_invalid_gripper(values):
    with pytest.raises(ValueError):
        Gripper(**{**vars(GENERIC), **values})


@pytest.mark.parametrize(
    "options",
    [dict(front=(0, 0, 1)), dict(front=(0, 0, 0)), dict(up=(0, 0, float("nan")))],
)
def test_invalid_directions(options):
    with pytest.raises(ValueError):
        run(product("can", diameter=53.0, height=134.0), **options)


def test_invalid_search():
    with pytest.raises(ValueError):
        Search(-1.0, 15.0)


def bag(width=90.0, depth=30.0, height=130.0, seal=None):
    slack = {"width": 10.0, "depth": 6.0, "height": 10.0}
    dims = {"width": width, "depth": depth, "height": height}
    return Product("b", "b", "bag", dims, slack, seal_mm=seal)


def test_bag_reference_is_a_closed_pillow_standing_on_its_seal():
    mesh = reference_mesh(bag())
    prepare(mesh.vertices, mesh.faces)  # closed and oriented
    v = mesh.vertices
    assert v[:, 2].min() == pytest.approx(0) and v[:, 2].max() == pytest.approx(0.130)
    seal = v[v[:, 2] < 1e-9]
    assert np.ptp(seal[:, 1]) == pytest.approx(0.090, abs=2e-4)  # across: the seal
    assert np.ptp(seal[:, 0]) < 0.0025  # flat seal fin
    middle = v[np.abs(v[:, 2] - 0.065) < 0.002]
    assert np.ptp(middle[:, 0]) == pytest.approx(0.030, abs=5e-4)  # front: the puff
    assert np.ptp(middle[:, 1]) < 0.085  # the film went into the puff


def test_bag_is_held_at_its_waist_from_the_front():
    result = grip_point(reference_mesh(bag()), GENERIC)
    assert result["grasp"] == "front_horizontal"
    assert result["grip_width"] < 85  # narrower than the 90 mm seal
    assert result["grip_height"] > result["cm"][2]


def test_longer_seal_is_a_catalog_value():
    short, long = (reference_mesh(bag(seal=s)) for s in (5.0, 25.0))
    # 20 mm below the top the long seal is still a flat fin; the short one has puffed.
    thickness = lambda m: 2 * np.abs(m.vertices[m.vertices[:, 2] > 0.110, 0]).max()
    assert thickness(long) == pytest.approx(0.002, abs=1e-6)
    assert thickness(short) > 0.010


# --- command line ---------------------------------------------------------


@pytest.fixture
def files(tmp_path):
    (tmp_path / "scan.toml").write_text(
        "[gripper]\n"
        + "".join(f"{k} = {v}\n" for k, v in vars(GENERIC).items() if k != "model")
        + 'model = "rg2"\ngrip_force_n = 15.0\n'
    )
    (tmp_path / "products.toml").write_text(
        'format = 1\n[products.cider]\nname = "c"\nfamily = "can"\n'
        "[products.cider.dimensions_mm]\ndiameter = 53.0\nheight = 134.0\n"
    )
    return tmp_path


def test_command_writes_a_dictionary_once(files, capsys):
    out = files / "grip.json"
    args = [
        "--product",
        "cider",
        "--catalog",
        str(files / "products.toml"),
        "--config",
        str(files / "scan.toml"),
        "--output",
        str(out),
    ]
    assert gp.main(args) == 0
    result = json.loads(out.read_text())
    assert result["product_id"] == "cider" and result["grasp"] == "front_horizontal"
    assert result["gripper"]["pad_width_m"] == 0.012
    before = out.read_text()
    assert gp.main(args) == 1 and out.read_text() == before
    assert "already exists" in capsys.readouterr().err


def test_command_errors(files, capsys):
    common = [
        "--catalog",
        str(files / "products.toml"),
        "--config",
        str(files / "scan.toml"),
    ]
    assert gp.main(["--product", "none", *common]) == 1
    assert gp.main(["--mesh", str(files / "missing.ply"), *common]) == 1
    (files / "empty.toml").write_text("")
    assert (
        gp.main(
            [
                "--product",
                "cider",
                "--catalog",
                str(files / "products.toml"),
                "--config",
                str(files / "empty.toml"),
            ]
        )
        == 1
    )
    assert capsys.readouterr().err.count("Error") == 3


def test_open_mesh_is_refused(files, tmp_path):
    o3d = pytest.importorskip("open3d")
    box = product("box", width=40.0, depth=25.0, height=150.0)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(box.vertices),
        o3d.utility.Vector3iVector(box.faces[1:]),
    )
    o3d.io.write_triangle_mesh(str(tmp_path / "open.ply"), mesh)
    assert (
        gp.main(
            ["--mesh", str(tmp_path / "open.ply"), "--config", str(files / "scan.toml")]
        )
        == 1
    )


def test_hull_helper_keeps_closed_boxes():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    assert len(hull(v).faces) == 12


def test_opening_adds_the_margin_on_both_sides():
    r = run(product("can", diameter=53.0, height=134.0))
    assert r["opening"] == pytest.approx(53.0 + 10.0, abs=0.05)
    tight = product("can", diameter=91.0, height=134.0)
    assert run(tight, allow_top=False)["grasp"] == "none"


def test_top_grasp_needs_room_for_the_pad_across():
    thin = product("box", width=8.0, depth=25.0, height=150.0)
    triangles = thin.vertices[thin.faces]
    reason, found, _ = gp.check_top(triangles, 0.15, GENERIC, Search())
    assert found is None and reason == "narrower than the pad"


def test_directions_need_not_have_unit_length():
    box = product("box", width=40.0, depth=25.0, height=150.0)
    a, b = run(box), run(box, front=(3, 0, 1), up=(0, 0, 7))
    assert a["grip_point"] == pytest.approx(b["grip_point"], abs=1e-6)


# --- RG2 datasheet ----------------------------------------------------------

DATASHEET = Gripper(
    max_open_m=0.110,
    min_open_m=0.0,
    finger_reach_m=0.050,
    pad_length_m=0.0298,
    pad_width_m=0.0202,
    open_margin_m=0.005,
    palm_margin_m=0.005,
    contact_gap_m=0.003,
    floor_margin_m=0.005,
    model="RG2",
)


@pytest.mark.parametrize(
    "width, limit",
    [
        (5, 50.0),
        (10, 50.0),
        (20, 50.0),
        (50, 48.0),
        (65, 44.0),
        (100, 36.5),
        (110, 34.0),
    ],
)
def test_rg2_height_limit_follows_the_datasheet_curve(width, limit):
    # finger_reach_m (50 mm) caps the narrow end of the curve.
    assert gp.reach(DATASHEET, width / 1000) * 1000 == pytest.approx(limit - 5.0)


def test_other_grippers_use_only_the_finger_reach():
    other = Gripper(**{**vars(DATASHEET), "model": "rg6"})
    assert gp.reach(other, 0.100) == pytest.approx(0.045)


def test_rg2_curve_rejects_a_can_the_plain_reach_would_accept():
    can = product("can", diameter=60.0, height=134.0)
    plain = Gripper(**{**vars(DATASHEET), "model": ""})
    assert run(can, gripper=plain)["grasp"] == "front_horizontal"
    r = run(can, gripper=DATASHEET, allow_top=False)
    assert r["grasp"] == "none"
    assert "contact too deep" in json.dumps(r["rejected_heights"])


def test_rg2_holds_the_registered_can_within_the_curve():
    r = run(product("can", diameter=53.0, height=134.0), gripper=DATASHEET)
    assert r["grasp"] == "front_horizontal"
    assert r["insertion"] == pytest.approx(26.5 + 14.9, abs=0.1)
    assert r["insertion"] <= gp.reach(DATASHEET, 0.053) * 1000


def test_rg2_curve_limits_the_top_grasp_as_well():
    """98 mm front to back: 37 mm allowed; the pad band 3 mm below the top needs 32.8."""
    deep = product("box", width=120.0, depth=98.0, height=150.0)
    triangles = deep.vertices[deep.faces]
    reason, found, _ = gp.check_top(triangles, 0.15, DATASHEET, Search(top_edge_mm=3.0))
    assert found is None and reason == "fingers too short for a top grasp"
    assert gp.check_top(triangles, 0.15, DATASHEET, Search(top_edge_mm=0.0))[1]


# --- asking for one kind of grasp -------------------------------------------


def test_top_only_holds_a_can_from_above_across_its_diameter():
    r = run(product("can", diameter=53.0, height=134.0), allow_front=False)
    assert r["grasp"] == "top_vertical" and r["reason"] == "top grasp requested"
    assert r["closing_axis"] == [1, 0, 0] and r["approach"] == [0, 0, -1]
    assert r["grip_width"] == pytest.approx(53.0, abs=0.05)
    assert r["grip_height"] == pytest.approx(134 - 3 - 9, abs=0.01)
    assert r["grip_point"] == pytest.approx([0, 0, 122.0], abs=0.01)
    assert r["insertion"] == pytest.approx(3 + 18, abs=0.01)


def test_top_only_gives_the_same_top_grasp_as_the_fallback():
    wide = product("box", width=120.0, depth=25.0, height=150.0)
    auto, top = run(wide), run(wide, allow_front=False)
    assert auto["grasp"] == top["grasp"] == "top_vertical"
    for key in ("grip_point", "grip_width", "opening", "insertion", "cm"):
        assert auto[key] == top[key]


def test_top_only_failure_names_only_the_top_reason():
    r = run(product("can", diameter=53.0, height=20.0), allow_front=False)
    assert r["grasp"] == "none" and "rejected_heights" not in r
    assert r["reason"] == "top grasp: product too short for a top grasp"


def test_some_grasp_must_be_allowed():
    with pytest.raises(ValueError, match="front or a top"):
        run(
            product("can", diameter=53.0, height=134.0),
            allow_front=False,
            allow_top=False,
        )


def test_command_top_only(files, capsys):
    common = [
        "--catalog",
        str(files / "products.toml"),
        "--config",
        str(files / "scan.toml"),
    ]
    assert gp.main(["--product", "cider", "--top-only", *common]) == 0
    assert json.loads(capsys.readouterr().out)["grasp"] == "top_vertical"
    with pytest.raises(SystemExit):
        gp.main(["--product", "cider", "--top-only", "--front-only", *common])
