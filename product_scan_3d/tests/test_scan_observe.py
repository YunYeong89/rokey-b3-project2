"""observe and measured (voice) scan jobs of the product_scan action, on the toy arm."""

from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from product_scan import orbit, scan_process
from product_scan.scan_job import (
    JobRefused,
    JobSettings,
    ObserveSettings,
    ProductPlan,
    ScanJob,
    load_job_settings,
    object_obstacle,
    zone_obstacle,
)
from product_scan.settings import load_settings

from test_orbit import Clock, FakeRobot, model, plan, urdf  # noqa: F401

ROOT = Path(__file__).parents[1]
HOME = (0.0, -20.0, 90.0, 0.0, 110.0, 30.0)  # supervisor home of the toy arm
# The toy arm looks from its plan home; a small zone in front of it.
OBSERVE = dict(
    joints_deg=(0.0, -20.0, 90.0, 0.0, 110.0, 0.0),
    zone_min_m=(0.33, -0.07),
    zone_max_m=(0.47, 0.07),
    max_height_m=0.15,
)
CAMERA = np.array([[1, 0, 0, 0.4], [0, -1, 0, 0.0], [0, 0, -1, 0.6], [0, 0, 0, 1.0]])


# ------------------------------------------------------------------ synthetic views
def table(step=0.004):
    x, y = np.meshgrid(np.arange(0.2, 0.62, step), np.arange(-0.2, 0.2, step))
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]


def cylinder(centre, diameter, height, step=0.003):
    r = diameter / 2
    a = np.arange(0, 2 * np.pi, step / r)
    z = np.arange(0, height, step)
    side = np.c_[
        np.repeat(centre[0] + r * np.cos(a), len(z)),
        np.repeat(centre[1] + r * np.sin(a), len(z)),
        np.tile(z, len(a)),
    ]
    rr, aa = np.meshgrid(np.arange(0, r, step), a)
    top = np.c_[centre[0] + (rr * np.cos(aa)).ravel(), centre[1] + (rr * np.sin(aa)).ravel(),
                np.full(rr.size, height)]
    return np.r_[side, top]


def view(path, *objects):
    """A saved view as the camera 600 mm above (0.4, 0) would see it."""
    base = np.concatenate([table(), *objects])
    camera = (base - CAMERA[:3, 3]) @ CAMERA[:3, :3]
    np.savez(path, points_camera_m=camera, base_from_camera=CAMERA)
    return path


CAN = ((0.40, 0.01), 0.066, 0.124)


@pytest.fixture
def scan_config(tmp_path):
    path = tmp_path / "scan.toml"
    shutil.copy(ROOT / "config/scan.toml", path)
    return path


def made(tmp_path, urdf, scan_config, replay=None, **values):
    observe = values.pop("observe", ObserveSettings(replay_view=replay, **OBSERVE))
    return JobSettings(
        urdf=urdf,
        scan_config=scan_config,
        catalog=tmp_path / "products.toml",
        output=tmp_path / "out",
        plans=values.pop("plans", {}),
        home_deg=HOME,
        observe=observe,
        **values,
    )


class Planner:
    """orbit.make_plan on one small ring: fast enough for the toy arm."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, settings, log):
        self.calls.append(settings)
        return orbit.make_plan(model, replace(settings, elevations_deg=(60.0,), views=6))


def job(settings, model, start=HOME, planner=None, wall=lambda: 1000.0, **faults):
    robot, clock = FakeRobot(start, **faults), Clock()
    scan = ScanJob(settings, robot, model, log=lambda text: None, clock=clock,
                   sleep=clock.sleep, make_plan=planner or Planner(), wall=wall)
    return scan, robot


def targets(robot):
    return [np.round(target, 3).tolist() for target, _, _ in robot.sent]


# ------------------------------------------------------------------ observe
def test_observe_goes_out_looks_and_comes_back(tmp_path, urdf, model, scan_config):
    settings = made(tmp_path, urdf, scan_config, view(tmp_path / "v.npz", cylinder(*CAN)))
    scan, robot = job(settings, model)
    states = []
    result = scan.observe(lambda **f: states.append(f["state"]))
    assert result["success"] and result["at_home"]
    assert targets(robot) == [list(OBSERVE["joints_deg"]), list(HOME)]
    assert states == ["to_observe", "observing", "to_home"]
    assert (result["centre_x_m"], result["centre_y_m"]) == pytest.approx(CAN[0], abs=0.003)
    assert result["height_m"] == pytest.approx(0.124, abs=0.004)
    assert result["shape"] == "round" and result["zone_problem"] == ""
    record = json.loads((tmp_path / "out/observations" / f"{result['observation']}.json").read_text())
    assert record["time"] == 1000.0 and record["mode"] == "virtual"


@pytest.mark.parametrize(
    "objects, code, words",
    [
        ([], "empty", "보이지 않아요"),
        ([cylinder((0.37, -0.03), 0.04, 0.1), cylinder((0.43, 0.035), 0.04, 0.1)], "several", "여러 개"),
        ([cylinder((0.34, 0.0), 0.04, 0.1)], "edge", "가장자리"),
        ([cylinder((0.40, 0.0), 0.06, 0.18)], "too_tall", "15센티미터보다 높아요"),
    ],
)
def test_zone_problems_come_back_home_and_are_reported(
    tmp_path, urdf, model, scan_config, objects, code, words
):
    settings = made(tmp_path, urdf, scan_config, view(tmp_path / "v.npz", *objects))
    scan, robot = job(settings, model)
    result = scan.observe()
    assert not result["success"] and result["at_home"]
    assert result["zone_problem"] == code and words in result["speech"]
    assert result["observation"] == ""
    assert targets(robot)[-1] == list(HOME)


def test_a_failed_picture_still_comes_back(tmp_path, urdf, model, scan_config):
    settings = made(tmp_path, urdf, scan_config, tmp_path / "missing.npz")
    scan, robot = job(settings, model)
    result = scan.observe()
    assert result["zone_problem"] == "camera" and result["at_home"]
    assert targets(robot)[-1] == list(HOME)


def test_the_way_out_assumes_the_tallest_object_anywhere(tmp_path, urdf, model, scan_config, monkeypatch):
    settings = made(tmp_path, urdf, scan_config, view(tmp_path / "v.npz", cylinder(*CAN)))
    scan, robot = job(settings, model)
    seen = []
    real = model.check_path

    def check(a, b, obstacles, *rest):
        seen.append(obstacles)
        return real(a, b, obstacles, *rest)

    monkeypatch.setattr(model, "check_path", check)
    scan.observe()
    out, back = seen[0], seen[-1]
    assert out == zone_obstacle(settings.observe, 0.15)
    assert out.diameter_m == pytest.approx(np.hypot(0.14, 0.14))
    assert back.centre_xy == pytest.approx(CAN[0], abs=0.003)
    assert back.diameter_m > CAN[1] + 0.035  # measured object with the plan margins


def test_home_j_inside_the_margins_leaves_and_returns_straight_up(
    tmp_path, urdf, model, scan_config, monkeypatch
):
    # The real HOME_J hangs the gripper over the zone centre, inside the margins of a
    # tall object: only the vertical lift may start there (checked against the table).
    settings = made(tmp_path, urdf, scan_config, view(tmp_path / "v.npz", cylinder(*CAN)))
    scan, robot = job(settings, model)
    real = model.check_path
    home = np.radians(HOME)
    checked = []

    def check(a, b, obstacles, *rest):
        table = obstacles.diameter_m < 0.01
        checked.append(table)
        at_home = np.allclose(a, home, atol=1e-6) or np.allclose(b, home, atol=1e-6)
        if at_home and not table:
            return "gripper over the zone"
        return real(a, b, obstacles, *rest)

    monkeypatch.setattr(model, "check_path", check)
    result = scan.observe()
    assert result["success"] and result["at_home"], result["message"]
    sent = np.array([target for target, _, _ in robot.sent])
    lift = np.array(scan.home_lift())
    assert len(lift) == 3
    assert sent[:3] == pytest.approx(lift)  # out: up, up, up
    assert sent[3] == pytest.approx(OBSERVE["joints_deg"])
    assert sent[4:] == pytest.approx(np.r_[lift[::-1], [HOME]])  # back: top, down, down, HOME_J
    rise = [model.camera_pose(np.radians(q))[:3, 3] for q in [HOME, *lift]]
    assert np.diff(np.array(rise)[:, 2]) == pytest.approx([0.05] * 3, abs=1e-3)
    assert np.ptp(np.array(rise)[:, :2], axis=0).max() < 0.005


def test_a_blocked_way_out_moves_nothing(tmp_path, urdf, model, scan_config, monkeypatch):
    settings = made(tmp_path, urdf, scan_config, view(tmp_path / "v.npz", cylinder(*CAN)))
    scan, robot = job(settings, model)
    monkeypatch.setattr(model, "check_path", lambda *a: "too close to the zone")
    result = scan.observe()
    assert not result["success"] and result["at_home"] and "not free" in result["message"]
    assert robot.sent == []


@pytest.mark.parametrize(
    "change, start, message",
    [
        (dict(observe=None), HOME, "observation pose"),
        (dict(replay=None), HOME, "replay_view"),
        ({}, orbit.HOME_DEG, "HOME_J"),
    ],
)
def test_observe_refusals_move_nothing(tmp_path, urdf, model, scan_config, change, start, message):
    values = dict(replay=view(tmp_path / "v.npz", cylinder(*CAN)))
    values.update(change)
    if "observe" in change:
        values.pop("replay")
    settings = made(tmp_path, urdf, scan_config, **values)
    scan, robot = job(settings, model, start=start)
    with pytest.raises(JobRefused, match=message):
        scan.observe()
    assert robot.sent == []


def test_bad_observe_settings():
    with pytest.raises(ValueError, match="joint limits"):
        ObserveSettings(joints_deg=(0, 0, 0, 0, 90, 200))
    with pytest.raises(ValueError, match="wrist"):
        ObserveSettings(joints_deg=(0, 0, 0, 0, -90, 0))
    with pytest.raises(ValueError, match="min must be below"):
        ObserveSettings(zone_min_m=(0.5, 0.0), zone_max_m=(0.4, 0.1))
    ObserveSettings()  # the voice scan pose and zone


# ------------------------------------------------------------------ measured scans
def observed(tmp_path, urdf, model, scan_config, *objects, name="v.npz", **values):
    settings = made(tmp_path, urdf, scan_config, view(tmp_path / name, *objects), **values)
    scan, _ = job(settings, model)
    result = scan.observe()
    assert result["success"], result
    return settings, result["observation"]


def test_up_plans_around_the_measured_object_and_scans(tmp_path, urdf, model, scan_config):
    settings, ident = observed(tmp_path, urdf, model, scan_config, cylinder(*CAN))
    planner = Planner()
    scan, robot = job(settings, model, planner=planner)
    states = []
    result = scan.run("new_can", "up", lambda **f: states.append(f["state"]), observation=ident)
    assert result["success"] and result["at_home"] and not result["plan_reused"]
    assert states[0] == "planning" and states[1] == "to_start" and states[-1] == "to_home"
    (asked,) = planner.calls
    assert asked.centre_xy == pytest.approx(CAN[0], abs=0.003)
    # diameter + 2 x (20 mm estimate + 10 mm flip room), height + 15 mm
    assert asked.product_diameter_m == pytest.approx(0.066 + 0.06, abs=0.008)
    assert asked.product_height_m == pytest.approx(0.124 + 0.015, abs=0.004)
    run = next((tmp_path / "out/new_can").glob("run-*"))
    record = json.loads((run / "measured_up.json").read_text())
    assert record["observation"] == ident and record["plan_id"] == result["plan_id"]
    scan_up, _ = load_settings(run / "scan_up.toml")
    centre = (np.add(scan_up.roi_min_m[:2], scan_up.roi_max_m[:2])) / 2
    assert centre == pytest.approx(CAN[0], abs=0.003)  # capture ROI recentred
    assert targets(robot)[-1] == list(HOME)


def test_down_reuses_the_upright_plan_within_10_mm(tmp_path, urdf, model, scan_config):
    settings, up = observed(tmp_path, urdf, model, scan_config, cylinder(*CAN))
    planner = Planner()
    scan, _ = job(settings, model, planner=planner)
    first = scan.run("new_can", "up", observation=up)
    _, down = observed(tmp_path, urdf, model, scan_config,
                       cylinder((0.405, 0.012), 0.066, 0.124), name="down.npz")
    states = []
    result = scan.run("new_can", "down", lambda **f: states.append(f["state"]), observation=down)
    assert result["success"] and result["plan_reused"]
    assert result["plan_id"] == first["plan_id"] and len(planner.calls) == 1
    assert "planning" not in states
    run = next((tmp_path / "out/new_can").glob("run-*"))
    assert (run / "scan_down.toml").is_file() and not (run / "plan_down.json").exists()


def test_moved_after_the_flip_plans_again(tmp_path, urdf, model, scan_config):
    settings, up = observed(tmp_path, urdf, model, scan_config, cylinder(*CAN))
    planner = Planner()
    scan, _ = job(settings, model, planner=planner)
    scan.run("new_can", "up", observation=up)
    _, down = observed(tmp_path, urdf, model, scan_config,
                       cylinder((0.38, -0.02), 0.066, 0.124), name="down.npz")
    result = scan.run("new_can", "down", observation=down)
    assert result["success"] and not result["plan_reused"] and len(planner.calls) == 2
    assert planner.calls[1].centre_xy == pytest.approx((0.38, -0.02), abs=0.003)
    run = next((tmp_path / "out/new_can").glob("run-*"))
    assert (run / "plan_down.json").is_file()


def test_down_needs_a_measured_up_first(tmp_path, urdf, model, scan_config):
    settings, ident = observed(tmp_path, urdf, model, scan_config, cylinder(*CAN))
    scan, robot = job(settings, model)
    with pytest.raises(JobRefused, match="upright first"):
        scan.run("new_can", "down", observation=ident)
    assert robot.sent == []


def real_setup(tmp_path, urdf, model, scan_config, wall, centre=CAN[0]):
    """Real-mode settings, a catalog with new_can and a real-mode observation."""
    from product_scan.zone import Found

    (tmp_path / "products.toml").write_text(
        '[products.new_can]\nname = "새 캔"\nfamily = "can"\nestimated = true\n'
        '[products.new_can.dimensions_mm]\ndiameter = 66.0\nheight = 124.0\n'
    )
    settings = made(tmp_path, urdf, scan_config, mode="real")
    scan, _ = job(settings, model, wall=wall)
    found = Found(tuple(centre), 0.124, 0.068, 0.067, 0.066, 0.0, "round", 900)
    return settings, scan.save_observation(found, 0.0)["observation"]


def test_real_mode_plans_then_drives_only_the_approved_plan(tmp_path, urdf, model, scan_config):
    clock = [1000.0]
    settings, ident = real_setup(tmp_path, urdf, model, scan_config, lambda: clock[0])
    planner = Planner()
    scan, robot = job(settings, model, planner=planner, wall=lambda: clock[0], system=0)
    states = []
    first = scan.run("new_can", "up", lambda **f: states.append(f["state"]), observation=ident)
    assert first["needs_approval"] and not first["success"] and first["at_home"]
    assert robot.sent == [] and states == ["planning"] and len(planner.calls) == 1
    run = next((tmp_path / "out/new_can").glob("run-*"))
    assert (run / "pending_up.json").is_file() and not (run / "measured_up.json").exists()

    for wrong in ("00000000", "nonsense"):
        with pytest.raises(JobRefused):
            scan.run("new_can", "up", observation=ident, approved_plan=wrong)
    assert robot.sent == []

    clock[0] += 60  # the person said "네" a minute later
    result = scan.run("new_can", "up", observation=ident, approved_plan=first["plan_id"])
    assert result["success"] and result["at_home"] and result["plan_id"] == first["plan_id"]
    assert len(planner.calls) == 1  # driven as approved, not planned again
    assert targets(robot)[-1] == list(HOME)
    record = json.loads((run / "measured_up.json").read_text())
    assert record["approved"] == first["plan_id"] and not (run / "pending_up.json").exists()
    with pytest.raises(JobRefused, match="waiting for approval"):  # used once
        scan.run("new_can", "up", observation=ident, approved_plan=first["plan_id"])


def test_real_mode_late_approval_is_refused(tmp_path, urdf, model, scan_config):
    clock = [1000.0]
    settings, ident = real_setup(tmp_path, urdf, model, scan_config, lambda: clock[0])
    scan, robot = job(settings, model, wall=lambda: clock[0], system=0)
    first = scan.run("new_can", "up", observation=ident)
    clock[0] += 301
    with pytest.raises(JobRefused, match="plan again"):
        scan.run("new_can", "up", observation=ident, approved_plan=first["plan_id"])
    assert robot.sent == []


def test_real_mode_flip_reuses_the_approved_plan_without_asking(tmp_path, urdf, model, scan_config):
    from product_scan.zone import Found

    clock = [1000.0]
    settings, ident = real_setup(tmp_path, urdf, model, scan_config, lambda: clock[0])
    scan, robot = job(settings, model, wall=lambda: clock[0], system=0)
    first = scan.run("new_can", "up", observation=ident)
    scan.run("new_can", "up", observation=ident, approved_plan=first["plan_id"])
    near = Found((0.405, 0.012), 0.124, 0.068, 0.067, 0.066, 0.0, "round", 900)
    down = scan.save_observation(near, 0.0)["observation"]
    result = scan.run("new_can", "down", observation=down)
    assert result["success"] and result["plan_reused"] and not result.get("needs_approval")
    far = Found((0.38, -0.02), 0.124, 0.068, 0.067, 0.066, 0.0, "round", 900)
    (tmp_path / "out/new_can").glob("run-*")
    run = next((tmp_path / "out/new_can").glob("run-*"))
    (run / "measured_down.json").unlink()  # pretend the flipped scan is still to come
    moved = scan.save_observation(far, 0.0)["observation"]
    again = scan.run("new_can", "down", observation=moved)
    assert again["needs_approval"] and not again["plan_reused"]


def test_real_mode_needs_the_product_in_the_catalog(tmp_path, urdf, model, scan_config):
    settings, ident = real_setup(tmp_path, urdf, model, scan_config, lambda: 1000.0)
    planner = Planner()
    scan, robot = job(settings, model, planner=planner, system=0)
    with pytest.raises(JobRefused, match="not in the product catalog"):
        scan.run("other", "up", observation=ident)
    assert planner.calls == [] and robot.sent == []


@pytest.mark.parametrize("ident, now, message", [
    ("obs-../../x", 1000.0, "Not an observation"),
    ("obs-20260101-000000-abcd", 1000.0, "Unknown observation"),
    (None, 1000.0 + 901, "observe the object again"),
])
def test_unknown_or_old_observations_are_refused(tmp_path, urdf, model, scan_config, ident, now, message):
    settings, made_id = observed(tmp_path, urdf, model, scan_config, cylinder(*CAN))
    planner = Planner()
    scan, robot = job(settings, model, planner=planner, wall=lambda: now)
    with pytest.raises(JobRefused, match=message):
        scan.run("new_can", "up", observation=ident or made_id)
    assert robot.sent == [] and planner.calls == []


def test_too_few_views_around_the_object_moves_nothing(tmp_path, urdf, model, scan_config):
    settings, ident = observed(tmp_path, urdf, model, scan_config, cylinder(*CAN))
    few = lambda model, s, log: orbit.make_plan(model, replace(s, elevations_deg=(60.0,), views=4))
    scan, robot = job(settings, model, planner=few)
    with pytest.raises(JobRefused, match="4 views"):
        scan.run("new_can", "up", observation=ident)
    assert robot.sent == []


def test_fixed_down_refuses_a_measured_up(tmp_path):
    from product_scan.scan_job import run_folder

    run = tmp_path / "can" / "run-20260101-000000"
    (run / "up").mkdir(parents=True)
    (run / "measured_up.json").write_text("{}")
    with pytest.raises(JobRefused, match="measured"):
        run_folder(tmp_path, "can", "down")


def test_settings_file_with_an_observe_table(tmp_path):
    path = tmp_path / "node.toml"
    path.write_text(
        'urdf = "robot.urdf"\nscan_config = "scan.toml"\ncatalog = "products.toml"\n'
        'output = "data/scans"\nsettle_s = 0.5\n'
        '[observe]\njoints_deg = [-2.2, 7.8, 48.8, 0.0, 123.5, 87.8]\n'
        'zone_min_m = [0.275, -0.225]\nzone_max_m = [0.575, 0.225]\nreplay_view = "v.npz"\n'
    )
    settings = load_job_settings(path)
    assert settings.observe.joints_deg == (-2.2, 7.8, 48.8, 0.0, 123.5, 87.8)
    assert settings.observe.replay_view == tmp_path / "v.npz" and settings.settle_s == 0.5
    path.write_text(path.read_text().replace("replay_view", "replay"))
    with pytest.raises(ValueError, match="unknown \\[observe\\]"):
        load_job_settings(path)
    path.write_text(path.read_text().replace('replay = "v.npz"\n', 'replay_view = "v.npz"\n')
                    .replace("settle_s = 0.5", 'mode = "real"'))
    with pytest.raises(ValueError, match="only for virtual"):
        load_job_settings(path)


def test_obstacles_for_the_trips():
    from product_scan.zone import Found

    full = zone_obstacle(ObserveSettings(), 0.2)
    assert full.centre_xy == pytest.approx((0.425, 0.0))
    assert full.diameter_m == pytest.approx(np.hypot(0.30, 0.45))
    assert full.height_m == pytest.approx(0.2)
    found = Found((0.42, 0.03), 0.124, 0.07, 0.066, 0.066, 0.0, "round", 900)
    seen = object_obstacle(found)
    assert seen.diameter_m == pytest.approx(0.07 + 0.04)
    assert seen.height_m == pytest.approx(0.124 + 0.015)


# ------------------------------------------------------------------ processing
def test_measured_run_is_merged_with_its_own_configs(tmp_path, monkeypatch):
    import product_scan.cli
    import product_scan.grip_point
    import product_scan.mass_center
    import product_scan.view_registration

    calls = {}

    def merge(argv):
        calls["merge"] = argv
        out = Path(argv[argv.index("--output") + 1])
        out.mkdir()
        (out / "mesh.ply").write_text("ply")
        (out / "summary.json").write_text(json.dumps(dict(problems=[])))  # surface: no model
        return 0

    def grip(argv):
        calls.setdefault("grip", []).append(argv)
        Path(argv[argv.index("--output") + 1]).write_text(json.dumps(dict(grasp="none")))
        return 0

    monkeypatch.setattr(product_scan.cli, "main", merge)
    monkeypatch.setattr(product_scan.mass_center, "main", lambda argv: 0)
    monkeypatch.setattr(product_scan.grip_point, "main", grip)
    monkeypatch.setattr(product_scan.view_registration, "build",
                        lambda folders: dict(shift_mm=[0, 0, 0], rotation_deg=[0, 0, 0]))
    catalog = tmp_path / "products.toml"
    catalog.write_text(
        '[products.new_box]\nname = "새 상자"\nfamily = "box"\nestimated = true\n'
        '[products.new_box.dimensions_mm]\nwidth = 88.0\ndepth = 24.0\nheight = 150.0\n'
    )
    settings = JobSettings(urdf=tmp_path / "r.urdf", scan_config=tmp_path / "scan.toml",
                           catalog=catalog, output=tmp_path / "out", plans={})
    run = tmp_path / "run-1"
    for side in ("up", "down"):
        (run / side).mkdir(parents=True)
        (run / f"scan_{side}.toml").write_text("")
    summary = scan_process.process_run(run, "new_box", settings, log=lambda t: None)
    argv = calls["merge"]
    assert argv[argv.index("--config") + 1] == str(run / "scan_up.toml")
    assert argv[argv.index("--config-down") + 1] == str(run / "scan_down.toml")
    assert argv[argv.index("--method") + 1] == "surface" and "--product" not in argv
    assert summary["steps"]["merge"]["method"] == "surface"
    grip_config = calls["grip"][0][calls["grip"][0].index("--config") + 1]
    assert grip_config == str(run / "scan_up.toml")
