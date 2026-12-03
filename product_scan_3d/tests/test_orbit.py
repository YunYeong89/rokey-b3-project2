import sys
import json

import numpy as np
import pytest

from product_scan import orbit, orbit_cli
from product_scan.orbit import OrbitSettings, Plan, camera_pose, load_plan
from product_scan.orbit_capture import ViewSaver, still
from product_scan.orbit_drive import Drive, DriveError, DriveSettings, line_error
from product_scan.orbit_robot import COVER_M, ArmModel, Obstacles, _cover, _outer_hull

H = 1.5707963267948966
JOINTS = [  # parent-to-child offsets of an M0609-like arm
    ("0 0 0.1345", "0 0 0"),
    ("0 0.0062 0", f"0 {-H} {-H}"),
    ("0.411 0 0", f"0 0 {H}"),
    ("0 -0.368 0", f"{H} 0 0"),
    ("0 0 0", f"{-H} 0 0"),
    ("0 -0.121 0", f"{H} 0 0"),
]
BOXES = [  # thin links: size and centre
    ("0.08 0.08 0.10", "0 0 -0.02"),
    ("0.05 0.05 0.05", "0.2 0 0.1"),
    ("0.05 0.05 0.05", "0 0 0"),
    ("0.05 0.05 0.05", "0 0.1 0"),
    ("0.05 0.05 0.05", "0 0 0"),
    ("0.05 0.05 0.02", "0 0 -0.02"),
]


def box(size, centre):
    return (
        f'<collision><origin xyz="{centre}"/><geometry><box size="{size}"/>'
        "</geometry></collision>"
    )


@pytest.fixture(scope="module")
def urdf(tmp_path_factory):
    text = ['<robot name="r"><link name="base_link"/>']
    parent = "base_link"
    for i, ((xyz, rpy), (size, centre)) in enumerate(zip(JOINTS, BOXES), 1):
        text.append(f'<link name="link_{i}">{box(size, centre)}</link>')
        text.append(
            f'<joint name="joint_{i}" type="revolute"><parent link="{parent}"/>'
            f'<child link="link_{i}"/><origin xyz="{xyz}" rpy="{rpy}"/>'
            '<axis xyz="0 0 1"/><limit lower="-6.2832" upper="6.2832"/></joint>'
        )
        parent = f"link_{i}"
    text.append(f'<link name="hand">{box("0.04 0.04 0.1", "0 0 0.05")}</link>')
    text.append(f'<link name="finger">{box("0.01 0.01 0.06", "0 0 0.03")}</link>')
    text.append('<link name="camera_depth_optical_frame"/>')
    for child, xyz in (("hand", "0 0 0"), ("camera_depth_optical_frame", "0 0.07 0")):
        text.append(
            f'<joint name="{child}_j" type="fixed"><parent link="link_6"/>'
            f'<child link="{child}"/><origin xyz="{xyz}"/></joint>'
        )
    text.append(
        '<joint name="finger_j" type="revolute"><parent link="hand"/>'
        '<child link="finger"/><origin xyz="0 0 0.1"/><axis xyz="1 0 0"/>'
        '<limit lower="-0.5" upper="0.5"/></joint></robot>'
    )
    path = tmp_path_factory.mktemp("urdf") / "arm.urdf"
    path.write_text("".join(text))
    return path


@pytest.fixture(scope="module")
def model(urdf):
    return ArmModel(urdf)


SETTINGS = OrbitSettings(
    elevations_deg=(60.0,), views=4, product_diameter_m=0.06, product_height_m=0.1
)


@pytest.fixture(scope="module")
def plan(model):
    return orbit.make_plan(model, SETTINGS)


# --- geometry -------------------------------------------------------------


def test_camera_looks_at_target_from_the_requested_direction():
    target = np.array([0.4, 0, 0.05])
    for roll in (0, 70, 200):
        pose = camera_pose(target, 0.3, 40, 90, roll)
        assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)
        assert pose[:3, 3] + 0.3 * pose[:3, 2] == pytest.approx(target)
        assert pose[1, 3] > 0.2 and pose[0, 3] == pytest.approx(0.4)


def test_inverse_kinematics_reproduces_known_poses(model):
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = np.array([0, 0, 1.5, 0, 1.5, 0]) + rng.uniform(-0.4, 0.4, 6)
        target = model.camera_pose(q)
        solved = model.solve(target, q + rng.uniform(-0.2, 0.2, (8, 6)))
        assert len(solved)
        for s in solved:
            assert model.camera_pose(s) == pytest.approx(target, abs=2e-3)


def test_cover_points_and_outer_hull_are_conservative():
    rng = np.random.default_rng(1)
    cloud = rng.normal(size=(60, 3)) * [0.1, 0.05, 0.02]
    outer = _outer_hull(cloud)
    samples, hull = _cover(outer)
    inside = cloud @ hull.equations[:, :3].T + hull.equations[:, 3]
    assert inside.max() < 1e-9
    weights = rng.dirichlet([1, 1, 1], 400)
    triangles = outer[hull.simplices[rng.integers(len(hull.simplices), size=400)]]
    surface = np.einsum("nk,nkd->nd", weights, triangles)
    nearest = np.linalg.norm(surface[:, None] - samples[None], axis=2).min(axis=1)
    assert nearest.max() <= COVER_M


def test_gap_is_a_lower_bound_of_the_true_distance(model):
    a = model.shapes[1]
    for distance in (0.0, 0.02, 0.05, 0.2):
        tf = np.eye(4)
        tf[0, 3] = np.ptp(a.vertices[:, 0]) + distance
        gap = model._gap(a, a, tf)
        assert gap <= distance + 1e-9
        assert gap >= distance - COVER_M - 0.02
    assert model._gap(a, a, np.eye(4)) < 0


def test_all_finger_openings_are_covered(model):
    finger = next(s for s in model.shapes if s.link == "finger")
    tip = 0.06 * np.sin(0.5)
    assert finger.vertices[:, 1].min() < -tip and finger.vertices[:, 1].max() > tip


def test_joint_motion_never_changes_a_gap_faster_than_its_bound(model):
    rng = np.random.default_rng(2)
    for _ in range(40):
        q = rng.uniform(-2, 2, 6)
        step = rng.normal(size=6) * 1e-4
        for shape, reach in zip(model.shapes, model.reach):
            f, g = model.frames(q)[shape.body], model.frames(q + step)[shape.body]
            moved = shape.vertices @ (g - f)[:3, :3].T + (g - f)[:3, 3]
            assert np.linalg.norm(moved, axis=1).max() <= reach @ np.abs(step) * 1.001


def free_distance(model, q, obstacles):
    return model.clearance(q, obstacles)[0]


def test_path_check_finds_a_narrow_obstacle_between_free_ends(model):
    """Both ends are free; only a short part of the path hits the product."""
    thin = Obstacles((0.4, 0.0), 0.01, 0.6, object_clearance_m=0.0)
    a, b = np.radians([-60, 0, 90, 0, 90, 0]), np.radians([60, 0, 90, 0, 90, 0])
    assert free_distance(model, a, thin) > 0.05 and free_distance(model, b, thin) > 0.05
    assert "product" in model.check_path(a, b, thin)
    away = Obstacles((-0.6, 0.0), 0.01, 0.6)
    assert model.check_path(a, b, away) is None


def test_path_check_agrees_with_dense_sampling(model):
    rng = np.random.default_rng(3)
    o = SETTINGS.obstacles
    free = blocked = 0
    for _ in range(40):
        a = np.array([0, -0.3, 1.5, 0, 1.9, 0]) + rng.uniform(-1.1, 1.1, 6)
        b = np.array([0, -0.3, 1.5, 0, 1.9, 0]) + rng.uniform(-1.1, 1.1, 6)
        dense = min(
            free_distance(model, a + t * (b - a), o) for t in np.linspace(0, 1, 60)
        )
        if model.check_path(a, b, o, 0.002) is None:
            assert dense > 0
            free += 1
        else:
            blocked += 1
    assert free > 3 and blocked > 3


def test_tracking_error_reserves_room(model):
    o = SETTINGS.obstacles
    q = np.radians(orbit.HOME_DEG)
    exact, tolerant = model.clearance(q, o)[0], model.clearance(q, o, 0.5)[0]
    assert tolerant < exact


# --- planning -------------------------------------------------------------


def test_plan_reaches_the_ring_and_survives_saving(plan, model, tmp_path):
    assert len(plan.reached) >= 3
    plan.save(tmp_path / "plan.json")
    loaded = load_plan(tmp_path / "plan.json")
    assert loaded.id == plan.id
    orbit.verify(loaded, model)
    with pytest.raises(FileExistsError):
        plan.save(tmp_path / "plan.json")


def test_plan_starts_and_ends_at_home(plan):
    for move in (plan.moves[0], plan.moves[-1]):
        assert move["joints_deg"] == pytest.approx(orbit.HOME_DEG)


def test_edited_plan_is_rejected(plan, tmp_path):
    path = tmp_path / "plan.json"
    plan.save(path)
    data = json.loads(path.read_text())
    data["moves"][1]["joints_deg"][0] += 5
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed"):
        load_plan(path)


def copied(plan):
    data = json.loads(json.dumps(plan.content()))
    return Plan(plan.settings, plan.urdf_sha256, data["views"], data["moves"])


def test_verify_rejects_bad_plans(plan, model):
    other = copied(plan)
    other.urdf_sha256 = "0"
    with pytest.raises(ValueError, match="another URDF"):
        orbit.verify(other, model)
    wrong = copied(plan)
    wrong.moves[1]["joints_deg"][5] += 3
    wrong.moves[1]["joints_deg"][4] += 10
    with pytest.raises(ValueError, match="look at"):
        orbit.verify(wrong, model)
    beyond = copied(plan)
    beyond.moves[0]["joints_deg"][0] = 190
    with pytest.raises(ValueError, match="limit"):
        orbit.verify(beyond, model)
    broken = copied(plan)
    broken.moves[0]["joints_deg"][0] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        orbit.verify(broken, model)
    crash = copied(plan)
    crash.moves.insert(1, {"joints_deg": [0, 60, 90, 0, 30, 0], "view": None})
    with pytest.raises(ValueError, match="not free"):
        orbit.verify(crash, model)


def test_unreachable_views_are_reported_not_hidden(model):
    far = OrbitSettings(
        elevations_deg=(60.0, 10.0),
        views=4,
        centre_xy=(0.6, 0.0),
        product_diameter_m=0.06,
        product_height_m=0.1,
    )
    result = orbit.make_plan(model, far)
    missing = [v for v in result.views if v["state"] != "planned"]
    assert missing and len(result.views) == 8
    assert all("joints_deg" not in v for v in missing)
    assert "missing azimuth" in orbit.summary(result)


@pytest.mark.parametrize(
    "values",
    [
        dict(views=2),
        dict(elevations_deg=()),
        dict(elevations_deg=(40.0, 40.0)),
        dict(elevations_deg=(90.0,)),
        dict(distances_m=(0.1,)),
        dict(product_height_m=0.0),
        dict(product_diameter_m=float("nan")),
        dict(object_clearance_m=-0.01),
    ],
)
def test_invalid_settings(values):
    with pytest.raises(ValueError):
        OrbitSettings(**values)


# --- motion ---------------------------------------------------------------


class FakeRobot:
    """Moves along the joint line a little per joints() call; faults are injected."""

    def __init__(self, start, **faults):
        self.q = np.array(start, float)
        self.goal, self.sent, self.stopped = None, [], 0
        self.faults = faults
        self.count = 0

    def servers(self):
        return self.faults.get("servers", 1)

    def system(self):
        return self.faults.get("system", 1)

    def mode(self):
        return self.faults.get("mode", 1)

    def state(self):
        if self.goal is not None and self.count > 2 and "state" in self.faults:
            return self.faults["state"]
        if self.goal is None:
            return self.faults.get("idle_state", 1)
        return 2

    def joints(self):
        self.count += 1
        if self.goal is not None:
            if self.faults.get("raise_on") == self.count:
                raise self.faults["error"]
            left = self.goal - self.q
            if not self.faults.get("frozen"):
                self.q = self.q + np.clip(
                    left / max(np.abs(left).max(), 1e-9) * 5, -abs(left), abs(left)
                )
            if (
                self.faults.get("leave")
                and len(self.sent) == 2
                and np.abs(left).max() > 20
            ):
                self.q = self.q + [0, 1.0, 0, 0, 0, 0]
            if (
                self.faults.get("halt")
                and len(self.sent) == 2
                and np.abs(left).max() < 20
            ):
                self.goal = None
                return self.q.copy()
            if np.abs(self.goal - self.q).max() < 1e-6:
                self.goal = None
        return self.q.copy()

    def move(self, target, velocity, acceleration):
        self.sent.append((np.array(target), velocity, acceleration))
        self.goal, self.count = np.array(target, float), 0

    def stop(self):
        self.stopped += 1
        self.goal = None
        if "stop_error" in self.faults:
            raise self.faults["stop_error"]


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(seconds, 0.02)


def drive(model, plan, settings=None, start=orbit.HOME_DEG, **faults):
    robot, clock = FakeRobot(start, **faults), Clock()
    made = Drive(robot, model, plan, settings or DriveSettings(), clock, clock.sleep)
    return made, robot


def test_run_visits_every_pose_in_order_and_captures(model, plan):
    made, robot = drive(model, plan)
    seen = []
    missed = made.run(
        lambda v: seen.append((v, robot.q.copy())) or True, log=lambda t: 0
    )
    assert missed == [] and robot.stopped == 0
    assert len(seen) == len(plan.reached)
    for view, q in seen:
        assert q == pytest.approx(view["joints_deg"], abs=0.2)
    assert all(v == 10 and a == 10 for _, v, a in robot.sent)


@pytest.mark.parametrize(
    "faults",
    [
        dict(system=0),
        dict(mode=0),
        dict(servers=2),
        dict(servers=0),
        dict(idle_state=5),
        dict(idle_state=6),
        dict(idle_state=2),
    ],
)
def test_wrong_controller_state_moves_nothing(model, plan, faults):
    made, robot = drive(model, plan, **faults)
    with pytest.raises(DriveError):
        made.run(log=lambda t: 0)
    assert robot.sent == []


def test_virtual_controller_is_refused_in_real_mode(model, plan):
    made, robot = drive(model, plan, DriveSettings("real"))
    with pytest.raises(DriveError, match="not a real"):
        made.run(log=lambda t: 0)
    assert robot.sent == []


def test_start_pose_without_free_way_home_moves_nothing(model, plan):
    made, robot = drive(model, plan, start=[0, 60, 90, 0, 30, 0])
    with pytest.raises(DriveError, match="not free"):
        made.run(log=lambda t: 0)
    assert robot.sent == []


@pytest.mark.parametrize(
    "faults, message",
    [
        (dict(state=5), "state changed"),
        (dict(leave=True), "left the checked path"),
        (dict(halt=True), "stopped before"),
        (dict(raise_on=3, error=DriveError("no answer")), "no answer"),
        (dict(raise_on=3, error=KeyboardInterrupt()), ""),
    ],
)
def test_surprise_during_a_move_stops_and_is_not_retried(model, plan, faults, message):
    start = np.array(orbit.HOME_DEG) + [3, 0, 0, 0, 0, 10]
    made, robot = drive(model, plan, start=start, **faults)
    with pytest.raises((DriveError, KeyboardInterrupt), match=message):
        made.run(log=lambda t: 0)
    assert robot.stopped == 1
    count = len(robot.sent)
    with pytest.raises(DriveError, match="failed before"):
        made.move(orbit.HOME_DEG)
    assert len(robot.sent) == count


def test_frozen_robot_is_stopped(model, plan):
    made, robot = drive(model, plan, start=np.array(orbit.HOME_DEG) + 3, frozen=True)
    with pytest.raises(DriveError, match="did not start"):
        made.run(log=lambda t: 0)
    assert robot.stopped == 1


def test_failed_stop_asks_for_the_emergency_stop(model, plan):
    start = np.array(orbit.HOME_DEG) + 3
    made, _ = drive(model, plan, start=start, state=5, stop_error=DriveError("lost"))
    with pytest.raises(DriveError, match="emergency stop"):
        made.run(log=lambda t: 0)


def test_robot_moved_by_hand_between_moves_is_noticed(model, plan):
    made, robot = drive(model, plan)

    def capture(view):
        robot.q = robot.q + 2
        return True

    with pytest.raises(DriveError, match="by hand"):
        made.run(capture, log=lambda t: 0)


def test_operator_can_stop_before_any_move(model, plan):
    made, robot = drive(model, plan)
    missed = made.run(confirm=lambda text: False, log=lambda t: 0)
    assert robot.sent == [] and len(missed) == len(plan.reached)


def test_failed_captures_are_reported(model, plan):
    made, _ = drive(model, plan)
    missed = made.run(lambda view: False, log=lambda t: 0)
    assert len(missed) == len(plan.reached)


@pytest.mark.parametrize(
    "values",
    [
        ("real", 16.0, 10.0),
        ("real", 10.0, 16.0),
        ("virtual", 61.0, 10.0),
        ("x", 5.0, 5.0),
    ],
)
def test_speed_and_mode_limits(values):
    with pytest.raises(ValueError):
        DriveSettings(*values)


@pytest.mark.parametrize("velocity", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_velocity(velocity):
    with pytest.raises(ValueError):
        DriveSettings("real", velocity)


def test_line_error_ignores_progress_but_sees_deviation():
    a, b = np.zeros(6), np.array([90.0, 45, 0, 0, 0, 0])
    assert line_error(a + 0.37 * (b - a), a, b) == pytest.approx(0, abs=1e-9)
    assert line_error(a + 0.37 * (b - a) + [0, 0, 1, 0, 0, 0], a, b) == pytest.approx(1)
    assert line_error(b * 1.1, a, b) == pytest.approx(9)  # overshoot


# --- capture --------------------------------------------------------------


def sample(stamp, shift=0.0, frame="camera"):
    matrix = np.eye(4)
    matrix[0, 3] = shift
    return np.ones((5, 3)), matrix, stamp, frame


def test_still_needs_same_frame_and_no_motion():
    assert still(sample(1), sample(2))
    assert not still(sample(1), sample(2, 0.002))
    assert not still(sample(1), sample(2, frame="other"))


class FakeCamera:
    def __init__(self, samples):
        self.samples, self.asked = list(samples), []

    def now(self):
        return 100

    def sample_after(self, stamp):
        self.asked.append(stamp)
        item = self.samples.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_capture_waits_for_a_second_sample_and_saves_it(monkeypatch):
    saved = []
    monkeypatch.setattr("product_scan.orbit_capture.check_product", lambda *a: 500)

    class Name:
        name = "view.npz"

    def save(folder, points, matrix, stamp, *rest, **options):
        saved.append(stamp)
        return Name, 500

    monkeypatch.setattr("product_scan.orbit_capture.save_view", save)
    camera = FakeCamera([ValueError("no cloud"), sample(200), sample(300)])
    saver = ViewSaver(camera, "folder", None, log=lambda t: 0)
    assert saver({}) and saved == [300]
    assert camera.asked == [100, 100, 200 + 250_000_000]


def test_moving_camera_is_never_saved(monkeypatch):
    monkeypatch.setattr(
        "product_scan.orbit_capture.save_view", lambda *a, **k: pytest.fail("saved")
    )
    camera = FakeCamera([sample(1), sample(2, 0.01)] * 2)
    assert not ViewSaver(camera, "folder", None, log=lambda t: 0)({})


# --- command line ---------------------------------------------------------


@pytest.fixture
def files(plan, urdf, tmp_path):
    plan.save(tmp_path / "plan.json")
    return ["run", "--plan", str(tmp_path / "plan.json"), "--urdf", str(urdf)]


@pytest.fixture
def no_robot(monkeypatch):
    def made(*args):
        pytest.fail("connected to a robot")

    monkeypatch.setattr("product_scan.orbit_drive.DoosanRobot", made)


def test_run_is_a_dry_run_by_default(files, no_robot, capsys):
    assert orbit_cli.main(files) == 0
    assert "nothing was moved" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--execute", "--mode", "real"], "terminal"),
        (["--execute", "--mode", "real", "--no-step"], "virtual robot only"),
        (["--execute", "--mode", "real", "--velocity", "30"], "at most"),
        (["--execute", "--session", "s", "--config", "c"], "captures would be wrong"),
        (["--session", "s"], "needs --config"),
        (["--robot-filter"], "needs --session"),
    ],
)
def test_unsafe_options_never_connect(files, no_robot, capsys, extra, message):
    assert orbit_cli.main([*files, *extra]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("answer", ["", "yes", "REAL", "real {id}", "REAL 00000000"])
def test_real_needs_the_exact_phrase(files, plan, no_robot, monkeypatch, answer):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda text: answer.format(id=plan.id))
    assert orbit_cli.main([*files, "--execute", "--mode", "real"]) == 1


@pytest.mark.parametrize("answer", ["q", "n", "stop", "x"])
def test_only_enter_moves(monkeypatch, answer):
    monkeypatch.setattr("builtins.input", lambda text: answer)
    assert not orbit_cli.ask("move")
    monkeypatch.setattr("builtins.input", lambda text: "")
    assert orbit_cli.ask("move")


def test_verify_checks_the_viewing_direction_not_only_the_position(
    plan, model, monkeypatch
):
    real = model.camera_pose

    def tilted(q):
        pose = real(q).copy()
        turn = np.radians(3)
        pose[:3, 2] = np.cos(turn) * pose[:3, 2] + np.sin(turn) * pose[:3, 0]
        return pose

    monkeypatch.setattr(model, "camera_pose", tilted)
    with pytest.raises(ValueError, match="look at"):
        orbit.verify(plan, model)


def test_path_that_is_only_free_without_tracking_error_is_refused(model):
    q = np.radians(orbit.HOME_DEG)
    o = SETTINGS.obstacles
    for tolerance in np.linspace(0.1, 20, 80):
        if model.clearance(q, o, tolerance)[0] < 0.002:
            break
    assert model.clearance(q, o)[0] > 0.002
    assert model.check_path(q, q, o, 0.002) is None
    assert model.check_path(q, q, o, 0.002, tolerance) is not None


class CreepingRobot(FakeRobot):
    """Reports STANDBY while it still creeps through the last tenths of a degree."""

    def joints(self):
        self.count += 1
        if self.goal is not None:
            left = self.goal - self.q
            far = np.abs(left).max()
            step = 5 if far > 5.1 else 0.02 if far < 0.21 else far - 0.15
            self.q = self.q + left * min(1, step / max(far, 1e-9))
            if np.abs(self.goal - self.q).max() < 0.005:
                self.goal = None
        return self.q.copy()

    def state(self):
        return 1 if self.goal is None or np.abs(self.goal - self.q).max() < 0.21 else 2


def test_next_command_waits_until_the_robot_really_stands_still(model, plan):
    robot, clock = CreepingRobot(orbit.HOME_DEG), Clock()
    send = robot.move

    def move(*args):
        assert robot.goal is None, "commanded while still moving"
        send(*args)

    robot.move = move
    made = Drive(robot, model, plan, DriveSettings(), clock, clock.sleep)
    assert made.run(lambda v: True, log=lambda t: 0) == []


# --- wrist and route ------------------------------------------------------


def test_default_plan_never_flips_the_wrist(plan):
    joints = np.array([m["joints_deg"] for m in plan.moves])
    assert (joints[:, 4] * orbit.HOME_DEG[4] > 0).all()
    assert (np.abs(joints) <= np.array(SETTINGS.joint_limit_deg) + 1e-3).all()


def test_candidates_respect_the_wrist_setting(model):
    from dataclasses import replace

    wide = replace(
        SETTINGS,
        keep_wrist=False,
        joint_limit_deg=(95.0, 95.0, 145.0, 200.0, 140.0, 270.0),
    )
    free, _ = orbit.candidates(model, wide, 60.0, 90.0, 0.34)
    kept, _ = orbit.candidates(model, replace(wide, keep_wrist=True), 60.0, 90.0, 0.34)
    assert {np.sign(q[4]) for q in free} == {-1.0, 1.0}
    assert kept and all(q[4] > 0 for q in kept)


def test_verify_rejects_a_wrist_flip(plan, model):
    flipped = copied(plan)
    flipped.moves[0]["joints_deg"][4] *= -1
    with pytest.raises(ValueError, match="flips the wrist"):
        orbit.verify(flipped, model)


def test_wrist_rule_needs_a_usable_home():
    with pytest.raises(ValueError, match="J5"):
        OrbitSettings(home_deg=(0.0, 0.0, 90.0, 0.0, 0.0, 0.0))


def test_blocked_agrees_with_clearance(model):
    rng = np.random.default_rng(5)
    o, seen = SETTINGS.obstacles, set()
    for _ in range(60):
        q = np.array([0, 0.3, 1.5, 0, 1.4, 0]) + rng.uniform(-1.2, 1.2, 6)
        blocked = model.blocked(q, o, 0.002, 0.15)
        assert blocked == (model.clearance(q, o, 0.15)[0] < 0.002)
        seen.add(blocked)
    assert seen == {True, False}


class Pool:
    """Runs the worker functions in this process."""

    def __init__(self, planner):
        self.planner = planner

    def imap(self, function, jobs, chunksize=1):
        return self.map(function, jobs)

    def map(self, function, jobs, chunksize=1):
        before, orbit._worker = orbit._worker, self.planner
        try:
            return [function(job) for job in jobs]
        finally:
            orbit._worker = before


class ToyPlanner(orbit.Planner):
    """Only listed moves are blocked; the quick look notices none or all of them."""

    def __init__(self, blocked=(), rough=False):
        super().__init__(None, SETTINGS)
        self.home = np.zeros(6)
        self.blocked, self.sees = [set(b) for b in blocked], rough

    def hit(self, a, b):
        return {round(a[0], 3), round(b[0], 3)} in self.blocked

    def rough(self, a, b):
        return not (self.sees and self.hit(a, b))

    def free(self, a, b):
        return not self.hit(a, b)


def pose(value):
    return np.array([value, 0, 0, 0, 0, 0]), 0.3


def routed(planner, *layers):
    found = planner.route([[pose(v) for v in x] for x in layers], Pool(planner))
    return [(n, round(q[0], 3), through) for n, q, through in found]


def test_route_prefers_a_smooth_sequence_over_single_near_poses():
    result = routed(ToyPlanner(), [0.9, -0.1], [1.0, -2.0], [1.1, -2.0])
    assert result == [(0, 0.9, True), (1, 1.0, False), (2, 1.1, False)]


@pytest.mark.parametrize("rough", [False, True])
def test_route_avoids_blocked_moves(rough):
    planner = ToyPlanner([(0.2, 0.3)], rough)
    assert routed(planner, [0.2], [0.3, 0.5]) == [(0, 0.2, True), (1, 0.5, False)]


@pytest.mark.parametrize("rough", [False, True])
def test_route_goes_through_home_if_the_direct_move_is_blocked(rough):
    planner = ToyPlanner([(0.2, 0.3)], rough)
    assert routed(planner, [0.2], [0.3]) == [(0, 0.2, True), (1, 0.3, True)]


@pytest.mark.parametrize("rough", [False, True])
def test_route_leaves_out_a_view_that_cannot_be_entered(rough):
    planner = ToyPlanner([(0.2, 0.3), (0.0, 0.3), (0.3, 0.4)], rough)
    result = routed(planner, [0.2], [0.3], [0.4])
    assert [n for n, *_ in result] == [0, 2]


def test_route_never_ends_where_home_cannot_be_reached():
    planner = ToyPlanner([(0.0, 0.4)])
    assert routed(planner, [0.2], [0.4, 0.7])[-1] == (1, 0.7, False)


def test_route_without_any_free_view_is_an_error():
    with pytest.raises(ValueError, match="No view"):
        routed(ToyPlanner([(0.0, 0.2)]), [0.2])


def test_effort_counts_total_travel_not_only_the_largest_joint():
    planner, zero = ToyPlanner(), np.zeros(6)
    one = planner.effort(zero, np.array([1.0, 0, 0, 0, 0, 0]))
    two = planner.effort(zero, np.array([1.0, 0, 0, 0, 0, 1.0]))
    assert 0 < one < two


# --- controller limits and alarms ------------------------------------------


def test_default_limits_stay_inside_the_controller_setting():
    planned = np.array(orbit.OrbitSettings().joint_limit_deg)
    assert (planned <= np.array(orbit.CONTROLLER_LIMIT_DEG) - 2.0).all()
    assert (np.abs(orbit.HOME_DEG) <= planned).all()


class AlarmRobot(FakeRobot):
    """Accepts the move but raises a controller alarm and never moves."""

    def __init__(self, start, **faults):
        super().__init__(start, frozen=True, **faults)
        self.alarm = "level 2, group 2, index 100: old alarm"

    def move(self, *args):
        super().move(*args)
        self.alarm = "level 2, group 2, index 1207: JNT(5) POS LIMIT ERROR"

    def last_alarm(self):
        return self.alarm


def test_a_refused_move_shows_the_new_controller_alarm(model, plan):
    robot, clock = AlarmRobot(np.array(orbit.HOME_DEG) + 3), Clock()
    made = Drive(robot, model, plan, DriveSettings(), clock, clock.sleep)
    with pytest.raises(DriveError, match="did not start.*JNT\\(5\\) POS LIMIT"):
        made.run(log=lambda t: 0)
    assert robot.stopped == 1


def test_an_old_alarm_is_not_reported_as_the_cause(model, plan):
    robot, clock = AlarmRobot(np.array(orbit.HOME_DEG) + 3), Clock()
    robot.move = lambda *a: FakeRobot.move(robot, *a)  # no new alarm
    made = Drive(robot, model, plan, DriveSettings(), clock, clock.sleep)
    with pytest.raises(DriveError) as caught:
        made.run(log=lambda t: 0)
    assert "did not start" in str(caught.value) and "alarm" not in str(caught.value)


def test_an_unreadable_alarm_keeps_the_original_error(model, plan):
    robot, clock = AlarmRobot(np.array(orbit.HOME_DEG) + 3), Clock()

    def broken():
        raise DriveError("no answer")

    robot.last_alarm = broken
    made = Drive(robot, model, plan, DriveSettings(), clock, clock.sleep)
    with pytest.raises(DriveError, match="did not start"):
        made.run(log=lambda t: 0)
    assert robot.stopped == 1


CATALOG = """format = 1
[products.box1]
name = "box"
family = "box"
[products.box1.dimensions_mm]
width = 88.0
depth = 24.0
height = 163.0
[products.can1]
name = "can"
family = "can"
[products.can1.dimensions_mm]
diameter = 53.0
height = 134.0
[products.cup1]
name = "cup"
family = "cup"
[products.cup1.dimensions_mm]
top_diameter = 80.0
bottom_diameter = 60.0
height = 100.0
[products.bag1]
name = "bag"
family = "bag"
[products.bag1.dimensions_mm]
width = 120.0
depth = 50.0
height = 180.0
[products.bag1.slack_mm]
width = 15.0
depth = 10.0
height = 20.0
"""


@pytest.fixture
def plan_args(tmp_path, monkeypatch):
    """Plan with the given options; returns the settings the planner received."""
    (tmp_path / "products.toml").write_text(CATALOG)
    seen = {}

    def planner(model, settings, log):
        seen["settings"] = settings
        raise KeyboardInterrupt  # stop before the slow planning

    monkeypatch.setattr(orbit, "ArmModel", lambda path: None)
    monkeypatch.setattr(orbit, "make_plan", planner)

    def call(*extra):
        argv = ["plan", "--urdf", "u", "--output", str(tmp_path / "p.json")]
        argv += ["--catalog", str(tmp_path / "products.toml"), *extra]
        code = orbit_cli.main(argv)
        return code, seen.pop("settings", None)

    return call


@pytest.mark.parametrize(
    "extra, diameter, height",
    [
        (["--width-mm", "88", "--depth-mm", "24", "--height-mm", "163"], 91.21, 163),
        (["--diameter-mm", "53", "--height-mm", "134"], 53, 134),
        (["--product", "box1"], 91.21, 163),
        (["--product", "can1"], 53, 134),
        (["--product", "cup1"], 80, 100),
        (["--product", "bag1"], 147.73, 200),  # the largest the bag may be
    ],
)
def test_plan_size_from_box_sides_or_catalog(
    plan_args, capsys, extra, diameter, height
):
    code, settings = plan_args(*extra)
    assert code == 130
    assert settings.product_diameter_m * 1e3 == pytest.approx(diameter, abs=0.01)
    assert settings.product_height_m * 1e3 == pytest.approx(height)
    assert f"diameter {diameter:.1f} mm" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra, message",
    [
        ([], "Give --product"),
        (["--height-mm", "100"], "Give --product"),
        (["--diameter-mm", "50", "--width-mm", "50", "--depth-mm", "9"], "Give"),
        (["--width-mm", "88", "--height-mm", "163"], "go together"),
        (["--depth-mm", "24", "--height-mm", "163"], "go together"),
        (["--diameter-mm", "53"], "--height-mm is needed"),
        (["--width-mm", "88", "--depth-mm", "0", "--height-mm", "1"], "positive"),
        (["--diameter-mm", "nan", "--height-mm", "1"], "positive"),
        (["--product", "box1", "--height-mm", "150"], "omit the mm options"),
        (["--product", "box1", "--width-mm", "80"], "omit the mm options"),
        (["--product", "nothing"], "Unknown product"),
    ],
)
def test_plan_size_is_unambiguous(plan_args, capsys, extra, message):
    code, settings = plan_args(*extra)
    assert code == 1 and settings is None
    assert message in capsys.readouterr().err


# --- first capture older than the first TF -------------------------------------

from types import SimpleNamespace  # noqa: E402

from product_scan import orbit_capture  # noqa: E402
from product_scan.orbit_capture import CloudBeforeTf, RosCamera  # noqa: E402


def camera_with(outcomes):
    """A RosCamera whose captures give these results in turn; records 'after'."""
    camera, asked = RosCamera.__new__(RosCamera), []

    def once(after):
        asked.append(after)
        result = outcomes.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    camera._sample_once = once
    return camera, asked


def test_capture_older_than_the_first_tf_is_skipped_for_a_newer_one():
    camera, asked = camera_with([CloudBeforeTf("too early", 150), "sample"])
    assert camera.sample_after(100) == "sample"
    assert asked == [100, 150]  # the next capture must be newer than the skipped one


def test_skipping_stops_after_a_few_captures():
    early = [CloudBeforeTf("too early", 100 + i) for i in range(5)]
    camera, asked = camera_with(early)
    with pytest.raises(ValueError, match="older than the TF"):
        camera.sample_after(100)
    assert len(asked) == orbit_capture.TF_START_RETRIES


def test_other_capture_errors_are_not_retried():
    camera, asked = camera_with([ValueError("No fresh cloud"), "sample"])
    with pytest.raises(ValueError, match="No fresh cloud"):
        camera.sample_after(100)
    assert asked == [100]


@pytest.fixture
def fake_tf(monkeypatch):
    class TransformException(Exception):
        pass

    class ExtrapolationException(TransformException):
        pass

    monkeypatch.setitem(
        sys.modules,
        "tf2_ros",
        SimpleNamespace(
            TransformException=TransformException,
            ExtrapolationException=ExtrapolationException,
        ),
    )
    monkeypatch.setitem(
        sys.modules, "rclpy.duration", SimpleNamespace(Duration=lambda **kw: None)
    )

    def camera(error):
        def lookup(*args, **kwargs):
            raise error

        cam = RosCamera.__new__(RosCamera)
        cam.settings = SimpleNamespace(base_frame="base_link")
        cam.buffer = SimpleNamespace(lookup_transform=lookup)
        return cam

    return SimpleNamespace(
        camera=camera,
        Extrapolation=ExtrapolationException,
        Transform=TransformException,
    )


STAMP = SimpleNamespace(nanoseconds=1234)


def test_tf_into_the_past_means_the_capture_came_too_early(fake_tf):
    error = fake_tf.Extrapolation("Lookup would require extrapolation into the past.")
    with pytest.raises(CloudBeforeTf) as caught:
        fake_tf.camera(error)._lookup("camera_depth_optical_frame", STAMP)
    assert caught.value.stamp_ns == 1234


@pytest.mark.parametrize(
    "message, kind",
    [
        ("Lookup would require extrapolation into the future.", "Extrapolation"),
        ('"camera_link" passed to lookupTransform does not exist', "Transform"),
    ],
)
def test_other_tf_errors_stay_errors(fake_tf, message, kind):
    error = getattr(fake_tf, kind)(message)
    with pytest.raises(ValueError, match="No TF for") as caught:
        fake_tf.camera(error)._lookup("camera_depth_optical_frame", STAMP)
    assert not isinstance(caught.value, CloudBeforeTf)
