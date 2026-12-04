import json
from pathlib import Path

import numpy as np
import pytest

from product_scan import orbit, scan_process
from product_scan.scan_job import (
    JobRefused,
    JobSettings,
    ProductPlan,
    ScanJob,
    load_job_settings,
    run_folder,
)

# Fixtures and fakes of the orbit tests: a toy arm, its plan, a simulated controller.
from test_orbit import Clock, FakeRobot, model, plan, urdf  # noqa: F401

# A supervisor home the toy arm can reach freely from the plan home (only J6 differs).
HOME = (0.0, -20.0, 90.0, 0.0, 110.0, 30.0)


@pytest.fixture
def plan_file(plan, tmp_path):
    path = tmp_path / "plan.json"
    plan.save(path)
    return path


def settings(tmp_path, plan_file, urdf, **values):
    values.setdefault(
        "plans", {"can": ProductPlan(plan_file, values.pop("approved_id", ""))}
    )
    return JobSettings(
        urdf=urdf,
        scan_config=tmp_path / "scan.toml",
        catalog=tmp_path / "products.toml",
        output=tmp_path / "out",
        home_deg=HOME,
        **values,
    )


def job(made, model, start=HOME, **faults):
    robot, clock = FakeRobot(start, **faults), Clock()
    return (
        ScanJob(
            made, robot, model, log=lambda text: None, clock=clock, sleep=clock.sleep
        ),
        robot,
    )


def targets(robot):
    return [np.round(target, 3).tolist() for target, _, _ in robot.sent]


def test_virtual_job_goes_round_and_back_to_the_supervisor_home(
    tmp_path, plan_file, plan, urdf, model
):
    scan, robot = job(settings(tmp_path, plan_file, urdf), model)
    states = []
    result = scan.run("can", "up", lambda **f: states.append(f["state"]))
    assert result["success"] and result["at_home"]
    assert result["session"] == "" and result["captured"] == 0
    assert result["planned"] == len(plan.reached)
    sent = targets(robot)
    planned = [m["joints_deg"] for m in plan.moves]
    assert sent[: len(planned)] == np.round(planned, 3).tolist()
    assert sent[-1] == list(HOME)
    assert states[0] == "to_start" and states[-1] == "to_home"
    assert not (tmp_path / "out").exists()  # nothing captured, no folders


def test_job_starts_only_at_the_supervisor_home(tmp_path, plan_file, urdf, model):
    scan, robot = job(settings(tmp_path, plan_file, urdf), model, start=orbit.HOME_DEG)
    with pytest.raises(JobRefused, match="HOME_J"):
        scan.run("can", "up")
    assert robot.sent == []


@pytest.mark.parametrize(
    "product, side, message",
    [
        ("cup", "up", "No plan"),
        ("can", "sideways", "side"),
    ],
)
def test_bad_goals_move_nothing(
    tmp_path, plan_file, urdf, model, product, side, message
):
    scan, robot = job(settings(tmp_path, plan_file, urdf), model)
    with pytest.raises(JobRefused, match=message):
        scan.run(product, side)
    assert robot.sent == []


def test_real_mode_needs_the_approved_plan(tmp_path, plan_file, plan, urdf, model):
    with pytest.raises(ValueError, match="approve"):
        settings(tmp_path, plan_file, urdf, mode="real")
    made = settings(tmp_path, plan_file, urdf, mode="real", approved_id="00000000")
    scan, robot = job(made, model, system=0)
    with pytest.raises(JobRefused, match="approve the plan again"):
        scan.run("can", "up")
    assert robot.sent == []
    made = settings(tmp_path, plan_file, urdf, mode="real", approved_id=plan.id)
    scan, robot = job(made, model, system=0)
    assert scan.run("can", "up")["success"]


def test_real_mode_refuses_a_virtual_controller(tmp_path, plan_file, plan, urdf, model):
    made = settings(tmp_path, plan_file, urdf, mode="real", approved_id=plan.id)
    scan, robot = job(made, model)  # FakeRobot reports a virtual system
    with pytest.raises(JobRefused, match="not a real robot"):
        scan.run("can", "up")
    assert robot.sent == []


class Saver:
    def __init__(self, fail=()):
        self.views, self.fail = [], set(fail)

    def __call__(self, view):
        self.views.append(view)
        return len(self.views) not in self.fail


class Camera:
    closed = False

    def close(self):
        self.closed = True


def capturing(tmp_path, plan_file, plan, urdf, model, monkeypatch, saver):
    made = settings(tmp_path, plan_file, urdf, mode="real", approved_id=plan.id)
    camera = Camera()
    scan, robot = job(made, model, system=0)
    scan.open_camera = lambda scan_settings: camera

    def open_capture(product, session):
        session.mkdir(parents=True)
        return saver, camera

    monkeypatch.setattr(scan, "open_capture", open_capture)
    return scan, robot, camera


def test_captures_are_counted_and_missed_views_reported(
    tmp_path, plan_file, plan, urdf, model, monkeypatch
):
    saver = Saver(fail=[2])
    scan, robot, camera = capturing(
        tmp_path, plan_file, plan, urdf, model, monkeypatch, saver
    )
    result = scan.run("can", "up")
    assert len(saver.views) == len(plan.reached)
    assert result["captured"] == len(plan.reached) - 1
    assert result["missed"] == [
        f"{v['elevation']:g}/{v['azimuth']:g}" for v in saver.views[1:2]
    ]
    assert not result["success"] and result["at_home"]
    assert Path(result["session"]).name == "up" and camera.closed
    assert targets(robot)[-1] == list(HOME)


def test_cancel_returns_over_the_plan_home(tmp_path, plan_file, plan, urdf, model):
    scan, robot = job(settings(tmp_path, plan_file, urdf), model)
    asked = []

    def cancelled():
        asked.append(1)
        return len(asked) > 3

    result = scan.run("can", "up", cancelled=cancelled)
    assert not result["success"] and result["at_home"]
    assert "Cancelled" in result["message"]
    sent = targets(robot)
    assert sent[-1] == list(HOME)
    assert sent[-2] == np.round(plan.moves[-1]["joints_deg"], 3).tolist()
    assert len(sent) < len(plan.moves) + 1


def test_a_surprise_stops_the_robot_where_it_is(tmp_path, plan_file, urdf, model):
    scan, robot = job(settings(tmp_path, plan_file, urdf), model, state=5)
    result = scan.run("can", "up")
    assert not result["success"] and not result["at_home"]
    assert "state changed" in result["message"]
    assert robot.stopped == 1 and len(robot.sent) == 1  # never moved again


def test_no_free_way_home_leaves_the_robot_and_says_so(
    tmp_path, plan_file, urdf, model, monkeypatch
):
    scan, robot = job(settings(tmp_path, plan_file, urdf), model)
    real = model.check_path
    home = np.radians(HOME)

    def blocked(a, b, *rest):
        return "blocked" if np.allclose(b, home) else real(a, b, *rest)

    monkeypatch.setattr(model, "check_path", blocked)
    result = scan.run("can", "up")
    assert not result["at_home"] and "not free" in result["message"]
    assert targets(robot)[-1] != list(HOME)


def test_down_pairs_with_the_latest_up_scan(tmp_path):
    with pytest.raises(JobRefused, match="upright first"):
        run_folder(tmp_path, "can", "down")
    first = run_folder(tmp_path, "can", "up")
    (first / "up").mkdir(parents=True)
    assert run_folder(tmp_path, "can", "down") == first
    (first / "down").mkdir()
    with pytest.raises(JobRefused, match="upright first"):
        run_folder(tmp_path, "can", "down")


def test_settings_file(tmp_path):
    path = tmp_path / "node.toml"
    path.write_text(
        'urdf = "robot.urdf"\nscan_config = "scan.toml"\ncatalog = "products.toml"\n'
        'output = "data/scans"\nvelocity = 8.0\n'
        '[products.can]\nplan = "plans/can.json"\napproved_id = "abc"\n'
    )
    made = load_job_settings(path)
    assert made.urdf == tmp_path / "robot.urdf" and made.velocity == 8.0
    assert made.plans["can"] == ProductPlan(tmp_path / "plans/can.json", "abc")
    assert made.home_deg == (0.0, 0.0, 90.0, 0.0, 90.0, 90.0)
    path.write_text(path.read_text().replace("velocity", "speed"))
    with pytest.raises(ValueError, match="unknown settings"):
        load_job_settings(path)
    path.write_text(
        'urdf = "robot.urdf"\nmode = "real"\nscan_config = "s"\ncatalog = "c"\n'
        'output = "o"\n[products.can]\nplan = "p.json"\n'
    )
    with pytest.raises(ValueError, match="approve"):
        load_job_settings(path)


def test_real_velocity_is_limited(tmp_path, plan_file, plan, urdf):
    with pytest.raises(ValueError, match="velocity"):
        settings(
            tmp_path, plan_file, urdf, mode="real", approved_id=plan.id, velocity=20.0
        )


# --- processing -----------------------------------------------------------------

CATALOG = """
[products.can]
name = "can"
family = "can"
[products.can.dimensions_mm]
diameter = 53.0
height = 134.0

[products.box]
name = "box"
family = "box"
[products.box.dimensions_mm]
width = 88.0
depth = 24.0
height = 150.0
"""


@pytest.fixture
def fake_steps(tmp_path, monkeypatch):
    """Records the command lines; writes the files each step would write."""
    calls = {}

    def merge(argv):
        calls["merge"] = argv
        out = Path(argv[argv.index("--output") + 1])
        out.mkdir()
        (out / "mesh.ply").write_text("ply")
        rotation = np.eye(4)
        rotation[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
        (out / "summary.json").write_text(
            json.dumps(
                dict(
                    problems=calls.get("problems", []),
                    base_from_model=rotation.tolist(),
                )
            )
        )
        return calls.get("merge_code", 0)

    def mass(argv):
        calls["mass"] = argv
        return 0

    def grip(argv):
        calls.setdefault("grip", []).append(argv)
        Path(argv[argv.index("--output") + 1]).write_text(
            json.dumps(dict(grasp="front_horizontal"))
        )
        return 0

    def build(folders):
        calls["build"] = folders
        if calls.get("no_correction"):
            raise ValueError("too few views")
        return dict(shift_mm=[0, 0, 0], rotation_deg=[0, 0, 0])

    import product_scan.cli
    import product_scan.grip_point
    import product_scan.mass_center
    import product_scan.view_registration

    monkeypatch.setattr(product_scan.cli, "main", merge)
    monkeypatch.setattr(product_scan.mass_center, "main", mass)
    monkeypatch.setattr(product_scan.grip_point, "main", grip)
    monkeypatch.setattr(product_scan.view_registration, "build", build)
    catalog = tmp_path / "products.toml"
    catalog.write_text(CATALOG)
    made = JobSettings(
        urdf=tmp_path / "r.urdf",
        scan_config=tmp_path / "scan.toml",
        catalog=catalog,
        output=tmp_path / "out",
        plans={},
    )
    run = tmp_path / "run-1"
    for side in ("up", "down"):
        (run / side).mkdir(parents=True)
    return calls, made, run


def option(argv, name):
    return argv[argv.index(name) + 1]


def test_round_product_is_merged_as_a_solid_of_revolution(fake_steps):
    calls, made, run = fake_steps
    summary = scan_process.process_run(run, "can", made, log=lambda t: None)
    assert summary["status"] == "ok"
    argv = calls["merge"]
    assert option(argv, "--method") == "round" and "--allow-mismatch" in argv
    assert "--assume-flipped" not in argv and "--product" not in argv
    correction = run / "processed" / "camera_correction.json"
    assert option(argv, "--camera-correction-up") == str(correction)
    assert calls["build"] == [run / "up", run / "down"]
    assert [a for a in calls["grip"][0] if a.endswith("-only")] == ["--front-only"]
    assert [a for a in calls["grip"][1] if a.endswith("-only")] == ["--top-only"]
    assert (
        json.loads((run / "processed" / "summary.json").read_text())["status"] == "ok"
    )


def test_box_uses_the_catalog_model_and_its_axes(fake_steps):
    calls, made, run = fake_steps
    scan_process.process_run(run, "box", made, log=lambda t: None)
    argv = calls["merge"]
    assert option(argv, "--product") == "box" and "--method" not in argv
    grip = calls["grip"][0]
    up = grip[grip.index("--up") + 1 : grip.index("--up") + 4]
    front = grip[grip.index("--front") + 1 : grip.index("--front") + 4]
    assert [float(v) for v in up] == [0, 0, 1]
    assert [float(v) for v in front] == [1, 0, 0]  # model y in BASE


def test_problems_and_missing_correction_ask_for_review(fake_steps):
    calls, made, run = fake_steps
    calls.update(no_correction=True, problems=["height differs by 4.1 mm"])
    summary = scan_process.process_run(run, "can", made, log=lambda t: None)
    assert summary["status"] == "review"
    assert "--camera-correction-up" not in calls["merge"]
    assert any("no camera correction" in p for p in summary["problems"])
    assert "merge: height differs by 4.1 mm" in summary["problems"]


def test_failed_merge_stops_and_is_recorded(fake_steps):
    calls, made, run = fake_steps
    calls["merge_code"] = 1
    summary = scan_process.process_run(run, "can", made, log=lambda t: None)
    assert summary["status"] == "failed" and "mass" not in calls
    saved = json.loads((run / "processed" / "summary.json").read_text())
    assert saved["status"] == "failed" and "Merge failed" in saved["error"]


def test_failure_right_after_home_is_not_reported_as_at_home(
    tmp_path, plan_file, urdf, model
):
    # The arm has hardly moved, but the controller had a problem: a person must look.
    made = settings(tmp_path, plan_file, urdf)
    scan, robot = job(made, model, raise_on=1, error=ValueError("no answer"))
    result = scan.run("can", "up")
    assert np.abs(robot.q - HOME).max() < 1.0
    assert not result["at_home"] and "no answer" in result["message"]
