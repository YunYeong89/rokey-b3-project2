"""One automatic scan job for a supervisor: HOME_J -> orbit with captures -> HOME_J.

A supervisor keeps the robot at HOME_J between jobs and sends one job at a time.
`ScanJob.run` keeps that contract: it starts only at HOME_J and, when it can,
ends there. Every move is checked against the plan's product and table first.

After a failure the robot stays where it stopped (`at_home` False): nobody
should move it again before a person has looked.

Importing this module needs no ROS.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import time
import tomllib

import numpy as np

from . import orbit
from .orbit_drive import Drive, DriveError, DriveSettings

# HOME_J of the pick-and-place supervisor (rokey-b3-project2, branch package).
SUPERVISOR_HOME_DEG = (0.0, 0.0, 90.0, 0.0, 90.0, 90.0)
AT_HOME_DEG = 1.0
SIDES = ("up", "down")


@dataclass(frozen=True)
class ProductPlan:
    plan: Path
    # Real mode: the operator approves this exact plan file (its id) in the config.
    approved_id: str = ""


@dataclass(frozen=True)
class JobSettings:
    urdf: Path
    scan_config: Path
    catalog: Path
    output: Path
    plans: dict
    mode: str = "virtual"
    velocity: float = 10.0
    acceleration: float = 10.0
    namespace: str = "dsr01"
    home_deg: tuple = SUPERVISOR_HOME_DEG
    robot_filter: bool = False
    process: bool = True
    # The flipped scan is checked to really be flipped. Only switch this off for
    # a place where that check is known to fail (see results/coke_bc_20261203).
    assume_flipped: bool = False

    def __post_init__(self):
        DriveSettings(self.mode, self.velocity, self.acceleration)  # checks limits
        if len(self.home_deg) != 6:
            raise ValueError("home_deg needs six joints")
        if self.mode == "real":
            for product, entry in self.plans.items():
                if not entry.approved_id:
                    raise ValueError(
                        f"Real mode: approve the plan of {product} with approved_id"
                    )


def load_job_settings(path):
    """TOML; relative paths are relative to the file."""
    path = Path(path)
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    root = path.parent

    def place(value):
        value = Path(value).expanduser()
        return value if value.is_absolute() else (root / value)

    plans = {}
    for product, entry in data.pop("products", {}).items():
        plans[product] = ProductPlan(
            place(entry["plan"]), str(entry.get("approved_id", ""))
        )
    for key in ("urdf", "scan_config", "catalog", "output"):
        if key not in data:
            raise ValueError(f"{path}: {key} is missing")
        data[key] = place(data[key])
    if "home_deg" in data:
        data["home_deg"] = tuple(float(v) for v in data["home_deg"])
    unknown = set(data) - set(JobSettings.__dataclass_fields__) - {"plans"}
    if unknown:
        raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
    return JobSettings(plans=plans, **data)


class JobRefused(ValueError):
    """Nothing was moved."""


def view_name(view):
    return f"{view['elevation']:g}/{view['azimuth']:g}"


def stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def run_folder(output, product, side):
    """up: a new run folder. down: the latest run of this product with only an up scan."""
    base = Path(output) / product
    if side == "up":
        folder = base / f"run-{stamp()}"
        if folder.exists():
            raise JobRefused(f"{folder} already exists; wait a second")
        return folder
    runs = sorted(p for p in base.glob("run-*") if (p / "up").is_dir())
    if not runs or (runs[-1] / "down").exists():
        raise JobRefused(f"Scan {product} upright first (side up), then flipped")
    return runs[-1]


class ScanJob:
    """`robot` is a DoosanRobot-like object; `open_camera(scan)` returns a camera
    with sample_after/now/close (orbit_capture.RosCamera), or None when not capturing.
    """

    def __init__(
        self,
        settings,
        robot,
        model,
        open_camera=None,
        log=print,
        clock=time.monotonic,
        sleep=time.sleep,
    ):
        self.settings, self.robot, self.model = settings, robot, model
        self.open_camera, self.log = open_camera, log
        self.clock, self.sleep = clock, sleep

    def plan_for(self, product):
        if product not in self.settings.plans:
            raise JobRefused(
                f"No plan for product {product!r} in the scan node settings"
            )
        entry = self.settings.plans[product]
        plan = orbit.load_plan(entry.plan)
        if self.settings.mode == "real" and plan.id != entry.approved_id:
            raise JobRefused(
                f"Plan {entry.plan.name} is {plan.id}, approved is {entry.approved_id}: "
                "check and approve the plan again"
            )
        orbit.verify(plan, self.model)
        return plan

    def at_home(self):
        joints = np.asarray(self.robot.joints(), float)
        return np.abs(joints - self.settings.home_deg).max() <= AT_HOME_DEG

    def checked_move(self, drive, plan, target):
        """A move outside the plan, checked against the plan's obstacles first."""
        drive.check_controller()
        now = np.asarray(self.robot.joints(), float)
        problem = self.model.check_path(
            np.radians(now),
            np.radians(target),
            plan.settings.obstacles,
            orbit.MIN_GAP_M,
            orbit.TRACKING_DEG,
        )
        if problem:
            raise DriveError(
                f"The way to {np.round(target, 1).tolist()} is not free ({problem})"
            )
        drive.move(target)

    def run(self, product, side, feedback=lambda **_: None, cancelled=lambda: False):
        """Returns a result dict. Raises JobRefused when nothing was moved."""
        if side not in SIDES:
            raise JobRefused(f"side must be up or down, not {side!r}")
        plan = self.plan_for(product)
        capture = self.settings.mode == "real" and self.open_camera is not None
        folder = run_folder(self.settings.output, product, side) if capture else None
        drive = Drive(
            self.robot,
            self.model,
            plan,
            DriveSettings(
                self.settings.mode, self.settings.velocity, self.settings.acceleration
            ),
            self.clock,
            self.sleep,
        )
        try:
            drive.check_controller()
        except DriveError as exc:
            raise JobRefused(str(exc)) from exc
        if not self.at_home():
            raise JobRefused("The robot is not at HOME_J")
        result = dict(
            success=False,
            at_home=True,
            session="",
            captured=0,
            planned=len(plan.reached),
            missed=[],
            message="",
        )
        camera = saver = None
        session = None if folder is None else folder / side
        try:
            if capture:
                saver, camera = self.open_capture(product, session)
            result["at_home"] = False
            feedback(state="to_start", done=0, total=len(plan.reached))
            drive.check_start()  # HOME_J -> plan home is checked here
            done = [0]

            def confirm(text):
                if cancelled():
                    return False
                feedback(state="scanning", done=done[0], total=len(plan.reached))
                return True

            def save(view):
                ok = saver(view) if saver is not None else True
                done[0] += 1
                feedback(state="scanning", done=done[0], total=len(plan.reached))
                return ok

            missed = drive.run(save, confirm, self.log)
            result["missed"] = [view_name(plan.views[i]) for i in missed]
            result["captured"] = len(plan.reached) - len(missed) if capture else 0
            stopped = cancelled()
            feedback(state="to_home", done=done[0], total=len(plan.reached))
            # A cancelled run stands at some view: back over the plan home.
            self.checked_move(drive, plan, plan.moves[-1]["joints_deg"])
            self.checked_move(drive, plan, self.settings.home_deg)
            result["at_home"] = True
            if stopped:
                result["message"] = "Cancelled; back at HOME_J"
            else:
                result["success"] = not missed
                result["message"] = (
                    f"{result['captured']}/{len(plan.reached)} views"
                    if capture
                    else f"Moved through {len(plan.reached)} views without capturing ({self.settings.mode})"
                )
        except (DriveError, ValueError, OSError) as exc:
            result["message"] = str(exc)
            # Refused before moving, or stopped near HOME_J: still the supervisor's pose.
            if not drive.failed:
                try:
                    result["at_home"] = self.at_home()
                except Exception:
                    result["at_home"] = False
        finally:
            if camera is not None:
                camera.close()
        if session is not None and session.exists():
            result["session"] = str(session)
        return result

    def open_capture(self, product, session):
        from .catalog import apply_product, select_product
        from .orbit_capture import ViewSaver
        from .session import open_session
        from .settings import load_settings

        chosen = select_product(product, self.settings.catalog)
        scan, _ = load_settings(self.settings.scan_config, chosen)
        scan = apply_product(scan, chosen)
        robot_model = None
        if self.settings.robot_filter:
            from .robot_filter import RobotModel

            robot_model = RobotModel(self.settings.urdf, 0.005)
        camera = self.open_camera(scan)
        try:
            camera.sample_after(camera.now())  # fail before the first move
            folder = open_session(session, scan, chosen)
        except BaseException:
            camera.close()
            raise
        return ViewSaver(camera, folder, scan, robot_model, log=self.log), camera
