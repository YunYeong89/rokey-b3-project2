"""Robot jobs for a supervisor, each from HOME_J back to HOME_J.

- `ScanJob.observe`: to the observation pose (camera above the scan zone), one
  picture, find the single object in the zone, back to HOME_J. The object is saved
  as an observation (id) for the scan.
- `ScanJob.run(product, side)`: orbit around the product with captures, using the
  product's pre-made, pre-approved plan (product at the plan's place, X 400 Y 0).
- `ScanJob.run(product, side, observation=id)`: plan around the measured object
  first (the flipped `down` scan reuses the upright plan when the object stands
  within 10 mm of it), then the same orbit.

A supervisor keeps the robot at HOME_J between jobs and sends one job at a time.
Every job starts only at HOME_J and, when it can, ends there. Every move is checked
against an obstacle first: the plan's product, the measured object, or (while
nothing is known) a tallest object anywhere in the zone.

After a failure the robot stays where it stopped (`at_home` False): nobody
should move it again before a person has looked.

Importing this module needs no ROS.
"""

from dataclasses import asdict, dataclass, replace
from datetime import datetime
import json
from pathlib import Path
import re
import secrets
import time
import tomllib

import numpy as np

from . import orbit
from .orbit_drive import Drive, DriveError, DriveSettings

# HOME_J of the pick-and-place supervisor (rokey-b3-project2, branch package).
SUPERVISOR_HOME_DEG = (0.0, 0.0, 90.0, 0.0, 90.0, 90.0)
AT_HOME_DEG = 1.0
SIDES = ("up", "down")

# Observation pose of the voice scan: camera 600 mm above the zone centre.
OBSERVE_DEG = (-2.2, 7.8, 48.8, 0.0, 123.5, 87.8)
ZONE_MIN_M = (0.275, -0.225)
ZONE_MAX_M = (0.575, 0.225)
MAX_HEIGHT_M = 0.20
# Planning cylinder around a measured object (voice scan): room for the error of
# the camera estimate and for the object landing a little off after the flip, so
# one plan serves both scans.
ESTIMATE_MARGIN_M = 0.020
REUSE_SHIFT_M = 0.010
HEIGHT_MARGIN_M = 0.015
FLIP_HEIGHT_WARN_M = 0.015
MIN_VIEWS = 5
OBSERVATION_ID = re.compile(r"obs-\d{8}-\d{6}-[0-9a-f]{4}")
PLAN_ID = re.compile(r"[0-9a-f]{8}")
# Real mode: a person approves a measured plan (by voice) within this time after it
# was made; later, plan again (the object may have been moved meanwhile).
APPROVE_WITHIN_S = 300.0
# HOME_J lifted straight up (the pick-and-place HOME_LIFT is 150 mm as well).
LIFT_M = 0.15
LIFT_STEP_M = 0.05
LIFT_DRIFT_M = 0.005
NOTHING_M = 1e-3


def table_only(support_z_m=0.0):
    """The table, with a 1 mm stub as the product (Obstacles needs one)."""
    from .orbit_robot import Obstacles

    return Obstacles((0.4, 0.0), NOTHING_M, NOTHING_M, float(support_z_m))


@dataclass(frozen=True)
class ProductPlan:
    plan: Path
    # Real mode: the operator approves this exact plan file (its id) in the config.
    approved_id: str = ""


@dataclass(frozen=True)
class ObserveSettings:
    """Where the object is put down and from where it is seen ([observe] table)."""

    joints_deg: tuple = OBSERVE_DEG
    zone_min_m: tuple = ZONE_MIN_M
    zone_max_m: tuple = ZONE_MAX_M
    max_height_m: float = MAX_HEIGHT_M
    # A scan is refused for an older observation: the object may have been moved.
    max_age_s: float = 900.0
    # Virtual mode only: a saved view-*.npz is "seen" instead of the camera
    # (the virtual arm does not move the camera).
    replay_view: Path | None = None

    def __post_init__(self):
        q = np.asarray(self.joints_deg, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("observe joints_deg: give six joint angles in degrees")
        limits = np.asarray(orbit.OrbitSettings().joint_limit_deg)
        if (np.abs(q) > limits).any():
            raise ValueError(
                f"observe joints_deg {q.tolist()} is outside the joint limits {limits.tolist()}"
            )
        if q[4] * orbit.HOME_DEG[4] <= 0:
            raise ValueError("observe joints_deg would flip the wrist (J5 sign)")
        lo = np.asarray(self.zone_min_m, float)
        hi = np.asarray(self.zone_max_m, float)
        if lo.shape != (2,) or hi.shape != (2,) or not np.isfinite([*lo, *hi]).all():
            raise ValueError("observe zone_min_m/zone_max_m: give X, Y in metres")
        if (hi <= lo).any():
            raise ValueError("observe zone: min must be below max")
        if not 0.02 <= self.max_height_m <= 0.40:
            raise ValueError("observe max_height_m must be between 0.02 and 0.40 m")
        if not 0 < self.max_age_s <= 3600:
            raise ValueError("observe max_age_s must be between 0 and 3600 s")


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
    # Pause at every view (and at the observation pose) before the picture.
    settle_s: float = 1.0
    # Wait after announcing the orbit (feedback to_start) before the first move,
    # so that a voice front-end can say so before the arm moves.
    announce_s: float = 3.0
    observe: ObserveSettings | None = None

    def __post_init__(self):
        DriveSettings(self.mode, self.velocity, self.acceleration, settle_s=self.settle_s)
        if len(self.home_deg) != 6:
            raise ValueError("home_deg needs six joints")
        if not 0 <= self.announce_s <= 30:
            raise ValueError("announce_s must be between 0 and 30 s")
        if self.mode == "real":
            for product, entry in self.plans.items():
                if not entry.approved_id:
                    raise ValueError(
                        f"Real mode: approve the plan of {product} with approved_id"
                    )
            if self.observe is not None and self.observe.replay_view is not None:
                raise ValueError("observe replay_view is only for virtual mode")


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
    if "observe" in data:
        table = dict(data["observe"])
        unknown = set(table) - set(ObserveSettings.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown [observe] settings {sorted(unknown)}")
        for key in ("joints_deg", "zone_min_m", "zone_max_m"):
            if key in table:
                table[key] = tuple(float(v) for v in table[key])
        if table.get("replay_view"):
            table["replay_view"] = place(table["replay_view"])
        data["observe"] = ObserveSettings(**table)
    unknown = set(data) - set(JobSettings.__dataclass_fields__) - {"plans"}
    if unknown:
        raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
    return JobSettings(plans=plans, **data)


class JobRefused(ValueError):
    """Nothing was moved."""


class NeedsApproval(Exception):
    """Real mode: a plan around a measured object is ready; nothing was moved."""

    def __init__(self, plan):
        super().__init__(f"Plan {plan.id} ready ({len(plan.reached)} views): approve it to scan")
        self.plan = plan


def view_name(view):
    return f"{view['elevation']:g}/{view['azimuth']:g}"


def stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def run_folder(output, product, side):
    """Fixed plans. up: a new run folder. down: the latest run of this product with
    only an up scan."""
    base = Path(output) / product
    if side == "up":
        folder = base / f"run-{stamp()}"
        if folder.exists():
            raise JobRefused(f"{folder} already exists; wait a second")
        return folder
    runs = sorted(p for p in base.glob("run-*") if (p / "up").is_dir())
    if runs and (runs[-1] / "measured_up.json").exists():
        raise JobRefused(
            f"The latest upright scan of {product} was measured: send down with an observation"
        )
    if not runs or (runs[-1] / "down").exists():
        raise JobRefused(f"Scan {product} upright first (side up), then flipped")
    return runs[-1]


def measured_run_folder(output, product, side):
    """Plans around a measured object. The run keeps its plans and records even when
    nothing is captured (virtual), so that `down` can reuse the upright plan."""
    base = Path(output) / product
    if side == "up":
        folder = base / f"run-{stamp()}"
        if folder.exists():
            raise JobRefused(f"{folder} already exists; wait a second")
        return folder
    runs = sorted(p for p in base.glob("run-*") if (p / "measured_up.json").is_file())
    if not runs or (runs[-1] / "measured_down.json").exists():
        raise JobRefused(
            f"Scan {product} upright first (observe, side up), then flipped"
        )
    return runs[-1]


# --------------------------------------------------------------- obstacles
def zone_obstacle(observe, height_m, support_z_m=0.0):
    """An object of the given height anywhere in the zone: the circle around the zone."""
    from .orbit_robot import Obstacles

    lo, hi = np.asarray(observe.zone_min_m, float), np.asarray(observe.zone_max_m, float)
    return Obstacles(
        tuple(((lo + hi) / 2).tolist()),
        float(np.hypot(*(hi - lo))),
        float(height_m),
        float(support_z_m),
    )


def object_obstacle(found, support_z_m=0.0):
    """The measured object with the same margins as its orbit plan."""
    from .orbit_robot import Obstacles

    return Obstacles(
        tuple(found.centre_xy),
        found.diameter_m + 2 * ESTIMATE_MARGIN_M,
        found.height_m + HEIGHT_MARGIN_M,
        float(support_z_m),
    )


def found_from(data):
    from .zone import Found

    values = dict(data)
    values["centre_xy"] = tuple(float(v) for v in values["centre_xy"])
    return Found(**values)


class ScanJob:
    """`robot` is a DoosanRobot-like object; `open_camera(scan)` returns a camera
    with sample_after/now/close (orbit_capture.RosCamera), or None when not capturing.
    `make_plan(model, settings, log)` plans around a measured object (orbit.make_plan).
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
        make_plan=None,
        wall=time.time,
    ):
        self.settings, self.robot, self.model = settings, robot, model
        self.open_camera, self.log = open_camera, log
        self.clock, self.sleep, self.wall = clock, sleep, wall
        self.make_plan = make_plan or orbit.make_plan

    # ------------------------------------------------------------ shared
    def drive_for(self, plan):
        return Drive(
            self.robot,
            self.model,
            plan,
            DriveSettings(
                self.settings.mode,
                self.settings.velocity,
                self.settings.acceleration,
                settle_s=self.settings.settle_s,
            ),
            self.clock,
            self.sleep,
        )

    def check_ready(self, drive):
        """Refuse (nothing moved) unless the controller is fine and the arm at HOME_J."""
        try:
            drive.check_controller()
        except DriveError as exc:
            raise JobRefused(str(exc)) from exc
        if not self.at_home():
            raise JobRefused("The robot is not at HOME_J")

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
        # A plain bool: the ROS result message refuses numpy.bool_.
        return bool(np.abs(joints - self.settings.home_deg).max() <= AT_HOME_DEG)

    def checked_move(self, drive, obstacles, target):
        """A move outside a plan, checked against `obstacles` first."""
        drive.check_controller()
        now = np.asarray(self.robot.joints(), float)
        problem = self.model.check_path(
            np.radians(now),
            np.radians(target),
            obstacles,
            orbit.MIN_GAP_M,
            orbit.TRACKING_DEG,
        )
        if problem:
            raise DriveError(
                f"The way to {np.round(target, 1).tolist()} is not free ({problem})"
            )
        drive.move(np.asarray(target, float))

    # ------------------------------------------------------------ HOME_J lift
    def free(self, start_deg, end_deg, obstacles):
        return self.model.check_path(
            np.radians(start_deg),
            np.radians(end_deg),
            obstacles,
            orbit.MIN_GAP_M,
            orbit.TRACKING_DEG,
        )

    def home_lift(self):
        """Joints (deg) that raise the tool straight up from HOME_J by LIFT_STEP_M
        steps to LIFT_M; the last is the raised HOME_J.

        At the supervisor HOME_J the gripper hangs about 17 cm above the zone
        centre, inside the margins of a tall object there. A person put the object
        down while the arm stood there, so a straight lift cannot reach it: this
        segment is checked against the table (and the arm itself) and for being
        straight, not against the object. Every move beyond it is checked as usual.
        """
        if getattr(self, "_lift", None) is not None:
            return self._lift
        home = np.radians(self.settings.home_deg)
        base = self.model.camera_pose(home)
        table = table_only(self.zone_support())
        path, q = [], home
        steps = int(round(LIFT_M / LIFT_STEP_M))
        for k in range(1, steps + 1):
            target = base.copy()
            target[2, 3] += k * LIFT_STEP_M
            seeds = q + np.random.default_rng(k).normal(0, 0.02, (8, 6))
            seeds[0] = q
            solved = self.model.solve(target, seeds)
            if not len(solved):
                raise DriveError(f"No joints lift HOME_J by {k * LIFT_STEP_M * 100:g} cm")
            nxt = solved[np.argmin(np.abs(solved - q).max(axis=1))]
            if np.degrees(np.abs(nxt - q)).max() > 20:
                raise DriveError("The HOME_J lift needs a large joint turn")
            for t in np.linspace(0, 1, 6):  # straight: the joint line keeps X, Y and tilt
                pose = self.model.camera_pose(q + t * (nxt - q))
                if (
                    np.linalg.norm(pose[:2, 3] - base[:2, 3]) > LIFT_DRIFT_M
                    or pose[:3, 2] @ base[:3, 2] < 0.9995
                ):
                    raise DriveError("The HOME_J lift is not straight up")
            problem = self.model.check_path(q, nxt, table, orbit.MIN_GAP_M, orbit.TRACKING_DEG)
            if problem:
                raise DriveError(f"The HOME_J lift is not free ({problem})")
            path.append(np.degrees(nxt))
            q = nxt
        self._lift = path
        return path

    def zone_support(self):
        try:
            from .settings import load_settings

            return float(load_settings(self.settings.scan_config)[0].support_z_m)
        except (OSError, ValueError, KeyError):
            return 0.0

    def route_out(self, obstacles, target):
        """Moves (deg) from HOME_J to `target`: direct when free, else over the lift.
        Raises DriveError before anything moves."""
        home = self.settings.home_deg
        direct = self.free(home, target, obstacles)
        if direct is None:
            return [np.asarray(target, float)]
        try:
            lift = self.home_lift()
        except DriveError as exc:
            raise DriveError(f"The way out of HOME_J is not free ({direct}); {exc}") from exc
        problem = self.free(lift[-1], target, obstacles)
        if problem:
            raise DriveError(
                f"The way to {np.round(target, 1).tolist()} is not free ({direct}; "
                f"over the HOME_J lift: {problem})"
            )
        self.log(f"leaving HOME_J straight up ({direct})")
        return [*lift, np.asarray(target, float)]

    def leave_home(self, drive, obstacles, target):
        drive.check_controller()
        for joints in self.route_out(obstacles, target):
            drive.move(joints)

    def come_home(self, drive, obstacles):
        """Present pose -> HOME_J: direct when free, else to the raised HOME_J
        (checked) and straight down."""
        now = np.asarray(self.robot.joints(), float)
        home = np.asarray(self.settings.home_deg, float)
        if self.free(now, home, obstacles) is None:
            return self.checked_move(drive, obstacles, home)
        direct = self.free(now, home, obstacles)
        try:
            lift = self.home_lift()
        except DriveError as exc:
            raise DriveError(f"The way to HOME_J is not free ({direct}); {exc}") from exc
        down = [*lift[-2::-1], home]
        table = table_only(self.zone_support())
        problems = [self.free(now, lift[-1], obstacles)] + [
            self.free(a, b, table) for a, b in zip([lift[-1], *down[:-1]], down)
        ]
        if any(problems):
            raise DriveError(
                f"The way to HOME_J is not free ({direct}; over the HOME_J lift: "
                f"{next(p for p in problems if p)})"
            )
        self.log(f"back to HOME_J over the lift ({direct})")
        for joints in [lift[-1], *down]:
            drive.check_controller()
            drive.move(joints)

    # ------------------------------------------------------------ observe
    def zone_scan(self):
        """Scan settings whose ROI X/Y is the zone where the object is put down."""
        from .settings import load_settings

        scan = load_settings(self.settings.scan_config)[0]
        observe = self.settings.observe
        return replace(
            scan,
            roi_min_m=[*map(float, observe.zone_min_m), scan.roi_min_m[2]],
            roi_max_m=[*map(float, observe.zone_max_m), scan.roi_max_m[2]],
        )

    def picture(self, scan):
        """(points in the base frame, the same points in the camera frame)."""
        from .session import transform_points

        replay = self.settings.observe.replay_view
        if self.settings.mode == "virtual":
            data = np.load(replay)
            points, matrix = data["points_camera_m"], data["base_from_camera"]
            self.log(f"observing the saved view {replay}")
        else:
            camera = self.open_camera(scan)
            try:
                points, matrix, _, _ = camera.sample_after(camera.now())
            finally:
                camera.close()
        points = np.asarray(points, float).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1) & (np.linalg.norm(points, axis=1) > 0)]
        return transform_points(points, matrix), points

    def look(self, scan):
        from .zone import ZoneError, find_object

        points_base, points_camera = self.picture(scan)
        found = find_object(points_base, scan, points_camera)
        limit = self.settings.observe.max_height_m
        if found.height_m > limit:
            raise ZoneError(
                f"Object {found.height_m * 1e3:.0f} mm tall, limit {limit * 1e3:.0f} mm",
                f"물건이 {limit * 100:.0f}센티미터보다 높아요.",
                "too_tall",
            )
        return found

    def observe(self, feedback=lambda **_: None, cancelled=lambda: False):
        """HOME_J -> observation pose -> one picture -> HOME_J. Returns a result dict;
        raises JobRefused when nothing was moved."""
        from .zone import ZoneError

        observe = self.settings.observe
        if observe is None:
            raise JobRefused("No observation pose: add [observe] to the scan node settings")
        if self.settings.mode == "virtual" and observe.replay_view is None:
            raise JobRefused(
                "Virtual mode sees nothing: set [observe] replay_view to a saved view"
            )
        if self.settings.mode == "real" and self.open_camera is None:
            raise JobRefused("No camera to observe with")
        scan = self.zone_scan()
        support = float(scan.support_z_m)
        drive = self.drive_for(None)
        self.check_ready(drive)
        if cancelled():
            raise JobRefused("Cancelled before moving")
        result = dict(
            success=False, at_home=True, observation="", zone_problem="", speech="",
            message="",
        )
        found = None
        try:
            result["at_home"] = False
            feedback(state="to_observe", done=0, total=1)
            # The zone should be empty or hold one object: assume the tallest anywhere.
            self.leave_home(
                drive, zone_obstacle(observe, observe.max_height_m, support), observe.joints_deg
            )
            self.sleep(self.settings.settle_s)  # the mount stops swaying
            feedback(state="observing", done=0, total=1)
            try:
                found = self.look(scan)
            except ZoneError as exc:
                self.log(f"zone: {exc}")
                result.update(zone_problem=exc.code or "zone", speech=exc.speech, message=str(exc))
            except (ValueError, OSError, KeyError) as exc:  # camera, TF, replay file
                self.log(f"picture failed: {exc}")
                result.update(
                    zone_problem="camera",
                    speech="카메라로 영역을 보지 못했어요. 카메라를 확인해 주세요.",
                    message=f"No picture: {exc}",
                )
            feedback(state="to_home", done=1, total=1)
            back = (
                zone_obstacle(observe, observe.max_height_m, support)
                if found is None
                else object_obstacle(found, support)
            )
            self.come_home(drive, back)
            result["at_home"] = True
            if found is not None:
                result.update(self.save_observation(found, support))
                result["success"] = True
                result["message"] = f"Found {found.summary()}"
        except (DriveError, ValueError, OSError) as exc:
            result["message"] = str(exc)
            if not drive.failed:
                try:
                    result["at_home"] = self.at_home()
                except Exception:
                    result["at_home"] = False
        return result

    def save_observation(self, found, support_z_m):
        folder = Path(self.settings.output) / "observations"
        folder.mkdir(parents=True, exist_ok=True)
        ident = f"obs-{stamp()}-{secrets.token_hex(2)}"
        record = dict(
            id=ident,
            time=self.wall(),
            mode=self.settings.mode,
            found=asdict(found),
            support_z_m=support_z_m,
            zone_min_m=list(self.settings.observe.zone_min_m),
            zone_max_m=list(self.settings.observe.zone_max_m),
        )
        (folder / f"{ident}.json").write_text(json.dumps(record, indent=2))
        return dict(
            observation=ident,
            centre_x_m=found.centre_xy[0],
            centre_y_m=found.centre_xy[1],
            height_m=found.height_m,
            diameter_m=found.diameter_m,
            width_m=found.width_m,
            depth_m=found.depth_m,
            yaw_deg=found.yaw_deg,
            shape=found.shape,
        )

    def load_observation(self, ident):
        if not OBSERVATION_ID.fullmatch(ident):
            raise JobRefused(f"Not an observation id: {ident!r}")
        path = Path(self.settings.output) / "observations" / f"{ident}.json"
        if not path.is_file():
            raise JobRefused(f"Unknown observation {ident}")
        record = json.loads(path.read_text())
        age = self.wall() - float(record["time"])
        if self.settings.observe is None:
            raise JobRefused("No [observe] settings")
        if not 0 <= age <= self.settings.observe.max_age_s:
            raise JobRefused(
                f"Observation {ident} is {age:.0f} s old: observe the object again"
            )
        if record.get("mode") != self.settings.mode:
            raise JobRefused(f"Observation {ident} was made in {record.get('mode')} mode")
        return found_from(record["found"]), float(record["support_z_m"])

    # ------------------------------------------------------------ measured plans
    def plan_around(self, found, diameter_m, path):
        settings = orbit.OrbitSettings(
            centre_xy=tuple(float(v) for v in found.centre_xy),
            product_diameter_m=float(diameter_m),
            product_height_m=float(found.height_m + HEIGHT_MARGIN_M),
            look_at_height_m=float(found.height_m / 2),
        )
        self.log(
            f"planning around {settings.centre_xy}, cylinder {diameter_m * 1e3:.0f} x "
            f"{settings.product_height_m * 1e3:.0f} mm"
        )
        try:
            plan = self.make_plan(self.model, settings, self.log)
        except ValueError as exc:
            raise JobRefused(f"No orbit around the object: {exc}") from exc
        if len(plan.reached) < MIN_VIEWS:
            raise JobRefused(
                f"Only {len(plan.reached)} views can be reached around the object"
            )
        plan.save(path)
        self.log(orbit.summary(plan))
        return plan

    def write_config(self, path, found):
        """scan.toml with the capture ROI recentred on the object."""
        from .zone import recentred_roi, write_scan_config

        lo, hi = recentred_roi(found, self.zone_scan())
        size = [found.width_m, found.depth_m, found.height_m]
        text = Path(self.settings.scan_config).read_text(encoding="utf-8")
        path.write_text(write_scan_config(text, lo, hi, size), encoding="utf-8")
        return path

    def measured_plan(self, product, side, ident, feedback, approved=""):
        """(plan, run folder, capture config, record). Refuses before any move.

        Real mode: a new plan is not driven. It is saved as pending_<side>.json and
        NeedsApproval is raised; the same goal with `approved` = that plan id drives
        it (approval rule A: the person confirms by voice). A flipped scan that
        reuses the upright plan of the run needs no second approval: that plan id
        was approved (or driven) already.
        """
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", product or ""):
            raise JobRefused(f"Not a product id: {product!r}")
        if approved:
            return self.approved_plan(product, side, ident, approved)
        found, _ = self.load_observation(ident)
        if self.settings.mode == "real":
            from .catalog import read_catalog

            if product not in read_catalog(self.settings.catalog):
                raise JobRefused(f"{product} is not in the product catalog")
        folder = measured_run_folder(self.settings.output, product, side)
        self.check_ready(self.drive_for(None))
        record = dict(observation=ident, found=asdict(found), reused=False)
        if side == "down":
            up = json.loads((folder / "measured_up.json").read_text())
            shift = float(np.linalg.norm(np.subtract(found.centre_xy, up["plan_centre"])))
            needed = found.diameter_m + 2 * (ESTIMATE_MARGIN_M + shift)
            if abs(found.height_m - up["found"]["height_m"]) > FLIP_HEIGHT_WARN_M:
                self.log("warning: the flipped height differs from the upright one")
            if shift <= REUSE_SHIFT_M and needed <= up["plan_diameter_m"]:
                self.log(f"flipped object {shift * 1e3:.0f} mm off: the upright plan is reused")
                plan = orbit.load_plan(folder / up["plan"])
                if plan.id != up["plan_id"]:
                    raise JobRefused("The upright plan changed after it was approved")
                orbit.verify(plan, self.model)
                record.update(
                    plan=up["plan"], plan_centre=up["plan_centre"],
                    plan_diameter_m=up["plan_diameter_m"], reused=True,
                )
        if not record["reused"]:
            folder.mkdir(parents=True, exist_ok=True)
            # Up: room for the flip as well, so that down can reuse the plan.
            diameter = found.diameter_m + 2 * (
                ESTIMATE_MARGIN_M + (REUSE_SHIFT_M if side == "up" else 0.0)
            )
            feedback(state="planning", done=0, total=0)
            name = f"plan_{side}.json"
            if (folder / name).exists():  # an earlier plan nobody approved
                name = f"plan_{side}-{stamp()}.json"
            plan = self.plan_around(found, diameter, folder / name)
            record.update(
                plan=name,
                plan_centre=list(found.centre_xy),
                plan_diameter_m=diameter,
            )
            # Planning takes minutes: check again that nothing changed meanwhile.
            self.check_ready(self.drive_for(None))
        record["plan_id"] = plan.id
        if self.settings.mode == "real" and not record["reused"]:
            record.update(planned_at=self.wall())
            (folder / f"pending_{side}.json").write_text(json.dumps(record, indent=2))
            raise NeedsApproval(plan)
        return self.start_measured(folder, side, plan, record)

    def start_measured(self, folder, side, plan, record):
        config = self.write_config(folder / f"scan_{side}.toml", found_from(record["found"]))
        (folder / f"measured_{side}.json").write_text(json.dumps(record, indent=2))
        (folder / f"pending_{side}.json").unlink(missing_ok=True)
        return plan, folder, config, record

    def approved_plan(self, product, side, ident, approved):
        """The pending plan `approved` of this product, side and observation."""
        if not PLAN_ID.fullmatch(approved):
            raise JobRefused(f"Not a plan id: {approved!r}")
        if side == "up":
            base = Path(self.settings.output) / product
            runs = sorted(
                p for p in base.glob("run-*")
                if (p / "pending_up.json").is_file() and not (p / "measured_up.json").exists()
            )
        else:
            run = measured_run_folder(self.settings.output, product, "down")
            runs = [run] if (run / "pending_down.json").is_file() else []
        for folder in reversed(runs):
            record = json.loads((folder / f"pending_{side}.json").read_text())
            if record["observation"] == ident and record["plan_id"] == approved:
                break
        else:
            raise JobRefused(f"No plan {approved} of {product} {side} is waiting for approval")
        age = self.wall() - float(record["planned_at"])
        if not 0 <= age <= APPROVE_WITHIN_S:
            raise JobRefused(f"Plan {approved} was approved {age:.0f} s after planning: plan again")
        plan = orbit.load_plan(folder / record["plan"])
        if plan.id != approved:
            raise JobRefused(f"The plan file is {plan.id}, not the approved {approved}")
        orbit.verify(plan, self.model)
        self.check_ready(self.drive_for(None))
        self.log(f"plan {approved} approved for {product} {side}")
        record.update(approved=approved, approved_at=self.wall())
        return self.start_measured(folder, side, plan, record)

    # ------------------------------------------------------------ orbit
    def run(
        self,
        product,
        side,
        feedback=lambda **_: None,
        cancelled=lambda: False,
        observation="",
        approved_plan="",
    ):
        """Returns a result dict. Raises JobRefused when nothing was moved.

        Real mode, measured object: the first goal only plans and returns
        `needs_approval` with the plan id; the goal again with `approved_plan`
        drives it."""
        if side not in SIDES:
            raise JobRefused(f"side must be up or down, not {side!r}")
        capture = self.settings.mode == "real" and self.open_camera is not None
        config, record = None, None
        if approved_plan and not observation:
            raise JobRefused("approved_plan is for plans around an observed object")
        if observation:
            try:
                plan, folder, config, record = self.measured_plan(
                    product, side, observation, feedback, approved_plan
                )
            except NeedsApproval as wait:
                return dict(
                    success=False, at_home=True, session="", captured=0,
                    planned=len(wait.plan.reached), missed=[], message=str(wait),
                    plan_id=wait.plan.id, plan_reused=False, needs_approval=True,
                )
        else:
            plan = self.plan_for(product)
            folder = run_folder(self.settings.output, product, side) if capture else None
        drive = self.drive_for(plan)
        self.check_ready(drive)
        result = dict(
            success=False,
            at_home=True,
            session="",
            captured=0,
            planned=len(plan.reached),
            missed=[],
            message="",
            plan_id=plan.id,
            plan_reused=bool(record and record["reused"]),
        )
        camera = saver = None
        session = None if folder is None or not capture else folder / side
        try:
            if capture:
                extra = () if config is None else (config,)
                saver, camera = self.open_capture(product, session, *extra)
            result["at_home"] = False
            feedback(state="to_start", done=0, total=len(plan.reached))
            self.sleep(self.settings.announce_s)
            # HOME_J -> plan home, checked (over the HOME_J lift when needed)
            self.leave_home(drive, plan.settings.obstacles, plan.moves[0]["joints_deg"])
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
            obstacles = plan.settings.obstacles
            self.checked_move(drive, obstacles, plan.moves[-1]["joints_deg"])
            self.come_home(drive, obstacles)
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

    def open_capture(self, product, session, config=None):
        from .catalog import apply_product, select_product
        from .orbit_capture import ViewSaver
        from .session import open_session
        from .settings import load_settings

        chosen = select_product(product, self.settings.catalog)
        scan, _ = load_settings(config or self.settings.scan_config, chosen)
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
