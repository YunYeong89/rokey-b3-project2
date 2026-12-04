"""Moves the Doosan arm along a verified plan.

Every move is an asynchronous MoveJ that is watched until the arm stands still at the
target. Any surprise stops the arm. Nothing is retried and the arm never returns home
by itself: a person has to look first.
"""

from dataclasses import dataclass
import time

import numpy as np

from .orbit import MIN_GAP_M, TRACKING_DEG

REAL, VIRTUAL = 0, 1
STANDBY, MOVING = 1, 2
AUTONOMOUS = 1
SOFT_STOP = 2
MAX_VELOCITY = {"virtual": 60.0, "real": 15.0}  # deg/s
MAX_ACCELERATION = {"virtual": 60.0, "real": 15.0}  # deg/s2
ARRIVED_DEG = 0.2
LINE_TOLERANCE_DEG = TRACKING_DEG  # room reserved when the plan was checked


class DriveError(RuntimeError):
    pass


@dataclass(frozen=True)
class DriveSettings:
    mode: str = "virtual"
    velocity: float = 10.0
    acceleration: float = 10.0
    start_tolerance_deg: float = 0.5
    start_timeout_s: float = 3.0
    # Pause at every view before capturing: the arm and camera mount stop swaying.
    settle_s: float = 1.0

    def __post_init__(self):
        if not 0 <= self.settle_s <= 10:  # also rejects NaN
            raise ValueError("settle time must be between 0 and 10 s")
        if self.mode not in MAX_VELOCITY:
            raise ValueError("mode must be virtual or real")
        if not 0 < self.velocity <= MAX_VELOCITY[self.mode]:
            raise ValueError(
                f"velocity must be at most {MAX_VELOCITY[self.mode]:g} deg/s"
            )
        if not 0 < self.acceleration <= MAX_ACCELERATION[self.mode]:
            raise ValueError(
                f"acceleration must be at most {MAX_ACCELERATION[self.mode]:g} deg/s2"
            )


def line_error(joints, start, end):
    """Largest joint distance (deg) from the straight joint line, at any progress."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    delta = end - start
    length = float(delta @ delta)
    t = 0.0 if length == 0 else float((np.asarray(joints) - start) @ delta) / length
    return float(np.abs(joints - (start + np.clip(t, 0, 1) * delta)).max())


class Drive:
    """`robot` provides system(), state(), mode(), joints(), servers(), move(), stop()."""

    def __init__(
        self, robot, model, plan, settings, clock=time.monotonic, sleep=time.sleep
    ):
        self.robot, self.model, self.plan, self.settings = robot, model, plan, settings
        self.clock, self.sleep = clock, sleep
        self.failed = False

    def check_controller(self):
        if self.failed:
            raise DriveError("A move failed before. Inspect the robot and start again")
        # Two controllers on one ROS domain: the one that was checked might not be
        # the one that moves.
        if self.robot.servers() != 1:
            raise DriveError("Expected exactly one robot controller on this ROS domain")
        expected = REAL if self.settings.mode == "real" else VIRTUAL
        if self.robot.system() != expected:
            raise DriveError(
                f"The controller is not a {self.settings.mode} robot; nothing was moved"
            )
        if self.robot.mode() != AUTONOMOUS:
            raise DriveError("The controller is not in autonomous mode")
        if self.robot.state() != STANDBY:
            raise DriveError("The robot is not in STANDBY")

    def check_start(self):
        """The unplanned move from the present pose to home must be free as well."""
        self.check_controller()
        now, home = self.robot.joints(), self.plan.moves[0]["joints_deg"]
        problem = self.model.check_path(
            np.radians(now),
            np.radians(home),
            self.plan.settings.obstacles,
            MIN_GAP_M,
            TRACKING_DEG,
        )
        if problem:
            raise DriveError(
                f"The way from the present pose to home is not free ({problem}). "
                "Bring the robot near home with the teach pendant"
            )

    def move(self, target, expected_start=None):
        self.check_controller()
        start = np.asarray(self.robot.joints(), float)
        target = np.asarray(target, float)
        if expected_start is not None:
            off = np.abs(start - expected_start).max()
            if off > self.settings.start_tolerance_deg:
                raise DriveError(
                    f"The robot is {off:.1f} deg away from the planned start; "
                    "was it moved by hand?"
                )
        distance = np.abs(target - start).max()
        if distance < ARRIVED_DEG / 2:
            return
        s = self.settings
        limit = 2 * (distance / s.velocity + s.velocity / s.acceleration) + 5
        began = self.clock()
        moved = False
        alarm = self._alarm()
        try:
            self.robot.move(target, s.velocity, s.acceleration)
            while True:
                state, joints = self.robot.state(), np.asarray(self.robot.joints())
                if state not in (STANDBY, MOVING):
                    raise DriveError(f"Robot state changed to {state}")
                error = line_error(joints, start, target)
                if error > LINE_TOLERANCE_DEG:
                    raise DriveError(
                        f"The robot left the checked path ({error:.2f} deg)"
                    )
                moved = moved or np.abs(joints - start).max() > ARRIVED_DEG
                near = np.abs(joints - target).max() <= ARRIVED_DEG
                # Near is not enough: a command sent while the arm still settles
                # would blend into this move and leave the checked path.
                if state == STANDBY and near and self._settled(joints):
                    return
                elapsed = self.clock() - began
                if state == STANDBY and moved and not near and self._settled(joints):
                    raise DriveError("The robot stopped before reaching the target")
                if not moved and elapsed > s.start_timeout_s:
                    raise DriveError("The robot did not start to move")
                if elapsed > limit:
                    raise DriveError("The move took too long")
                self.sleep(0.02)
        except BaseException as exc:  # also Ctrl+C: the arm must not keep moving
            self.failed = True
            try:
                self.robot.stop()
            except Exception as stop_error:
                raise DriveError(
                    f"{exc or type(exc).__name__}. STOP COMMAND FAILED "
                    f"({stop_error}): use the emergency stop"
                ) from exc
            # The controller often explains a refused or stopped move in an alarm.
            if isinstance(exc, DriveError):
                latest = self._alarm()
                if latest is not None and latest != alarm:
                    raise DriveError(f"{exc}. Controller alarm: {latest}") from exc
            raise

    def _alarm(self):
        """Text of the controller's last alarm, or None if it cannot be read."""
        read = getattr(self.robot, "last_alarm", None)
        if read is None:
            return None
        try:
            return read()
        except Exception:
            return None

    def _settled(self, joints):
        self.sleep(0.2)
        later = np.asarray(self.robot.joints())
        return self.robot.state() == STANDBY and np.abs(later - joints).max() < 0.01

    def run(self, capture=None, confirm=lambda text: True, log=print):
        """capture(view) -> bool. Returns indices of planned views without a capture."""
        self.check_start()
        moves, missed = self.plan.moves, []
        previous = None
        for n, step in enumerate(moves):
            view = None if step["view"] is None else self.plan.views[step["view"]]
            where = (
                "home"
                if view is None
                else f"elevation {view['elevation']:g}, azimuth {view['azimuth']:g}"
            )
            text = f"[{n + 1}/{len(moves)}] {where}"
            if not confirm(text):
                log("Stopped by the operator; the robot stays where it is")
                rest = [m["view"] for m in moves[n:] if m["view"] is not None]
                return missed + rest
            log(text)
            self.move(step["joints_deg"], previous)
            previous = step["joints_deg"]
            if view is not None and capture is not None:
                if self.settings.settle_s > 0:
                    self.sleep(self.settings.settle_s)
                if not capture(view):
                    missed.append(step["view"])
        return missed


class DoosanRobot:
    """Service client of dsr_controller2. Importing this module needs no ROS."""

    def __init__(self, namespace="dsr01", timeout=3.0):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from dsr_msgs2 import srv

        self.srv, self.timeout = srv, timeout
        self.prefix = f"/{namespace.strip('/')}/dsr_controller2"
        self.context = Context()
        # Ctrl+C must reach Drive.move, which still needs ROS to stop the arm.
        rclpy.init(
            args=[],
            context=self.context,
            signal_handler_options=rclpy.signals.SignalHandlerOptions.NO,
        )
        self.node = rclpy.create_node("project2_orbit_drive", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.clients = {}

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.context.try_shutdown()

    def call(self, kind, suffix, **fields):
        name = f"{self.prefix}/{suffix}"
        service = getattr(self.srv, kind)
        if name not in self.clients:
            self.clients[name] = self.node.create_client(service, name)
        client = self.clients[name]
        if not client.wait_for_service(timeout_sec=self.timeout):
            raise DriveError(f"Service not found: {name}")
        request = service.Request()
        for key, value in fields.items():
            setattr(request, key, value)
        future = client.call_async(request)
        self.executor.spin_until_future_complete(future, timeout_sec=self.timeout)
        if not future.done() or future.result() is None:
            raise DriveError(f"No answer: {name}")
        if not future.result().success:
            raise DriveError(f"The controller refused: {name}")
        return future.result()

    def servers(self):
        names = [
            f"{self.prefix}/{s}"
            for s in (
                "system/get_robot_system",
                "motion/move_joint",
                "motion/move_stop",
            )
        ]
        self.call("GetRobotSystem", "system/get_robot_system")  # wait for discovery
        counts = {self.node.count_services(name) for name in names}
        return counts.pop() if len(counts) == 1 else -1

    def system(self):
        answer = self.call("GetRobotSystem", "system/get_robot_system")
        return int(answer.robot_system)

    def state(self):
        answer = self.call("GetRobotState", "system/get_robot_state")
        return int(answer.robot_state)

    def mode(self):
        answer = self.call("GetRobotMode", "system/get_robot_mode")
        return int(answer.robot_mode)

    def joints(self):
        answer = self.call("GetCurrentPosj", "aux_control/get_current_posj")
        joints = np.array(answer.pos, dtype=float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise DriveError("The controller returned invalid joints")
        return joints

    def move(self, target, velocity, acceleration):
        self.call(
            "MoveJoint",
            "motion/move_joint",
            pos=[float(v) for v in target],
            vel=float(velocity),
            acc=float(acceleration),
            time=0.0,
            radius=0.0,
            mode=0,
            blend_type=0,
            sync_type=1,
        )

    def stop(self):
        self.call("MoveStop", "motion/move_stop", stop_mode=SOFT_STOP)

    def last_alarm(self):
        alarm = self.call("GetLastAlarm", "system/get_last_alarm").log_alarm
        text = " ".join(p.strip() for p in alarm.param if p.strip())
        return f"level {alarm.level}, group {alarm.group}, index {alarm.index}: {text}"
