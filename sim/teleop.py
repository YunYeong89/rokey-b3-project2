"""Keyboard teleop of the robot's TCP (sim/robot.py, e.g. UR5e robotiq_pinch) from the launch terminal, pose saving
to configs/<robot>/pose.json,
and joint moves (a target or a waypoint path) plus 2F-85 commands requested by the vision side through shared memory
(ArmShm, the stand-in for a controller's movej / waypoint move and gripper command).

Directions follow the wrist camera image: TCP +z is forward, +y is image right, +x is image up.
"""
import json
from multiprocessing import resource_tracker, shared_memory
import sys
import termios
import threading
import tty
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.robot import ACTUATORS as ARM, BASE, GRIPPER as FINGERS, JOINTS, POSES, TCP  # noqa: E402

# POSES: named arm poses in degrees, joint order base .. wrist; ARM: arm actuators, JOINTS: their joints
ARM_SHM = 'ur_vision_arm'
MAX_PATH = 64            # waypoints per requested move
SPEED = 0.5              # rad/s of the fastest joint in a requested move
STEP = 0.01              # m per key press
TILT = np.radians(3.0)   # rad per key press
MOVES = {  # key: (translation in the TCP frame, tilt about TCP +y; + raises the tool)
    'w': ((0, 0, STEP), 0.0), 's': ((0, 0, -STEP), 0.0),
    'd': ((0, STEP, 0), 0.0), 'a': ((0, -STEP, 0), 0.0),
    '1': ((STEP, 0, 0), 0.0), '2': ((-STEP, 0, 0), 0.0),
    'q': ((0, 0, 0), -TILT), 'e': ((0, 0, 0), TILT),
}
HELP = ('Teleop (focus this terminal): w/s forward/back, a/d left/right, 1/2 up/down, '
        'q/e tilt down/up, c save pose{}, Ctrl+C quit')


def load_pose(name, path=POSES):
    """Arm joint angles (rad) of a named pose in pose.json."""
    return np.radians(json.loads(Path(path).read_text())[name])


def save_pose(name, q, path=POSES):
    """Append a named pose (deg, one pose per line; an existing name is overwritten); returns the saved values."""
    poses = json.loads(Path(path).read_text())
    poses[name] = [round(float(v), 2) for v in np.degrees(q)]
    lines = [f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in poses.items()]
    Path(path).write_text('{\n' + ',\n'.join(lines) + '\n}\n')
    return poses[name]


def shared_block(name, size, create):
    """Shared memory block by name: create it (replacing one left behind by a killed run) or attach to it."""
    if not create:
        shm = shared_memory.SharedMemory(name)
        resource_tracker.unregister(shm._name, 'shared_memory')  # Python < 3.13 would unlink it on exit
        return shm
    try:
        return shared_memory.SharedMemory(name, create=True, size=size)
    except FileExistsError:
        shared_memory.SharedMemory(name).unlink()
        return shared_memory.SharedMemory(name, create=True, size=size)


def solve_ik(model, data, site, q, pos, R, iters=50):
    """Damped least-squares IK of the ARM joints from q toward the pose (pos, R) of `site` (both in the model's world
    frame); data is scratch MjData. Returns (joints, converged within 0.1 mm / 1 mrad)."""
    joints = [model.joint(name) for name in JOINTS]
    qadr, dadr = [j.qposadr[0] for j in joints], [j.dofadr[0] for j in joints]
    lo, hi = np.array([j.range for j in joints]).T
    q = np.array(q, dtype=float)
    target, current, inverse, delta = np.empty(4), np.empty(4), np.empty(4), np.empty(4)
    mujoco.mju_mat2Quat(target, np.asarray(R, dtype=float).flatten())
    jp, jr, err = np.zeros((3, model.nv)), np.zeros((3, model.nv)), np.empty(6)
    for _ in range(iters):
        data.qpos[qadr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        err[:3] = pos - data.site_xpos[site]
        mujoco.mju_mat2Quat(current, data.site_xmat[site])
        mujoco.mju_negQuat(inverse, current)
        mujoco.mju_mulQuat(delta, target, inverse)
        mujoco.mju_quat2Vel(err[3:], delta, 1.0)
        if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
            return q, True
        mujoco.mj_jacSite(model, data, jp, jr, site)
        J = np.vstack([jp[:, dadr], jr[:, dadr]])
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err), lo, hi)
    return q, False


class ArmShm:
    """Joint move requests from the vision side to the simulation, like movej / a waypoint move on a real controller,
    each with an optional 2F-85 command.

    Layout: int64 request count + int64 waypoints n + float64 gripper command (NaN = keep) + float64[MAX_PATH, 6]
    waypoint joints (rad, UR order). The simulation creates it and polls it every viewer tick (Teleop.apply); the
    vision side attaches by name and calls move(). A new request replaces the running move. The vision side learns
    that a move is over from the joints in RgbdShm, as from a robot state."""

    def __init__(self, name=ARM_SHM, create=False):
        self.owner = create
        self.shm = shared_block(name, 24 + MAX_PATH * 48, create)
        self.header = np.ndarray(2, np.int64, self.shm.buf)
        self.gripper = np.ndarray(1, np.float64, self.shm.buf, offset=16)
        self.path = np.ndarray((MAX_PATH, 6), np.float64, self.shm.buf, offset=24)
        self.seen = int(self.header[0])

    def move(self, path, gripper=None):
        """Request the move through joint waypoints (n, 6) or to one target (6,), and the gripper command (0 open ..
        255 closed) to set with it."""
        path = np.reshape(path, (-1, 6))
        self.path[:len(path)] = path
        self.header[1] = len(path)
        self.gripper[0] = np.nan if gripper is None else gripper
        self.header[0] += 1

    def poll(self):
        """(waypoints (n, 6), gripper command or None) of a request newer than the last poll, else None."""
        count = int(self.header[0])
        if count == self.seen:
            return None
        self.seen = count
        gripper = float(self.gripper[0])
        return self.path[:int(self.header[1])].copy(), None if np.isnan(gripper) else gripper

    def close(self):
        del self.header, self.gripper, self.path  # release buffer views before closing
        self.shm.close()
        if self.owner:
            self.shm.unlink()


def path_length(start, path):
    """(points (n + 1, 6), cumulative length (n + 1,)) of the joint path from start through the waypoints (n, 6) or to
    one target (6,); a segment's length is its largest joint change, rad."""
    points = np.vstack([start, np.reshape(path, (-1, 6))])
    return points, np.r_[0.0, np.cumsum(np.abs(np.diff(points, axis=0)).max(1))]


def move_duration(start, path):
    """Seconds of a move from start through the waypoints or to the target: its length at SPEED, at least 1 s."""
    return max(1.0, float(path_length(start, path)[1][-1]) / SPEED)


def eased(start, path, s):
    """Joints s (0..1) of the way through a requested move: piecewise-linear along the waypoints (or straight to one
    target), cosine-eased over the path length."""
    points, length = path_length(start, path)
    at = length[-1] * (0.5 - 0.5 * np.cos(np.pi * min(max(s, 0.0), 1.0)))
    i = min(int(np.searchsorted(length, at, side='right')) - 1, len(points) - 2)
    return points[i] + (points[i + 1] - points[i]) * (at - length[i]) / max(length[i + 1] - length[i], 1e-12)


class Teleop:
    """Reads keys in a thread, jogs the commanded TCP pose with damped least-squares IK,
    and leaves the joint command for the physics loop to apply. Joint moves requested through ArmShm are played
    as smooth (cosine-eased) joint interpolations along their waypoints, with their gripper commands. With instruct
    (a callable taking the text), the i key prompts for a detection instruction and passes it on. With a real-robot
    DualShock session (controller.real), DualShock moves are streamed to the robot from this IK, seeded at its
    measured joints, and between them the arm follows the robot's joint states."""

    def __init__(self, model, data, site=TCP, instruct=None, channel=ARM_SHM, controller=None):
        self.model, self.data, self.instruct = model, data, instruct
        self.ik = mujoco.MjData(model)  # scratch data for IK, never stepped
        self.site = model.site(site).id
        joints = [model.joint(name) for name in JOINTS]
        self.qadr = [j.qposadr[0] for j in joints]
        self.lo, self.hi = np.array([j.range for j in joints]).T
        self.act = [model.actuator(name).id for name in ARM]
        self.fingers, self.grip = model.actuator(FINGERS).id, None
        self.command = data.ctrl[self.act].copy()
        self.controller, self.control_time = controller, data.time
        self.real, self.driving = getattr(controller, 'real', False), False
        self.base = model.body(BASE).id
        self.remote = ArmShm(channel, create=True)  # checks running beside a live simulation use their own
        self.motion = None  # (start joints, waypoints, start time, duration) of the requested move
        if self.real:
            print('Real M0609: L1 moves the robot through this IK; otherwise the arm mirrors the robot and '
                  'vision moves are not sent to it.')
        self.tty = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
        if self.tty is None:
            print('Keyboard teleop disabled: stdin is not a terminal.')
            return
        suffix = ', i instruction (CLIP target)' if instruct else ''
        print(HELP.format(suffix) if controller is None else f'Teleop: c save pose{suffix}, Ctrl+C quit')
        threading.Thread(target=self.read_keys, daemon=True).start()

    def apply(self, data):
        """Physics thread: start a newly requested move, advance the running one and send the joint command to the
        arm servos and the gripper command to the 2F-85."""
        request = self.remote.poll()
        control = self.controller.sample() if self.controller is not None else None
        robot = self.controller.joints if self.real else None  # real joints (rad) or None
        dt, self.control_time = max(0.0, data.time - self.control_time), data.time
        driving, self.driving = self.driving, control is not None and control['enabled']
        if self.driving:
            if not driving and robot is not None:
                self.command = np.array(robot)  # resume the IK from where the robot actually is
            self.motion = None
            self.velocity(control['linear'], control['angular'], dt, control['frame'], data)
            if control['gripper'] is not None:
                self.grip = control['gripper']
            if self.real:
                self.controller.send(self.command)
        elif robot is not None:  # real robot between DualShock moves: mirror it
            self.motion, self.command = None, np.array(robot)
        elif request is not None:
            target, grip = request
            target = np.clip(target, self.lo, self.hi)
            self.motion = (self.command.copy(), target, data.time, move_duration(self.command, target))
            self.grip = self.grip if grip is None else grip
        if self.motion is not None:
            start, target, began, duration = self.motion
            s = (data.time - began) / duration
            self.command = eased(start, target, s)
            if s >= 1.0:
                self.motion = None
        data.ctrl[self.act] = self.command
        if self.grip is not None:
            data.ctrl[self.fingers] = self.grip

    def close(self):
        """Restore the terminal (the key thread may still be blocked in read) and remove the move channel."""
        self.remote.close()
        if self.tty is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.tty)

    def read_keys(self):
        tty.setcbreak(sys.stdin)
        while True:
            key = sys.stdin.read(1).lower()
            if key == 'c':
                name = self.prompt('save_pose: ')
                if name:
                    robot = self.controller.joints if self.real else None
                    q = self.data.qpos[self.qadr] if robot is None else robot
                    print(f'saved "{name}" to {POSES.name}: {save_pose(name, q)}')
            elif key == 'i' and self.instruct:
                text = self.prompt('instruction? ')
                if text:
                    self.instruct(text)
            elif key in MOVES and self.controller is None:
                self.jog(*MOVES[key])

    def prompt(self, label):
        """Read one line with echo and line editing, then go back to single-key input."""
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.tty)
        text = input('\n' + label).strip()
        tty.setcbreak(sys.stdin)
        return text

    def jog(self, move, tilt):
        """Shift the commanded TCP pose by move (TCP frame, m) and tilt (rad about TCP +y)."""
        pos, R = self.tcp(self.command)
        quat, rot = np.empty(4), np.empty(9)
        mujoco.mju_axisAngle2Quat(quat, R[:, 1], tilt)
        mujoco.mju_quat2Mat(rot, quat)
        self.command = self.solve(pos + R @ np.array(move), rot.reshape(3, 3) @ R)
        x, y, z = self.tcp(self.command)[0]
        sys.stdout.write(f'\rTCP (base) x {x:+.3f}  y {y:+.3f}  z {z:+.3f} m   ')
        sys.stdout.flush()

    def tcp(self, q):
        """TCP position and rotation matrix in the base frame for arm joints q."""
        self.ik.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.ik)
        return self.ik.site_xpos[self.site].copy(), self.ik.site_xmat[self.site].reshape(3, 3).copy()

    def velocity(self, linear, angular, dt, frame, data):
        """Integrate TCP velocity in m/s and rad/s, then solve through the existing arm IK."""
        if dt <= 0.0 or not (np.any(linear) or np.any(angular)):
            return
        pos, R = self.tcp(self.command)
        basis = R if frame == 'tcp' else data.xmat[self.base].reshape(3, 3)
        move, turn = basis @ np.asarray(linear) * dt, basis @ np.asarray(angular) * dt
        angle = np.linalg.norm(turn)
        target_R = R
        if angle > 0.0:
            quat, rotation = np.empty(4), np.empty(9)
            mujoco.mju_axisAngle2Quat(quat, turn / angle, angle)
            mujoco.mju_quat2Mat(rotation, quat)
            target_R = rotation.reshape(3, 3) @ R
        self.command = self.solve(pos + move, target_R)

    def solve(self, pos, R):
        """Damped least-squares IK from the current command toward the TCP pose (pos, R)."""
        return solve_ik(self.model, self.ik, self.site, self.command, pos, R)[0]
