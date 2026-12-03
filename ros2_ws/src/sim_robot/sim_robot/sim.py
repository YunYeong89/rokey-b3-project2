"""Link to the MuJoCo simulation of launch/launch.sh and the controller-side models of the mock robot (no ROS here).

The simulation creates both shared-memory blocks (sim/camera.py RgbdShm, sim/teleop.py ArmShm); this side attaches:
  ur_vision_rgbd  int64 (seq, stamp_ns sim time) + float64[26] (fx, fy, cx, cy, base<-optical 4x4, 6 joints rad)
                  + uint8 BGR (480, 640, 3) + float32 depth m (480, 640); seqlock, odd seq = being written
  ur_vision_arm   int64 request count + int64 waypoint count + float64 gripper (0 open .. 255 closed, NaN keep)
                  + float64[64, 6] waypoints rad; a new request replaces the running move, played cosine-eased at
                  SPEED rad/s of the fastest joint (at least 1 s)
Kinematics: the simulated M0609 model; controller TCP GripperDA_v1 = flange (link_6) + 237.5 mm along its z, poses in
mm and ZYZ degrees like the Doosan controller.
"""
import asyncio
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
import threading
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

WIDTH, HEIGHT = 640, 480
MAX_PATH, SPEED, MIN_MOVE = 64, .5, 1.  # sim/teleop.py ArmShm and move_duration
TCP_OFFSET = 237.5  # mm, GripperDA_v1 along the flange z
JOINTS = [f'joint_{i}' for i in range(1, 7)]
RG2_MAX = 110.  # mm, RG2 opening at gripper command 0
# Arm shapes (J2..J6 deg) tried with J1 turned toward the target when the IK from the current joints fails, like
# the controller's solution spaces: home, scan pose, top-down bag view, low reach
SHAPES = np.radians([[0, 90, 0, 90, 90], [-54.91, 85.55, 0, 90, 90], [21.17, 42.38, -.19, 117.73, 85.76],
                     [30, 60, 0, 90, 90], [-20, 110, 0, 60, 90]])


def attach(name):
    shm = shared_memory.SharedMemory(name)
    resource_tracker.unregister(shm._name, 'shared_memory')  # never unlink the simulation's block on exit
    return shm


def move_duration(start, path):
    points = np.vstack([start, np.reshape(path, (-1, 6))])
    return max(MIN_MOVE, float(np.abs(np.diff(points, axis=0)).max(1).sum())/SPEED)


class SimLink:
    """Newest wrist frame with the arm joints, and joint/gripper move requests, through the simulation's blocks."""

    def __init__(self, timeout=180.):
        deadline = time.monotonic()+timeout
        while True:
            try:
                rgbd, arm = attach('ur_vision_rgbd'), attach('ur_vision_arm')
                break
            except FileNotFoundError:
                if time.monotonic() > deadline:
                    raise TimeoutError('MuJoCo simulation not running (no ur_vision_rgbd / ur_vision_arm)')
                time.sleep(.5)
        self.rgbd, self.arm = rgbd, arm
        self.header = np.ndarray(2, np.int64, rgbd.buf)
        self.camera = np.ndarray(26, np.float64, rgbd.buf, offset=16)
        self.color = np.ndarray((HEIGHT, WIDTH, 3), np.uint8, rgbd.buf, offset=224)
        self.depth = np.ndarray((HEIGHT, WIDTH), np.float32, rgbd.buf, offset=224+HEIGHT*WIDTH*3)
        self.request = np.ndarray(2, np.int64, arm.buf)
        self.gripper = np.ndarray(1, np.float64, arm.buf, offset=16)
        self.path = np.ndarray((MAX_PATH, 6), np.float64, arm.buf, offset=24)

    def frame(self):
        """(seq, sim stamp s, BGR, depth m, (fx, fy, cx, cy), joints rad) of the newest complete frame"""
        while True:
            seq = int(self.header[0])
            if seq > 0 and seq % 2 == 0:
                bgr, depth, camera, stamp = self.color.copy(), self.depth.copy(), self.camera.copy(), int(self.header[1])
                if seq == self.header[0]:
                    return seq, stamp*1e-9, bgr, depth, tuple(camera[:4]), camera[20:].copy()
            time.sleep(.001)

    def move(self, path, gripper=None):
        path = np.reshape(path, (-1, 6))
        if len(path) > MAX_PATH:  # keep the end, sample the rest evenly
            path = path[np.unique(np.r_[np.linspace(0, len(path)-1, MAX_PATH).round().astype(int)])]
        self.path[:len(path)] = path
        self.request[1] = len(path)
        self.gripper[0] = np.nan if gripper is None else gripper
        self.request[0] += 1


class Kinematics:
    """FK/IK of the controller TCP on the simulated M0609 (damped least squares on link_6)."""

    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(name) for name in JOINTS]
        self.qadr, self.dadr = [j.qposadr[0] for j in joints], [j.dofadr[0] for j in joints]
        self.lo, self.hi = np.array([j.range for j in joints]).T
        self.flange = self.model.body('link_6').id
        home = self.tcp(np.r_[0., SHAPES[0]])
        self.azimuth0 = np.arctan2(home[1, 3], home[0, 3])  # TCP azimuth of J1 = 0

    def tcp(self, q):
        """base <- controller TCP (4x4, mm) of the joints q (rad)"""
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[self.flange].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.flange]*1000+T[:3, 2]*TCP_OFFSET
        return T

    def posx(self, q):
        T = self.tcp(q)
        return T[:3, 3].tolist()+Rotation.from_matrix(T[:3, :3]).as_euler('ZYZ', degrees=True).tolist()

    @staticmethod
    def matrix(posx):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('ZYZ', posx[3:6], degrees=True).as_matrix()
        T[:3, 3] = posx[:3]
        return T

    def ik(self, posx, seed, iters=300):
        """Joints (rad) reaching posx: from the seed, else the solution nearest the seed among the arm shapes turned
        toward the target (the controller solves every solution space, not only near the current joints)"""
        q = self.solve(posx, seed, iters)
        if q is not None:
            return q
        target = self.matrix(posx)
        turn = np.arctan2(target[1, 3], target[0, 3])-self.azimuth0
        found = [q for shape in SHAPES for j1 in (turn, turn+np.pi)
                 if (q := self.solve(posx, np.r_[np.arctan2(np.sin(j1), np.cos(j1)), shape], iters)) is not None]
        return min(found, key=lambda q: abs(q-np.asarray(seed)).sum()) if found else None

    def solve(self, posx, seed, iters):
        target = self.matrix(posx)
        flange = target[:3, 3]/1000-target[:3, 2]*TCP_OFFSET/1000
        goal, current, inverse, delta = np.empty(4), np.empty(4), np.empty(4), np.empty(4)
        mujoco.mju_mat2Quat(goal, target[:3, :3].ravel())
        jp, jr, err = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv)), np.empty(6)
        q = np.clip(np.array(seed, float), self.lo, self.hi)
        for _ in range(iters):
            self.data.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            err[:3] = flange-self.data.xpos[self.flange]
            mujoco.mju_mat2Quat(current, self.data.xmat[self.flange])
            mujoco.mju_negQuat(inverse, current)
            mujoco.mju_mulQuat(delta, goal, inverse)
            mujoco.mju_quat2Vel(err[3:], delta, 1.)
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                return q
            mujoco.mj_jacBody(self.model, self.data, jp, jr, self.flange)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            q = np.clip(q+J.T @ np.linalg.solve(J @ J.T+1e-4*np.eye(6), err), self.lo, self.hi)
        return None

    def line(self, start, posx, step=5., turn=2.):
        """Joint waypoints (rad) of a straight TCP move from the joints start to posx, or None (IK fails on the way)"""
        a, b = self.tcp(start), self.matrix(posx)
        angle = np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
        n = max(2, int(np.ceil(np.linalg.norm(b[:3, 3]-a[:3, 3])/step)), int(np.ceil(angle/turn)))
        slerp = Slerp([0, 1], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))
        path, q = [], np.array(start, float)
        for s in np.linspace(0, 1, n+1)[1:]:
            pose = (a[:3, 3]+s*(b[:3, 3]-a[:3, 3])).tolist()+slerp(s).as_euler('ZYZ', degrees=True).tolist()
            q = self.solve(pose, q, 300)  # continuous: each step from the previous one, never another arm shape
            if q is None:
                return None
            path.append(q)
        return np.array(path)


class Gripper:
    """OnRobot RG2 Modbus TCP registers (slave 65) like the real Compute Box, driving the simulated fingers.
    Writes: 0 force, 1 target width (1/10 mm), 2 control (16 = move). Reads: 258 fingertip offset, 267 width,
    268 status (bit 0 busy, bit 1 grip detected), 275 width with offset. command(width mm) moves the fingers and
    returns the seconds the motion takes."""

    def __init__(self, host, port, command):
        from pymodbus.datastore import ModbusSequentialDataBlock, ModbusServerContext, ModbusSlaveContext
        gripper = self

        class Registers(ModbusSequentialDataBlock):
            def setValues(self, address, values):
                super().setValues(address, values)
                if address <= 2 < address+len(values) and self.values[2] == 16:
                    gripper.move(self.values[1]/10.)

        self.registers = Registers(0, [0]*300)
        self.command, self.busy_until, self.width = command, 0., RG2_MAX
        self.set_width(RG2_MAX, grip=False)
        context = ModbusServerContext(slaves={65: ModbusSlaveContext(hr=self.registers, zero_mode=True)}, single=False)
        threading.Thread(target=self.serve, args=(context, host, port), daemon=True).start()

    @staticmethod
    def serve(context, host, port):
        from pymodbus.server import StartAsyncTcpServer
        try:
            asyncio.run(StartAsyncTcpServer(context=context, address=(host, port)))
        except OSError as error:  # port 502 needs: sudo sysctl -w net.ipv4.ip_unprivileged_port_start=0
            print(f'RG2 Modbus server could not listen on {host}:{port}: {error}', flush=True)

    def set_width(self, width, grip):
        self.width = width
        self.registers.values[258] = 0
        self.registers.values[267] = self.registers.values[275] = int(round(width*10))
        self.registers.values[268] = int(time.monotonic() < self.busy_until) | (2 if grip else 0)

    def move(self, width):
        width = float(np.clip(width, 0., RG2_MAX))
        self.busy_until = time.monotonic()+self.command(width)
        self.set_width(width, grip=width < 1.)  # closing on an object: the real box reports a grip

    def update(self):
        """Refresh the busy bit (called with every frame)"""
        self.set_width(self.width, grip=bool(self.registers.values[268] & 2))
