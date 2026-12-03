"""Offline checks of ros2_ws/src/sim_robot (no ROS, no MuJoCo viewer): fake shared-memory simulation, stubbed rclpy.

    ~/miniconda3/envs/ur_vision/bin/python Agent_util/check_sim_robot.py [--package /path/to/vision_project]

1. controller TCP FK of the simulated M0609 == vision_project ModelKinematics (its validate_model tolerance 3 mm / 1 deg)
2. IK round trip and straight-line paths
3. mock controller services on a fake simulation: blocking timed moves, reported joints/posx, stop
4. RG2 Modbus registers (pymodbus 3.6, slave 65) drive the simulated gripper command and the busy bit
5. camera topics: rgb8, 16UC1 mm, camera_info K
6. sim/camera.py mount_camera puts the color optical frame at the real hand-eye result
"""
import argparse
from multiprocessing import shared_memory
from pathlib import Path
import sys
import threading
import time
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ros2_ws/src/sim_robot'))
for site in Path.home().glob('miniconda3/envs/vision_pjt/lib/python3.*/site-packages'):
    sys.path.append(str(site))  # pymodbus only (pure Python)


class Msg:
    def __init__(self, **kw):
        self.header = types.SimpleNamespace(stamp=None, frame_id='')
        self.__dict__.update(kw)


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


stub('rclpy', ok=lambda: True, init=lambda: None, try_shutdown=lambda: None)
stub('rclpy.callback_groups', ReentrantCallbackGroup=object)
stub('rclpy.executors', MultiThreadedExecutor=object)
stub('sensor_msgs'); stub('sensor_msgs.msg', Image=Msg, CameraInfo=Msg, JointState=Msg)
stub('std_msgs'); stub('std_msgs.msg', Float64MultiArray=Msg)
names = ['GetCurrentPosx', 'GetCurrentPosj', 'GetRobotMode', 'SetRobotMode', 'CheckMotion', 'Fkin', 'Ikin', 'MoveJoint',
         'MoveSplineJoint', 'MoveLine', 'MoveStop', 'GetCurrentTool', 'SetCurrentTool', 'GetCurrentTcp', 'SetCurrentTcp']
stub('dsr_msgs2'); stub('dsr_msgs2.srv', **{n: type(n, (), {}) for n in names})

from sim_robot.sim import HEIGHT, WIDTH, Kinematics, move_duration  # noqa: E402
from sim_robot.node import MockRobot  # noqa: E402

MODEL = ROOT/'assets/robot/doosan_m0609/m0609.mjcf'
HOME = np.radians([0, 0, 90, 0, 90, 90])


def check_kinematics(package):
    sys.path.insert(0, str(package))
    from vision_project.robot import CameraGeometry, ModelKinematics, pose_matrix
    ours, theirs = Kinematics(MODEL), ModelKinematics(CameraGeometry())
    rng = np.random.default_rng(0)
    worst = [0., 0.]
    for _ in range(50):
        q = rng.uniform(np.maximum(ours.lo, -2.5), np.minimum(ours.hi, 2.5))
        a, b = ours.matrix(ours.posx(q)), pose_matrix(*theirs.controller_pose(theirs.base_tcp(q)))
        worst[0] = max(worst[0], np.linalg.norm(a[:3, 3]-b[:3, 3]))
        worst[1] = max(worst[1], np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3])-1)/2, -1, 1))))
    assert worst[0] < 3 and worst[1] < 1, worst
    print(f'PASS controller TCP FK matches vision_project: max {worst[0]:.3f} mm, {worst[1]:.3f} deg')


def check_ik():
    kin = Kinematics(MODEL)
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = HOME+rng.normal(0, .3, 6)
        q2 = kin.ik(kin.posx(q), q+rng.normal(0, .05, 6))
        assert q2 is not None and np.linalg.norm(kin.tcp(q2)[:3, 3]-kin.tcp(q)[:3, 3]) < .1
    goal = kin.posx(HOME)
    goal[0] += 100
    path = kin.line(HOME, goal)
    assert path is not None and np.allclose(kin.posx(path[-1])[:3], goal[:3], atol=.1)
    mid = kin.tcp(path[len(path)//2])[:3, 3]
    start = kin.tcp(HOME)[:3, 3]
    assert abs(mid[1]-start[1]) < .5 and abs(mid[2]-start[2]) < .5  # straight along x
    # release pose over the simulation box: reachable from HOME_J and from the bag view alike (all arm shapes)
    view = np.radians([85.38, 21.17, 42.38, -0.19, 117.73, 85.76])
    pose = kin.posx(view)
    pose[2] -= 150
    a, b = kin.ik(pose, HOME), kin.ik(pose, view)
    assert a is not None and b is not None and np.allclose(kin.posx(a)[:3], pose[:3], atol=.1)
    print(f'PASS IK round trip, straight line ({len(path)} waypoints), seed-independent IK over the box')


class FakeSim:
    """ur_vision_rgbd / ur_vision_arm blocks; plays each request for move_duration in real time"""

    def __init__(self):
        size = 224+HEIGHT*WIDTH*7
        for name in ('ur_vision_rgbd', 'ur_vision_arm'):
            try:
                shared_memory.SharedMemory(name).unlink()
            except FileNotFoundError:
                pass
        self.rgbd = shared_memory.SharedMemory('ur_vision_rgbd', create=True, size=size)
        self.arm = shared_memory.SharedMemory('ur_vision_arm', create=True, size=24+64*48)
        self.header = np.ndarray(2, np.int64, self.rgbd.buf)
        self.camera = np.ndarray(26, np.float64, self.rgbd.buf, offset=16)
        self.depth = np.ndarray((HEIGHT, WIDTH), np.float32, self.rgbd.buf, offset=224+HEIGHT*WIDTH*3)
        self.request = np.ndarray(2, np.int64, self.arm.buf)
        self.gripper = np.ndarray(1, np.float64, self.arm.buf, offset=16)
        self.path = np.ndarray((64, 6), np.float64, self.arm.buf, offset=24)
        self.joints, self.requests, self.grips = HOME.copy(), [], []
        self.depth[:] = .5
        self.camera[:4] = 600., 600., 319.5, 239.5
        self.stop = False
        self.t0 = time.monotonic()
        self.write()
        threading.Thread(target=self.run, daemon=True).start()

    def write(self):
        self.header[0] += 1
        self.camera[20:] = self.joints
        self.header[1] = int((time.monotonic()-self.t0)*1e9)
        self.header[0] += 1

    def run(self):
        seen, motion = 0, None
        while not self.stop:
            if self.request[0] != seen:
                seen = int(self.request[0])
                path = self.path[:int(self.request[1])].copy()
                grip = float(self.gripper[0])
                self.requests.append(path)
                if not np.isnan(grip):
                    self.grips.append(grip)
                motion = path[-1], time.monotonic()+move_duration(self.joints, path)
            if motion is not None and time.monotonic() >= motion[1]:
                self.joints, motion = motion[0].copy(), None
            self.write()
            time.sleep(1/15)

    def close(self):
        self.stop = True
        time.sleep(.1)
        for shm in (self.rgbd, self.arm):
            shm.close()
            shm.unlink()


class Node:
    def __init__(self, port):
        self.params, self.services, self.published = dict(sim_root=str(ROOT), gripper_port=port), {}, []
        self.clock = types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: 'stamp'))

    def declare_parameter(self, name, value):
        return types.SimpleNamespace(value=self.params.get(name, value))

    def get_logger(self):
        return types.SimpleNamespace(info=print, warn=print)

    def get_clock(self):
        return self.clock

    def create_service(self, kind, name, callback, callback_group=None):
        self.services[name.rsplit('/', 2)[-2]+'/'+name.rsplit('/', 1)[-1]] = callback

    def create_publisher(self, kind, topic, depth):
        return types.SimpleNamespace(publish=lambda m: self.published.append((topic, m)))


def call(node, name, **request):
    return node.services[name](types.SimpleNamespace(**request), types.SimpleNamespace())


def check_mock(port):
    sim = FakeSim()
    node = Node(port)
    try:
        robot = MockRobot(node)
        time.sleep(.3)
        posj = call(node, 'aux_control/get_current_posj').pos
        assert np.allclose(posj, np.degrees(HOME)), posj
        assert call(node, 'tcp/get_current_tcp').info == 'GripperDA_v1' and call(node, 'system/get_robot_mode').robot_mode == 1
        target = [-90., -54.91, 85.55, 0., 90., 90.]
        began = time.monotonic()
        reply = call(node, 'motion/move_joint', pos=target, vel=30., acc=20.)
        took = time.monotonic()-began
        assert reply.success and took >= move_duration(HOME, np.radians(target)), took
        assert np.allclose(call(node, 'aux_control/get_current_posj').pos, target)
        assert call(node, 'motion/check_motion').status == 0
        posx = call(node, 'aux_control/get_current_posx').task_pos_info[0].data[:6]
        assert np.allclose(posx, call(node, 'motion/fkin', pos=target, ref=0).conv_posx)
        goal = list(posx)
        goal[2] += 50.
        assert call(node, 'motion/move_line', pos=goal, vel=[50, 30], acc=[50, 30]).success
        assert abs(call(node, 'aux_control/get_current_posx').task_pos_info[0].data[2]-goal[2]) < .1
        ik = call(node, 'motion/ikin', pos=posx, sol_space=0, ref=0)
        assert ik.success and np.allclose(ik.conv_posj, target, atol=.05)
        rows = [types.SimpleNamespace(data=np.degrees(HOME*s+np.radians(target)*(1-s)).tolist()) for s in np.linspace(0, 1, 80)]
        assert call(node, 'motion/move_spline_joint', pos=rows, pos_cnt=80, vel=[30.]*6, acc=[20.]*6).success
        assert len(sim.requests[-1]) <= 64 and np.allclose(sim.requests[-1][-1], HOME)
        result = {}
        mover = threading.Thread(target=lambda: result.update(r=call(node, 'motion/move_joint', pos=target, vel=30., acc=20.)))
        mover.start()
        time.sleep(.3)
        assert call(node, 'motion/check_motion').status == 2
        call(node, 'motion/move_stop', stop_mode=2)
        mover.join(2.)
        assert not result['r'].success and call(node, 'motion/check_motion').status == 0
        print('PASS mock controller: timed blocking moves, posj/posx/fkin/ikin, line, spline (<=64), stop')
        from pymodbus.client import ModbusTcpClient
        client = ModbusTcpClient('127.0.0.1', port=port)
        assert client.connect()
        client.write_registers(address=0, values=[400, 500, 16], slave=65)
        time.sleep(.1)
        status = client.read_holding_registers(address=268, count=1, slave=65).registers[0]
        width = client.read_holding_registers(address=267, count=1, slave=65).registers[0]
        assert status & 1 and width == 500 and abs(sim.grips[-1]-255*(1-50/110)) < 1e-6, (status, width, sim.grips)
        time.sleep(move_duration(HOME, HOME)+.6)
        assert not client.read_holding_registers(address=268, count=1, slave=65).registers[0] & 1
        client.write_registers(address=0, values=[400, 0, 16], slave=65)
        time.sleep(.1)
        assert sim.grips[-1] == 255 and client.read_holding_registers(address=268, count=1, slave=65).registers[0] & 2
        client.close()
        print('PASS RG2 Modbus: width -> gripper command, busy bit, grip bit on close')
        topics = {topic: m for topic, m in node.published}
        color, depth, info = (topics[t] for t in ('/camera/color/image_raw', '/camera/aligned_depth_to_color/image_raw',
                                                  '/camera/color/camera_info'))
        assert color.encoding == 'rgb8' and len(color.data) == HEIGHT*WIDTH*3
        assert depth.encoding == '16UC1' and np.frombuffer(depth.data, np.uint16)[0] == 500
        assert info.k[0] == 600. and info.k[2] == 319.5 and '/dsr01/joint_states' in topics
        print('PASS camera topics: rgb8, 16UC1 mm, camera_info, joint_states')
    finally:
        sim.close()


def check_mount(package):
    import os
    os.environ.setdefault('UR_VISION_ROBOT', 'm0609')
    sys.path.insert(0, str(ROOT))
    import mujoco
    from sim import robot
    from sim.camera import camera_pose, mount_camera
    real = package/'resource/T_gripper2camera.npy'
    model = mujoco.MjModel.from_xml_path(str(robot.SCENE))
    mount_camera(model, real)
    data = mujoco.MjData(model)
    kin = Kinematics(MODEL)
    q = np.radians([10, -20, 100, 10, 70, 40])
    for k, name in enumerate(f'joint_{i}' for i in range(1, 7)):
        data.qpos[model.joint(name).qposadr[0]] = q[k]
    mujoco.mj_forward(model, data)
    optical = camera_pose(model, data, 'wrist_color')
    optical[:3, 3] *= 1000
    got = np.linalg.inv(kin.tcp(q)) @ optical
    assert np.abs(got[:3, 3]-np.load(real)[:3, 3]).max() < .01, got
    print('PASS camera mounted at the real hand-eye calibration')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', type=Path,
                        default=Path.home()/'Desktop/wonjun/ws_vision_pjt/ros2_ws/src/vision_project')
    args = parser.parse_args()
    check_kinematics(args.package)
    check_ik()
    check_mock(15020)
    check_mount(args.package)
