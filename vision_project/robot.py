"""Package-local poses, calibrated RGB-D geometry and Doosan observation motion."""
import time
import json
from collections import deque
from functools import lru_cache
from threading import Condition, Thread

from vision_project.model_loader import package_resource
from vision_project.motion_gate import PickRestart

import numpy as np

ROBOT_ID, ROBOT_MODEL = 'dsr01', 'm0609'
SCAN_J = [-90.0, -54.91, 85.55, 0.0, 90.0, 90.0]
HOME_J = [0, 0, 90, 0, 90, 90]
HOME_LIFT = 150.  # mm: carry start after a grasp = HOME_J with the TCP raised along base Z
# Joint velocity (deg/s) and acceleration (deg/s^2) for initial real-robot validation.
VELOCITY, ACC = 15, 5
NORMAL_VELOCITY, NORMAL_ACC = 30, 20
LINE_VELOCITY, LINE_ACC = (50., 30.), (50., 30.)  # move_line: mm/s, deg/s
REACHED = 3.  # mm: 직선 이동 뒤 목표와의 허용 오차
# 수치 모델과 컨트롤러 FK의 차이입니다. 실제 목표 도달 오차(REACHED)와 구분합니다.
MODEL_POSITION_TOLERANCE_MM, MODEL_ROTATION_TOLERANCE_DEG = 5., 1.
ORBIT_YAW, ORBIT_PITCH = 20., 15.  # degrees about the individual observation center


@lru_cache(maxsize=1)
def joint_limits():
    """컨트롤러의 실제 관절각 제한 (deg). 시뮬레이터의 기계적 가동 범위와 구분합니다."""
    config = json.loads(package_resource('robot_limits.json').read_text())
    limits = np.asarray(config['position'], float)
    if config['units'] != 'deg' or config['joint_order'] != [f'joint_{i}' for i in range(1, 7)] or \
            limits.shape != (6, 2) or not np.isfinite(limits).all() or (limits[:, 0] >= limits[:, 1]).any():
        raise ValueError('robot_limits.json must contain six ordered joint angle limits in degrees')
    return limits


def nearest_turn(joints, reference):
    """관절각(deg)을 각각 360도 단위로 옮겨 reference에 가장 가까운 값으로 (컨트롤러 제한 안에서만). 컨트롤러 IK가
    -7 대신 353처럼 한 바퀴 돌린 값을 줘도 관절이 한 바퀴 돌지 않게 함"""
    joints, limits = np.asarray(joints, float), joint_limits()
    turns = joints+360.*np.round((np.asarray(reference, float)-joints)/360.)
    return np.where((turns >= limits[:, 0]) & (turns <= limits[:, 1]), turns, joints)


def check_joint_limits(joints, label='Joint target'):
    """전송 직전에도 범위 초과를 차단합니다. 값을 잘라 목표 자세를 바꾸지 않습니다."""
    path = np.asarray(joints, float).reshape(-1, 6)
    limits = joint_limits()
    invalid = np.argwhere(~np.isfinite(path) | (path < limits[:, 0]-1e-6) | (path > limits[:, 1]+1e-6))
    if len(invalid):
        row, axis = invalid[0]
        raise ValueError(f'{label}: J{axis+1} {path[row, axis]:.3f} deg outside controller limits '
                         f'[{limits[axis, 0]:g}, {limits[axis, 1]:g}] at waypoint {row}')


def spin(node, threads=4):
    """Spin a node in a background MultiThreadedExecutor (service calls wait on futures from other threads)."""
    from rclpy.executors import MultiThreadedExecutor
    executor = MultiThreadedExecutor(num_threads=threads)
    executor.add_node(node)
    Thread(target=executor.spin, daemon=True).start()
    return executor


def pose_matrix(x, y, z, rx, ry, rz):
    """Controller TCP pose in mm/ZYZ degrees -> base <- TCP, translation in mm."""
    from scipy.spatial.transform import Rotation
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('ZYZ', [rx, ry, rz], degrees=True).as_matrix()
    matrix[:3, 3] = x, y, z
    return matrix


class CameraGeometry:
    """All perception geometry uses meters; ROS legacy payloads are converted to mm at publication."""
    def __init__(self, gripper_camera=None):
        self.gripper_camera = np.eye(4) if gripper_camera is None else np.array(gripper_camera, float, copy=True)
        self.gripper_camera[:3, 3] /= 1000

    def base_camera(self, pose):
        if pose is None:
            return np.eye(4)  # camera-only viewer has no robot-base pose
        base_tcp = pose_matrix(*pose)
        base_tcp[:3, 3] /= 1000
        return base_tcp @ self.gripper_camera

    @staticmethod
    def pixel_to_camera(u, v, z, intrinsics):
        fx, fy, cx, cy = intrinsics
        return np.stack([(u-cx)*z/fx, (v-cy)*z/fy, z], axis=-1)

    def mask_to_base(self, depth, mask, intrinsics, pose):
        v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
        points = self.pixel_to_camera(u, v, depth[v, u], intrinsics)
        camera = self.base_camera(pose)
        return points @ camera[:3, :3].T + camera[:3, 3]

    def tcp_for_camera(self, camera):
        from scipy.spatial.transform import Rotation
        tcp = camera @ np.linalg.inv(self.gripper_camera)
        return np.r_[tcp[:3, 3]*1000, Rotation.from_matrix(tcp[:3, :3]).as_euler('ZYZ', degrees=True)].tolist()


def approach_view(points, base_camera, intrinsics, fill=.7, near=.35):
    """Upright optical pose containing every supplied category-bound corner."""
    fx, fy, cx, cy = intrinsics
    low, high = points.min(0), points.max(0)
    center = (low+high)/2
    z = center-base_camera[:3, 3]
    z /= np.linalg.norm(z)
    up = np.array([0., 0., 1.])
    y = (up@z)*z-up
    if np.linalg.norm(y) < 1e-6:
        y = base_camera[:3, 1] - (base_camera[:3, 1]@z)*z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    r = points-center
    fit = max((abs(r@x)*fx/(fill*cx)-r@z).max(), (abs(r@y)*fy/(fill*cy)-r@z).max())
    camera = np.eye(4)
    camera[:3, :3] = np.column_stack([x, y, z])
    camera[:3, 3] = center-max(near, fit)*z
    return camera, center


def observation_view(points, intrinsics, shape, direction, near=.35, fill=.7):
    """Center the individual object's 3D bounds on the optical axis and fit them inside the image."""
    points = np.asarray(points, float)
    direction = np.asarray(direction, float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all()
            or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0
            or not np.isfinite(near) or near <= 0 or not 0 < fill < 1):
        raise ValueError('Centered observation needs finite points, direction, positive distance and 0 < fill < 1')
    fx, fy, cx, cy = intrinsics
    height, width = shape
    borders = np.array([min(cx, width-1-cx), min(cy, height-1-cy)]) * fill
    if min(fx, fy, *borders) <= 0:
        raise ValueError('Camera intrinsics must place the principal point inside the image')
    center = (points.min(0)+points.max(0))/2
    z = direction/np.linalg.norm(direction)
    y = (np.array([0., 0., 1.]) @ z)*z-np.array([0., 0., 1.])
    if np.linalg.norm(y) < 1e-6:
        raise ValueError('Observation direction must not be vertical')
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    r = points-center
    distance = max(near-(r@z).min(), (abs(r@x)*fx/borders[0]-r@z).max(),
                   (abs(r@y)*fy/borders[1]-r@z).max())
    camera = np.eye(4)
    camera[:3, :3] = np.column_stack([x, y, z])
    camera[:3, 3] = center-distance*z
    return camera


def orbit_views(center, camera, steps=8):
    """Small constant-radius excursions, each starting at the original optical pose.

    Interpolate roll as well as position so an off-center target never causes an
    instantaneous wrist rotation. Each excursion is returned along the same path.
    """
    from scipy.spatial.transform import Rotation, Slerp
    center = np.asarray(center, float)
    up = np.array([0., 0., 1.])
    offset = camera[:3, 3]-center
    across = np.cross(offset, up)
    if np.linalg.norm(across) < 1e-6:
        across = camera[:3, 0].copy()
    across /= np.linalg.norm(across)
    for name, axis, angle in ((f'yaw+{ORBIT_YAW:g}', up, ORBIT_YAW), (f'pitch+{ORBIT_PITCH:g}', across, ORBIT_PITCH),
                              (f'yaw-{ORBIT_YAW:g}', up, -ORBIT_YAW), (f'pitch-{ORBIT_PITCH:g}', across, -ORBIT_PITCH)):
        poses = []
        for fraction in np.linspace(0, 1, steps+1)[1:]:
            moved = Rotation.from_rotvec(axis*np.radians(angle)*fraction).apply(offset)
            z = -moved/np.linalg.norm(moved)
            y = (up @ z)*z-up
            if np.linalg.norm(y) < 1e-6:
                y = camera[:3, 1]-(camera[:3, 1] @ z)*z
            y /= np.linalg.norm(y)
            upright = np.column_stack([np.cross(y, z), y, z])
            rotation = Slerp([0, 1], Rotation.from_matrix([camera[:3, :3], upright]))([fraction]).as_matrix()[0]
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rotation, center+moved
            poses.append(pose)
        yield name, poses


def continuous_orbit_views(center, camera, route='full', steps=48, scale=1.):
    """A smooth closed optical path; keep the target at its original image position."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation
    yaw, pitch = ORBIT_YAW*scale, ORBIT_PITCH*scale
    routes = {
        'full': [(0, 0), (yaw, 0), (0, pitch), (-yaw, 0), (0, -pitch), (yaw, 0), (0, 0)],
        'right_up': [(0, 0), (yaw, 0), (yaw, pitch), (0, pitch), (0, 0)],
        'left_up': [(0, 0), (-yaw, 0), (-yaw, pitch), (0, pitch), (0, 0)],
        'right_down': [(0, 0), (yaw, 0), (yaw, -pitch), (0, -pitch), (0, 0)],
        'left_down': [(0, 0), (-yaw, 0), (-yaw, -pitch), (0, -pitch), (0, 0)]}
    angles = np.radians(routes[route])
    curve = CubicSpline(np.linspace(0, 1, len(angles)), angles, bc_type='clamped')
    up = np.array([0., 0., 1.])
    offset = camera[:3, 3]-center
    across = np.cross(offset, up)
    if np.linalg.norm(across) < 1e-6:
        across = camera[:3, 0].copy()
    across /= np.linalg.norm(across)
    for yaw, pitch in curve(np.linspace(0, 1, steps+1)):
        rotate = Rotation.from_rotvec(up*yaw)*Rotation.from_rotvec(across*pitch)
        pose = np.eye(4)
        pose[:3, :3] = rotate.as_matrix() @ camera[:3, :3]
        pose[:3, 3] = center+rotate.apply(offset)
        yield pose


class JointHistory:
    """Stamped actual joint positions in radians; interpolate only between nearby measurements."""
    def __init__(self, max_gap=.05):
        self.samples = deque(maxlen=4000)
        self.condition = Condition()
        self.max_gap_ns = int(max_gap*1e9)

    def add(self, stamp_ns, joints):
        q = np.asarray(joints, float)
        if stamp_ns <= 0 or q.shape != (6,) or not np.isfinite(q).all():
            return
        with self.condition:
            if self.samples and stamp_ns < self.samples[-1][0]:
                self.samples.clear()  # a ROS clock reset must not mix epochs
            if self.samples and stamp_ns == self.samples[-1][0]:
                return
            self.samples.append((int(stamp_ns), q.copy()))
            self.condition.notify_all()

    def callback(self, message):
        indices = []
        for name in JOINTS:
            found = [i for i, value in enumerate(message.name) if value == name or value.endswith('_'+name)]
            if len(found) != 1 or found[0] >= len(message.position):
                return
            indices.append(found[0])
        stamp = int(message.header.stamp.sec)*1_000_000_000+int(message.header.stamp.nanosec)
        self.add(stamp, np.asarray(message.position)[indices])

    def at(self, stamp_ns, timeout=.1):
        deadline = time.monotonic()+timeout
        with self.condition:
            while not self.samples or self.samples[-1][0] < stamp_ns:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise ValueError('No joint-state sample after RGB-D exposure; frame omitted')
                self.condition.wait(remaining)
            times = [item[0] for item in self.samples]
            index = int(np.searchsorted(times, stamp_ns))
            if index < len(times) and times[index] == stamp_ns:
                return self.samples[index][1].copy(), 0
            if index == 0 or times[index]-times[index-1] > self.max_gap_ns:
                raise ValueError('RGB-D exposure has no close bracketing joint states; frame omitted')
            first, last = self.samples[index-1], self.samples[index]
            fraction = (stamp_ns-first[0])/(last[0]-first[0])
            return first[1]+fraction*(last[1]-first[1]), last[0]-first[0]


class ObservationRobot:
    """Blocking motion interface, with asynchronous controller calls when emergency integration is enabled."""
    def __init__(self, node, group, namespace='/dsr01/dsr_controller2/', motion_timeout=120.,
                 velocity=VELOCITY, acceleration=ACC, configure=True, emergency=False, role=None):
        """configure: 시작 시 tool/TCP 설정 (여러 노드가 함께 뜨면 supervisor 하나만 — 움직이는 중에는 설정 불가)."""
        from dsr_msgs2 import srv
        from vision_project import calibration
        self.node, self.group, self.srv = node, group, srv
        self.namespace = namespace.rstrip('/')+'/'
        self.motion_timeout = motion_timeout
        self.velocity, self.acceleration = float(velocity), float(acceleration)
        from vision_project.motion_gate import MotionGate
        self.gate = MotionGate(node, group, emergency, role)
        self.clients = {}
        for name, kind in (('aux_control/get_current_posx', srv.GetCurrentPosx),
                           ('aux_control/get_current_posj', srv.GetCurrentPosj),
                           ('aux_control/get_tool_force', srv.GetToolForce),
                           ('system/get_robot_mode', srv.GetRobotMode), ('system/set_robot_mode', srv.SetRobotMode),
                           ('motion/check_motion', srv.CheckMotion),
                           ('motion/fkin', srv.Fkin),
                           ('motion/ikin', srv.Ikin), ('motion/move_joint', srv.MoveJoint),
                           ('motion/move_line', srv.MoveLine),
                           ('motion/move_spline_joint', srv.MoveSplineJoint), ('motion/move_stop', srv.MoveStop),
                           ('tool/get_current_tool', srv.GetCurrentTool), ('tool/set_current_tool', srv.SetCurrentTool),
                           ('tcp/get_current_tcp', srv.GetCurrentTcp), ('tcp/set_current_tcp', srv.SetCurrentTcp)):
            self.clients[name] = node.create_client(kind, self.namespace+name, callback_group=group)
        if configure:
            self.configure_tool(calibration.TOOL_NAME, calibration.TCP_NAME)

    def set_mode(self, mode):
        # Check the setter result first: DRFL can cache a requested mode even when it rejects it.
        self.call('system/set_robot_mode', self.srv.SetRobotMode.Request(robot_mode=mode))
        if self.call('system/get_robot_mode', self.srv.GetRobotMode.Request()).robot_mode != mode:
            raise RuntimeError(f'Controller robot mode does not match requested mode {mode}')

    def configure_tool(self, tool, tcp):
        """Select registered tool/TCP in manual mode, then enter auto mode for motion."""
        if self.call('motion/check_motion', self.srv.CheckMotion.Request()).status != 0:
            raise RuntimeError('Robot must be stationary before tool/TCP initialization')
        mode = self.call('system/get_robot_mode', self.srv.GetRobotMode.Request()).robot_mode
        if mode not in (0, 1):
            raise RuntimeError(f'Cannot initialize tool/TCP in robot mode {mode}; expected manual or auto')
        settings = (('tool', tool, self.srv.GetCurrentTool, self.srv.SetCurrentTool),
                    ('tcp', tcp, self.srv.GetCurrentTcp, self.srv.SetCurrentTcp))
        pending = [(kind, name, get, put) for kind, name, get, put in settings
                   if self.call(f'{kind}/get_current_{kind}', get.Request()).info != name]
        if pending:
            if mode != 0:
                self.set_mode(0)
                mode = 0
            for kind, name, get, put in pending:
                self.call(f'{kind}/set_current_{kind}', put.Request(name=name))
            for kind, name, get, put in settings:
                if self.call(f'{kind}/get_current_{kind}', get.Request()).info != name:
                    raise RuntimeError(f'Controller did not activate {kind} {name!r}')
        if mode != 1:
            self.set_mode(1)

    def call(self, name, request, timeout=3., pick_generation=None):
        if name.startswith('motion/move_') and name != 'motion/move_stop':
            with self.gate.command(pick_generation):
                return self.controller_call(name, request, timeout)
        return self.controller_call(name, request, timeout)

    def controller_call(self, name, request, timeout):
        client = self.clients[name]
        if not client.wait_for_service(timeout_sec=timeout):
            raise TimeoutError(f'Controller service unavailable: {self.namespace+name}')
        future = client.call_async(request)
        deadline = time.monotonic()+timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(.005)
        if not future.done():
            raise TimeoutError(f'Controller response timed out: {name}')
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f'Controller rejected {name}')
        return response

    def pose(self):
        response = self.call('aux_control/get_current_posx', self.srv.GetCurrentPosx.Request(ref=0))
        return list(response.task_pos_info[0].data[:6])

    def joints(self):
        return np.array(self.call('aux_control/get_current_posj', self.srv.GetCurrentPosj.Request()).pos)

    def move(self, joints, speed=1.):
        """Joint move (deg); speed is a time scale like move_path: vel x speed, acc x speed^2"""
        check_joint_limits(joints, 'move_joint')
        request = self.srv.MoveJoint.Request(pos=list(map(float, joints)), vel=self.velocity*speed,
                                             acc=self.acceleration*speed**2, mode=0, sync_type=0, radius=0.)
        if self.gate.enabled:
            self.interruptible_motion('motion/move_joint', request, joints)
        else:
            self.call('motion/move_joint', request, timeout=self.motion_timeout)

    def move_line(self, pose):
        """Straight TCP move to a controller pose (mm, ZYZ deg); the controller can stop short near singularities."""
        request = self.srv.MoveLine.Request(pos=list(map(float, pose)), vel=list(LINE_VELOCITY), acc=list(LINE_ACC),
                                            time=0., radius=0., ref=0, mode=0, blend_type=0, sync_type=0)
        if self.gate.enabled:
            self.interruptible_motion('motion/move_line', request)
        else:
            self.call('motion/move_line', request, timeout=self.motion_timeout)
        self.reached(pose, REACHED)

    def interruptible_motion(self, name, request, target=None, pick_generation=None):
        """컨트롤러 콜백을 점유하지 않고, pause/resume을 허용하면서 같은 이동의 완료를 기다립니다."""
        if pick_generation is None and self.gate.phase == 'pick':
            pick_generation = self.gate.pick_generation
        self.gate.wait()
        self.gate.check_pick_generation(pick_generation)
        request.sync_type = 1
        started = self.gate.clock()
        moving, idle_since = False, None
        self.gate.set_motion(True)
        try:
            response = self.call(name, request, pick_generation=pick_generation)
            while True:
                self.gate.wait()
                self.gate.check_pick_generation(pick_generation)
                status = self.call('motion/check_motion', self.srv.CheckMotion.Request()).status
                self.gate.wait()  # 조회 중 pause가 발생했으면 완료로 오인하지 않습니다.
                self.gate.check_pick_generation(pick_generation)
                elapsed = self.gate.clock()-started
                moving = moving or status != 0
                idle_since = (elapsed if idle_since is None else idle_since) if status == 0 else None
                # pause 응답과 emergency 상태 메시지의 수신 순서가 달라도 정지를 완료로 오인하지 않습니다.
                if idle_since is not None and elapsed-idle_since >= .15 and (moving or elapsed >= .5):
                    error = 0. if target is None else np.max(np.abs(self.joints()-target))
                    self.gate.check_pick_generation(pick_generation)
                    if error > 1.:
                        raise RuntimeError(f'{name} stopped before its joint target; not advancing')
                    self.gate.wait()
                    self.gate.check_pick_generation(pick_generation)
                    return response
                if elapsed >= self.motion_timeout:
                    raise TimeoutError(f'Controller motion timed out: {name}')
                time.sleep(.02)
        except PickRestart:
            # 취소된 이전 집기 호출이 새 복귀 이동에 stop을 보내지 않도록 그대로 전달합니다.
            raise
        except BaseException:
            self.gate.check_pick_generation(pick_generation)
            self.stop_motion()
            raise
        finally:
            self.gate.set_motion(False)

    def reached(self, pose, tolerance):
        error = np.abs(np.subtract(self.pose()[:3], pose[:3])).max()
        if error > tolerance:
            raise RuntimeError(f'TCP stopped {error:.1f} mm from {np.round(pose[:3], 1).tolist()}')
        return error

    def ik_nearest(self, pose, min_elbow=20., min_wrist=10.):
        """Controller IK over 8 solution spaces -> joints (deg) nearest the current ones, or None. Each joint is first
        moved by whole turns to the value nearest the current one (no full J1/J4/J6 turn).
        Near-straight elbow/wrist and arm-behind/elbow-down solutions go last (pickplace_sam2 movejx rule)."""
        now, best = self.joints(), None
        azimuth = np.degrees(np.arctan2(pose[1], pose[0]))
        for space in range(8):
            try:
                q = np.array(self.call('motion/ikin', self.srv.Ikin.Request(
                    pos=list(map(float, pose)), sol_space=space, ref=0)).conv_posj, float)
            except RuntimeError:
                continue
            if len(q) == 6 and np.isfinite(q).all():
                q = nearest_turn(q, now)
            if len(q) != 6 or not np.isfinite(q).all() or (q < joint_limits()[:, 0]).any() or \
                    (q > joint_limits()[:, 1]).any():
                continue
            cost = abs(q-now).sum() + 1e4*(abs(q[2]) < min_elbow or abs(q[4]) < min_wrist) \
                + 1e3*(abs((q[0]-azimuth+180) % 360-180) > 90) + 500*(q[2] < 0)
            if best is None or cost < best[0]:
                best = cost, q
        return None if best is None else best[1]

    def move_pose(self, pose):
        """Joint-interpolated move to a controller pose (avoids straight-line singularities on long transfers)."""
        q = self.ik_nearest(pose)
        if q is None:
            raise RuntimeError(f'No controller IK solution for {np.round(pose[:3], 1).tolist()}')
        self.move(q)
        if self.reached(pose, 50.) > REACHED:
            self.move_line(pose)

    def move_path(self, radians, speed=1.):
        """Execute a phase in one spline, stopping only at its final waypoint (speed: time scale of vel/acc)."""
        path = np.asarray(radians, float).reshape(-1, 6)
        if not len(path) or not np.isfinite(path).all():
            raise ValueError('Joint path must contain finite waypoints')
        path = path[np.r_[True, abs(np.diff(path, axis=0)).max(1) > 1e-10]]
        if len(path) == 1:
            return self.move(np.degrees(path[0]), speed)
        future = self.start_spline(path, speed)
        deadline = self.gate.clock()+self.motion_timeout
        try:
            while not future.done():
                if self.gate.clock() >= deadline:
                    raise TimeoutError('Controller joint spline timed out')
                time.sleep(.005)
            self.finish_spline(future)
        except BaseException:
            if not future.done():
                self.stop_motion()
            raise

    def start_spline(self, radians, speed=1.):
        """One controller spline; the returned future completes at the end while RGB-D processing continues."""
        generation = self.gate.pick_generation if self.gate.phase == 'pick' else None
        from std_msgs.msg import Float64MultiArray
        path = np.asarray(radians, float).reshape(-1, 6)
        if not 2 <= len(path) <= 100 or not np.isfinite(path).all():
            raise ValueError('Joint spline requires 2-100 finite waypoints')
        from vision_project.planning import spline_samples
        check_joint_limits(np.degrees(spline_samples(path)[0]), 'move_spline_joint')
        client = self.clients['motion/move_spline_joint']
        if not client.wait_for_service(timeout_sec=3.):
            raise TimeoutError('Controller move_spline_joint service unavailable')
        request = self.srv.MoveSplineJoint.Request(
            pos=[Float64MultiArray(data=row.tolist()) for row in np.degrees(path)], pos_cnt=len(path),
            vel=[self.velocity*speed]*6, acc=[self.acceleration*speed**2]*6, time=0., mode=0, sync_type=0)
        self.gate.wait()
        if self.gate.enabled:
            # 외부 호출자는 기존과 같이 실제 경로가 끝났을 때 완료되는 Future를 받습니다.
            from rclpy.task import Future
            completed = Future()
            def execute():
                try:
                    completed.set_result(self.interruptible_motion('motion/move_spline_joint', request,
                                                                   np.degrees(path[-1]), generation))
                except BaseException as error:
                    completed.set_exception(error)
            Thread(target=execute, name='interruptible-spline', daemon=True).start()
            return completed
        return client.call_async(request)

    def finish_spline(self, future):
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError('Controller rejected motion/move_spline_joint')

    def stop_motion(self):
        self.call('motion/move_stop', self.srv.MoveStop.Request(stop_mode=2))

    def forward(self, radians):
        response = self.call('motion/fkin', self.srv.Fkin.Request(pos=np.degrees(radians).tolist(), ref=0))
        result = pose_matrix(*response.conv_posx)
        result[:3, 3] /= 1000
        return result

    def validate_model(self, kinematics, joints, pose=None):
        """Reject a TCP/kinematic convention mismatch before executing a planned motion."""
        expected = kinematics.base_tcp(joints) @ kinematics.pinch_controller
        actual = self.forward(joints) if pose is None else pose_matrix(*pose)
        if pose is not None:
            actual[:3, 3] /= 1000
        distance = np.linalg.norm(expected[:3, 3]-actual[:3, 3])
        cosine = (np.trace(expected[:3, :3].T @ actual[:3, :3])-1)/2
        angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        if not np.isfinite([distance, angle]).all() or distance*1000 > MODEL_POSITION_TOLERANCE_MM or \
                angle > MODEL_ROTATION_TOLERANCE_DEG:
            tcp_name = 'unavailable'
            try:
                tcp_name = self.call('tcp/get_current_tcp', self.srv.GetCurrentTcp.Request()).info
            except (AttributeError, RuntimeError, TimeoutError):
                pass
            source = 'controller_fkin' if pose is None else 'current_pose_and_joints'
            raise RuntimeError(f'M0609 model and controller TCP disagree: source={source}, '
                               f'position_error={distance*1000:.3f} mm, rotation_error={angle:.3f} deg, '
                               f'limits={MODEL_POSITION_TOLERANCE_MM:g} mm/{MODEL_ROTATION_TOLERANCE_DEG:g} deg, '
                               f'active_tcp={tcp_name}; joints_deg={np.round(np.degrees(joints), 3).tolist()}; '
                               f'model_tcp_mm_deg={np.round(task_pose(expected), 3).tolist()}; '
                               f'controller_tcp_mm_deg={np.round(task_pose(actual), 3).tolist()}; '
                               'verify GripperDA_v1 (237.5 mm) and joint frames')

    def validate_plan(self, kinematics, plan):
        path = np.vstack([plan.pre, plan.reach, plan.leave])
        check_joint_limits(np.degrees(path), 'Planned path')
        for joints in path:
            self.validate_model(kinematics, joints)

    def approach(self, points, intrinsics, geometry, validator=None, horizontal=False, allow_retreat=True):
        current, joints = geometry.base_camera(self.pose()), self.joints()
        desired, center = approach_view(points, current, intrinsics)
        if horizontal:
            direction = center-current[:3, 3]
            direction[2] = 0.
            desired = observation_view(points, intrinsics, (int(intrinsics[3]*2), int(intrinsics[2]*2)), direction)
        direction = desired[:3, 2]
        near = np.linalg.norm(center-desired[:3, 3])
        current_distance = np.linalg.norm(center-current[:3, 3])
        if not allow_retreat and near > current_distance+1e-6:
            raise RuntimeError(f'No controller IK solution without retreat: framing requires {near:.3f} m, '
                               f'current camera distance {current_distance:.3f} m')
        far = max(near, current_distance) if allow_retreat else current_distance
        failures = dict(controller_ik=0, joint_limits=0, collision=0)
        for distance in np.unique(np.r_[np.arange(near, far, .05), far]):
            desired[:3, 3] = center-distance*direction
            tcp = geometry.tcp_for_camera(desired)
            solutions = []
            for space in range(8):
                try:
                    response = self.call('motion/ikin', self.srv.Ikin.Request(pos=tcp, sol_space=space, ref=0))
                except RuntimeError:
                    failures['controller_ik'] += 1
                    continue
                q = np.array(response.conv_posj, float)
                if q.shape != (6,) or not np.isfinite(q).all():
                    failures['controller_ik'] += 1
                    continue
                if ((q < joint_limits()[:, 0]) | (q > joint_limits()[:, 1])).any():
                    failures['joint_limits'] += 1
                    continue
                if validator is not None and not validator(np.radians(q)):
                    failures['collision'] += 1
                    continue
                solutions.append(q)
            if solutions:
                print(f'Category approach: distance {distance:.3f} m (current {current_distance:.3f} m); '
                      f'{len(solutions)} valid IK solutions; '
                      f'rejections={failures}', flush=True)
                self.move(min(solutions, key=lambda q: abs(q-joints).max()))
                return float(distance)
        raise RuntimeError(f'No controller IK solution frames all category instances: {failures}')


# Planning TCP has +x toward the camera, +y along the jaws, +z toward the object.
# GripperDA_v1 is the controller flange frame translated 237.5 mm along flange +z.
BASE, FLANGE, TCP = 'base_link', 'link_6', 'rg2_pinch'
GRIPPER, GRIPPER_BASE = 'rg2_fingers_actuator', 'rg2_mount'
PADS = (('rg2_left_pad',), ('rg2_right_pad',))
JOINTS = tuple(f'joint_{i}' for i in range(1, 7))
ROBOT = package_resource('robot/doosan_m0609/m0609.mjcf')


def eased(start, end, fraction):
    return np.asarray(start)+(3*fraction**2-2*fraction**3)*(np.asarray(end)-start)


def matrix(rotation, position):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = np.asarray(rotation).reshape(3, 3), position
    return result


def task_pose(transform):
    from scipy.spatial.transform import Rotation
    return np.r_[transform[:3, 3]*1000,
                 Rotation.from_matrix(transform[:3, :3]).as_euler('ZYZ', degrees=True)].tolist()


def configure_camera(model, tcp_camera, prefixes=('',)):
    """Place camera collision geometry using the installed hand-eye calibration."""
    if tcp_camera is None:
        return
    import mujoco
    data = mujoco.MjData(model)
    for prefix in prefixes:
        mujoco.mj_kinematics(model, data)
        link = model.body(prefix+'wrist_camera_link').id
        optical = model.body(prefix+'wrist_camera_color_optical_frame').id
        site = model.site(prefix+TCP).id
        world_link = matrix(data.xmat[link], data.xpos[link])
        world_optical = matrix(data.xmat[optical], data.xpos[optical])
        world_tcp = matrix(data.site_xmat[site], data.site_xpos[site])
        parent = model.body_parentid[link]
        world_parent = matrix(data.xmat[parent], data.xpos[parent])
        desired = np.linalg.inv(world_parent) @ world_tcp @ tcp_camera @ np.linalg.inv(np.linalg.inv(world_link) @ world_optical)
        model.body_pos[link] = desired[:3, 3]
        mujoco.mju_mat2Quat(model.body_quat[link], desired[:3, :3].ravel())


def solve_ik(model, data, site, q, pos, R, iters=50):
    """Damped least-squares IK of the ARM joints from q toward the pose (pos, R) of `site` (both in the model's world
    frame); data is scratch MjData. Returns (joints, converged within 0.1 mm / 1 mrad)."""
    import mujoco
    joints = [model.joint(name) for name in JOINTS]
    qadr, dadr = [j.qposadr[0] for j in joints], [j.dofadr[0] for j in joints]
    lo, hi = np.array([j.range for j in joints]).T
    q = np.clip(np.array(q, dtype=float), lo, hi)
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


def home_lift(tf, height=HOME_LIFT):
    """Joint waypoints (rad) from HOME_J raising the TCP straight up along base Z by height mm (XY and orientation
    kept); the last one is the raised HOME pose (carry start after a grasp, basket search start)."""
    home = np.radians(HOME_J)
    tcp = tf.base_tcp(home)
    path, q = [home], home
    for fraction in np.linspace(0, 1, max(2, int(np.ceil(height/5.)))+1)[1:]:
        q, ok = solve_ik(tf.model, tf.data, tf.site, q, tcp[:3, 3]+[0., 0., fraction*height/1000], tcp[:3, :3], iters=100)
        if not ok or abs(q-path[-1]).max() > .3:
            raise ValueError(f'No IK for HOME +{height:g} mm')
        path.append(q)
    return np.array(path)


class ModelKinematics:
    """M0609/RG2 collision-model FK/IK, with an explicit controller-TCP conversion."""
    def __init__(self, geometry):
        import mujoco
        self.model = mujoco.MjModel.from_xml_path(str(ROBOT))
        # MJCF는 기계적 가동 범위입니다. IK에는 실기 펜던트의 실제 제한을 교집합으로 적용합니다.
        for name, configured in zip(JOINTS, np.radians(joint_limits())):
            joint = self.model.joint(name)
            joint.range[:] = [max(joint.range[0], configured[0]), min(joint.range[1], configured[1])]
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self.lo, self.hi = np.array([self.model.joint(name).range for name in JOINTS]).T
        self.site = self.model.site(TCP).id
        mujoco.mj_kinematics(self.model, self.data)
        controller = self.model.site('controller_tcp').id
        self.pinch_controller = np.linalg.inv(self.base_tcp(np.zeros(6))) @ matrix(
            self.data.site_xmat[controller], self.data.site_xpos[controller])
        self.tcp_camera = self.pinch_controller @ geometry.gripper_camera
        configure_camera(self.model, self.tcp_camera)

    def base_tcp(self, joints):
        import mujoco
        self.data.qpos[self.qadr] = joints
        mujoco.mj_kinematics(self.model, self.data)
        return matrix(self.data.site_xmat[self.site], self.data.site_xpos[self.site])

    def base_camera(self, joints):
        return self.base_tcp(joints) @ self.tcp_camera

    def controller_pose(self, tcp):
        return task_pose(tcp @ self.pinch_controller)

    def solve(self, base_camera, joints, starts=32):
        base_tcp = base_camera @ np.linalg.inv(self.tcp_camera)
        offsets = np.random.default_rng(0).normal(0., .6, (starts, 6))
        offsets[0] = 0.
        near = np.clip(joints+offsets, self.lo, self.hi)
        azimuth = np.arctan2(base_tcp[1, 3], base_tcp[0, 3])
        branches = []
        for base in (azimuth, (azimuth+2*np.pi) % (2*np.pi)-np.pi):
            for elbow in (-np.pi/2, np.pi/2):
                seed = np.array(joints, float, copy=True)
                seed[:3] = [base, 0., elbow]
                branches.append(np.clip(seed, self.lo, self.hi))
                seed[3:] = [(seed[3]+2*np.pi) % (2*np.pi)-np.pi, -seed[4],
                            (seed[5]+2*np.pi) % (2*np.pi)-np.pi]
                branches.append(np.clip(seed, self.lo, self.hi))
        solutions = []
        for seeds in (near, branches):
            for start in seeds:
                q, converged = solve_ik(self.model, self.data, self.site, start,
                                        base_tcp[:3, 3], base_tcp[:3, :3], iters=300)
                if converged:
                    turns = q + 2*np.pi*(np.floor((joints-q)/(2*np.pi)) + np.array([[0.], [1.]]))
                    change = np.where((turns >= self.lo) & (turns <= self.hi), abs(turns-joints), np.inf)
                    solutions.append(np.where(np.isfinite(change.min(0)), turns[change.argmin(0), np.arange(6)], q))
            if solutions:
                break
        return sorted(solutions, key=lambda q: abs(q-joints).max())
