"""Package-local poses, calibrated RGB-D geometry and Doosan observation motion."""
import time

import numpy as np

ROBOT_ID, ROBOT_MODEL = 'dsr01', 'm0609'
SCAN_J = [-90.0, -54.91, 85.55, 0.0, 90.0, 90.0]
HOME_J = [0, 0, 90, 0, 90, 90]
VELOCITY, ACC = 24, 24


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


class ObservationRobot:
    """Controller services only: named observation poses and IK-based category framing, never gripping."""
    def __init__(self, node, group, namespace='/dsr01/dsr_controller2/', motion_timeout=120.):
        from dsr_msgs2 import srv
        from vision_project import calibration
        self.node, self.group, self.srv = node, group, srv
        self.namespace = namespace.rstrip('/')+'/'
        self.motion_timeout = motion_timeout
        self.clients = {}
        for name, kind in (('aux_control/get_current_posx', srv.GetCurrentPosx),
                           ('aux_control/get_current_posj', srv.GetCurrentPosj),
                           ('motion/ikin', srv.Ikin), ('motion/move_joint', srv.MoveJoint),
                           ('tool/set_current_tool', srv.SetCurrentTool), ('tcp/set_current_tcp', srv.SetCurrentTcp)):
            self.clients[name] = node.create_client(kind, self.namespace+name, callback_group=group)
        self.call('tool/set_current_tool', srv.SetCurrentTool.Request(name=calibration.TOOL_NAME))
        self.call('tcp/set_current_tcp', srv.SetCurrentTcp.Request(name=calibration.TCP_NAME))

    def call(self, name, request, timeout=3.):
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

    def move(self, joints):
        request = self.srv.MoveJoint.Request(pos=list(map(float, joints)), vel=float(VELOCITY), acc=float(ACC),
                                             mode=0, sync_type=0, radius=0.)
        self.call('motion/move_joint', request, timeout=self.motion_timeout)

    def approach(self, points, intrinsics, geometry):
        current, joints = geometry.base_camera(self.pose()), self.joints()
        desired, center = approach_view(points, current, intrinsics)
        direction = desired[:3, 2]
        near = np.linalg.norm(center-desired[:3, 3])
        far = max(near, np.linalg.norm(center-current[:3, 3]))
        for distance in np.unique(np.r_[np.arange(near, far, .05), far]):
            desired[:3, 3] = center-distance*direction
            tcp = geometry.tcp_for_camera(desired)
            solutions = []
            for space in range(8):
                try:
                    response = self.call('motion/ikin', self.srv.Ikin.Request(pos=tcp, sol_space=space, ref=0))
                except RuntimeError:
                    continue
                q = np.array(response.conv_posj)
                if np.isfinite(q).all():
                    solutions.append(q)
            if solutions:
                self.move(min(solutions, key=lambda q: abs(q-joints).max()))
                return float(distance)
        raise RuntimeError('No controller IK solution frames all category instances')
