"""Camera -> TCP -> base transforms for the wrist D435i, and IK for a wanted camera pose.

configs/<robot>/calibration.json holds the fixed TCP <- camera transform (translation in m, 3x3 rotation):
TCP = the robot's TCP site (UR5e robotiq_pinch between the finger pads, M0609 rg2_pinch at the closed RG2
fingertips), camera = wrist_color optical frame (x right, y down, z forward; depth is aligned to it). With base <- TCP from the arm FK, a point the camera sees maps to the base frame as
    p_base = T_base_tcp(joints) @ T_tcp_camera @ p_camera

    python -m vision.TF --calibrate [--robot m0609]   # TCP <- camera from the robot model -> configs/<robot>/
    python -m vision.TF --pixel 320 240    # camera and base coordinates of a pixel in the running simulation
"""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # also allow `python vision/TF.py`
from sim import robot as selected  # noqa: E402
from sim.camera import RgbdShm, camera_pose  # noqa: E402
from sim.teleop import JOINTS, solve_ik  # noqa: E402

ROBOT = selected.MODEL  # its world frame is the robot base frame
CALIBRATION = selected.CALIBRATION
TCP, CAMERA = selected.TCP, selected.CAMERA


def transform(rotation, translation):
    """4x4 homogeneous transform from a rotation (3x3 or 9 values) and a translation."""
    T = np.eye(4)
    T[:3, :3] = np.reshape(rotation, (3, 3))
    T[:3, 3] = translation
    return T


def calibrate(robot=ROBOT, path=CALIBRATION):
    """Compute TCP <- camera from the robot model and write it; the mount is rigid, so any joint angles agree."""
    model = mujoco.MjModel.from_xml_path(str(robot))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    site = model.site(TCP).id
    tcp_camera = np.linalg.inv(transform(data.site_xmat[site], data.site_xpos[site])) @ camera_pose(model, data, CAMERA)
    rows = ',\n    '.join(json.dumps([round(float(v), 9) for v in row]) for row in tcp_camera[:3, :3])
    Path(path).write_text(
        '{\n'
        f'  "parent": "{TCP} (TCP)",\n'
        f'  "child": "{CAMERA} optical frame (x right, y down, z forward)",\n'
        f'  "translation": {json.dumps([round(float(v), 6) for v in tcp_camera[:3, 3]])},\n'
        f'  "rotation": [\n    {rows}\n  ]\n'
        '}\n')
    return tcp_camera


class TF:
    """base <- TCP from MuJoCo FK of the arm joints, TCP <- camera from calibration.json."""

    def __init__(self, calibration=CALIBRATION, robot=ROBOT):
        values = json.loads(Path(calibration).read_text())
        self.tcp_camera = transform(values['rotation'], values['translation'])
        self.model = mujoco.MjModel.from_xml_path(str(robot))
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.joint(name).qposadr[0] for name in JOINTS]
        self.lo, self.hi = np.array([self.model.joint(name).range for name in JOINTS]).T
        self.site = self.model.site(TCP).id

    def base_tcp(self, joints):
        """base <- TCP for the arm joints (rad, UR order base .. wrist 3)."""
        self.data.qpos[self.qadr] = joints
        mujoco.mj_kinematics(self.model, self.data)
        return transform(self.data.site_xmat[self.site], self.data.site_xpos[self.site])

    def base_camera(self, joints):
        """base <- camera optical frame."""
        return self.base_tcp(joints) @ self.tcp_camera

    def camera_to_base(self, points, joints):
        """Camera-frame points (..., 3) in m -> base-frame points (..., 3)."""
        T = self.base_camera(joints)
        return np.asarray(points) @ T[:3, :3].T + T[:3, 3]

    def mask_to_base(self, depth, mask, intrinsics, joints):
        """Base-frame points (N, 3) of the mask pixels with depth (0 = no data)."""
        v, u = np.nonzero(mask & (depth > 0))
        return self.camera_to_base(self.pixel_to_camera(u, v, depth[v, u], intrinsics), joints)

    def solve(self, base_camera, joints, starts=32):
        """IK solutions (rad) putting the camera optical frame at the 4x4 pose base_camera, smallest largest joint
        change first. Damped least-squares IK runs from the current joints and from starts - 1 fixed perturbations
        of them: from a folded pose like scan_pose the arm has to swing around, and one start alone often stalls.
        Each solution is shifted by whole turns to the angles nearest the current joints (most joints span +-2 pi)."""
        base_tcp = base_camera @ np.linalg.inv(self.tcp_camera)
        offsets = np.random.default_rng(0).normal(0.0, 0.6, (starts, 6))
        offsets[0] = 0.0
        solutions = []
        for start in np.clip(joints + offsets, self.lo, self.hi):
            q, converged = solve_ik(self.model, self.data, self.site, start, base_tcp[:3, 3], base_tcp[:3, :3],
                                    iters=300)
            if converged:  # of the two whole-turn shifts around the current joints, the nearer one within limits
                turns = q + 2 * np.pi * (np.floor((joints - q) / (2 * np.pi)) + np.array([[0.0], [1.0]]))
                change = np.where((turns >= self.lo) & (turns <= self.hi), np.abs(turns - joints), np.inf)
                solutions.append(np.where(np.isfinite(change.min(0)), turns[change.argmin(0), np.arange(6)], q))
        return sorted(solutions, key=lambda q: np.abs(q - joints).max())

    @staticmethod
    def pixel_to_camera(u, v, depth, intrinsics):
        """Pixels (u, v) with depth along the optical axis (m) -> camera-frame points (..., 3).
        intrinsics = (fx, fy, cx, cy) of the color image the depth is aligned to."""
        fx, fy, cx, cy = intrinsics
        z = np.asarray(depth, dtype=float)
        return np.stack([(np.asarray(u) - cx) * z / fx, (np.asarray(v) - cy) * z / fy, z], axis=-1)


def main():
    parser = argparse.ArgumentParser(description='TCP <- camera calibration and camera -> base coordinates.')
    selected.add_argument(parser)
    parser.add_argument('--calibrate', action='store_true',
                        help='Compute TCP <- camera from the robot model and write calibration.json.')
    parser.add_argument('--pixel', type=int, nargs=2, metavar=('U', 'V'),
                        help='Pixel of the running simulation frame to express in the camera and base frames.')
    args = parser.parse_args()
    if not (args.calibrate or args.pixel):
        parser.print_help()
    if args.calibrate:
        T = calibrate()
        print(f'Saved {CALIBRATION.name}: TCP <- camera translation {T[:3, 3].round(4).tolist()} m')
    if args.pixel:
        u, v = args.pixel
        source = RgbdShm()
        depth = source.read(timeout=5.0)[2][1]
        window = depth[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]  # no-data pixels are 0
        if not (window > 0).any():
            sys.exit(f'No valid depth around pixel ({u}, {v}).')
        z = float(np.median(window[window > 0]))
        tf = TF()
        point = tf.pixel_to_camera(u, v, z, source.intrinsics)
        base = tf.camera_to_base(point, source.joints)
        print(f'pixel ({u}, {v}) depth {z:.3f} m -> camera {point.round(4).tolist()} m -> base {base.round(4).tolist()} m')
        source.close()


if __name__ == '__main__':
    main()
