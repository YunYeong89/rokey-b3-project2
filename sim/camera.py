"""Wrist RealSense D435i: 640x480 color and depth aligned to color at 15 Hz, shown with OpenCV
and published to shared memory (RgbdShm) for the vision side (vision/bridge.py).

Rendering and the OpenCV windows run in a spawned process: on macOS mjpython keeps the main
thread for the MuJoCo viewer, and OpenCV windows need a main thread of their own.
"""
import multiprocessing
import os
import signal
import time

import cv2
import mujoco
import numpy as np

from sim.teleop import JOINTS, shared_block

WIDTH, HEIGHT = 640, 480
RATE = 15.0               # Hz of simulation time
DEPTH_RANGE = (0.1, 2.0)  # m, colormap span of the depth window
SHM_NAME = 'ur_vision_rgbd'
CALIBRATION_ENV = 'UR_VISION_CAMERA_CALIBRATION'  # .npy 4x4 mm: controller TCP <- color optical (real hand-eye)


def focal_px(model, camera):
    """(fx, fy) in pixels of a camera defined by focalpixel/sensorsize/resolution."""
    c = model.camera(camera).id
    return model.cam_intrinsic[c][:2] / model.cam_sensorsize[c] * model.cam_resolution[c]


def mount_camera(model, path=None):
    """Move wrist_camera_link (the D435i body with both optical frames) so that the color optical frame sits at the
    Doosan controller TCP GripperDA_v1 (link_6 + 237.5 mm along z) times the calibration in UR_VISION_CAMERA_CALIBRATION
    (e.g. the real robot's T_gripper2camera.npy, mm). Without one the model's own mount stays."""
    path = path or os.environ.get(CALIBRATION_ENV)
    if not path:
        return
    calibration = np.load(path).astype(float)
    calibration[:3, 3] /= 1000
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    def pose(body):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = data.xmat[body].reshape(3, 3), data.xpos[body]
        return T
    link = model.body('wrist_camera_link').id
    tcp = pose(model.body('link_6').id)
    tcp[:3, 3] += tcp[:3, 2] * 0.2375
    link_optical = np.linalg.inv(pose(link)) @ pose(model.body('wrist_camera_color_optical_frame').id)
    local = np.linalg.inv(pose(model.body_parentid[link])) @ tcp @ calibration @ np.linalg.inv(link_optical)
    model.body_pos[link] = local[:3, 3]
    mujoco.mju_mat2Quat(model.body_quat[link], local[:3, :3].ravel())


def camera_pose(model, data, camera):
    """4x4 pose in the base (world) frame of the camera's OpenCV optical frame (x right, y down, z forward)."""
    c = model.camera(camera).id
    pose = np.eye(4)
    pose[:3, :3] = data.cam_xmat[c].reshape(3, 3) * (1, -1, -1)  # MuJoCo camera: y up, looks along -z
    pose[:3, 3] = data.cam_xpos[c]
    return pose


class RealSenseNoise:
    """RealSense D435 depth error model, modified from Cognicore sensors/depth_to_cloud_node.py
    (https://github.com/Mythical633/Cognicore, Apache-2.0).

    Depth Z -> stereo disparity d = f*B/Z, quantised to 1/subpixel px (depth banding), plus Gaussian
    disparity noise (error grows ~Z^2), back to Z. Pixels on depth steps and a random fraction drop out.
    Changes from the original: NumPy only (no ROS), no-data pixels are 0 like a real RealSense instead
    of inf, depth outside depth_range is dropped, and f is the depth imager's focal length while the
    image itself stays aligned to color.
    """

    def __init__(self, focal, baseline=0.05, subpixel=8, disparity_sigma=0.09, edge_thresh=0.04,
                 random_drop=0.015, depth_range=(0.2, 8.0), seed=None):
        self.focal, self.baseline = focal, baseline        # px, m
        self.subpixel = subpixel                           # disparity steps per px
        self.disparity_sigma = disparity_sigma             # px
        self.edge_thresh = edge_thresh                     # m, depth step that punches a hole
        self.random_drop = random_drop                     # fraction of pixels
        self.depth_range = depth_range                     # m, valid D435 range
        self.rng = np.random.default_rng(seed)

    def __call__(self, depth):
        fb = self.focal * self.baseline
        disparity = np.round(fb / depth * self.subpixel) / self.subpixel
        disparity = np.maximum(disparity + self.rng.normal(0.0, self.disparity_sigma, depth.shape), 1e-3)
        noisy = (fb / disparity).astype(np.float32)
        gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
        gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
        near, far = self.depth_range
        noisy[(gx > self.edge_thresh) | (gy > self.edge_thresh) | (depth < near) | (depth > far)
              | (self.rng.random(depth.shape) < self.random_drop)] = 0.0
        return noisy


class RgbdRenderer:
    """Offscreen color (uint8 RGB) and depth (float32, m along the optical axis, 0 = no data) of one camera.

    With noise on, depth goes through RealSenseNoise using the depth imager's focal length.
    """

    def __init__(self, model, camera='wrist_color', depth_camera='wrist_depth', width=WIDTH, height=HEIGHT,
                 noise=True):
        self.camera = camera
        self.color = mujoco.Renderer(model, height, width)
        self.depth = mujoco.Renderer(model, height, width)
        self.depth.enable_depth_rendering()
        self.noise = RealSenseNoise(focal_px(model, depth_camera)[0]) if noise else None

    def render(self, data):
        self.color.update_scene(data, self.camera)
        self.depth.update_scene(data, self.camera)
        depth = self.depth.render()
        return self.color.render(), self.noise(depth) if self.noise else depth

    def close(self):
        self.color.close()
        self.depth.close()


class RgbdShm:
    """Newest wrist RGB-D frame in shared memory, seqlock like the webcam FrameShm (odd seq = being written).

    Layout: int64[2] (seq, stamp_ns of simulation time)
    + float64[26] (fx, fy, cx, cy, 4x4 base<-optical pose from the simulation, 6 arm joints rad)
    + uint8 BGR (H, W, 3) + float32 depth m (H, W). The camera process creates it; readers attach by name.
    read()/capture()/close()/frame follow the RealSenseCamera interface of model/DINOv3/grasp_clustering.py.
    The joints play the role of the robot state read with a real frame (vision/TF.py turns them into the pose).
    """

    def __init__(self, name=SHM_NAME, create=False, width=WIDTH, height=HEIGHT):
        self.owner = create
        self.shm = shared_block(name, 224 + height * width * 7, create)
        buf = self.shm.buf
        self.header = np.ndarray(2, np.int64, buf)
        self.camera = np.ndarray(26, np.float64, buf, offset=16)
        self.frame = np.ndarray((height, width, 3), np.uint8, buf, offset=224)
        self.depth = np.ndarray((height, width), np.float32, buf, offset=224 + height * width * 3)
        self.intrinsics, self.pose, self.joints, self.stamp = None, None, None, None  # of the last frame read

    def write(self, stamp_ns, bgr, depth, intrinsics, pose, joints):
        self.header[0] += 1  # odd: writing
        self.frame[:] = bgr
        self.depth[:] = depth
        self.camera[:4] = intrinsics
        self.camera[4:20] = pose.ravel()
        self.camera[20:] = joints
        self.header[1] = stamp_ns
        self.header[0] += 1  # even: done

    def read(self, timeout=None):
        """(frame_id, stamp_ns, (BGR, depth m)) of the newest complete frame; also sets intrinsics, pose, joints and
        stamp (s of simulation time)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            seq = int(self.header[0])
            if seq > 0 and seq % 2 == 0:
                bgr, depth, camera, stamp = self.frame.copy(), self.depth.copy(), self.camera.copy(), int(self.header[1])
                if seq == self.header[0]:
                    self.intrinsics, self.pose, self.joints = camera[:4], camera[4:20].reshape(4, 4), camera[20:]
                    self.stamp = stamp * 1e-9
                    return seq // 2, stamp, (bgr, depth)
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('No complete simulation frame available.')
            time.sleep(0.001)

    def capture(self):
        """One (BGR, depth m) frame, like RealSenseCamera.capture."""
        return self.read(timeout=5.0)[2]

    def close(self):
        del self.header, self.camera, self.frame, self.depth  # release buffer views before closing
        self.shm.close()
        if self.owner:
            self.shm.unlink()


def depth_image(depth, near=DEPTH_RANGE[0], far=DEPTH_RANGE[1]):
    """Colormap metric depth for display: near is red, far is blue, no data is black."""
    scaled = np.clip((far - depth) / (far - near), 0.0, 1.0)
    image = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[depth <= 0] = 0
    return image


def latest(connection):
    """Block for the next state, then skip to the newest one queued behind it (None = stop)."""
    state = connection.recv()
    while state is not None and connection.poll():
        state = connection.recv()
    return state


def show(model_path, camera, noise, windows, states):
    """Child process: render every received (time, qpos), publish it to RgbdShm and, with windows on,
    refresh the color and depth windows (off when vision/detect_obj.py shows the camera instead).

    The windows sit side by side and stay on top: this process never becomes the active app,
    so without that they open stacked and behind the MuJoCo viewer or the terminal.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # terminal Ctrl+C hits the whole group; the parent stops us via the pipe
    model = mujoco.MjModel.from_xml_path(model_path)
    mount_camera(model)
    data = mujoco.MjData(model)
    rgbd = RgbdRenderer(model, camera, noise=noise)
    intrinsics = (*focal_px(model, camera), (WIDTH - 1) / 2, (HEIGHT - 1) / 2)  # principal point at the image center
    arm = [model.joint(name).qposadr[0] for name in JOINTS]
    shm = RgbdShm(create=True)
    names = ('D435i color', 'D435i depth') if windows else ()
    for i, name in enumerate(names):
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(name, i * WIDTH, 0)
        cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 1)
    try:
        while (state := latest(states)) is not None:
            stamp, data.qpos[:] = state
            mujoco.mj_forward(model, data)
            color, depth = rgbd.render(data)
            bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            shm.write(round(stamp * 1e9), bgr, depth, intrinsics, camera_pose(model, data, camera), data.qpos[arm])
            if names:
                cv2.imshow(names[0], bgr)
                cv2.imshow(names[1], depth_image(depth))
                cv2.waitKey(1)
    finally:
        shm.close()
        rgbd.close()
        cv2.destroyAllWindows()


class CameraWindows:
    """Owns the render/display process and sends it (time, qpos) once per 1/RATE s of simulation time."""

    def __init__(self, model_path, camera='wrist_color', noise=True, windows=True):
        context = multiprocessing.get_context('spawn')
        receiver, self.sender = context.Pipe(duplex=False)
        self.process = context.Process(target=show, args=(str(model_path), camera, noise, windows, receiver),
                                       daemon=True)
        self.process.start()
        self.frame = -1

    def update(self, data):
        frame = int(data.time * RATE)
        if frame != self.frame:
            self.frame = frame
            self.sender.send((data.time, data.qpos.copy()))

    def close(self):
        self.sender.send(None)
        self.process.join(timeout=3)
