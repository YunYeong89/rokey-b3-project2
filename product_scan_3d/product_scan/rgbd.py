"""RGB-D capture format and calibrated projection; no ROS imports needed offline."""

from dataclasses import dataclass
import json
from pathlib import Path
import tomllib

import numpy as np

from .session import transform_points, validate_transform


def opencv():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError('RGB-D needs OpenCV: python -m pip install -e ".[rgbd]"') from exc
    return cv2


@dataclass(frozen=True)
class RgbdSettings:
    color_topic: str = '/camera/camera/color/image_raw'
    depth_topic: str = '/camera/camera/depth/image_rect_raw'
    color_info_topic: str = '/camera/camera/color/camera_info'
    depth_info_topic: str = '/camera/camera/depth/camera_info'
    max_skew_ms: float = 20.0
    depth_scale_m: float = .001
    min_depth_m: float = .10
    max_depth_m: float = 2.0
    grabcut_iterations: int = 5
    silhouette_tolerance_px: float = 6.0

    def __post_init__(self):
        if not all(isinstance(v, str) and v.startswith('/') for v in
                   (self.color_topic, self.depth_topic, self.color_info_topic, self.depth_info_topic)):
            raise ValueError('RGB-D topics must be absolute ROS topic names')
        numbers = [self.max_skew_ms, self.depth_scale_m, self.min_depth_m,
                   self.max_depth_m, self.silhouette_tolerance_px]
        if not np.isfinite(numbers).all() or min(numbers) <= 0 or self.max_skew_ms > 100:
            raise ValueError('Invalid RGB-D scale, time tolerance or geometry')
        if self.min_depth_m >= self.max_depth_m or not 1 <= self.grabcut_iterations <= 20:
            raise ValueError('Invalid RGB-D range or GrabCut iterations')


def load_rgbd_settings(path):
    with Path(path).open('rb') as stream:
        return RgbdSettings(**tomllib.load(stream)['rgbd'])


def decode_image(message, depth=False):
    """Handle ROS row padding and byte order without cv_bridge/NumPy ABI coupling."""
    encoding = message.encoding.lower()
    if depth:
        formats = {'16uc1': ('u2', 1), '32fc1': ('f4', 1)}
    else:
        formats = {'rgb8': ('u1', 3), 'bgr8': ('u1', 3), 'rgba8': ('u1', 4), 'bgra8': ('u1', 4)}
    if encoding not in formats:
        raise ValueError(f'Unsupported {"depth" if depth else "color"} encoding: {encoding}')
    dtype, channels = formats[encoding]
    dtype = np.dtype(('>' if message.is_bigendian else '<') + dtype)
    width, height, step = int(message.width), int(message.height), int(message.step)
    if min(width, height) <= 0 or step < width * channels * dtype.itemsize or len(message.data) != height * step:
        raise ValueError('Malformed ROS Image dimensions, step or data length')
    result = np.ndarray((height, width, channels), dtype=dtype, buffer=bytes(message.data),
                        strides=(step, channels * dtype.itemsize, dtype.itemsize)).astype(dtype.newbyteorder('='))
    if depth:
        return result[:, :, 0].copy()
    result = result[:, :, :3]
    return (result[:, :, ::-1] if encoding.startswith('bgr') else result).copy()


def camera_info(message, rectified=False):
    if message.roi.width or message.roi.height or message.binning_x > 1 or message.binning_y > 1:
        raise ValueError('Cropped/binned CameraInfo is unsupported; use full-resolution camera topics')
    k = np.asarray(message.k, float).reshape(3, 3)
    d = np.asarray(message.d, float)
    model = message.distortion_model
    if rectified:
        p = np.asarray(message.p, float).reshape(3, 4)
        if not np.allclose(np.asarray(message.r).reshape(3, 3), np.eye(3), atol=1e-6):
            raise ValueError('Depth rectification rotation needs an explicit optical frame transform')
        if not np.allclose(p[:, 3], 0):
            raise ValueError('Depth CameraInfo has a nonzero stereo projection offset')
        k, d, model = p[:, :3], np.zeros(5), 'plumb_bob'
    return validate_intrinsics(dict(width=int(message.width), height=int(message.height),
                                    k=k.tolist(), d=d.tolist(), model=model, rectified=rectified,
                                    original_camera_info=dict(
                                        k=np.asarray(message.k, float).tolist(),
                                        d=np.asarray(message.d, float).tolist(),
                                        r=np.asarray(message.r, float).tolist(),
                                        p=np.asarray(message.p, float).tolist(),
                                        distortion_model=message.distortion_model)))


def validate_intrinsics(info):
    k, d = np.asarray(info['k'], float), np.asarray(info['d'], float)
    if (k.shape != (3, 3) or d.ndim != 1 or not np.isfinite(k).all() or not np.isfinite(d).all()
            or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
            or abs(k[0, 1]) > 1e-9 or min(info['width'], info['height']) <= 0):
        raise ValueError('Invalid/un-calibrated RGB-D CameraInfo')
    if info['model'] not in ('', 'plumb_bob', 'rational_polynomial') or len(d) not in (0, 4, 5, 8, 12, 14):
        raise ValueError('Unsupported distortion model; use pinhole/plumb_bob camera streams')
    return info


def unproject(uv, z, info):
    cv2 = opencv()
    xy = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2),
                             np.array(info['k']), np.array(info['d'])).reshape(-1, 2)
    return np.c_[xy, np.ones(len(xy))] * np.asarray(z)[:, None]


def depth_points(depth, info, settings):
    if depth.shape != (info['height'], info['width']):
        raise ValueError('Depth image and CameraInfo dimensions differ')
    if depth.dtype == np.uint16:
        z = depth.astype(float) * settings.depth_scale_m
    elif depth.dtype == np.float32:
        z = depth.astype(float)  # REP-118: 32FC1 depth is already metres.
    else:
        raise ValueError('Depth image must be uint16 or float32')
    yy, xx = np.nonzero(np.isfinite(z) & (z >= settings.min_depth_m) & (z <= settings.max_depth_m))
    return unproject(np.c_[xx, yy], z[yy, xx], info)


def project(points, info):
    cv2 = opencv()
    points = np.asarray(points, float).reshape(-1, 3)
    positive = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-6)
    uv = np.full((len(points), 2), -1e6)
    if positive.any():
        uv[positive] = cv2.projectPoints(points[positive], np.zeros(3), np.zeros(3),
                                         np.array(info['k']), np.array(info['d']))[0].reshape(-1, 2)
    valid = positive & (uv[:, 0] >= 0) & (uv[:, 0] < info['width'] - .5) & (uv[:, 1] >= 0) & (uv[:, 1] < info['height'] - .5)
    return uv, valid


def payload_arrays(payload, stamp, frame):
    """Validate before saving; the session remains readable by the XYZ-only pipeline."""
    meta, rgb, depth = payload['meta'], np.asarray(payload['rgb']), np.asarray(payload['depth'])
    if meta.get('format') != 1 or meta['depth_stamp_ns'] != int(stamp) or meta['depth_frame'] != frame:
        raise ValueError('RGB-D payload belongs to another depth frame or timestamp')
    settings = RgbdSettings(**meta['capture_settings'])
    if abs(meta['color_stamp_ns'] - int(stamp)) > settings.max_skew_ms * 1e6:
        raise ValueError('RGB and Depth timestamps exceed the synchronization tolerance')
    for key in ('color_info', 'depth_info'):
        validate_intrinsics(meta[key])
    c = meta['color_info']; d = meta['depth_info']
    if rgb.dtype != np.uint8 or rgb.shape != (c['height'], c['width'], 3):
        raise ValueError('Invalid RGB image')
    if depth.dtype not in (np.uint16, np.float32) or depth.shape != (d['height'], d['width']):
        raise ValueError('Invalid native depth image')
    validate_transform(meta['color_from_depth'])
    validate_transform(meta['base_from_color'])
    if not isinstance(meta['color_frame'], str) or not meta['color_frame']:
        raise ValueError('Missing color optical frame')
    return dict(rgb_image=rgb, depth_image=depth,
                rgbd_json=json.dumps(meta, allow_nan=False))


def read_payload(view):
    if not {'rgb_image', 'depth_image', 'rgbd_json'}.issubset(view.keys()):
        raise ValueError('No RGB-D images in this capture; record a new session with --rgbd-config')
    payload = dict(rgb=np.asarray(view['rgb_image']), depth=np.asarray(view['depth_image']),
                   meta=json.loads(str(view['rgbd_json'])))
    payload_arrays(payload, int(view['stamp_ns']), str(view['camera_frame']))
    return payload


def color_zbuffer(payload):
    meta = payload['meta']; info = meta['color_info']
    points = depth_points(payload['depth'], meta['depth_info'], RgbdSettings(**meta['capture_settings']))
    color_points = transform_points(points, meta['color_from_depth'])
    uv, valid = project(color_points, info)
    pix = np.rint(uv[valid]).astype(int)
    z = np.full((info['height'], info['width']), np.inf)
    np.minimum.at(z, (pix[:, 1], pix[:, 0]), color_points[valid, 2])
    # Fill only tiny rasterization gaps, keeping a foreground z-buffer at discontinuities.
    return opencv().erode(z.astype(np.float32), np.ones((3, 3), np.uint8))


def paired_messages(depths, colors, after_ns, tolerance_ns, stamp):
    pairs = [(d, c) for d in depths for c in colors
             if min(stamp(d), stamp(c)) > after_ns and abs(stamp(d) - stamp(c)) <= tolerance_ns]
    return max(pairs, key=lambda p: (stamp(p[0]), -abs(stamp(p[0]) - stamp(p[1])))) if pairs else None
