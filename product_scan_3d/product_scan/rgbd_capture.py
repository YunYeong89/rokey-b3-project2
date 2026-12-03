"""Stationary, synchronized native depth/RGB capture. Sends no motion commands."""

from collections import deque
from dataclasses import asdict
import threading

import numpy as np
from scipy.spatial.transform import Rotation

from .rgbd import (camera_info, decode_image, depth_points, paired_messages,
                   payload_arrays, opencv)
from .orbit_capture import RosCamera, ViewSaver
from .session import open_session


class RgbdCamera(RosCamera):
    def __init__(self, settings, rgbd_settings, robot_tf_prefix=''):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, CameraInfo
        from tf2_ros import Buffer, TransformListener

        opencv()  # fail before opening a session or an automatic-motion capture
        self.settings, self.rgbd_settings = settings, rgbd_settings
        self.robot_tf_prefix = robot_tf_prefix
        self.context = Context()
        rclpy.init(args=[], context=self.context,
                    signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
        self.node = rclpy.create_node('project2_rgbd_capture', context=self.context)
        self.buffer = Buffer(node=self.node)
        self.listener = TransformListener(self.buffer, self.node)
        self.condition = threading.Condition()
        self.depths, self.colors = deque(maxlen=12), deque(maxlen=12)
        self.depth_info = self.color_info = None
        self.payloads = {}
        for topic, kind in ((rgbd_settings.depth_topic, 'depth'), (rgbd_settings.color_topic, 'color')):
            self.node.create_subscription(Image, topic, lambda m, k=kind: self._image(m, k), qos_profile_sensor_data)
        for topic, kind in ((rgbd_settings.depth_info_topic, 'depth'), (rgbd_settings.color_info_topic, 'color')):
            self.node.create_subscription(CameraInfo, topic, lambda m, k=kind: self._info(m, k), qos_profile_sensor_data)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.worker = threading.Thread(target=self.executor.spin, daemon=True)
        self.worker.start()

    @staticmethod
    def stamp(message):
        return int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)

    def _image(self, message, kind):
        with self.condition:
            (self.depths if kind == 'depth' else self.colors).append(message)
            self.condition.notify_all()

    def _info(self, message, kind):
        with self.condition:
            setattr(self, kind + '_info', message)
            self.condition.notify_all()

    def link_pose(self, link, stamp_ns):
        if link == self.settings.base_frame:
            return np.eye(4)
        return super().link_pose(self.robot_tf_prefix + link, stamp_ns)

    def sample_after(self, stamp_ns):
        from rclpy.time import Time

        def ready():
            return (self.depth_info is not None and self.color_info is not None
                    and paired_messages(self.depths, self.colors, stamp_ns,
                                        self.rgbd_settings.max_skew_ms * 1e6, self.stamp) is not None)
        with self.condition:
            if not self.condition.wait_for(ready, timeout=5.):
                raise ValueError('No synchronized fresh RGB/Depth/CameraInfo. Check topics, enable_color and enable_sync')
            depth_msg, color_msg = paired_messages(self.depths, self.colors, stamp_ns,
                                                    self.rgbd_settings.max_skew_ms * 1e6, self.stamp)
            depth_info_msg, color_info_msg = self.depth_info, self.color_info
        depth_frame, color_frame = depth_msg.header.frame_id, color_msg.header.frame_id
        if not depth_frame or not color_frame:
            raise ValueError('RGB/Depth Image needs an optical frame')
        if self.settings.camera_frame and self.settings.camera_frame != depth_frame:
            raise ValueError('RGB-D camera_frame must be empty or match the native depth optical frame')
        if depth_frame != depth_info_msg.header.frame_id or color_frame != color_info_msg.header.frame_id:
            raise ValueError('Image optical frames and CameraInfo frames differ')
        depth = decode_image(depth_msg, depth=True); rgb = decode_image(color_msg)
        d_info, c_info = camera_info(depth_info_msg, rectified=True), camera_info(color_info_msg)
        stamp = self.stamp(depth_msg); color_stamp = self.stamp(color_msg)
        clock = self.node.get_clock().clock_type
        depth_time = Time(nanoseconds=stamp, clock_type=clock)
        color_time = Time(nanoseconds=color_stamp, clock_type=clock)
        base_from_depth = self._lookup(depth_frame, depth_time)
        base_from_color = self._lookup(color_frame, color_time)
        # Same-time sensor transform, plus the actual color-time pose for motion validation.
        color_from_depth = np.linalg.inv(self._lookup(color_frame, depth_time)) @ base_from_depth
        difference = np.linalg.inv(base_from_color) @ base_from_depth @ np.linalg.inv(color_from_depth)
        if np.linalg.norm(difference[:3, 3]) > .001 or Rotation.from_matrix(difference[:3, :3]).magnitude() > np.deg2rad(.5):
            raise ValueError('Robot moved between RGB and Depth exposures')
        meta = dict(format=1, depth_stamp_ns=stamp, color_stamp_ns=color_stamp,
                    depth_frame=depth_frame, color_frame=color_frame,
                    depth_info=d_info, color_info=c_info, color_from_depth=color_from_depth.tolist(),
                    base_from_color=base_from_color.tolist(), capture_settings=asdict(self.rgbd_settings),
                    depth_encoding=depth_msg.encoding, color_encoding=color_msg.encoding,
                    stored_color_encoding='rgb8')
        payload = dict(meta=meta, rgb=rgb, depth=depth)
        payload_arrays(payload, stamp, depth_frame)
        points = depth_points(depth, d_info, self.rgbd_settings)
        self.payloads = {stamp: payload}
        return points, base_from_depth, stamp, depth_frame

    def payload_for(self, stamp):
        if stamp not in self.payloads:
            raise ValueError('RGB-D payload expired before saving; retry capture')
        return self.payloads[stamp]


def record_rgbd(folder, settings, rgbd_settings, robot_urdf=None, robot_padding_m=.005,
                robot_tf_prefix='', product=None):
    from .robot_filter import RobotModel

    robot = RobotModel(robot_urdf, robot_padding_m) if robot_urdf else None
    camera = RgbdCamera(settings, rgbd_settings, robot_tf_prefix)
    try:
        folder = open_session(folder, settings, product, rgbd=rgbd_settings)
        saver = ViewSaver(camera, folder, settings, robot)
        print(f'RGB-D session: {folder}; s + Enter = save, q + Enter = finish')
        while True:
            try:
                command = input('rgbd> ').strip().lower()
            except EOFError:
                break
            if command == 'q':
                break
            if command == 's':
                saver(None)
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
