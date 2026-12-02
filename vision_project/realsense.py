"""ROS aligned RGB-D source with timestamp pairing and explicit depth units."""
from collections import deque
from threading import Condition, Thread

import numpy as np
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


class ImgNode(Node):
    def __init__(self, max_skew=.05):
        super().__init__('vision_rgbd')
        self.bridge = CvBridge()
        self.condition = Condition()
        self.colors, self.depths = deque(maxlen=5), deque(maxlen=5)
        self.latest, self.intrinsics = None, None
        self.max_skew_ns = int(max_skew*1e9)
        self.subscriptions_rgbd = [
            self.create_subscription(Image, '/camera/color/image_raw', self.color_callback, 1),
            self.create_subscription(Image, '/camera/aligned_depth_to_color/image_raw', self.depth_callback, 1),
            self.create_subscription(CameraInfo, '/camera/color/camera_info', self.camera_info_callback, 1)]

    @staticmethod
    def stamp(message):
        return int(message.header.stamp.sec)*1_000_000_000+int(message.header.stamp.nanosec)

    def camera_info_callback(self, message):
        with self.condition:
            self.intrinsics = dict(fx=message.k[0], fy=message.k[4], ppx=message.k[2], ppy=message.k[5])
            self.condition.notify_all()

    def color_callback(self, message):
        frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8').copy()
        with self.condition:
            self.colors.append((self.stamp(message), frame))
            self.pair()

    def depth_callback(self, message):
        frame = np.asarray(self.bridge.imgmsg_to_cv2(message, desired_encoding='passthrough'), np.float32)
        if message.encoding.upper() in ('16UC1', 'MONO16'):
            frame = frame/1000
        elif message.encoding.upper() != '32FC1':
            self.get_logger().error(f'Unsupported aligned depth encoding: {message.encoding}')
            return
        frame = np.where(np.isfinite(frame) & (frame > 0), frame, 0)
        with self.condition:
            self.depths.append((self.stamp(message), frame))
            self.pair()

    def pair(self):
        if not self.colors or not self.depths:
            return
        stamp, color = self.colors[-1]
        depth_stamp, depth = min(self.depths, key=lambda item: abs(item[0]-stamp))
        if stamp and abs(stamp-depth_stamp) <= self.max_skew_ns and color.shape[:2] == depth.shape:
            self.latest = stamp, color, depth, depth_stamp
            self.condition.notify_all()


class RosCamera:
    """Keep subscriptions alive during inference and synchronous robot moves."""
    def __init__(self, max_skew=.05):
        self.node = ImgNode(max_skew=max_skew)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = Thread(target=self.executor.spin, name='rgbd-subscriptions', daemon=True)
        self.closed, self.last, self.stamp_ns = False, 0, 0
        self.thread.start()
        try:
            _, _, (self.frame, _) = self.read(timeout=15.)
        except Exception:
            self.close()
            raise

    def read(self, timeout=.1):
        with self.node.condition:
            ready = self.node.condition.wait_for(lambda: self.closed or (
                self.node.latest is not None and self.node.latest[0] > self.last and
                self.node.intrinsics is not None), timeout=timeout)
            if self.closed:
                raise TimeoutError('RGB-D source closed')
            if not ready:
                raise TimeoutError('No synchronized RGB-D frame available')
            stamp, color, depth, depth_stamp = self.node.latest
            self.last = self.stamp_ns = stamp
            self.depth_stamp_ns = depth_stamp
            self.intrinsics = self.node.intrinsics.copy()
            return stamp, stamp, (color.copy(), depth.copy())

    def close(self):
        with self.node.condition:
            self.closed = True
            self.node.condition.notify_all()
        self.executor.shutdown(timeout_sec=1.)
        self.thread.join(timeout=1.)
        self.node.destroy_node()
