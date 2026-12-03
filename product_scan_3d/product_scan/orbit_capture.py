"""Captures one view at a time from ROS 2, with the same checks as manual capture."""

import threading

import numpy as np
from scipy.spatial.transform import Rotation

from .capture import check_product
from .session import save_view, transform_points


def still(first, second):
    """Same camera frame and no motion between two samples."""
    shift = np.linalg.norm(first[1][:3, 3] - second[1][:3, 3])
    turn = Rotation.from_matrix(first[1][:3, :3].T @ second[1][:3, :3]).magnitude()
    return first[3] == second[3] and shift <= 0.001 and turn <= np.deg2rad(0.5)


class ViewSaver:
    """`camera.sample_after(stamp_ns)` -> (points, matrix, stamp_ns, frame)."""

    def __init__(
        self, camera, folder, settings, robot_model=None, attempts=2, log=print
    ):
        self.camera, self.folder, self.settings = camera, folder, settings
        self.robot_model, self.attempts, self.log = robot_model, attempts, log

    def __call__(self, view):
        for attempt in range(self.attempts):
            try:
                self.save()
                return True
            except ValueError as exc:
                self.log(f"  capture {attempt + 1}/{self.attempts} failed: {exc}")
        return False

    def save(self):
        first = self.camera.sample_after(self.camera.now())
        second = self.camera.sample_after(first[2] + 250_000_000)
        if not still(first, second):
            raise ValueError("Camera moved during the capture")
        points, matrix, stamp, frame = second
        snapshot, visible = None, points
        if self.robot_model is not None:
            from .robot_filter import keep_mask

            snapshot = self.robot_model.snapshot(
                self.settings.base_frame,
                stamp,
                lambda link: self.camera.link_pose(link, stamp),
            )
            visible = points[keep_mask(transform_points(points, matrix), snapshot)]
        check_product(visible, matrix, self.settings)
        name, count = save_view(
            self.folder,
            points,
            matrix,
            stamp,
            frame,
            self.settings,
            robot_snapshot=snapshot,
            rgbd_payload=(
                self.camera.payload_for(stamp)
                if hasattr(self.camera, "payload_for")
                else None
            ),
        )
        self.log(f"  saved {name.name}: {count} product ROI points")


# A new TF listener starts empty: the first capture can be a few ms older than the
# first transform it received. Such a capture is skipped for a newer one.
TF_START_RETRIES = 3


class CloudBeforeTf(ValueError):
    """The capture is older than every transform received so far."""

    def __init__(self, message, stamp_ns):
        super().__init__(message)
        self.stamp_ns = stamp_ns


class RosCamera:
    def __init__(self, settings):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from tf2_ros import Buffer, TransformListener

        self.settings = settings
        self.context = Context()
        rclpy.init(
            args=[],
            context=self.context,
            signal_handler_options=rclpy.signals.SignalHandlerOptions.NO,
        )
        self.node = rclpy.create_node("project2_orbit_capture", context=self.context)
        self.buffer = Buffer(node=self.node)
        self.listener = TransformListener(self.buffer, self.node)
        self.condition, self.latest = threading.Condition(), None
        self.node.create_subscription(
            PointCloud2, settings.topic, self._receive, qos_profile_sensor_data
        )
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.worker = threading.Thread(target=self.executor.spin, daemon=True)
        self.worker.start()

    def _receive(self, message):
        with self.condition:
            self.latest = message
            self.condition.notify_all()

    def close(self):
        self.executor.shutdown()
        self.context.try_shutdown()
        self.worker.join(timeout=3)
        self.node.destroy_node()

    def now(self):
        return self.node.get_clock().now().nanoseconds

    def _lookup(self, frame, stamp):
        from rclpy.duration import Duration
        from tf2_ros import ExtrapolationException, TransformException

        try:
            tf = self.buffer.lookup_transform(
                self.settings.base_frame, frame, stamp, timeout=Duration(seconds=2.0)
            ).transform
        except ExtrapolationException as exc:
            if "into the past" in str(exc):
                raise CloudBeforeTf(
                    f"No TF for {frame} yet: {exc}", stamp.nanoseconds
                ) from exc
            raise ValueError(f"No TF for {frame}: {exc}") from exc
        except TransformException as exc:
            raise ValueError(f"No TF for {frame}: {exc}") from exc
        t, q = tf.translation, tf.rotation
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        matrix[:3, 3] = [t.x, t.y, t.z]
        return matrix

    def link_pose(self, link, stamp_ns):
        from rclpy.time import Time

        if link == self.settings.base_frame:
            return np.eye(4)
        clock = self.node.get_clock().clock_type
        return self._lookup(link, Time(nanoseconds=stamp_ns, clock_type=clock))

    def sample_after(self, stamp_ns):
        """Points, base_from_camera, stamp and frame of the first capture after stamp_ns."""
        for _ in range(TF_START_RETRIES):
            try:
                return self._sample_once(stamp_ns)
            except CloudBeforeTf as exc:
                stamp_ns, last = max(stamp_ns, exc.stamp_ns), exc
        raise ValueError(
            f"{last}. Every capture was older than the TF; "
            "check robot_state_publisher and the clocks"
        )

    def _sample_once(self, stamp_ns):
        from rclpy.time import Time
        from sensor_msgs_py import point_cloud2

        def fresh():
            return (
                self.latest is not None
                and Time.from_msg(self.latest.header.stamp).nanoseconds > stamp_ns
            )

        with self.condition:
            if not self.condition.wait_for(fresh, timeout=5.0):
                raise ValueError("No fresh cloud. Check topic and ROS clock")
            message = self.latest
        frame = self.settings.camera_frame or message.header.frame_id
        if not frame:
            raise ValueError("PointCloud2 has no optical frame")
        clock = self.node.get_clock().clock_type
        stamp = Time.from_msg(message.header.stamp, clock_type=clock)
        matrix = self._lookup(frame, stamp)
        points = point_cloud2.read_points_numpy(
            message, field_names=["x", "y", "z"], skip_nans=True
        )
        return points, matrix, stamp.nanoseconds, frame
