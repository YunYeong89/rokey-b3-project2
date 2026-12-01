"""Manual teaching capture: subscribes to ROS 2; sends no motion commands."""

import threading

import numpy as np
from scipy.spatial.transform import Rotation

from .session import open_session, product_surface_count, save_view


def check_product(points, matrix, settings):
    """Reject a capture that shows the table but hardly any of the product."""
    count = product_surface_count(points, matrix, settings)
    if count < settings.min_points_per_view:
        raise ValueError(
            f"Only {count} product surface samples (need {settings.min_points_per_view}). "
            "Move the camera back (about 250 mm or more from the product) or check the ROI"
        )
    return count


def record(folder, settings, robot_urdf=None, robot_padding_m=0.005, robot_tf_prefix="", product=None):
    # Lazy imports allow the offline pipeline to run on a computer without ROS.
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.duration import Duration
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from tf2_ros import Buffer, TransformListener, TransformException

    robot_model = None
    if robot_urdf:
        from .robot_filter import RobotModel
        robot_model = RobotModel(robot_urdf, robot_padding_m)
    folder = open_session(folder, settings, product)
    rclpy.init()
    node = rclpy.create_node("project2_scan_capture")
    buffer = Buffer(node=node)
    listener = TransformListener(buffer, node)
    condition = threading.Condition()
    latest = None

    def receive(message):
        nonlocal latest
        with condition:
            latest = message
            condition.notify_all()

    subscription = node.create_subscription(
        PointCloud2, settings.topic, receive, qos_profile_sensor_data
    )
    def spin():
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    worker = threading.Thread(target=spin, daemon=True)
    worker.start()

    def sample_after(stamp_ns):
        def available():
            return latest is not None and Time.from_msg(latest.header.stamp).nanoseconds > stamp_ns

        with condition:
            if not condition.wait_for(available, timeout=5.0):
                raise ValueError("No fresh cloud. Check topic and ROS clock")
            message = latest
        source = settings.camera_frame or message.header.frame_id
        if not source or not message.header.frame_id:
            raise ValueError("PointCloud2 has no optical frame")
        stamp = Time.from_msg(message.header.stamp, clock_type=node.get_clock().clock_type)
        tf = buffer.lookup_transform(settings.base_frame, source, stamp,
                                     timeout=Duration(seconds=2.0)).transform
        t, q = tf.translation, tf.rotation
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        matrix[:3, 3] = [t.x, t.y, t.z]
        return message, matrix, stamp.nanoseconds, source

    print(f"Session: {folder}; topic={settings.topic}; BASE={settings.base_frame}")
    if product is not None:
        print(f'Product: {product.id} ({product.name}); reference dimensions {product.dimensions_mm} mm')
    print("Move using teach pendant, stop fully. s + Enter = capture; q + Enter = finish.")
    if robot_model:
        print(f"Robot filter: {len(robot_model.links)} collision links; "
              f"padding {robot_padding_m * 1000:g} mm. Geometry and timestamped TF will be saved.")
    try:
        while rclpy.ok():
            try:
                command = input("scan> ").strip().lower()
            except EOFError:
                break
            if command == "q":
                break
            if command != "s":
                continue
            try:
                first = sample_after(node.get_clock().now().nanoseconds)
                second = sample_after(first[2] + 250_000_000)
                translation = np.linalg.norm(first[1][:3, 3] - second[1][:3, 3])
                rotation = Rotation.from_matrix(first[1][:3, :3].T @ second[1][:3, :3]).magnitude()
                if first[3] != second[3] or translation > 0.001 or rotation > np.deg2rad(0.5):
                    raise ValueError("Camera moved; stop the robot before capturing")
                cloud, matrix, stamp_ns, source = second
                points = point_cloud2.read_points_numpy(cloud, field_names=["x", "y", "z"],
                                                        skip_nans=True)
                snapshot = None
                check_points = points
                if robot_model:
                    from .robot_filter import keep_mask
                    from .session import transform_points

                    def lookup(link):
                        frame = robot_tf_prefix + link
                        if frame == settings.base_frame:
                            return np.eye(4)
                        tf = buffer.lookup_transform(
                            settings.base_frame, frame,
                            Time.from_msg(cloud.header.stamp, clock_type=node.get_clock().clock_type),
                            timeout=Duration(seconds=1.0)).transform
                        pose = np.eye(4)
                        pose[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
                        pose[:3, :3] = Rotation.from_quat([
                            tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w]).as_matrix()
                        return pose

                    snapshot = robot_model.snapshot(settings.base_frame, stamp_ns, lookup)
                    keep = keep_mask(transform_points(points, matrix), snapshot)
                    check_points = points[keep]
                    print(f"Robot filter: removed {len(points) - len(check_points):,} points")
                check_product(check_points, matrix, settings)
                filename, count = save_view(folder, points, matrix, stamp_ns, source, settings,
                                           robot_snapshot=snapshot)
                print(f"Saved {filename.name}: {count} product ROI points")
            except (ValueError, TransformException, AssertionError) as exc:
                print(f"Capture skipped: {exc}")
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
        worker.join(timeout=3.0)
        listener.unregister()
        node.destroy_subscription(subscription)
        node.destroy_node()
