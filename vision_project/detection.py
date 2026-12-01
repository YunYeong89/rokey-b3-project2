"""Detection-only robot flow: local home/scan poses -> category approach -> stage 2.

--scan enables observation motion. No gripper commands or grasp plans are constructed.
Without --scan the existing /get_grasp_positions service detects at the current pose.
"""
import json
import sys
from queue import Empty, SimpleQueue
import time

import cv2
import rclpy
from rclpy.utilities import remove_ros_args
from std_srvs.srv import Trigger

from vision_project import calibration
from vision_project.detect_obj import ObjectDetector
from vision_project.perception import create_parser, empty_payload
from vision_project.robot import CameraGeometry, HOME_J, SCAN_J, ObservationRobot


class GraspDetector(ObjectDetector):
    """Keep the legacy service while returning detection coordinates, never grasp poses."""
    def __init__(self, args):
        super().__init__(args, CameraGeometry(calibration.load()))
        self.commands = SimpleQueue()
        self.state = 'start' if args.scan else 'detecting'
        self.fresh_after_ns = 0
        self.robot = ObservationRobot(self.node, self.callback_group, args.robot_namespace, args.motion_timeout)
        self.services = [
            self.node.create_service(Trigger, 'get_detections', self.get_detections, callback_group=self.callback_group),
            self.node.create_service(Trigger, 'get_grasp_positions', self.get_positions, callback_group=self.callback_group),
            self.node.create_service(Trigger, 'scan_objects', lambda request, response: self.queue('scan', response),
                                     callback_group=self.callback_group),
            self.node.create_service(Trigger, 'home_pose', lambda request, response: self.queue('home', response),
                                     callback_group=self.callback_group)]

    def queue(self, command, response):
        self.commands.put(command)
        response.success, response.message = True, f'{command} observation motion queued'
        return response

    def set_instruction(self, text):
        super().set_instruction(text)
        if self.args.scan:
            self.state = 'start'
            self.result = empty_payload('moving')

    def settle_after_motion(self, state):
        self.fresh_after_ns = self.node.get_clock().now().nanoseconds+int(self.args.settle*1e9)
        self.state = state

    def process(self, frame):
        bgr, depth = frame
        try:
            while True:
                try:
                    command = self.commands.get_nowait()
                except Empty:
                    break
                if command == 'scan':
                    self.args.scan = True
                self.state = 'start' if command == 'scan' else 'home'
            if self.state in ('start', 'home'):
                home_only = self.state == 'home'
                self.publish(bgr, empty_payload('moving_home'))
                self.robot.move(HOME_J)
                if not home_only:
                    self.publish(bgr, empty_payload('moving_scan'))
                    self.robot.move(SCAN_J)
                self.settle_after_motion('home_ready' if home_only else 'scan')
                return bgr, 'Waiting for a fresh settled RGB-D frame'
            if self.source.stamp_ns < self.fresh_after_ns:
                return bgr, 'Waiting for a fresh settled RGB-D frame'
            if self.state in ('waiting', 'home_ready', 'error'):
                if self.state == 'home_ready':
                    self.publish(bgr, empty_payload('home_ready'))
                return bgr, f'{self.state}: type an English instruction or request /scan_objects'
            pose = self.robot.pose()
            intrinsics = self.camera_intrinsics()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if self.state == 'scan':
                result = self.pipeline.scan(rgb, depth, intrinsics, pose)
                self.state = 'select' if self.pipeline.instruction else 'waiting'
                payload = self.pipeline.payload(result, depth, intrinsics, pose)
                payload.update(ready=False, state=self.state)
            elif self.state == 'select':
                points, corners, scores = self.pipeline.select_category()
                self.pipeline.set_region(points, self.pipeline.geometry.base_camera(pose))
                self.publish(bgr, empty_payload('approaching_category'))
                distance = self.robot.approach(corners, intrinsics, self.pipeline.geometry)
                print(f'Category {self.pipeline.parent}: observation distance {distance:.3f} m; scores {scores}', flush=True)
                self.settle_after_motion('fine')
                return bgr, 'Category approach finished; waiting for a fresh frame'
            elif self.state == 'fine':
                result = self.pipeline.fine(rgb, depth, intrinsics, pose)
                payload = self.pipeline.payload(result, depth, intrinsics, pose)
            elif self.state == 'detecting':
                result = self.pipeline.single(rgb, depth, intrinsics, pose)
                payload = self.pipeline.payload(result, depth, intrinsics, pose)
            else:
                return bgr, f'{self.state}: type an English instruction or request /scan_objects'
            payload['robot_tcp_mm_zyz_deg'] = list(pose)
            overlay = self.pipeline.render(bgr, result)
            self.publish(overlay, payload)
            return overlay, f'{self.state}: {len(result.masks)} detections, {payload["clusters"]} groups'
        except (ValueError, RuntimeError, TimeoutError) as error:
            self.state = 'error'
            payload = empty_payload('error')
            payload['error'] = str(error)
            self.publish(bgr, payload)
            print(f'Detection stopped: {error}', flush=True)
            return bgr, str(error)

    def get_detections(self, request, response):
        response.success = bool(self.result['ready']) and time.monotonic()-self.updated < 3.
        response.message = json.dumps(self.result)
        return response

    def get_positions(self, request, response):
        requested = time.monotonic()
        while (not self.stop.is_set() and self.updated < requested and self.state in ('detecting', 'fine')
               and time.monotonic()-requested < 10.):
            time.sleep(.02)
        self.get_detections(request, response)
        response.success = response.success and self.updated >= requested and self.result['clusters'] == 1
        if not response.success:
            payload = dict(self.result)
            payload.update(clusters=0, targets={}, target_points=[], ready=False)
            response.message = json.dumps(payload)
        return response


def parse_args():
    return create_parser().parse_args(remove_ros_args(sys.argv)[1:])


def main():
    args = parse_args()
    rclpy.init()
    try:
        GraspDetector(args).run()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
