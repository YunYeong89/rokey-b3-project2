"""Camera-only ROS detection: SAM2.1-small/DINOv3, FastSAM/DINOv3, or native SAM3."""
import json
import sys
from threading import Thread

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image
from std_msgs.msg import String

from vision_project.model_loader import load_grasp_clustering
from vision_project.perception import DetectionPipeline, create_parser, empty_payload
from vision_project.realsense import RosCamera

load_grasp_clustering()
InstructionStream = sys.modules['instruction'].InstructionStream


class ObjectDetector(InstructionStream):
    def __init__(self, args, geometry=None):
        self.initialize_stream(args)
        self.pipeline = DetectionPipeline(args, geometry)
        self.device = self.pipeline.device
        self.name = f'{args.model} + ROS detection'
        self.prompt_backend = 'SAM3 native text' if args.model == 'sam3' else f'DINOv3 + CLIP {args.clip_model}'
        self.node = rclpy.create_node(getattr(args, 'node_name', None) or
                                      ('detect_obj' if geometry is None else 'grasp_detection'))
        self.callback_group = ReentrantCallbackGroup()
        self.publisher = self.node.create_publisher(Image, 'detect_obj/image', 1)
        self.status_publisher = self.node.create_publisher(String, 'detect_obj/detections', 1)
        self.subscription = self.node.create_subscription(String, 'vision_project/instruction',
            lambda message: self._instructions.put(message.data.strip()), 10, callback_group=self.callback_group)
        self.bridge = CvBridge()
        self.result = empty_payload(frame='camera_optical' if geometry is None else 'robot_base')
        self.updated = 0.
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self.executor_thread = Thread(target=self.executor.spin, name='detection-services', daemon=True)
        self.executor_thread.start()

    def open_source(self):
        print('Source: aligned ROS RGB-D topics.', flush=True)
        continuous = self.args.grasp and self.args.orbit and self.args.orbit_mode == 'continuous'
        return RosCamera(max_skew=.01 if continuous else .05)

    def set_instruction(self, text):
        self.pipeline.set_instruction(text)

    def camera_intrinsics(self):
        k = self.source.intrinsics
        return k['fx'], k['fy'], k['ppx'], k['ppy']

    def publish(self, overlay, payload):
        import time
        self.result = payload
        self.updated = time.monotonic()
        self.publisher.publish(self.bridge.cv2_to_imgmsg(overlay, encoding='bgr8'))
        self.status_publisher.publish(String(data=json.dumps(payload)))

    def process(self, frame):
        bgr, depth = frame
        intrinsics = self.camera_intrinsics()
        result = self.pipeline.single(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth, intrinsics)
        payload = self.pipeline.payload(result, depth, intrinsics, None)
        overlay = self.pipeline.render(bgr, result)
        self.publish(overlay, payload)
        return overlay, f'{result.stage}: {len(result.masks)} objects, {payload["clusters"]} groups'

    def run(self):
        try:
            if not self.args.headless:
                return super().run()
            self.source = self.open_source()
            Thread(target=self._read_input, name='instruction-input', daemon=True).start()
            print(f'{self.name} on {self.device}; publishing /detect_obj/image.', flush=True)
            try:
                self._infer()
            except KeyboardInterrupt:
                pass
            finally:
                self.stop.set()
                self.source.close()
            if self.error is not None:
                raise RuntimeError('Detection inference failed') from self.error
        finally:
            self.executor.shutdown(timeout_sec=1.)
            self.executor_thread.join(timeout=1.)
            self.node.destroy_node()


def parse_args():
    parser = create_parser()
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    if args.scan or args.grasp or args.pick:
        parser.error('Use the detection executable for robot scan and category approach.')
    return args


def main():
    args = parse_args()
    rclpy.init()
    try:
        ObjectDetector(args).run()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
