"""Empty-basket geometry, shared-model service and configuration persistence; no ROS/device/weights."""
import json
from pathlib import Path
import sys
import tempfile
from threading import Lock, RLock, Thread
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Message:
    def __init__(self, **fields):
        self.__dict__.update(fields)


def stub(name, **fields):
    module = ModuleType(name)
    module.__dict__.update(fields)
    sys.modules[name] = module


stub('rclpy')
stub('rclpy.utilities', remove_ros_args=lambda argv: argv)
stub('rclpy.callback_groups', ReentrantCallbackGroup=object)
stub('rclpy.executors', MultiThreadedExecutor=object, SingleThreadedExecutor=object)
stub('rclpy.node', Node=object)
stub('rclpy.qos', qos_profile_sensor_data=None)
stub('rclpy.action', ActionServer=object, CancelResponse=SimpleNamespace(ACCEPT=1),
     GoalResponse=SimpleNamespace(ACCEPT=1, REJECT=0))
stub('std_msgs'); stub('std_msgs.msg', String=Message, Float64MultiArray=Message)
stub('std_srvs'); stub('std_srvs.srv', Trigger=object)
stub('sensor_msgs'); stub('sensor_msgs.msg', Image=object, CameraInfo=object, JointState=object)
stub('cv_bridge', CvBridge=object)

from vision_project.basket import basket_location
from vision_project.model_loader import load_sam3
from vision_project.place import Place, PlacePlanner, load_config
from vision_project.robot import CameraGeometry, HOME_J
from vision_project.worker import Worker


def frame():
    mask = np.zeros((80, 100), bool)
    mask[20:60, 25:75] = True
    depth = np.ones(mask.shape)
    result = SimpleNamespace(masks=mask[None], scores=np.array([.9]), prompts=np.array([0]))
    config = SimpleNamespace(cell=5., support_tol=10., min_support_ratio=.7, yaw=0.,
                             basket_prompts=['white bag'], center=None,
                             view_joints=[0.]*6, size=[200., 200.], auto_locate=True, settle=0.)
    return config, result, depth, (200., 200., 49.5, 39.5), [0., 0., 1000., 0., 180., 0.]


class BasketTests(unittest.TestCase):
    def test_horizontal_floor_center_and_raised_rim(self):
        config, raw, depth, k, pose = frame()
        depth[20:23, 25:75] = .9
        depth[57:60, 25:75] = .9
        depth[20:60, 25:28] = .9
        depth[20:60, 72:75] = .9
        found = basket_location(raw, depth, k, pose, CameraGeometry(), config)
        np.testing.assert_allclose(found['center'], [0., 0., 0.], atol=.1)
        self.assertGreater(found['floor_support_ratio'], .7)
        self.assertIsNone(config.center)

    def test_coordinate_uses_robot_base_frame_and_mm(self):
        config, raw, depth, k, pose = frame()
        pose[:3] = [600., 50., 1050.]
        found = basket_location(raw, depth, k, pose, CameraGeometry(), config)
        np.testing.assert_allclose(found['center'], [600., 50., 50.], atol=.1)

    def test_no_mask_missing_depth_and_clutter_do_not_guess_a_floor(self):
        config, raw, depth, k, pose = frame()
        empty = SimpleNamespace(masks=raw.masks[:0], scores=raw.scores[:0], prompts=raw.prompts[:0])
        with self.assertRaisesRegex(ValueError, 'no SAM3 basket mask'):
            basket_location(empty, depth, k, pose, CameraGeometry(), config)
        with self.assertRaisesRegex(ValueError, 'interior depth'):
            basket_location(raw, np.zeros_like(depth), k, pose, CameraGeometry(), config)
        depth[20:33, 25:75], depth[33:46, 25:75], depth[46:60, 25:75] = .8, .9, 1.
        with self.assertRaisesRegex(ValueError, 'floor plane'):
            basket_location(raw, depth, k, pose, CameraGeometry(), config)

    def test_service_reuses_worker_segmenter_and_does_not_move_robot(self):
        config, raw, depth, k, pose = frame()
        worker = object.__new__(Worker)
        worker.job, worker.state, worker.node = None, 'idle', Mock()
        worker.node.get_clock.return_value.now.return_value.nanoseconds = 10
        worker.source = Mock()
        worker.source.read.return_value = 1, 11, (np.zeros((*depth.shape, 3), np.uint8), depth)
        worker.robot = Mock()
        worker.robot.pose.return_value = pose
        worker.robot.joints.return_value = config.view_joints
        worker.robot.call.return_value.status = 0
        worker.pipeline = SimpleNamespace(segmenter=Mock(), geometry=CameraGeometry())
        worker.pipeline.segmenter.detect.return_value = raw
        worker.camera_intrinsics = lambda: k
        response = worker.locate_basket(Message(command='locate_basket', payload=json.dumps(vars(config))), Message())
        self.assertTrue(response.accepted, response.message)
        np.testing.assert_allclose(json.loads(response.message)['center'], [0., 0., 0.], atol=.1)
        self.assertEqual(worker.pipeline.segmenter.detect.call_args.args[1], config.basket_prompts)
        worker.robot.move.assert_not_called()
        worker.job, worker.state = SimpleNamespace(kind='inventory'), 'inventory_count'
        self.assertFalse(worker.locate_basket(Message(command='locate_basket'), Message()).accepted)
        self.assertEqual(worker.pipeline.segmenter.detect.call_count, 1)
        worker.job, worker.state = None, 'idle'
        worker.robot.call.return_value.status = 1
        response = worker.locate_basket(Message(command='locate_basket', payload=json.dumps(vars(config))), Message())
        self.assertFalse(response.accepted)
        self.assertIn('stationary', response.message)
        self.assertEqual(worker.pipeline.segmenter.detect.call_count, 1)
        worker.robot.call.return_value.status = 0
        empty = SimpleNamespace(masks=raw.masks[:0], scores=raw.scores[:0], prompts=raw.prompts[:0])
        worker.pipeline.segmenter.detect.reset_mock()
        worker.pipeline.segmenter.detect.side_effect = [empty, raw]
        response = worker.locate_basket(Message(command='locate_basket', payload=json.dumps(vars(config))), Message())
        self.assertTrue(response.accepted, response.message)
        self.assertEqual(worker.pipeline.segmenter.detect.call_count, 2)
        retry = worker.pipeline.segmenter.detect.call_args
        self.assertEqual(retry.kwargs, dict(confidence=.3))
        self.assertEqual(retry.args[1], ['white bag'])
        worker.pipeline.segmenter.detect.side_effect = [empty, empty]
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', ROS_HOME=folder):
            response = worker.locate_basket(Message(command='locate_basket', payload=json.dumps(vars(config))), Message())
            self.assertFalse(response.accepted)
            self.assertIn('no SAM3 basket mask', response.message)
            self.assertTrue((Path(folder)/'vision_project'/'basket_debug.jpg').is_file())

    def test_untaught_view_is_detected_without_motion_and_motion_invalidates_result(self):
        config, raw, depth, k, pose = frame()
        config.view_joints = None
        worker = object.__new__(Worker)
        worker.job, worker.state, worker.node = None, 'idle', Mock()
        worker.node.get_clock.return_value.now.return_value.nanoseconds = 10
        worker.source = Mock()
        worker.source.read.return_value = 1, 11, (np.zeros((*depth.shape, 3), np.uint8), depth)
        worker.robot = Mock()
        worker.robot.pose.return_value = pose
        worker.robot.joints.return_value = [1., 2., 3., 4., 5., 6.]
        worker.robot.call.return_value.status = 0
        worker.pipeline = SimpleNamespace(segmenter=Mock(), geometry=CameraGeometry())
        worker.pipeline.segmenter.detect.return_value = raw
        worker.camera_intrinsics = lambda: k
        request = Message(command='locate_basket', payload=json.dumps(vars(config)))
        response = worker.locate_basket(request, Message())
        self.assertTrue(response.accepted, response.message)
        self.assertEqual(json.loads(response.message)['view_joints'], [1., 2., 3., 4., 5., 6.])
        worker.robot.move.assert_not_called()
        worker.robot.joints.side_effect = [[0.]*6, [3.]*6]
        response = worker.locate_basket(request, Message())
        self.assertFalse(response.accepted)
        self.assertIn('moved', response.message)
        self.assertFalse(worker.basket_localizing)

    def node(self, accepted=True, sim=False):
        config, _, _, _, _ = frame()
        node = object.__new__(Place)
        node.move_search_start = Mock()
        node.args = SimpleNamespace(config=Path('resource/place_sim.json') if sim else None, motion_timeout=1.)
        node.config, node.located = config, False
        node.RobotCommand = SimpleNamespace(Request=Message)
        found = dict(center=[600., 50., 5.], prompt='basket', score=.9, floor_support_ratio=.95,
                     view_joints=[1., 2., 3., 4., 5., 6.])
        reply = Message(accepted=accepted, message=json.dumps(found) if accepted else 'no basket mask')
        node.locate_client = Mock()
        node.locate_client.call_async.return_value = SimpleNamespace(done=lambda: True, result=lambda: reply)
        return node

    def test_center_persists_without_overwriting_taught_settings(self):
        node = self.node()
        path = Path(tempfile.mkdtemp())/'place.json'
        settings = dict(view_joints=[1., 2., 3., 4., 5., 6.], size=[300, 240], yaw=15.)
        path.write_text(json.dumps(settings))
        with patch('vision_project.place.USER_CONFIG', path):
            node.locate_basket()
        saved = json.loads(path.read_text())
        self.assertEqual(saved['center'], [600., 50., 5.])
        for name, value in settings.items():
            self.assertEqual(saved[name], value)
        self.assertTrue(node.located)
        self.assertEqual(node.config.center, saved['center'])

    def test_failed_localization_preserves_existing_coordinates(self):
        node = self.node(accepted=False)
        path = Path(tempfile.mkdtemp())/'place.json'
        path.write_text('{"center": [1, 2, 3]}')
        original = path.read_text()
        with patch('vision_project.place.USER_CONFIG', path), self.assertRaisesRegex(ValueError, 'no basket mask'):
            node.locate_basket()
        self.assertEqual(path.read_text(), original)
        self.assertIsNone(node.config.center)
        self.assertFalse(node.located)

    def test_search_learns_view_only_on_success(self):
        path = Path(tempfile.mkdtemp())/'place.json'
        node = self.node(accepted=False)
        node.config.view_joints = None
        with patch('vision_project.place.USER_CONFIG', path), self.assertRaises(ValueError):
            node.locate_basket()
        self.assertIsNone(node.config.view_joints)
        self.assertFalse(path.exists())
        node = self.node()
        node.config.view_joints = None
        node.robot, node.planner, node.move_empty = Mock(), Mock(), Mock()
        node.planner.basket_views.return_value = [np.zeros(6)]
        with patch('vision_project.place.USER_CONFIG', path):
            node.search_basket()
        node.move_empty.assert_not_called()
        saved = json.loads(path.read_text())
        self.assertEqual(saved['view_joints'], [1., 2., 3., 4., 5., 6.])
        self.assertEqual(node.config.view_joints, saved['view_joints'])
        self.assertEqual(node.config.center, saved['center'])

    def test_search_checks_moves_and_stops_after_first_success(self):
        node = self.node()
        node.robot, node.planner, node.move_empty, node.locate_basket = Mock(), Mock(), Mock(), Mock()
        views = [np.zeros(6), np.ones(6), np.ones(6)*2]
        node.planner.basket_views.return_value = views
        node.locate_basket.side_effect = [ValueError('Basket not localized: no SAM3 basket mask'), None]
        node.search_basket()
        self.assertEqual(node.locate_basket.call_count, 2)
        np.testing.assert_array_equal(node.move_empty.call_args.args[0], views[1])
        node.locate_basket.assert_called_with(current_view=True)
        node.locate_basket.reset_mock(side_effect=True)
        node.move_empty.reset_mock()
        node.locate_basket.side_effect = ValueError('worker unavailable')
        with self.assertRaisesRegex(ValueError, 'worker unavailable'):
            node.search_basket()
        node.move_empty.assert_not_called()

    def test_order_preparation_searches_only_until_basket_is_localized(self):
        node = self.node()
        node.lock, node.placed = Lock(), []
        node.search_basket, node.move_empty = Mock(), Mock()
        node.item = Mock(side_effect=ValueError('stop before item planning'))
        request = Message(new_bag=False, product_id='cola')
        node.prepare(request, Message())
        node.search_basket.assert_called_once()
        node.search_basket.reset_mock()
        node.located = True
        node.prepare(request, Message())
        node.search_basket.assert_not_called()
        request.new_bag = True
        node.prepare(request, Message())
        node.search_basket.assert_called_once()

    def test_search_views_raise_gaze_with_small_joint_changes(self):
        config = load_config(ROOT/'resource/place_sim.json')
        config.view_joints = None
        planner = PlacePlanner(config, CameraGeometry())
        start = [0., 0., 90., 0., 90., 90.]
        views = planner.basket_views(start)
        self.assertGreaterEqual(len(views), 3)
        before = planner.tf.base_camera(np.radians(start))[2, 2]
        raised = planner.tf.base_camera(np.radians(views[1]))[2, 2]
        self.assertGreaterEqual(raised, before-1e-9)
        for joints in views:
            self.assertLessEqual(np.max(abs(joints-np.asarray(start))), 15.+1e-6)

    def test_basket_search_start_is_home_plus_150mm_base_z_with_unchanged_orientation(self):
        config = load_config()
        planner = PlacePlanner(config, CameraGeometry())
        home = np.radians(HOME_J)
        transit, lift = planner.basket_start(home)
        before = planner.tf.base_tcp(home) @ planner.tf.pinch_controller
        after = planner.tf.base_tcp(lift[-1]) @ planner.tf.pinch_controller
        np.testing.assert_allclose(after[:3, 3]-before[:3, 3], [0., 0., .150], atol=.0002)
        np.testing.assert_allclose(after[:3, :3], before[:3, :3], atol=.001)
        poses = [planner.tf.base_tcp(q) @ planner.tf.pinch_controller for q in lift]
        np.testing.assert_allclose(np.array([pose[:2, 3] for pose in poses]),
                                   np.tile(before[:2, 3], (len(lift), 1)), atol=.0002)
        self.assertTrue(np.all(np.diff([pose[2, 3] for pose in poses]) >= -.0001))
        scene = planner.scene()
        scene.open(.11)
        self.assertTrue(planner.checked(scene, transit))
        self.assertTrue(planner.checked(scene, lift))

    def test_basket_search_lift_runs_at_configured_speed(self):
        node = object.__new__(Place)
        node.config = load_config()
        node.robot = Mock(joints=Mock(return_value=list(HOME_J)))
        node.planner = Mock(basket_start=Mock(return_value=('transit', 'lift')))
        Place.move_search_start(node)
        self.assertEqual(node.planner.execute.call_args_list[0].args, (node.robot, 'transit'))
        self.assertEqual(node.planner.execute.call_args_list[1].args, (node.robot, 'lift', 2.5))
        robot = SimpleNamespace(velocity=15., acceleration=5., clients={'motion/move_spline_joint': Mock()},
                                srv=SimpleNamespace(MoveSplineJoint=SimpleNamespace(Request=Message)))
        from vision_project.robot import ObservationRobot
        ObservationRobot.start_spline(robot, np.zeros((2, 6)), 2.5)
        request = robot.clients['motion/move_spline_joint'].call_async.call_args.args[0]
        self.assertEqual((request.vel[0], request.acc[0]), (37.5, 31.25))

    def test_search_aborts_before_detection_if_elevated_start_cannot_be_reached(self):
        node = self.node()
        node.move_search_start.side_effect = ValueError('No collision-free elevated view')
        node.locate_basket = Mock()
        with self.assertRaisesRegex(ValueError, 'No collision-free elevated view'):
            node.search_basket()
        node.locate_basket.assert_not_called()

    def test_launch_does_not_start_basket_detection_or_movement(self):
        interfaces = ModuleType('rokey_interfaces.srv')
        interfaces.PlaceItem = interfaces.PreparePlace = interfaces.RobotCommand = Message
        with patch.dict(sys.modules, {'rokey_interfaces.srv': interfaces}), \
                patch('vision_project.place.load_config', return_value=frame()[0]), \
                patch('vision_project.place.products', return_value={}), \
                patch('vision_project.place.rclpy.create_node', create=True), \
                patch('vision_project.place.spin'), patch('vision_project.place.ObservationRobot') as robot, \
                patch('vision_project.place.calibration.load'), patch('vision_project.place.CameraGeometry'), \
                patch('vision_project.place.PlacePlanner'):
            args = SimpleNamespace(config=None, products=None, robot_namespace='/robot/', motion_timeout=120.)
            node = Place(args)
            self.assertFalse(node.located)
            node.locate_client.call_async.assert_not_called()
            robot.return_value.joints.assert_not_called()
            robot.return_value.move.assert_not_called()

    def test_simulation_never_overwrites_real_place_json(self):
        node = self.node(sim=True)
        path = Path(tempfile.mkdtemp())/'place.json'
        path.write_text('{"center": [1, 2, 3]}')
        with patch('vision_project.place.USER_CONFIG', path):
            node.locate_basket()
        self.assertEqual(json.loads(path.read_text())['center'], [1, 2, 3])
        self.assertEqual(json.loads(path.with_name('place_sim.json').read_text())['center'], [600., 50., 5.])

    def test_unknown_center_allows_checked_taught_view_before_localization(self):
        config = load_config(ROOT/'resource/place_sim.json')
        config.center = None
        scene = PlacePlanner(config, CameraGeometry()).scene()
        self.assertIsNotNone(scene.table_geom)

    def test_shared_sam3_inference_is_serialized(self):
        detector = load_sam3().Sam3Detector.__new__(load_sam3().Sam3Detector)
        detector._lock = RLock()
        active, peak, guard, outputs = [0], [0], Lock(), []
        def detect(rgb, prompts):
            with guard:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(.02)
            with guard:
                active[0] -= 1
            return prompts[0]
        detector._detect = detect
        threads = [Thread(target=lambda label=label: outputs.append(detector.detect(None, [label])))
                   for label in ('basket', 'pepsi')]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(peak[0], 1)
        self.assertEqual(set(outputs), {'basket', 'pepsi'})

    def test_basket_confidence_override_restores_product_threshold_and_discards_cached_masks(self):
        detector = load_sam3().Sam3Detector.__new__(load_sam3().Sam3Detector)
        detector._lock = RLock()
        detector.processor = SimpleNamespace(confidence_threshold=.5)
        detector.processor.set_confidence_threshold = lambda value: setattr(detector.processor, 'confidence_threshold', value)
        detector._predictions = {'basket': 'old threshold result'}
        def detect(rgb, prompts):
            self.assertEqual(detector.processor.confidence_threshold, .3)
            self.assertFalse(detector._predictions)
            detector._predictions['basket'] = 'low threshold result'
            raise RuntimeError('inference failed')
        detector._detect = detect
        with self.assertRaisesRegex(RuntimeError, 'inference failed'):
            detector.detect(None, ['basket'], confidence=.3)
        self.assertEqual(detector.processor.confidence_threshold, .5)
        self.assertFalse(detector._predictions)
        detector._detect = lambda rgb, prompts: detector.processor.confidence_threshold
        self.assertEqual(detector.detect(None, ['pepsi']), .5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
