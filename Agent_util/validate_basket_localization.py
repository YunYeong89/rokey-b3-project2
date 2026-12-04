"""Empty-basket geometry, shared-model service and configuration persistence; no ROS/device/weights."""
import itertools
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
stub('rclpy.qos', qos_profile_sensor_data=None, QoSProfile=Message,
     ReliabilityPolicy=SimpleNamespace(RELIABLE=1))
stub('rclpy.action', ActionServer=object, CancelResponse=SimpleNamespace(ACCEPT=1),
     GoalResponse=SimpleNamespace(ACCEPT=1, REJECT=0))
stub('std_msgs'); stub('std_msgs.msg', String=Message, Float64MultiArray=Message)
stub('std_srvs'); stub('std_srvs.srv', Trigger=object)
stub('sensor_msgs'); stub('sensor_msgs.msg', Image=object, CameraInfo=object, JointState=object,
                          CompressedImage=Message)
stub('cv_bridge', CvBridge=object)

from vision_project.basket import bag_rect, basket_location, norm_yaw
from vision_project.model_loader import load_sam3
from vision_project.place import Place, PlacePlanner, load_config
from vision_project.robot import CameraGeometry, HOME_J
from vision_project.worker import Worker


def scene(center=(600., 50.), yaw=30., outer=(220., 170.), camera_offset=(0., 0.), handle=False):
    """Synthetic top-down RGB-D of a box lined with a bag: floor 5 mm, rim 200 mm, table 0; camera 1 m above."""
    height, width, f = 240, 320, 300.
    k = (f, f, (width-1)/2, (height-1)/2)
    pose = [center[0]+camera_offset[0], center[1]+camera_offset[1], 1000., 0., 180., 0.]
    camera = CameraGeometry().base_camera(pose)
    v, u = np.mgrid[:height, :width]
    rays = np.stack([(u-k[2])/f, (v-k[3])/f, np.ones((height, width))], -1)
    a = np.radians(yaw)

    def local(depth):  # box frame (mm) where each pixel's ray meets the plane at this depth
        xyz = ((rays*depth) @ camera[:3, :3].T+camera[:3, 3])*1000
        dx, dy = xyz[..., 0]-center[0], xyz[..., 1]-center[1]
        return dx*np.cos(a)+dy*np.sin(a), -dx*np.sin(a)+dy*np.cos(a)

    def inside(depth, size, offset=0.):
        x, y = local(depth)
        return (abs(x-offset) <= size[0]/2) & (abs(y) <= size[1]/2)
    rim = inside(.8, outer)
    floor = inside(.995, (outer[0]-20, outer[1]-20))
    depth = np.where(rim, np.where(floor, .995, .8), 1.)
    mask = rim.copy()
    if handle:  # thin bag handle lying on the table beside the box
        mask |= inside(1., (80., 20.), outer[0]/2+40)
    result = SimpleNamespace(masks=mask[None], scores=np.array([.9]), prompts=np.array([0]))
    return result, depth, k, pose


def frame():
    config = load_config()
    config.view_joints, config.settle = [0.]*6, 0.
    return (config, *scene())


def frames(depth):
    """source.read: a new RGB-D frame with an increasing stamp on every call"""
    stamps = itertools.count(11)
    image = np.zeros((*depth.shape, 3), np.uint8)
    return lambda timeout=1.: (1, next(stamps), (image, depth))


class BasketTests(unittest.TestCase):
    def test_rectangle_center_yaw_and_floor_from_the_bag_outline(self):
        config, raw, depth, k, pose = frame()
        rect, mask = bag_rect(raw, depth, k, pose, CameraGeometry(), config)
        self.assertAlmostEqual(rect['x'], 600., delta=4.)
        self.assertAlmostEqual(rect['y'], 50., delta=4.)
        self.assertAlmostEqual(rect['yaw'], 30., delta=2.)
        self.assertAlmostEqual(rect['floor'], 5., delta=2.)
        self.assertAlmostEqual(rect['height_mm'], 195., delta=5.)
        self.assertGreater(rect['cover'], .95)
        np.testing.assert_allclose(rect['seen_size_mm'], [220., 170.], atol=12.)
        self.assertIsNone(config.center)

    def test_handle_is_cut_and_long_side_sets_yaw(self):
        config, *_ = frame()
        for yaw in (-60., 0., 75.):
            raw, depth, k, pose = scene(yaw=yaw, handle=True, camera_offset=(40., -30.))
            rect, _ = bag_rect(raw, depth, k, pose, CameraGeometry(), config)
            self.assertAlmostEqual(norm_yaw(rect['yaw']-yaw), 0., delta=2.)
            self.assertLess(np.hypot(rect['x']-600., rect['y']-50.), 6.)

    def test_wrong_size_cut_off_or_unreadable_bag_is_rejected(self):
        config, raw, depth, k, pose = frame()
        empty = SimpleNamespace(masks=raw.masks[:0], scores=raw.scores[:0], prompts=raw.prompts[:0])
        with self.assertRaisesRegex(ValueError, 'no SAM3 basket mask'):
            bag_rect(empty, depth, k, pose, CameraGeometry(), config)
        with self.assertRaisesRegex(ValueError, 'depth'):
            bag_rect(raw, np.zeros_like(depth), k, pose, CameraGeometry(), config)
        with self.assertRaisesRegex(ValueError, 'cm\\^2'):
            bag_rect(*scene(outer=(100., 80.)), CameraGeometry(), config)
        with self.assertRaisesRegex(ValueError, 'image border'):
            bag_rect(*scene(camera_offset=(330., 0.)), CameraGeometry(), config)

    def test_frames_are_combined_only_when_they_agree(self):
        config, *_ = frame()
        shot = dict(x=600., y=50., yaw=89., floor=5., score=.9, prompt_index=0)
        found = basket_location([shot, dict(shot, x=604., yaw=-89.), dict(shot, x=598., yaw=90., floor=7.)], config)
        self.assertEqual(found['center'], [600., 50., 5.])
        self.assertAlmostEqual(abs(found['yaw']), 90., delta=.5)
        self.assertEqual((found['shots'], found['frame'], found['size']), (3, 0, [200, 150]))
        with self.assertRaisesRegex(ValueError, 'disagree'):
            basket_location([shot, dict(shot, x=640.)], config)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            basket_location([shot, dict(shot, yaw=60.)], config)

    def test_service_reuses_worker_segmenter_and_does_not_move_robot(self):
        config, raw, depth, k, pose = frame()
        worker = object.__new__(Worker)
        worker.job, worker.state, worker.node = None, 'idle', Mock()
        worker.node.get_clock.return_value.now.return_value.nanoseconds = 10
        worker.source = Mock()
        worker.source.read.side_effect = frames(depth)
        worker.robot = Mock()
        worker.robot.pose.return_value = pose
        worker.robot.joints.return_value = config.view_joints
        worker.robot.call.return_value.status = 0
        worker.pipeline = SimpleNamespace(segmenter=Mock(), geometry=CameraGeometry())
        worker.pipeline.segmenter.detect.return_value = raw
        worker.camera_intrinsics = lambda: k
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', ROS_HOME=folder):
            response = worker.locate_basket(Message(command='locate_basket', payload=json.dumps(vars(config))),
                                            Message())
            self.assertTrue(response.accepted, response.message)
            found = json.loads(response.message)
            self.assertTrue(Path(found['image']).is_file())
        np.testing.assert_allclose(found['center'], [600., 50., 5.], atol=4.)
        self.assertAlmostEqual(found['yaw'], 30., delta=2.)
        self.assertEqual((found['shots'], found['size']), (3, [200, 150]))
        self.assertEqual(worker.pipeline.segmenter.detect.call_args.args[1], config.basket_prompts)
        self.assertEqual(worker.pipeline.segmenter.detect.call_count, 3)  # one SAM3 call per frame
        worker.robot.move.assert_not_called()
        worker.job, worker.state = SimpleNamespace(kind='inventory'), 'inventory_count'
        self.assertFalse(worker.locate_basket(Message(command='locate_basket'), Message()).accepted)
        self.assertEqual(worker.pipeline.segmenter.detect.call_count, 3)
        worker.job, worker.state = None, 'idle'
        worker.robot.call.return_value.status = 1
        response = worker.locate_basket(Message(command='locate_basket', payload=json.dumps(vars(config))), Message())
        self.assertFalse(response.accepted)
        self.assertIn('stationary', response.message)
        self.assertEqual(worker.pipeline.segmenter.detect.call_count, 3)
        worker.robot.call.return_value.status = 0
        empty = SimpleNamespace(masks=raw.masks[:0], scores=raw.scores[:0], prompts=raw.prompts[:0])
        worker.pipeline.segmenter.detect.reset_mock()
        worker.pipeline.segmenter.detect.side_effect = [empty, raw, raw, raw]
        response = worker.locate_basket(Message(command='locate_basket', payload=json.dumps(vars(config))), Message())
        self.assertTrue(response.accepted, response.message)
        self.assertEqual(worker.pipeline.segmenter.detect.call_count, 4)
        retry = worker.pipeline.segmenter.detect.call_args_list[1]
        self.assertEqual(retry.kwargs, dict(confidence=.3))
        self.assertEqual(retry.args[1], ['white bag'])
        worker.pipeline.segmenter.detect.side_effect = [empty]*10  # 5 frames x (prompt, lower confidence)
        with tempfile.TemporaryDirectory() as folder, patch.dict('os.environ', ROS_HOME=folder):
            response = worker.locate_basket(Message(command='locate_basket', payload=json.dumps(vars(config))), Message())
            self.assertFalse(response.accepted)
            self.assertIn('no SAM3 basket mask', response.message)
            self.assertTrue(Path(response.message.rsplit('RGB=', 1)[1]).is_file())  # package images/

    def test_untaught_view_is_detected_without_motion_and_motion_invalidates_result(self):
        config, raw, depth, k, pose = frame()
        config.view_joints = None
        worker = object.__new__(Worker)
        worker.job, worker.state, worker.node = None, 'idle', Mock()
        worker.node.get_clock.return_value.now.return_value.nanoseconds = 10
        worker.source = Mock()
        worker.source.read.side_effect = frames(depth)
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
        found = dict(center=[600., 50., 5.], yaw=12.5, prompt='white bag', score=.9, cover=.97,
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
        self.assertEqual((saved['center'], saved['yaw']), ([600., 50., 5.], 12.5))
        for name in ('view_joints', 'size'):
            self.assertEqual(saved[name], settings[name])
        self.assertEqual(node.config.yaw, 12.5)
        self.assertTrue(node.located)
        self.assertEqual(node.config.center, saved['center'])

    def test_detected_rim_height_becomes_the_wall_height(self):
        node = self.node()
        found = dict(center=[600., 50., 5.], yaw=12.5, height_mm=196.4, view_joints=[1., 2., 3., 4., 5., 6.])
        reply = Message(accepted=True, message=json.dumps(found))
        node.locate_client.call_async.return_value = SimpleNamespace(done=lambda: True, result=lambda: reply)
        path = Path(tempfile.mkdtemp())/'place.json'
        with patch('vision_project.place.USER_CONFIG', path):
            node.locate_basket()
        self.assertEqual((json.loads(path.read_text())['wall_height'], node.config.wall_height), (196.4, 196.4))
        node.config.wall_from_detection, node.config.wall_height = False, 0.
        with patch('vision_project.place.USER_CONFIG', path.with_name('other.json')):
            node.locate_basket()
        self.assertEqual(node.config.wall_height, 0.)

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
        node.robot, node.planner, node.move_empty, node.refine_basket = Mock(), Mock(), Mock(), Mock()
        node.planner.basket_views.return_value = [np.zeros(6)]
        with patch('vision_project.place.USER_CONFIG', path):
            node.search_basket()
        node.move_empty.assert_not_called()
        node.refine_basket.assert_called_once()
        saved = json.loads(path.read_text())
        self.assertEqual(saved['view_joints'], [1., 2., 3., 4., 5., 6.])
        self.assertEqual(node.config.view_joints, saved['view_joints'])
        self.assertEqual(node.config.center, saved['center'])

    def test_search_checks_moves_and_stops_after_first_success(self):
        node = self.node()
        node.robot, node.planner, node.move_empty, node.locate_basket = Mock(), Mock(), Mock(), Mock()
        node.refine_basket = Mock()
        views = [np.zeros(6), np.ones(6), np.ones(6)*2]
        node.planner.basket_views.return_value = views
        node.locate_basket.side_effect = [ValueError('Basket not localized: no SAM3 basket mask'), None]
        node.search_basket()
        self.assertEqual(node.locate_basket.call_count, 2)
        np.testing.assert_array_equal(node.move_empty.call_args.args[0], views[1])
        node.locate_basket.assert_called_with(current_view=True)
        node.refine_basket.assert_called_once()  # re-measure only after the first success
        node.locate_basket.reset_mock(side_effect=True)
        node.move_empty.reset_mock()
        node.locate_basket.side_effect = ValueError('worker unavailable')
        with self.assertRaisesRegex(ValueError, 'worker unavailable'):
            node.search_basket()
        node.move_empty.assert_not_called()

    def test_refine_goes_straight_above_the_found_center_and_measures_again(self):
        node = self.node()
        node.config.center, node.config.yaw, node.config.view_joints = [520., -40., 5.], 30., [0.]*6
        node.robot, node.planner, node.move_empty, node.locate_basket = Mock(), Mock(), Mock(), Mock()
        node.robot.joints.return_value = [0.]*6
        node.planner.solutions.return_value = [np.full(6, .1), np.full(6, .2)]
        node.move_empty.side_effect = [RuntimeError('No collision-free bag observation/home path: x'), None]
        with patch('vision_project.place.time.sleep'):
            node.refine_basket()
        camera = node.planner.solutions.call_args.args[0]
        np.testing.assert_allclose(camera[:3, 3]*1000, [520., -40., 5.+node.config.basket_refine_height_mm])
        np.testing.assert_allclose(camera[:3, 2], [0., 0., -1.], atol=1e-12)  # straight down
        np.testing.assert_allclose(camera[:3, 0], [np.cos(np.radians(30.)), np.sin(np.radians(30.)), 0.])  # long side
        np.testing.assert_allclose(node.move_empty.call_args.args[0], np.degrees(np.full(6, .2)))  # next solution
        node.locate_basket.assert_called_once_with(current_view=True)
        node.planner.solutions.return_value, node.move_empty.side_effect = [], None
        node.locate_basket.reset_mock()
        with patch('vision_project.place.time.sleep'):
            node.refine_basket()  # no view above: keep the first detection
        node.locate_basket.assert_not_called()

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
        for joints in views:  # one joint per view: J5 tilt (20 deg), J1 pan (30 deg) for a bag placed farther away
            change = abs(joints-np.asarray(start))
            self.assertLessEqual(np.count_nonzero(change > 1e-6), 2)
            self.assertLessEqual(change[4], config.basket_search_lift_deg+1e-6)
            self.assertLessEqual(change[0], max(abs(np.asarray(config.basket_search_pan_deg)))+1e-6)
        self.assertEqual((config.basket_search_lift_deg, config.basket_search_pan_deg), (20, [-30, 30]))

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
        self.assertEqual(node.planner.execute.call_args_list[1].args, (node.robot, 'lift', 1.25))
        # place runs at the normal speed (30 deg/s, 20 deg/s^2): the lift keeps 37.5 deg/s, the push down 30 deg/s
        from vision_project.robot import NORMAL_ACC, NORMAL_VELOCITY, ObservationRobot
        for speed, expected in ((1.25, (37.5, 31.25)), (node.config.place_descent_speed, (30., 20.))):
            robot = SimpleNamespace(velocity=float(NORMAL_VELOCITY), acceleration=float(NORMAL_ACC),
                                    clients={'motion/move_spline_joint': Mock()},
                                    srv=SimpleNamespace(MoveSplineJoint=SimpleNamespace(Request=Message)))
            ObservationRobot.start_spline(robot, np.zeros((2, 6)), speed)
            request = robot.clients['motion/move_spline_joint'].call_async.call_args.args[0]
            self.assertEqual((request.vel[0], request.acc[0]), expected)
        # worker: the move to the frontal observation pose (one joint target) at --observe-speed 2
        robot = SimpleNamespace(velocity=float(NORMAL_VELOCITY), acceleration=float(NORMAL_ACC), motion_timeout=1.,
                                call=Mock(), srv=SimpleNamespace(MoveJoint=SimpleNamespace(Request=Message)))
        robot.move = lambda joints, speed=1.: ObservationRobot.move(robot, joints, speed)
        ObservationRobot.move_path(robot, np.zeros((1, 6)), 2.)
        request = robot.call.call_args.args[1]
        self.assertEqual((request.vel, request.acc), (60., 80.))

    def test_worker_carries_the_grasped_item_to_home_plus_150mm_not_home(self):
        from vision_project.robot import home_lift
        tf = PlacePlanner(load_config(), CameraGeometry()).tf
        worker = object.__new__(Worker)
        worker.engine, worker.robot = SimpleNamespace(tf=tf), Mock()
        worker.feedback, worker.held = Mock(), Mock(side_effect=RuntimeError('stop'))
        with self.assertRaisesRegex(RuntimeError, 'stop'):
            Worker.place(worker, None, 'cola')
        self.assertEqual(worker.robot.move.call_count, 1)
        np.testing.assert_allclose(worker.robot.move.call_args.args[0], np.degrees(home_lift(tf)[-1]))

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
