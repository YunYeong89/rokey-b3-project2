"""Offline placement planning with real M0609/RG2 collision geometry; no ROS or robot motion."""
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ('rclpy', 'rclpy.callback_groups', 'rclpy.utilities'):
    sys.modules[name] = ModuleType(name)
sys.modules['rclpy.callback_groups'].ReentrantCallbackGroup = object
sys.modules['rclpy.utilities'].remove_ros_args = lambda argv: argv

from vision_project import calibration
from vision_project.basket import BasketMap, Item, Spot
from vision_project.place import Place, PlacePlanner, load_config
from vision_project.robot import CameraGeometry, HOME_J, home_lift, pose_matrix

ROOT = Path(__file__).resolve().parents[1]


def setup(base=0.):
    config = load_config(ROOT/'resource/place_sim.json')
    x, y = np.meshgrid(np.arange(-150, 150, 5.), np.arange(430, 670, 5.))
    points = np.c_[x.ravel(), y.ravel(), np.full(x.size, config.center[2]+base)]
    bag = BasketMap(points, config, camera=np.array([0., 550., 555.]))
    item = Item('cola', 370., 66., 66., 122.)
    held = SimpleNamespace(product_id='cola', approach=[0., -1., 0.], center_offset=47.,
                           grasp_height=61., face_width=66.)
    spot = Spot(-70., 500., 0, 0, 16, 16, base, 80., 80., False)
    return config, bag, item, held, spot


class PlaceTests(unittest.TestCase):
    def test_complete_place_and_open_gripper_return_over_box(self):
        for base in (0., 23.):
            with self.subTest(base=base):
                config, bag, item, held, spot = setup(base)
                planner = PlacePlanner(config, CameraGeometry(calibration.load()))
                plan = planner.plan(bag, spot, item, held, np.radians(HOME_J))
                self.assertIsNotNone(plan, planner.last_contact)
                np.testing.assert_allclose(plan.transfer[0], np.radians(HOME_J))
                np.testing.assert_allclose(plan.transfer[-1], plan.descent[0])
                # No independent branch selection during a vertical descent.
                self.assertLess(abs(np.diff(plan.descent, axis=0)).max(), .3)
                poses = [planner.tf.base_tcp(q) @ planner.tf.pinch_controller for q in plan.descent]
                np.testing.assert_allclose(np.array([p[:2, 3] for p in poses]),
                                           np.tile(np.array(plan.pose[:2])/1000, (len(poses), 1)), atol=.0002)
                self.assertTrue(np.all(np.diff([p[2, 3] for p in poses]) < .0001))
                self.assertGreaterEqual(plan.pose[2]-config.gripper_below, 80.)
                scene = planner.scene(bag, item, held)
                scene.open(.066)
                self.assertTrue(planner.checked(scene, plan.transfer, carrying=True))
                released = pose_matrix(*plan.pose)
                released[:3, 3] /= 1000
                after = planner.scene(bag, item, held, placed_pose=released)
                after.open(.086)
                self.assertTrue(planner.checked(after, plan.transfer[::-1], placed=True))

    def test_carry_starts_150mm_above_home_after_the_grasp(self):
        config, bag, item, held, spot = setup()
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        lift = home_lift(planner.tf)
        home, raised = (planner.tf.base_tcp(q) @ planner.tf.pinch_controller for q in (lift[0], lift[-1]))
        np.testing.assert_allclose(raised[:3, 3]-home[:3, 3], [0., 0., .150], atol=.0002)
        np.testing.assert_allclose(raised[:3, :3], home[:3, :3], atol=.001)
        self.assertLess(abs(np.diff(lift, axis=0)).max(), .3)
        plan = planner.plan(bag, spot, item, held, lift[-1])
        self.assertIsNotNone(plan, planner.last_contact)
        np.testing.assert_allclose(plan.transfer[0], lift[-1])
        node = object.__new__(Place)
        node.planner = planner
        node.planner.plan = Mock(return_value='plan')
        Place.reachable(node, bag, spot, item)  # prepare checks the path from where the worker carries the item
        np.testing.assert_allclose(node.planner.plan.call_args.args[4], lift[-1])

    def test_push_into_the_bag_is_not_collision_checked_but_the_transfer_is(self):
        config, bag, item, held, spot = setup()
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        reference = planner.plan(bag, spot, item, held, np.radians(HOME_J))
        descent = [tuple(q) for q in reference.descent[1:]]  # the push below the pose above the spot
        check = planner.checked
        calls = []

        def checked(scene, path, *args, **kwargs):  # any descent waypoint counts as a collision
            calls.append(path)
            return check(scene, path, *args, **kwargs) and not any(tuple(q) in descent for q in path)
        planner.checked = checked
        plan = planner.plan(bag, spot, item, held, np.radians(HOME_J))
        self.assertIsNotNone(plan, planner.last_contact)
        np.testing.assert_allclose(plan.descent, reference.descent)
        self.assertTrue(any(np.array_equal(path, plan.transfer) for path in calls))
        self.assertFalse(any(np.array_equal(path, plan.descent) or np.array_equal(path, plan.descent[::-1])
                             for path in calls))

    def test_mid_transfer_collision_is_detected_with_clear_endpoints(self):
        from vision_project.planning import PlanningScene
        config, bag, item, held, spot = setup()
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        plan = planner.plan(bag, spot, item, held, np.radians(HOME_J))
        self.assertIsNotNone(plan)
        a, b = plan.transfer[:2]
        q = (a+b)/2
        tcp = planner.tf.base_tcp(q)
        # Small obstacle on the swept gripper, outside both endpoint gripper poses.
        center = tcp[:3, 3]
        scene = PlanningScene([], table=False, obstacles=[('mid_path_obstacle', center, [.015]*3, [1, 0, 0, 0])])
        scene.open(.066)
        self.assertTrue(planner.clear(scene, a))
        self.assertTrue(planner.clear(scene, b))
        self.assertFalse(planner.edge(scene, a, b))

    def test_rrt_detours_around_blocked_direct_route(self):
        config, *_ = setup()
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        # A circular forbidden region in the first two joints, independent of the planner's implementation.
        planner.clear = lambda scene, q, carrying=False, placed=False: np.linalg.norm(q[:2]) > .3
        a, b = np.array([-1., 0., 0., 0., 0., 0.]), np.array([1., 0., 0., 0., 0., 0.])
        path = planner.transit(None, a, b)
        self.assertIsNotNone(path)
        self.assertGreater(len(path), 2)
        np.testing.assert_allclose(path[0], a)
        np.testing.assert_allclose(path[-1], b)
        self.assertTrue(all(planner.edge(None, x, y) for x, y in zip(path[:-1], path[1:])))

    def test_payload_collision_is_checked_separately_from_robot(self):
        config, bag, item, held, spot = setup()
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        scene = planner.scene(bag, item, held)
        scene.open(.066)
        q = np.radians(HOME_J)
        self.assertTrue(planner.clear(scene, q, carrying=True))
        # Put only the carried item under the known floor while keeping its robot pose unchanged.
        original = planner.tf.base_tcp
        def below_floor(joints):
            tcp = original(joints).copy()
            tcp[:3, 3] = [0., .55, -.1]
            return tcp
        planner.tf.base_tcp = below_floor
        self.assertTrue(planner.clear(scene, q))
        self.assertFalse(planner.clear(scene, q, carrying=True))

    def test_no_motion_or_release_without_a_complete_plan(self):
        config, bag, item, held, spot = setup()
        node = object.__new__(Place)
        node.lock, node.config, node.reserved = Lock(), config, ('cola', spot, bag)
        node.robot, node.planner, node.release = Mock(), Mock(), Mock()
        node.planner.last_contact = []
        node.robot.joints.return_value = HOME_J
        node.item = lambda pid: item
        node.reachable = Mock(return_value=None)
        reply = node.place(held, SimpleNamespace())
        self.assertFalse(reply.success)
        self.assertTrue(reply.holding)
        self.assertIn('No collision-free place path', reply.message)
        node.planner.execute.assert_not_called()
        node.release.assert_not_called()

    def test_execution_failure_never_starts_an_unplanned_retreat(self):
        config, bag, item, held, spot = setup()
        node = object.__new__(Place)
        node.lock, node.config, node.reserved = Lock(), config, ('cola', spot, bag)
        node.robot, node.planner, node.release = Mock(), Mock(), Mock()
        node.robot.joints.return_value = HOME_J
        node.item = lambda pid: item
        node.reachable = Mock(return_value=SimpleNamespace(pose=[0]*6, drop=0.,
                                                          transfer=np.array([HOME_J, HOME_J], float),
                                                          descent=np.array([HOME_J, HOME_J], float)))
        node.planner.execute.side_effect = RuntimeError('motion failed')
        reply = node.place(held, SimpleNamespace())
        self.assertTrue(reply.holding)
        self.assertFalse(reply.at_home)
        node.release.assert_not_called()
        node.robot.move.assert_not_called()
        node.robot.move_line.assert_not_called()

    def test_service_executes_the_planned_joints_then_releases_and_returns_home(self):
        config, bag, item, held, spot = setup(23.)
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        class Robot:
            def __init__(self):
                self.q, self.paths = np.radians(HOME_J), []

            def joints(self):
                return np.degrees(self.q)

            def pose(self):
                return planner.tf.controller_pose(planner.tf.base_tcp(self.q))

            def validate_model(self, tf, joints, pose):
                np.testing.assert_allclose(joints, self.q)

            def move_path(self, path, speed=1.):
                np.testing.assert_allclose(path[0], self.q)
                self.paths.append(np.array(path))
                self.q = np.array(path[-1])

            def reached(self, pose, tolerance):
                np.testing.assert_allclose(pose, self.pose(), atol=.001)

        node = object.__new__(Place)
        node.lock, node.config, node.reserved = Lock(), config, ('cola', spot, bag)
        node.planner, node.robot, node.placed = planner, Robot(), []
        node.item, node.release = lambda pid: item, Mock()
        reply = node.place(held, SimpleNamespace())
        self.assertTrue(reply.success, reply.message)
        self.assertFalse(reply.holding)
        self.assertTrue(reply.at_home)
        self.assertEqual(len(node.robot.paths), 4)
        node.release.assert_called_once_with(held.face_width)
        np.testing.assert_allclose(node.robot.q, np.radians(HOME_J))
        self.assertIsNone(node.reserved)
        self.assertEqual(len(node.placed), 1)

    def test_empty_observation_and_home_path_are_checked(self):
        config, *_ = setup()
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        scene = planner.scene()
        scene.open(.11)
        path = planner.transit(scene, np.radians(HOME_J), np.radians(config.view_joints))
        self.assertIsNotNone(path)
        self.assertTrue(planner.checked(scene, path))
        self.assertTrue(planner.checked(scene, path[::-1]))

    def test_controller_knot_limit_preserves_every_waypoint(self):
        path = np.arange(160*6, dtype=float).reshape(160, 6)
        parts = PlacePlanner.parts(path)
        self.assertTrue(all(len(part) <= 64 for part in parts))
        recovered = np.vstack([parts[0]]+[part[1:] for part in parts[1:]])
        np.testing.assert_array_equal(recovered, path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
