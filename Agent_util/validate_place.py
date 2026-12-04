"""Offline placement planning with real M0609/RG2 collision geometry; no ROS or robot motion."""
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for name in ('rclpy', 'rclpy.callback_groups', 'rclpy.utilities'):
    sys.modules[name] = ModuleType(name)
sys.modules['rclpy.callback_groups'].ReentrantCallbackGroup = object
sys.modules['rclpy.utilities'].remove_ros_args = lambda argv: argv

from vision_project import calibration
from vision_project.basket import BasketMap, Item, Placed, Spot
from vision_project.place import (Place, PlacePlanner, above_rim, box_mode, droppable, load_config, lying_item, lying_options,
                                   merge_depth, release_options, release_width, upright_fits)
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

    def test_ways_follow_main_bag_ways(self):
        config = load_config()
        config.center, config.yaw = [450., 0., 0.], 0.
        node = object.__new__(Place)
        node.config = config
        cola, spam = Item('cola', 370., 66., 66., 122.), Item('spam_can', 340., 100., 55., 85.)
        # 200 x 150 opening: the level gripper (fingertip to wrist ~310 mm) never fits inside
        self.assertFalse(upright_fits(config, cola))
        self.assertEqual([mode for mode, _ in node.ways(cola)], ['lying', 'drop'])
        self.assertEqual(node.ways(cola)[0][1], Item('cola', 370., 122., 66., 66., side_grasp=False))
        self.assertEqual([mode for mode, _ in node.ways(spam)], ['drop'])
        config.size = [700., 600.]
        self.assertTrue(upright_fits(config, cola))
        self.assertEqual([mode for mode, _ in node.ways(cola)], ['upright'])

    def test_lying_release_turns_the_gripper_down_and_lays_the_can_along_the_spot(self):
        config, bag, item, held, spot = setup(23.)
        for rotated in (False, True):
            spot.rotated = rotated
            axis = np.radians(config.yaw+(90. if rotated else 0.))
            support = config.center[2]+23.+config.release_clearance
            for drop, pose in lying_options(config, spot, item, held):
                R = pose_matrix(*pose)[:3, :3]
                np.testing.assert_allclose(R[:, 2], [0., 0., -1.], atol=1e-9)
                self.assertAlmostEqual(abs(R[:, 1] @ [np.cos(axis), np.sin(axis), 0.]), 1., places=9)
                # held item center (scene model): TCP + (height/2 - grasp_height) y - center_offset z
                center = np.asarray(pose[:3])+(item.height/2-held.grasp_height)*R[:, 1]-held.center_offset*R[:, 2]
                np.testing.assert_allclose(center, [spot.x, spot.y, support+item.width/2+drop], atol=1e-6)
                # fingertips (TCP) 47 mm past the can center: never below the support, the can drops 14 mm
                self.assertAlmostEqual(pose[2], support)
                self.assertAlmostEqual(drop, held.center_offset-item.width/2)

    def test_lying_plan_from_the_carry_start(self):
        from vision_project.robot import home_lift
        config, bag, item, held, _ = setup()
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        node = object.__new__(Place)
        node.config, node.planner = config, planner
        node.configure(bag, item, 'lying', held=held)
        spot = bag.find_spot(lying_item(item))
        plan = planner.plan(bag, spot, item, held, home_lift(planner.tf)[-1], 'lying')
        self.assertIsNotNone(plan, planner.last_contact)
        self.assertEqual(plan.mode, 'lying')
        tcp = planner.tf.base_tcp(plan.descent[-1]) @ planner.tf.pinch_controller
        np.testing.assert_allclose(tcp[:3, 2], [0., 0., -1.], atol=.01)
        top = planner.tf.base_tcp(plan.transfer[-1]) @ planner.tf.pinch_controller
        self.assertGreater(top[2, 3]*1000, config.center[2]+config.wall_height)  # above the rim before the push

    def test_drop_release_clears_the_rim_when_the_gripper_leaves_the_opening(self):
        config, bag, item, held, spot = setup()
        config.wall_height = 200.
        for drop, pose in release_options(config, bag, spot, item, held):
            self.assertGreaterEqual(pose[2], config.center[2]+200.+config.gripper_below+config.rim_margin-1e-6)
            self.assertGreater(drop, 100.)

    def test_stacking_rules_only_when_enabled(self):
        config, *_ = setup()
        x, y = np.meshgrid(np.arange(-150, 150, 2.5), np.arange(430, 670, 2.5))
        points = np.c_[x.ravel(), y.ravel(), np.full(x.size, config.center[2])]
        pepsi = Item('pepsi', 370., 66., 66., 122.)
        self.assertFalse(config.stack_rules)  # default: heaviest first, so no stacking-order rule
        config.stack_rules = True
        for under, allowed in ((dict(pid='cola', weight=370., fragile=False), True),     # same weight: on top
                               (dict(pid='cider', weight=265., fragile=False), False),   # heavier on lighter
                               (dict(pid='cup_ramen', weight=80., fragile=True), False)):
            placed = Placed(x=-40., y=550., du=132., dv=76., base=0., top=66., **under)
            bag = BasketMap(points, config, placed=[placed])
            ii, jj = np.nonzero(bag._footprint_mask(placed.x, placed.y, placed.du, placed.dv))
            a, b = int(ii.min()), int(jj.min())
            self.assertEqual(bag._stack_allowed(pepsi, a, b, ii.max()-a+1, jj.max()-b+1, 66.), allowed, under['pid'])

    def test_moves_a_bag_object_to_make_room_unless_disabled(self):
        config, *_ = setup()
        config.min_support_ratio = .7  # with the default 0 the box would simply be stacked on the object
        u, v = np.meshgrid(np.arange(-150, 150, 2.5), np.arange(-120, 120, 2.5))
        z = np.where((abs(u) < 30) & (abs(v) < 30), 80., 0.)
        bag = BasketMap(np.c_[u.ravel(), v.ravel()+550., z.ravel()+config.center[2]], config)
        big = Item('box', 300., 200., 150., 50.)
        self.assertEqual(len(bag.objects), 1)
        self.assertTrue(bag.objects[0].movable, bag.objects[0].reason)
        self.assertIsNone(bag.find_spot(big))
        plan = bag.plan(big)
        self.assertIsNotNone(plan.spot)
        self.assertEqual(len(plan.moves), 1)
        self.assertGreaterEqual(np.hypot(plan.moves[0].dest_x-bag.objects[0].x, plan.moves[0].dest_y-bag.objects[0].y),
                                config.min_move_dist)
        bag.allow_moves = False
        self.assertIsNone(bag.plan(big).spot)

    def test_rigid_box_hand_must_keep_clear_of_the_walls(self):
        config, bag, item, held, _ = setup()
        self.assertTrue(box_mode(config))  # sim box rim 75 mm >= box_wall_min
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        width = release_width(config, item.width)
        middle = Spot(0., 550., 0, 0, 0, 0, 0., 132., 76., False)
        wall = Spot(0., 550.+config.size[1]/2-25., 0, 0, 0, 0, 0., 132., 76., False)
        self.assertTrue(any(planner.hand_fits(pose, width) for _, pose in lying_options(config, middle, item, held)))
        self.assertFalse(any(planner.hand_fits(pose, width) for _, pose in lying_options(config, wall, item, held)))
        self.assertEqual(len(planner.camera_geoms) > 0, True)  # wrist camera / bracket are left out of the wall check

    def test_rigid_box_goes_in_vertically_and_drops_over_the_wall_only_without_an_in_box_spot(self):
        config, bag, *_ = setup()  # sim box rim 75 mm: rigid box
        snack, cola = Item('snack_bag', 60., 180., 130., 60.), Item('cola', 370., 66., 66., 122.)
        node = object.__new__(Place)
        node.lock, node.config, node.placed, node.reserved, node.located = Lock(), config, [], None, True
        node.scan, node.move_empty, node.planner = (lambda: bag), Mock(), Mock(last_contact=[])
        node.planner.hand_fits.return_value = True
        self.assertEqual(node.ways(cola), [('lying', lying_item(cola))])
        node.reachable = Mock(side_effect=lambda bag, spot, item, mode: None if mode == 'lying' else 'plan')
        for item, ok, mode in ((snack, True, 'wall_drop'), (cola, False, None)):  # cola is too heavy to drop
            node.item = lambda pid: item
            node.reachable.reset_mock()
            reply = node.prepare(SimpleNamespace(product_id=item.pid, new_bag=False), SimpleNamespace())
            self.assertEqual(reply.success, ok, reply.message)
            modes = [call.kwargs['mode'] for call in node.reachable.call_args_list]
            self.assertEqual(modes[0], 'lying')
            self.assertLessEqual(modes.count('lying'), config.place_tries*len(config.fill))
            if ok:
                self.assertEqual((reply.mode, node.reserved[3]), (mode, mode))
            else:
                self.assertIn('No feasible place path', reply.message)
                self.assertNotIn('wall_drop', modes)

    def test_second_cola_fits_by_stacking_or_lifting_instead_of_no_room(self):
        config = load_config()
        config.center, config.yaw, config.wall_height = [550., -60., 0.], 0., 200.  # 200 x 150 x 200 rigid box
        planner = PlacePlanner(config, CameraGeometry(calibration.load()))
        node = object.__new__(Place)
        node.config, node.planner = config, planner
        cola = Item('cola', 370., 66., 66., 122.)
        u, v = np.meshgrid(np.arange(-100, 100, 2.), np.arange(-75, 75, 2.))
        lying = (abs(u+60) < 33) & (abs(v) < 61)  # first cola lying across the box near one short wall
        z = np.where(lying, np.sqrt(np.clip(33**2-(u+60)**2, 0, None))+33, 0.)
        points = np.c_[u.ravel()+550., v.ravel()-60., z.ravel()]
        placed = [Placed('cola', 490., -60., 76., 132., 0., 66., 370., False)]
        for stacking in (True, False):
            config.stacking = stacking
            bag = BasketMap(points, config, placed=placed)
            spot = None
            for limit in config.fill:
                bag.fill_limit = limit
                node.configure(bag, cola, 'lying')
                spot = bag.plan(lying_item(cola)).spot
                if spot:
                    break
            self.assertIsNotNone(spot, f'stacking {stacking}')
            if stacking:  # the lowest release wins: beside the can lifted, or on the can
                self.assertLessEqual(spot.base+spot.lift, 66.+1.)
            else:  # beside it on the floor, lifted until the open fingers clear the walls and the first can
                self.assertEqual(spot.base, 0.)
                self.assertGreater(spot.lift, 0.)
                held = SimpleNamespace(approach=[0., 0., 0.], center_offset=47., grasp_height=61., face_width=66.)
                width = release_width(config, 66.)
                self.assertTrue(any(planner.hand_fits(pose, width) for _, pose in lying_options(config, spot, cola, held)))
                for drop, _ in lying_options(config, spot, cola, held):
                    self.assertGreaterEqual(drop, spot.lift)

    def test_droppable_follows_the_branch_rule(self):
        config = load_config()
        for item, ok in ((Item('snack_bag', 60., 180., 130., 60.), True), (Item('pepero', 50., 88., 24., 163.), False),
                         (Item('spam_can', 340., 100., 60., 75.), False),
                         (Item('cup_ramen', 80., 98., 98., 105., True), False)):
            self.assertEqual(droppable(config, item), ok, item.pid)

    def test_box_shaped_items_go_in_vertically_on_the_back_face(self):
        config, bag, _, held, spot = setup(23.)
        spam = Item('spam_can', 340., 100., 60., 75.)
        held = SimpleNamespace(approach=[0., -1., 0.], center_offset=10., grasp_height=37.5, face_width=60.)
        shape = lying_item(spam, held.face_width)
        self.assertEqual((shape.length, shape.width, shape.height), (75., 60., 100.))  # footprint height x face, depth up
        support = config.center[2]+23.+config.release_clearance
        options = lying_options(config, spot, spam, held)
        self.assertEqual(len(options), 2)  # footprint 75 x 60 is not square: only the 180 deg turn
        axis = np.radians(config.yaw+(90. if spot.rotated else 0.))
        for drop, pose in options:
            R = pose_matrix(*pose)[:3, :3]
            np.testing.assert_allclose(R[:, 2], [0., 0., -1.], atol=1e-9)
            self.assertAlmostEqual(abs(R[:, 1] @ [np.cos(axis), np.sin(axis), 0.]), 1., places=9)
            center = np.asarray(pose[:3])+(spam.height/2-held.grasp_height)*R[:, 1]-held.center_offset*R[:, 2]
            np.testing.assert_allclose(center, [spot.x, spot.y, support+50.+drop], atol=1e-6)
        cube = Item('cube', 100., 70., 60., 60.)
        self.assertEqual(len(lying_options(config, spot, cube, SimpleNamespace(
            approach=[0., -1., 0.], center_offset=0., grasp_height=30., face_width=60.))), 4)  # square footprint: 90 deg too
        bag.placed = []
        above = above_rim(config, bag)
        self.assertAlmostEqual(above, config.center[2]+config.wall_height+config.box_rim_clear)
        for _, pose in lying_options(config, spot, spam, held, above):
            self.assertGreaterEqual(pose[2]+held.center_offset-50., above-1e-6)  # item bottom above the wall

    def test_box_depth_frames_side_band_and_unknown_cells(self):
        frames = [np.array([[1., 1., 0.], [1., np.nan, 2.]]), np.array([[1.2, 1., 0.], [1.1, np.nan, 0.]]),
                  np.array([[5., 1., 0.], [1.2, np.nan, 0.]])]
        merged = merge_depth(frames, .5)
        np.testing.assert_allclose(merged[0, :2], [1.2, 1.])  # median drops the 5 m outlier
        self.assertTrue(np.isnan(merged[0, 2]) and np.isnan(merged[1, 1]) and np.isnan(merged[1, 2]))  # read < half
        config, *_ = setup()
        u, v = np.meshgrid(np.arange(-150, 150, 2.5), np.arange(-120, 120, 2.5))
        z = np.where((abs(u) < 30) & (abs(v) < 30), 80., 0.)  # an 80 mm object in the middle
        z = np.where(abs(u) > 150-8, 150., z)  # wall faces bleeding 8 mm into the box
        keep = ~((abs(u) < 10) & (abs(v) < 10)) & ~((u > 80) & (u < 120) & (v > 40) & (v < 80))  # holes without depth
        points = np.c_[u[keep], v[keep]+550., z[keep]+config.center[2]]
        bag = BasketMap(points, config, placed=[Placed('cola', 0.+145., 550., 20., 40., 0., 66., 370., False)])
        self.assertFalse(bag.unknown.any())
        self.assertGreater(bag.filled, 0)  # the empty hole is floor
        grid = bag.height_grid()
        self.assertAlmostEqual(float(grid[bag._cells(np.array([[0., 550.]]))[:2]][0]), 80., delta=1.)  # hole in the object
        self.assertEqual(float(grid[bag._cells(np.array([[100., 610.]]))[:2]][0]), 0.)
        band = bag._cells(np.array([[-141., 500.]]))[:2]
        self.assertEqual(float(grid[band][0]), 0.)  # bleeding wall face ignored
        self.assertAlmostEqual(float(grid[bag._cells(np.array([[141., 550.]]))[:2]][0]), 66.)  # placed record kept


    def test_release_opens_from_the_measured_rg2_width(self):
        class FakeRG:
            """Registers like the Compute Box: width with offset (reg 275), busy bit; stuck = ignores width moves"""
            width, stuck, moves = 66., False, []

            def __init__(self, *args):
                self.max_width = 1100

            def get_width_with_offset(self):
                return FakeRG.width

            def move_gripper(self, value, force=400):
                FakeRG.moves.append(value/10)
                if not FakeRG.stuck:
                    FakeRG.width = value/10

            def open_gripper(self, force=400):
                FakeRG.moves.append('open')
                FakeRG.width = 110.

            def status_word(self):
                return 0

            def close_connection(self):
                pass
        config, *_ = setup()
        node = object.__new__(Place)
        node.config, node.args = config, SimpleNamespace(gripper_ip='127.0.0.1', gripper_port=502)
        node.wait_rg = lambda rg: None
        cola, spam = Item('cola', 370., 66., 66., 122.), Item('spam_can', 340., 100., 60., 75.)
        with patch.dict(sys.modules, {'vision_project.onrobot': SimpleNamespace(RG=FakeRG)}):
            node.release(cola, 50.)  # vision face narrower than the held can: open from 66 mm, never squeeze
            self.assertEqual(FakeRG.moves, [release_width(config, 66.)])
            FakeRG.width, FakeRG.moves = 58., []
            node.release(spam, 58.)  # the product side across the jaws (60) is wider than the measured 58 mm
            self.assertEqual(FakeRG.moves, [release_width(config, 60.)])
            FakeRG.width, FakeRG.stuck, FakeRG.moves = 66., True, []
            node.release(cola, 66.)  # the width move did not open: fully open
            self.assertEqual(FakeRG.moves[-1], 'open')
            self.assertEqual(FakeRG.width, 110.)
            FakeRG.width, FakeRG.moves = 66., []
            FakeRG.open_gripper = lambda self, force=400: None
            with self.assertRaisesRegex(RuntimeError, 'did not open'):
                node.release(cola, 66.)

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
        node.lock, node.config, node.reserved = Lock(), config, ('cola', spot, bag, 'drop')
        node.robot, node.planner, node.release = Mock(), Mock(), Mock()
        node.gripper_width = Mock(return_value=held.face_width)
        node.planner.last_contact = []
        node.robot.joints.return_value = HOME_J
        node.item = lambda pid: item
        node.reachable = Mock(return_value=None)
        reply = node.place(held, SimpleNamespace())
        self.assertFalse(reply.success)
        self.assertTrue(reply.holding)
        self.assertIn('No feasible place path', reply.message)
        node.planner.execute.assert_not_called()
        node.release.assert_not_called()

    def test_execution_failure_never_starts_an_unplanned_retreat(self):
        config, bag, item, held, spot = setup()
        node = object.__new__(Place)
        node.lock, node.config, node.reserved = Lock(), config, ('cola', spot, bag, 'drop')
        node.robot, node.planner, node.release = Mock(), Mock(), Mock()
        node.gripper_width = Mock(return_value=held.face_width)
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
                self.q, self.paths, self.speeds = np.radians(HOME_J), [], []

            def joints(self):
                return np.degrees(self.q)

            def pose(self):
                return planner.tf.controller_pose(planner.tf.base_tcp(self.q))

            def forward(self, joints):
                return planner.tf.base_tcp(joints) @ planner.tf.pinch_controller

            def validate_model(self, tf, joints, pose=None):
                if pose is not None:
                    np.testing.assert_allclose(joints, self.q)

            def move_path(self, path, speed=1.):
                np.testing.assert_allclose(path[0], self.q)
                self.paths.append(np.array(path))
                self.speeds.append(speed)
                self.q = np.array(path[-1])

            def reached(self, pose, tolerance):
                np.testing.assert_allclose(pose, self.pose(), atol=.001)

        node = object.__new__(Place)
        node.lock, node.config, node.reserved = Lock(), config, ('cola', spot, bag, 'drop')
        node.planner, node.robot, node.placed = planner, Robot(), []
        node.item, node.release = lambda pid: item, Mock()
        node.gripper_width = Mock(return_value=held.face_width)
        reply = node.place(held, SimpleNamespace())
        self.assertTrue(reply.success, reply.message)
        self.assertFalse(reply.holding)
        self.assertTrue(reply.at_home)
        self.assertEqual(len(node.robot.paths), 4)
        self.assertEqual(node.robot.speeds, [config.place_speed, config.place_speed*config.place_descent_speed,
                                           config.place_speed, config.place_speed])
        node.release.assert_called_once_with(item, held.face_width, unittest.mock.ANY, release_width(config, 66.))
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
