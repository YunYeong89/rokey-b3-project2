"""Ordered pick lifecycle tests using real grasp orchestration and fake motion/RGB-D.

Run in the configured ROS environment: python3 Agent_util/validate_orders.py
No controller, camera, model inference or Modbus connection is used.
"""
from collections import OrderedDict
from pathlib import Path
from threading import Lock, Thread
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if '--fake-perception' in sys.argv:
    sys.argv.remove('--fake-perception')
    from fake_order_runtime import install
    install()

import numpy as np

from validate_ros import fake_node
from vision_project.detection import GraspDetector, parse_args
from vision_project.order_pick import OrderPickDetector
from vision_project.robot import HOME_J, SCAN_J


def order_node():
    node, events, q = fake_node(pick=True)
    node.__class__ = OrderPickDetector
    node._order_lock = Lock()
    node._order, node._ready_for_order = None, False
    node._completed_orders = OrderedDict()
    node.args.normal, node.args.orbit = True, False
    node.args.order_timeout, node.args.pick_service = 30., '/pick_keywords_srv'
    node.state = 'order_start'
    held = {'value': False, 'width': 110.}
    node.rg = SimpleNamespace(max_width=1100, status_word=lambda: 2 if held['value'] else 0,
                              get_width=lambda: held['width'])

    def grip(width=None):
        events.append(('grip', width))
        held['value'] = width is None
        held['width'] = 80. if width is None else width
        if width == 110.:
            events.append(('release', node.pipeline.instruction))
            np.testing.assert_allclose(node.robot.joints(), HOME_J)
    node.grip = grip
    node.robot.approach = lambda *args, **kwargs: .35
    original_plan = node.engine.plan

    def normal_plan(*args, **kwargs):
        plans = original_plan(*args, **kwargs)
        for plan in plans:
            plan.terms['mask_index'] = 0
        return plans
    node.engine.normal_plan = normal_plan
    node.view_points = lambda view: np.ones((100, 3))
    node.pipeline.track_target = lambda rgb, depth, *args: (np.ones(depth.shape, bool), {})
    original_scan = node.pipeline.scan

    def scan(*args):
        # Every item must rebuild its map and target context at scan pose.
        assert not node.pipeline.map_recorded
        assert node.pipeline.parent is None and node.pipeline.region is None
        assert not node.pipeline.tracks and node.selected is None and node.far is None
        np.testing.assert_allclose(node.robot.joints(), SCAN_J)
        events.append(('scan', node.pipeline.instruction))
        node.pipeline.map_recorded = True
        return original_scan(*args)
    node.pipeline.scan = scan
    return node, events, held


def tick(node):
    node.source.stamp_ns += 100_000_000
    node.process((node.source.bgr, node.source.depth))


def wait_until(predicate, timeout=2.):
    deadline = time.monotonic()+timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError('Timed out waiting for test condition')
        time.sleep(.005)


def ready(node):
    tick(node)
    tick(node)
    assert node.state == 'order_idle' and node._ready_for_order


def submit(node, keywords, order_id=7):
    request = SimpleNamespace(keywords=keywords, order_id=order_id)
    response = SimpleNamespace(success=None, message='')
    thread = Thread(target=node.pick_keywords, args=(request, response), daemon=True)
    thread.start()
    wait_until(lambda: node._order is not None or not thread.is_alive())
    return thread, response


def complete(node, thread):
    for _ in range(80):
        if node._order is None:
            break
        tick(node)
    thread.join(1.)
    assert not thread.is_alive()


class OrderTests(unittest.TestCase):
    def test_startup_and_idle_never_scan_or_open_gripper(self):
        node, events, _ = order_node()
        ready(node)
        for _ in range(5):
            tick(node)
        self.assertEqual([list(value) for name, value in events if name == 'move'], [HOME_J, SCAN_J])
        self.assertFalse(any(name in ('scan', 'grip', 'plan') for name, _ in events))

    def test_request_before_settled_scan_pose_is_rejected(self):
        node, events, _ = order_node()
        node.args.settle = .5
        tick(node)
        thread, response = submit(node, ['coke'])
        thread.join(1.)
        self.assertFalse(response.success)
        self.assertIsNone(node._order)
        self.assertFalse(any(name == 'scan' for name, _ in events))
        for _ in range(6):
            tick(node)
        self.assertTrue(node._ready_for_order)

    def test_duplicates_run_in_order_and_reply_only_after_all_placements_and_scan_return(self):
        node, events, held = order_node()
        ready(node)
        thread, response = submit(node, ['coke', 'coke', 'cupnoodle'])
        for _ in range(20):
            tick(node)
            if any(name == 'release' for name, _ in events):
                break
        self.assertTrue(any(name == 'release' for name, _ in events))
        self.assertTrue(thread.is_alive())
        self.assertIsNone(response.success)
        self.assertEqual(node._order.completed, 1)
        complete(node, thread)
        self.assertTrue(response.success, response.message)
        self.assertIn('placed 3/3', response.message)
        self.assertEqual([value for name, value in events if name == 'scan'], ['coke', 'coke', 'cupnoodle'])
        self.assertEqual([value for name, value in events if name == 'release'], ['coke', 'coke', 'cupnoodle'])
        self.assertFalse(held['value'])
        np.testing.assert_allclose(node.robot.joints(), SCAN_J)
        self.assertEqual(node.state, 'order_idle')
        self.assertTrue(node._ready_for_order)

    def test_other_orders_and_manual_commands_do_not_interrupt(self):
        node, _, _ = order_node()
        ready(node)
        first, first_response = submit(node, ['coke'])
        other, other_response = submit(node, ['pepsi'], order_id=8)
        other.join(1.)
        self.assertFalse(other_response.success)
        self.assertIn('busy', other_response.message)
        for command in ('scan', 'home', 'plan'):
            response = node.queue(command, SimpleNamespace())
            self.assertFalse(response.success)
        node.set_instruction('pepsi')
        self.assertFalse(node.get_positions(None, SimpleNamespace()).success)
        complete(node, first)
        self.assertTrue(first_response.success)

    def test_completed_order_is_not_executed_twice(self):
        node, events, _ = order_node()
        ready(node)
        first, _ = submit(node, ['coke'])
        complete(node, first)
        count = len(events)
        duplicate, response = submit(node, ['coke'])
        duplicate.join(1.)
        self.assertTrue(response.success)
        self.assertEqual(len(events), count)
        changed, changed_response = submit(node, ['pepsi'])
        changed.join(1.)
        self.assertFalse(changed_response.success)
        second, second_response = submit(node, ['pepsi'], order_id=8)
        complete(node, second)
        self.assertTrue(second_response.success)

    def test_partial_grasp_failure_latches_without_picking_next_item(self):
        node, events, _ = order_node()
        ready(node)
        normal_plan = node.engine.normal_plan
        node.engine.normal_plan = lambda *args, **kwargs: ([] if node.pipeline.instruction == 'pepsi'
                                                          else normal_plan(*args, **kwargs))
        node.engine.best = lambda plans: plans[0] if plans else None
        thread, response = submit(node, ['coke', 'pepsi', 'sprite'])
        complete(node, thread)
        self.assertFalse(response.success)
        self.assertIn('placed 1/3', response.message)
        self.assertEqual([value for name, value in events if name == 'scan'], ['coke', 'pepsi'])
        self.assertEqual([value for name, value in events if name == 'release'], ['coke'])
        self.assertEqual(node.state, 'order_error')
        retry, retry_response = submit(node, ['sprite'], order_id=8)
        retry.join(1.)
        self.assertFalse(retry_response.success)

    def test_home_transfer_failure_never_opens_held_object(self):
        node, events, held = order_node()
        ready(node)
        move = node.robot.move

        def fail_home(joints):
            if held['value'] and list(joints) == HOME_J:
                raise RuntimeError('home transfer rejected')
            move(joints)
        node.robot.move = fail_home
        thread, response = submit(node, ['coke', 'pepsi'])
        complete(node, thread)
        self.assertFalse(response.success)
        self.assertIn('home transfer rejected', response.message)
        self.assertTrue(held['value'])
        self.assertFalse(any(name == 'release' for name, _ in events))

    def test_release_requires_actual_home_and_full_open(self):
        node, _, held = order_node()
        held['value'] = True
        node.robot.move(SCAN_J)
        with self.assertRaisesRegex(RuntimeError, 'refusing to release'):
            node.release_at_home()
        node.robot.move(HOME_J)
        node.grip = lambda width: None
        with self.assertRaisesRegex(RuntimeError, 'fully release'):
            node.release_at_home()

    def test_timeout_without_camera_frames_keeps_robot_locked(self):
        node, events, _ = order_node()
        ready(node)
        thread, response = submit(node, ['coke'])
        node._order.deadline = time.monotonic()-1.
        thread.join(1.)
        self.assertFalse(response.success)
        self.assertIsNotNone(node._order)
        other, other_response = submit(node, ['pepsi'], order_id=8)
        other.join(1.)
        self.assertFalse(other_response.success)
        tick(node)
        self.assertEqual(node.state, 'order_error')
        self.assertIsNone(node._order)
        self.assertFalse(any(name == 'scan' for name, _ in events))

    def test_shutdown_unblocks_waiting_service(self):
        node, _, _ = order_node()
        ready(node)
        thread, response = submit(node, ['coke'])
        node.stop.set()
        thread.join(1.)
        self.assertFalse(thread.is_alive())
        self.assertFalse(response.success)
        self.assertIn('stopped', response.message)

    def test_invalid_keywords_do_not_reserve_robot(self):
        node, _, _ = order_node()
        ready(node)
        for words in ([], [''], [' '], ['coke', '']):
            with self.subTest(words=words):
                thread, response = submit(node, words)
                thread.join(1.)
                self.assertFalse(response.success)
                self.assertIsNone(node._order)

    def test_scan_pose_must_be_reached_before_admitting_requests(self):
        node, _, _ = order_node()
        node.robot.move = lambda joints: None
        tick(node)
        tick(node)
        self.assertEqual(node.state, 'order_error')
        self.assertFalse(node._ready_for_order)

    def test_completion_cannot_unlock_an_order_that_already_timed_out(self):
        node, _, _ = order_node()
        ready(node)
        thread, response = submit(node, ['coke'])
        node._order.deadline = time.monotonic()-1.
        self.assertFalse(node.finish_order(True, 'completed'))
        thread.join(1.)
        self.assertFalse(response.success)
        self.assertFalse(node._ready_for_order)
        self.assertEqual(node.state, 'order_error')

    def test_placement_progress_names_the_item_that_was_placed(self):
        node, _, _ = order_node()
        ready(node)
        thread, _ = submit(node, ['coke', 'pepsi'])
        node._order.completed = 1
        with patch.object(GraspDetector, 'publish') as publish:
            OrderPickDetector.publish(node, None, {'state': 'placed'})
        payload = publish.call_args.args[1]
        self.assertEqual((payload['done'], payload['total'], payload['current_keyword']), (1, 2, 'coke'))
        node.finish_order(False, 'test cleanup')
        thread.join(1.)


class ArgumentTests(unittest.TestCase):
    def test_normal_defaults_only_for_service_pick(self):
        with patch.object(sys, 'argv', ['pick']):
            args = parse_args(normal_default=True, order_service=True)
        self.assertTrue(args.normal)
        self.assertFalse(args.orbit)
        self.assertEqual(args.pick_service, '/pick_keywords_srv')
        with patch.object(sys, 'argv', ['detection']):
            self.assertFalse(parse_args().normal)
        with patch.object(sys, 'argv', ['pick', '--no-normal']):
            self.assertFalse(parse_args(normal_default=True, order_service=True).normal)

    def test_sam3_defaults_only_for_service_pick(self):
        with patch.object(sys, 'argv', ['pick']):
            args = parse_args(normal_default=True, order_service=True, model_default='sam3')
        self.assertEqual(args.model, 'sam3')
        self.assertEqual(args.sam3_checkpoint.name, 'sam3.1_multiplex.pt')
        self.assertTrue(args.sam3_checkpoint.is_file(), args.sam3_checkpoint)
        with patch.object(sys, 'argv', ['detection']):
            self.assertEqual(parse_args().model, 'sam2')
        with patch.object(sys, 'argv', ['pick', '--model', 'sam2']):
            self.assertEqual(parse_args(normal_default=True, order_service=True, model_default='sam3').model, 'sam2')


class RosServiceTests(unittest.TestCase):
    def test_real_service_waits_for_placement_without_blocking_other_replies(self):
        try:
            from rokey_interfaces.srv import PickKeywords
        except ImportError:
            self.skipTest('Build/source rokey_interfaces to test real ROS service transport')
        import rclpy
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from std_srvs.srv import Trigger

        detector, events, _ = order_node()
        ready(detector)
        rclpy.init()
        node = rclpy.create_node('ordered_pick_transport_test')
        group = ReentrantCallbackGroup()
        node.create_service(PickKeywords, '/test_order_pick', detector.pick_keywords, callback_group=group)
        node.create_service(Trigger, '/test_order_home', lambda req, res: detector.queue('home', res),
                            callback_group=group)
        client = node.create_client(PickKeywords, '/test_order_pick')
        manual = node.create_client(Trigger, '/test_order_home')
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        thread = Thread(target=executor.spin, daemon=True)
        thread.start()
        try:
            self.assertTrue(client.wait_for_service(timeout_sec=2.))
            future = client.call_async(PickKeywords.Request(order_id=7, keywords=['coke', 'coke']))
            wait_until(lambda: detector._order is not None)
            self.assertFalse(future.done())
            busy = client.call_async(PickKeywords.Request(order_id=8, keywords=['pepsi']))
            home = manual.call_async(Trigger.Request())
            wait_until(lambda: busy.done() and home.done())
            self.assertFalse(busy.result().success)
            self.assertFalse(home.result().success)
            self.assertFalse(future.done())
            for _ in range(50):
                tick(detector)
                if detector._order is None:
                    break
            wait_until(future.done)
            self.assertTrue(future.result().success, future.result().message)
            self.assertEqual([value for name, value in events if name == 'release'], ['coke', 'coke'])
        finally:
            detector.stop.set()
            executor.shutdown(timeout_sec=2.)
            thread.join(2.)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
