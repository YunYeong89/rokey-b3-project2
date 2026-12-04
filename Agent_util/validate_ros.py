"""ROS Jazzy service-schema and grasp-state tests; all controller and Modbus operations are fakes."""
import json
import os
from pathlib import Path
from queue import SimpleQueue
import sys
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from dsr_msgs2 import srv
from std_msgs.msg import Float64MultiArray

ROOT = Path(__file__).resolve().parents[1]
if not os.environ.get('VISION_TEST_INSTALLED'):
    sys.path.insert(0, str(ROOT))
from vision_project import calibration
from vision_project.detection import GraspDetector
from vision_project.perception import empty_payload
from vision_project.robot import CameraGeometry, ModelKinematics, ObservationRobot, task_pose


class ServiceNode:
    def __init__(self):
        self.kinematics = ModelKinematics(CameraGeometry(calibration.load()))
        self.q = np.zeros(6)
        self.calls = []
        self.mode, self.tool, self.tcp = 1, '', ''

    def create_client(self, kind, name, callback_group=None):
        def call(request):
            self.calls.append((name, request))
            response = kind.Response()
            response.success = True
            if kind is srv.GetRobotMode:
                response.robot_mode = self.mode
            elif kind is srv.SetRobotMode:
                self.mode = request.robot_mode
            elif kind is srv.GetCurrentTool:
                response.info = self.tool
            elif kind is srv.SetCurrentTool:
                response.success = self.mode == 0
                if response.success:
                    self.tool = request.name
            elif kind is srv.GetCurrentTcp:
                response.info = self.tcp
            elif kind is srv.SetCurrentTcp:
                response.success = self.mode == 0
                if response.success:
                    self.tcp = request.name
            elif kind is srv.GetCurrentPosj:
                response.pos = np.degrees(self.q).tolist()
            elif kind is srv.GetCurrentPosx:
                pose = self.kinematics.controller_pose(self.kinematics.base_tcp(self.q))
                response.task_pos_info = [Float64MultiArray(data=pose+[0.])]
            elif kind is srv.Fkin:
                response.conv_posx = self.kinematics.controller_pose(
                    self.kinematics.base_tcp(np.radians(request.pos)))
            elif kind is srv.MoveJoint:
                self.q = np.radians(request.pos)
            elif kind is srv.MoveSplineJoint:
                self.q = np.radians(request.pos[-1].data)
            elif kind is srv.Ikin:
                response.conv_posj = np.degrees(self.q).tolist()
            return SimpleNamespace(done=lambda: True, result=lambda: response)
        return SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=call)


class ControllerTests(unittest.TestCase):
    def test_controller_units_tcp_and_request_schema(self):
        node = ServiceNode()
        robot = ObservationRobot(node, None, namespace='/unit/controller/')
        robot.move_path(np.array([[np.pi/2, 0, 0, 0, 0, 0], [0., .1, 0, 0, 0, 0]]))
        moves = [r for name, r in node.calls if name.endswith('motion/move_spline_joint')]
        self.assertEqual(len(moves), 1)
        self.assertAlmostEqual(moves[0].pos[0].data[0], 90.)
        self.assertAlmostEqual(moves[0].pos[1].data[1], np.degrees(.1))
        self.assertEqual(moves[0].sync_type, 0)
        robot.validate_model(node.kinematics, node.q, robot.pose())
        robot.validate_plan(node.kinematics, SimpleNamespace(pre=node.q, reach=node.q[None], leave=node.q[None]))
        bad = robot.pose()
        bad[0] += 10.
        with self.assertRaisesRegex(RuntimeError, 'TCP disagree'):
            robot.validate_model(node.kinematics, node.q, bad)
        names = [name for name, _ in node.calls]
        self.assertIn('/unit/controller/tcp/set_current_tcp', names)
        self.assertIn('/unit/controller/motion/fkin', names)


class Source:
    def __init__(self):
        self.stamp_ns = 1_000_000_000
        self.intrinsics = dict(fx=100., fy=100., ppx=10., ppy=10.)
        self.reads = 0
        self.bgr = np.zeros((20, 20, 3), np.uint8)
        self.depth = np.full((20, 20), .7, np.float32)
        self.hook = None

    def read(self, timeout=None):
        self.reads += 1
        self.stamp_ns += 100_000_000
        if self.hook:
            self.hook()
        return self.stamp_ns, self.stamp_ns, (self.bgr, self.depth)


def fake_node(pick=False):
    detector = GraspDetector.__new__(GraspDetector)
    detector.direct, detector.focus_view = False, None
    detector.target_views, detector.target_label = [], None
    detector.args = SimpleNamespace(scan=True, grasp=True, pick=pick, settle=0., grasp_frames=2,
                                    motion_timeout=1., gripper_ip='unused', gripper_port=502, grasp_backend='octmae')
    detector.source = source = Source()
    events = []
    q = np.zeros(6)
    def move(joints):
        q[:] = np.radians(joints)
        events.append(('move', np.array(joints)))
    def path(joints, speed=1.):
        rows = np.array(joints).reshape(-1, 6)
        q[:] = rows[-1]
        events.append(('path', rows.copy()))
    def approach(*args, **kwargs):
        events.append(('approach', None))
        return .35
    detector.robot = SimpleNamespace(move=move, move_path=path, pose=lambda: np.r_[q[:3]*1000, [0., 0., 0.]].tolist(),
        forward=lambda joints: detector.engine.tf.base_tcp(joints),
        joints=lambda: np.degrees(q).copy(), validate_model=lambda *args: None,
        validate_plan=lambda *args: None, approach=approach)
    geometry = SimpleNamespace(base_camera=lambda pose: np.eye(4))
    result = SimpleNamespace(masks=np.ones((1, 20, 20), bool), labels=['spam-0'], groups=np.zeros(1, int), stage='fine')
    def payload(*args):
        p = empty_payload('fine')
        p.update(ready=True, clusters=1)
        return p
    detector.pipeline = SimpleNamespace(geometry=geometry, parent=0, instruction='spam', region=None, map_recorded=True,
        scan=lambda *args: result, select_category=lambda: (np.ones((12, 3)), np.ones((8, 3)), [1.]),
        set_region=lambda *args: None, fine=lambda *args: result, payload=payload,
        focus=lambda *args: events.append(('focus', source.reads)), render=lambda bgr, result: bgr)
    detector.pipeline.set_instruction = lambda text: setattr(detector.pipeline, 'instruction', text)
    def plan(*args, observe_only=False, **kwargs):
        events.append(('plan', (observe_only, source.reads)))
        return [SimpleNamespace(pre=np.full(6, .2), reach=np.full((8, 6), .3) if not observe_only else np.empty((0, 6)),
            leave=np.vstack([np.full((8, 6), .31), np.full((8, 6), .4)]) if not observe_only else np.empty((0, 6)),
            gap=.09, terms=dict(label='spam-0', pick_allowed=not observe_only))]
    tf = SimpleNamespace(base_tcp=lambda joints: np.r_[np.c_[np.eye(3), joints[:3]], [[0., 0., 0., 1.]]],
                         controller_pose=lambda tcp: np.r_[tcp[:3, 3]*1000, [0., 0., 0.]].tolist())
    detector.engine = SimpleNamespace(configure=lambda *args: None, tf=tf, surfaces=lambda *args, **kw: np.ones((10, 3)),
        observation_validator=lambda *args: (lambda q: True), plan=plan, best=lambda p: p[0],
        payload=lambda plans: [dict(label='spam-0', pick_allowed=p.terms['pick_allowed']) for p in plans], stats={},
        diagnostics={'spam-0': {'usable_depth_ratio': .9, 'fused_points': 250}})
    def record(**context):
        events.append(('record', (context['stage'], len(context['plans']), context['error'])))
        return {'overlay': '/unused/grasp.png', 'rgb': '/unused/rgb.png', 'metadata': '/unused/grasp.json'}
    detector.recorder = SimpleNamespace(save=record)
    detector.grasp_recording = None
    detector.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=source.stamp_ns)))
    detector.rg = SimpleNamespace(get_width=lambda: 80., status_word=lambda: 2)
    detector.grip = lambda width=None, hold=None: events.append(('close' if hold or width is None else 'grip', width))
    detector.commands, detector.stop = SimpleQueue(), Event()
    detector.state, detector.fresh_after_ns, detector.updated = 'start', 0, 0.
    detector.far, detector.plans, detector.selected, detector.plan_joints = None, [], None, None
    detector.result = empty_payload()
    def publish(bgr, p):
        detector.result, detector.updated = dict(p), time.monotonic()
    detector.publish = publish
    return detector, events, q


def drive(detector):
    for _ in range(8):
        detector.source.stamp_ns += 100_000_000
        detector.process((detector.source.bgr, detector.source.depth))
        if detector.state in ('picked', 'grasp_ready', 'error'):
            break


class StateTests(unittest.TestCase):
    def test_no_feasible_grasp_is_recorded_before_error(self):
        node, events, _ = fake_node()
        node.state = 'grasp_refine'
        node.engine.plan = lambda *args, **kwargs: []
        node.engine.best = lambda plans: None
        node.process((node.source.bgr, node.source.depth))
        self.assertEqual(node.state, 'error')
        records = [entry for name, entry in events if name == 'record']
        self.assertEqual(records, [('final_grasp', 0, 'No feasible pose')])
        self.assertEqual(node.result['grasp_recording']['overlay'], '/unused/grasp.png')

    def test_feasible_observation_and_grasp_are_each_recorded_once(self):
        node, events, _ = fake_node()
        drive(node)
        self.assertEqual(node.state, 'grasp_ready')
        self.assertEqual([entry for name, entry in events if name == 'record'],
                         [('pre_grasp_observation', 1, None), ('final_grasp', 1, None)])
        self.assertIn('grasp_recording', node.result)

    def test_recording_io_failure_is_reported_without_breaking_plan_only_flow(self):
        node, _, _ = fake_node()
        def unavailable(**context):
            raise OSError('diagnostic directory is not writable')
        node.recorder.save = unavailable
        drive(node)
        self.assertEqual(node.state, 'grasp_ready')
        self.assertIn('not writable', node.result['grasp_recording']['error'])

    def test_instruction_after_initial_scan_skips_home_and_reuses_scan(self):
        node, events, _ = fake_node(pick=True)
        node.pipeline.instruction = None
        for _ in range(2):
            node.source.stamp_ns += 100_000_000
            node.process((node.source.bgr, node.source.depth))
        self.assertEqual(node.state, 'waiting')
        self.assertEqual(len([event for event in events if event[0] == 'move']), 2)
        events.clear()
        node.set_instruction('Spam can')
        self.assertEqual(node.state, 'select')
        drive(node)
        self.assertEqual(node.state, 'picked')
        self.assertFalse(any(name == 'move' for name, _ in events))
        self.assertEqual(events[0][0], 'approach')

    def test_new_instruction_after_planning_rescans_without_home(self):
        node, events, _ = fake_node()
        drive(node)
        self.assertEqual(node.state, 'grasp_ready')
        events.clear()
        node.set_instruction('tuna can')
        self.assertEqual(node.state, 'rescan')
        self.assertFalse(node.plans)
        self.assertIsNone(node.selected)
        self.assertIsNone(node.plan_joints)
        self.assertIsNone(node.far)
        drive(node)
        self.assertEqual(node.state, 'grasp_ready')
        moves = [joints for name, joints in events if name == 'move']
        self.assertEqual(len(moves), 1)
        from vision_project.robot import SCAN_J
        np.testing.assert_allclose(moves[0], SCAN_J)

    def test_instruction_at_start_preserves_initial_home_and_scan(self):
        node, events, _ = fake_node()
        node.set_instruction('Spam can')
        self.assertEqual(node.state, 'start')
        drive(node)
        self.assertEqual(node.state, 'grasp_ready')
        self.assertEqual(len([event for event in events if event[0] == 'move']), 2)

    def test_explicit_home_service_still_moves_home(self):
        node, events, _ = fake_node()
        node.state = 'waiting'
        node.commands.put('home')
        node.process((node.source.bgr, node.source.depth))
        from vision_project.robot import HOME_J
        moves = [joints for name, joints in events if name == 'move']
        self.assertEqual(len(moves), 1)
        np.testing.assert_allclose(moves[0], HOME_J)
        self.assertEqual(node.state, 'home_ready')

    def test_plan_only_reobserves_before_final_plan(self):
        node, events, _ = fake_node()
        drive(node)
        self.assertEqual(node.state, 'grasp_ready')
        plans = [value for name, value in events if name == 'plan']
        self.assertEqual([p[0] for p in plans], [True, False])
        self.assertLess(plans[0][1], plans[1][1])
        self.assertFalse(any(name == 'close' for name, value in events))
        self.assertEqual(len([x for x in events if x[0] == 'path']), 1)
        self.assertFalse(node.result['detection_only'])
        self.assertEqual(node.result['observation_quality']['spam-0']['fused_points'], 250)
        json.dumps(node.result)

    def test_pick_entry_is_one_path_then_closes_and_splits_lift_retreat(self):
        node, events, _ = fake_node(pick=True)
        drive(node)
        self.assertEqual(node.state, 'picked')
        paths = [value for name, value in events if name == 'path']
        self.assertEqual(len(paths), 4)  # observation, continuous entry, lift, retreat
        np.testing.assert_allclose(paths[-2], .31)
        np.testing.assert_allclose(paths[-1], .4)
        close = next(i for i, (name, value) in enumerate(events) if name == 'close')
        self.assertEqual(events[close-1][0], 'path')  # closes right at the planned grasp: no extra insertion
        np.testing.assert_allclose(events[close-1][1][-1], .3)
        self.assertTrue((abs(events[close-1][1]-.2) < 1e-12).all(1).any())
        self.assertEqual(events[close+1][0], 'path')
        np.testing.assert_allclose(events[close+1][1], .31)
        self.assertTrue(node.result['grip_detected'])
        self.assertFalse(node.result['ready'])
        # No unplanned return-home motion with a held object.
        self.assertEqual(len([e for e in events if e[0] == 'move']), 2)

    def test_pick_closes_to_mask_width_minus_squeeze(self):
        # 풀 닫힘 대신 정면 마스크 폭(손가락 닫히는 방향) - 20 mm까지만 닫음
        node, events, _ = fake_node(pick=True)
        node.args.grip_squeeze = 20.
        plan = node.engine.plan
        def measured(*args, **kwargs):
            plans = plan(*args, **kwargs)
            for p in plans:
                p.terms['face_width_m'] = .066
            return plans
        node.engine.plan = measured
        drive(node)
        closes = [value for name, value in events if name == 'close']
        self.assertEqual(len(closes), 1)
        self.assertAlmostEqual(closes[0], 46.)
        self.assertEqual(node.state, 'picked')

    def test_motion_during_capture_does_not_close(self):
        node, events, q = fake_node(pick=True)
        node.state = 'fine'
        node.source.hook = lambda: q.__setitem__(0, q[0]+.1)
        node.process((node.source.bgr, node.source.depth))
        self.assertEqual(node.state, 'error')
        self.assertIn('moved during', node.result['error'])
        self.assertEqual(node.result['state_at_failure'], 'fine')
        self.assertIn('spam-0', node.result['observation_quality'])
        self.assertFalse(any(e[0] in ('grip', 'close') for e in events))

    def test_observation_only_cannot_execute(self):
        node, events, _ = fake_node()
        node.selected = SimpleNamespace(terms=dict(pick_allowed=False), reach=np.empty((0, 6)), leave=np.empty((0, 6)))
        with self.assertRaisesRegex(RuntimeError, 'observation-only'):
            node.execute({})
        self.assertFalse(events)

    def test_service_waits_past_intermediate_planning_publication(self):
        node, _, _ = fake_node()
        node.state = 'grasp_ready'
        node.result.update(ready=True, grasps=[{}])
        node.updated = time.monotonic()-1
        response = SimpleNamespace(success=False, message='')
        thread = Thread(target=node.get_positions, args=(None, response))
        thread.start()
        time.sleep(.03)
        node.state = 'grasp_refine'
        node.publish(None, empty_payload('planning_grasp'))
        time.sleep(.03)
        self.assertTrue(thread.is_alive())
        node.state = 'grasp_ready'
        node.publish(None, dict(ready=True, clusters=1, grasps=[{}]))
        thread.join(timeout=1.)
        self.assertFalse(thread.is_alive())
        self.assertTrue(response.success)

    def test_gripper_no_object_still_continues(self):
        # 너비/물체 감지로 파지 실패를 판정하지 않음: 닫히면 그대로 진행하고 닫힌 상태로 기록
        node, _, _ = fake_node()
        node.rg = SimpleNamespace(close_gripper=lambda: None, status_word=lambda: 0)
        with patch('vision_project.detection.time.sleep'):
            GraspDetector.grip(node)
        self.assertTrue(node.gripper_closed)


if __name__ == '__main__':
    unittest.main(verbosity=2)
