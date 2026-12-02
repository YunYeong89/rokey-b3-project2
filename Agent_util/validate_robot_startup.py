"""Offline startup regression checks using real ROS service types and a fake controller."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from dsr_msgs2 import srv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision_project import calibration
from vision_project.robot import ObservationRobot


class Controller:
    def __init__(self, mode=1, configured=False, motion=0, reject=None, ignore=None):
        self.mode, self.motion, self.reject, self.ignore = mode, motion, reject, ignore
        self.tool = calibration.TOOL_NAME if configured else 'other tool'
        self.tcp = calibration.TCP_NAME if configured else 'other tcp'
        self.calls = []

    def create_client(self, kind, name, callback_group=None):
        def call(request):
            self.calls.append((kind, request))
            response = kind.Response()
            response.success = kind is not self.reject
            if kind is srv.CheckMotion:
                response.status = self.motion
            elif kind is srv.GetRobotMode:
                response.robot_mode = self.mode
            elif kind is srv.SetRobotMode:
                # Model DRFL caching the requested mode even when the setter rejects it.
                if kind is not self.ignore:
                    self.mode = request.robot_mode
            elif kind in (srv.GetCurrentTool, srv.GetCurrentTcp):
                response.info = self.tool if kind is srv.GetCurrentTool else self.tcp
            elif kind in (srv.SetCurrentTool, srv.SetCurrentTcp):
                response.success = response.success and self.mode == 0
                if response.success and kind is not self.ignore:
                    if kind is srv.SetCurrentTool:
                        self.tool = request.name
                    else:
                        self.tcp = request.name
            elif kind is srv.MoveJoint:
                response.success = response.success and self.mode == 1
            return SimpleNamespace(done=lambda: True, result=lambda: response)
        return SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=call)

    def mode_requests(self):
        return [request.robot_mode for kind, request in self.calls if kind is srv.SetRobotMode]

    def setters(self):
        return [kind for kind, _ in self.calls if kind in (srv.SetCurrentTool, srv.SetCurrentTcp)]


class StartupTests(unittest.TestCase):
    def test_wrong_settings_use_manual_then_auto_without_motion(self):
        for mode in (0, 1):
            with self.subTest(mode=mode):
                node = Controller(mode=mode)
                ObservationRobot(node, None)
                self.assertEqual(node.mode_requests(), [0, 1] if mode == 1 else [1])
                self.assertEqual(node.setters(), [srv.SetCurrentTool, srv.SetCurrentTcp])
                self.assertEqual((node.tool, node.tcp), (calibration.TOOL_NAME, calibration.TCP_NAME))
                self.assertFalse(any(kind is srv.MoveJoint for kind, _ in node.calls))

    def test_correct_settings_skip_tool_tcp_writes(self):
        for mode in (0, 1):
            with self.subTest(mode=mode):
                node = Controller(mode=mode, configured=True)
                ObservationRobot(node, None)
                self.assertFalse(node.setters())
                self.assertEqual(node.mode_requests(), [1] if mode == 0 else [])

    def test_active_motion_stops_before_configuration(self):
        for motion in (1, 2):
            with self.subTest(motion=motion):
                node = Controller(motion=motion)
                with self.assertRaisesRegex(RuntimeError, 'stationary'):
                    ObservationRobot(node, None)
                self.assertFalse(node.mode_requests() or node.setters())

    def test_measure_mode_is_not_overridden(self):
        node = Controller(mode=2)
        with self.assertRaisesRegex(RuntimeError, 'robot mode 2'):
            ObservationRobot(node, None)
        self.assertFalse(node.mode_requests() or node.setters())

    def test_rejected_mode_stops_even_if_getter_would_report_requested_mode(self):
        for configured in (False, True):
            with self.subTest(configured=configured):
                node = Controller(mode=0 if configured else 1, configured=configured, reject=srv.SetRobotMode)
                with self.assertRaisesRegex(RuntimeError, 'Controller rejected system/set_robot_mode'):
                    ObservationRobot(node, None)
                self.assertEqual(node.mode_requests(), [1] if configured else [0])
                self.assertFalse(node.setters())

    def test_rejected_setting_leaves_manual_without_motion(self):
        for rejected in (srv.SetCurrentTool, srv.SetCurrentTcp):
            with self.subTest(rejected=rejected):
                node = Controller(reject=rejected)
                with self.assertRaisesRegex(RuntimeError, 'Controller rejected'):
                    ObservationRobot(node, None)
                self.assertEqual(node.mode_requests(), [0])
                self.assertFalse(any(kind is srv.MoveJoint for kind, _ in node.calls))

    def test_unapplied_mode_or_setting_is_reported(self):
        for ignored in (srv.SetRobotMode, srv.SetCurrentTool, srv.SetCurrentTcp):
            with self.subTest(ignored=ignored):
                node = Controller(ignore=ignored)
                with self.assertRaisesRegex(RuntimeError, 'mode does not match|did not activate'):
                    ObservationRobot(node, None)
                self.assertEqual(node.mode_requests(), [0])

    def test_motion_after_configuration_keeps_slow_joint_limits(self):
        node = Controller()
        robot = ObservationRobot(node, None)
        robot.move([0, 0, 90, 0, 90, 90])
        kind, request = node.calls[-1]
        self.assertIs(kind, srv.MoveJoint)
        self.assertEqual((request.vel, request.acc, request.sync_type, request.radius), (15., 5., 0, 0.))

    def test_spline_is_one_controller_request_with_joint_units_and_synchronous_completion(self):
        import numpy as np
        node = Controller()
        robot = ObservationRobot(node, None)
        path = np.array([[.01]*6, [.02]*6, [0.]*6])
        future = robot.start_spline(path)
        robot.finish_spline(future)
        kind, request = node.calls[-1]
        self.assertIs(kind, srv.MoveSplineJoint)
        self.assertEqual(request.pos_cnt, 3)
        np.testing.assert_allclose([row.data for row in request.pos], np.degrees(path))
        self.assertEqual(list(request.vel), [15.]*6)
        self.assertEqual(list(request.acc), [5.]*6)
        self.assertEqual((request.sync_type, request.time, request.mode), (0, 0., 0))
        self.assertFalse(any(kind is srv.MoveJoint for kind, _ in node.calls))
        robot.stop_motion()
        self.assertIs(node.calls[-1][0], srv.MoveStop)
        self.assertEqual(node.calls[-1][1].stop_mode, 2)

    def test_move_path_sends_one_spline_instead_of_stopping_at_each_waypoint(self):
        import numpy as np
        node = Controller()
        robot = ObservationRobot(node, None)
        path = np.linspace(np.zeros(6), np.full(6, .2), 12)
        robot.move_path(path)
        moves = [(kind, request) for kind, request in node.calls if kind in (srv.MoveJoint, srv.MoveSplineJoint)]
        self.assertEqual(len(moves), 1)
        self.assertIs(moves[0][0], srv.MoveSplineJoint)
        self.assertEqual(moves[0][1].pos_cnt, 12)
        np.testing.assert_allclose(moves[0][1].pos[-1].data, np.degrees(path[-1]))

    def test_single_or_repeated_target_is_one_move_without_spline(self):
        import numpy as np
        node = Controller()
        robot = ObservationRobot(node, None)
        robot.move_path(np.full((8, 6), .1))
        moves = [(kind, request) for kind, request in node.calls if kind in (srv.MoveJoint, srv.MoveSplineJoint)]
        self.assertEqual(len(moves), 1)
        self.assertIs(moves[0][0], srv.MoveJoint)

    def test_rejected_spline_never_falls_back_to_waypoint_moves(self):
        import numpy as np
        node = Controller(reject=srv.MoveSplineJoint)
        robot = ObservationRobot(node, None)
        with self.assertRaisesRegex(RuntimeError, 'move_spline_joint'):
            robot.move_path(np.array([[.1]*6, [.2]*6]))
        self.assertFalse(any(kind is srv.MoveJoint for kind, _ in node.calls))

    def test_spline_timeout_stops_outstanding_motion(self):
        import numpy as np
        from unittest.mock import patch
        robot = ObservationRobot.__new__(ObservationRobot)
        stopped = []
        robot.motion_timeout = .1
        robot.start_spline = lambda path: SimpleNamespace(done=lambda: False)
        robot.stop_motion = lambda: stopped.append(True)
        with patch('vision_project.robot.time.monotonic', side_effect=[0., 1.]), self.assertRaises(TimeoutError):
            robot.move_path(np.array([[.1]*6, [.2]*6]))
        self.assertEqual(stopped, [True])


if __name__ == '__main__':
    unittest.main(verbosity=2)
