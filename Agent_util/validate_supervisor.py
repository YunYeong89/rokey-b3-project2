"""Supervisor startup failures and reset recovery, with ROS and the controller stubbed."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def module(name, **attributes):
    result = ModuleType(name)
    result.__dict__.update(attributes)
    return result


class Message:
    def __init__(self, **values):
        self.__dict__.update(values)


modules = {
    'rclpy': module('rclpy', create_node=Mock()),
    'rclpy.action': module('rclpy.action', ActionClient=Mock()),
    'rclpy.callback_groups': module('rclpy.callback_groups', ReentrantCallbackGroup=object),
    'rclpy.utilities': module('rclpy.utilities', remove_ros_args=lambda argv: argv),
    'std_msgs': module('std_msgs'),
    'std_msgs.msg': module('std_msgs.msg', String=Message),
    'rokey_interfaces': module('rokey_interfaces'),
    'rokey_interfaces.action': module('rokey_interfaces.action', InventoryCheck=object, PickPlace=object),
    'rokey_interfaces.srv': module('rokey_interfaces.srv', RobotCommand=object),
}
sys.modules.update(modules)
from vision_project import supervisor


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.node, self.thread, self.robot = Mock(), Mock(), Mock()
        self.patches = [
            patch.object(supervisor.rclpy, 'create_node', return_value=self.node),
            patch.object(supervisor, 'spin'),
            patch.object(supervisor, 'Thread', self.thread),
            patch.object(supervisor, 'ObservationRobot', return_value=self.robot),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        self.args = SimpleNamespace(robot_namespace='/dsr01/dsr_controller2/', motion_timeout=120.)

    def test_initialization_runs_inside_startup_thread(self):
        node = supervisor.Supervisor(self.args)
        supervisor.ObservationRobot.assert_not_called()
        self.assertIsNone(node.robot)
        self.thread.assert_called_once_with(target=node.start, daemon=True)
        self.thread.return_value.start.assert_called_once()

    def test_controller_initialization_failure_keeps_status_and_retries_on_reset(self):
        for error in (TimeoutError('Controller service unavailable: motion/check_motion'),
                      RuntimeError('Controller rejected tcp/set_current_tcp')):
            with self.subTest(error=str(error)):
                node = supervisor.Supervisor(self.args)
                supervisor.ObservationRobot.side_effect = error
                node.start()
                self.assertEqual(node.state, 'error')
                self.assertIn(str(error), node.message)
                self.assertIsNone(node.robot)
                self.node.create_publisher.return_value.publish.assert_called()
                self.robot.move.assert_not_called()
                reply = node.command(Message(command='reset', payload=''), Message())
                self.assertTrue(reply.accepted)
                with patch.object(node, 'open_gripper') as release:
                    supervisor.ObservationRobot.side_effect = None
                    node.start(release=True)
                    release.assert_called_once()
                self.assertEqual(node.state, 'idle')
                self.assertIs(node.robot, self.robot)
                self.robot.move.assert_called_with(supervisor.HOME_J)
                self.robot.reset_mock()

    def test_home_failure_reports_error_without_reinitializing_controller(self):
        node = supervisor.Supervisor(self.args)
        self.robot.move.side_effect = RuntimeError('Controller rejected motion/move_joint')
        node.start()
        self.assertEqual(node.state, 'error')
        self.assertIn('motion/move_joint', node.message)
        self.robot.move.side_effect = None
        node.start()
        self.assertEqual(node.state, 'idle')
        supervisor.ObservationRobot.assert_called_once()


if __name__ == '__main__':
    unittest.main(verbosity=2)
