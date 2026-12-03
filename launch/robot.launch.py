"""supervisor, worker(/pick_and_place · /inventory_check), place, bridge를 함께 실행합니다.

    ros2 launch vision_project robot.launch.py            # SAM3.1 (기본)
    ros2 launch vision_project robot.launch.py bridge:=false
먼저: 두산 bringup(dsr_controller2), RealSense(aligned depth), rokey_interfaces source, 봉투 티칭(place --teach).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    namespace = LaunchConfiguration('robot_namespace')
    common = dict(package='vision_project', output='screen', emulate_tty=True,
                  additional_env={'PYTHONUNBUFFERED': '1'})
    return LaunchDescription([
        DeclareLaunchArgument('robot_namespace', default_value='/dsr01/dsr_controller2/'),
        DeclareLaunchArgument('gripper_ip', default_value='192.168.1.1'),
        DeclareLaunchArgument('bridge', default_value='true', description='Start the web command bridge.'),
        Node(executable='supervisor', arguments=['--robot-namespace', namespace,
                                                 '--gripper-ip', LaunchConfiguration('gripper_ip')], **common),
        Node(executable='worker', arguments=['--headless', '--robot-namespace', namespace,
                                             '--gripper-ip', LaunchConfiguration('gripper_ip')], **common),
        Node(executable='place', arguments=['--robot-namespace', namespace,
                                            '--gripper-ip', LaunchConfiguration('gripper_ip')], **common),
        Node(executable='bridge', condition=IfCondition(LaunchConfiguration('bridge')), **common),
    ])
