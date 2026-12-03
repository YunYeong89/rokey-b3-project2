"""MuJoCo simulation (launch/launch.sh: viewer + wrist color/depth windows) and the mock robot node in one terminal.

    ros2 launch sim_robot sim.launch.py                          # sim_root: this repository (symlink install)
    ros2 launch sim_robot sim.launch.py sim_root:=/path/to/vision_with_ur5e gripper_port:=502
Then run the robot code as on the real cell, with the gripper at 127.0.0.1, e.g.
    ros2 launch vision_project robot.launch.py gripper_ip:=127.0.0.1
"""
import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def default_root():
    here = Path(__file__).resolve()  # ros2_ws/src/sim_robot/launch/ in the source tree with --symlink-install
    return os.environ.get('SIM_ROOT') or str(here.parents[4] if (here.parents[4]/'launch/launch.sh').exists()
                                             else Path.home()/'vision_with_ur5e')


def generate_launch_description():
    root = LaunchConfiguration('sim_root')
    return LaunchDescription([
        DeclareLaunchArgument('sim_root', default_value=default_root(),
                              description='Repository with launch/launch.sh and assets/ (vision_with_ur5e / benchmark).'),
        DeclareLaunchArgument('gripper_port', default_value='502'),
        ExecuteProcess(cmd=['bash', [root, '/launch/launch.sh'], '--robot', 'm0609'], output='screen',
                       emulate_tty=True),
        Node(package='sim_robot', executable='sim_robot', output='screen', emulate_tty=True,
             parameters=[{'sim_root': root, 'gripper_port': LaunchConfiguration('gripper_port')}]),
    ])
