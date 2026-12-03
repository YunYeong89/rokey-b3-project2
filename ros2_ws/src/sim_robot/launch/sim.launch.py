"""MuJoCo simulation (launch/launch.sh: viewer + wrist color/depth windows) and the mock robot node in one terminal.

    ros2 launch sim_robot sim.launch.py                          # sim_root: this repository (symlink install)
    ros2 launch sim_robot sim.launch.py sim_root:=/path/to/vision_with_ur5e gripper_port:=502
The mock node runs with the simulation's Python (python, default <sim_root>/.venv/bin/python: mujoco, numpy<2,
scipy, pymodbus) on the sourced ROS PYTHONPATH, not the system ROS Python.
The wrist camera is mounted at the real hand-eye result (camera_calibration, default vision_project's
resource/T_gripper2camera.npy when vision_project is installed), so the robot code's calibration matches the images.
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


def default_calibration():
    try:
        from ament_index_python.packages import get_package_share_directory
        path = Path(get_package_share_directory('vision_project'))/'resource/T_gripper2camera.npy'
        return str(path) if path.exists() else ''
    except Exception:
        return ''


def generate_launch_description():
    root = LaunchConfiguration('sim_root')
    return LaunchDescription([
        DeclareLaunchArgument('sim_root', default_value=default_root(),
                              description='Repository with launch/launch.sh and assets/ (vision_with_ur5e / benchmark).'),
        DeclareLaunchArgument('gripper_port', default_value='502'),
        DeclareLaunchArgument('python', default_value=[root, '/.venv/bin/python'],
                              description='Interpreter of the mock node (needs mujoco, scipy, pymodbus, numpy<2).'),
        DeclareLaunchArgument('camera_calibration', default_value=default_calibration(),
                              description='Controller TCP <- color optical .npy (mm); empty keeps the model mount.'),
        ExecuteProcess(cmd=['bash', [root, '/launch/launch.sh'], '--robot', 'm0609'], output='screen',
                       emulate_tty=True,
                       additional_env={'UR_VISION_CAMERA_CALIBRATION': LaunchConfiguration('camera_calibration')}),
        Node(package='sim_robot', executable='sim_robot', output='screen', emulate_tty=True,
             prefix=LaunchConfiguration('python'),
             parameters=[{'sim_root': root, 'gripper_port': LaunchConfiguration('gripper_port')}]),
    ])
