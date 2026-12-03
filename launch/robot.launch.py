"""supervisor, worker(/pick_and_place · /inventory_check), place, bridge를 함께 실행합니다.

    ros2 launch vision_project robot.launch.py              # 실기 (SAM3.1 기본)
    ros2 launch vision_project robot.launch.py sim:=true    # simulation 브랜치 sim_robot: RG2 127.0.0.1,
                                                            # 봉투 = resource/place_sim.json (시뮬레이션 상자)
    ros2 launch vision_project robot.launch.py bridge:=false
먼저: 두산 bringup(dsr_controller2) 또는 sim_robot, RealSense(aligned depth), rokey_interfaces source,
실기는 촬영 자세가 없으면 현재 화면의 빈 바구니를 인식해 촬영 자세와 중심을 자동 저장합니다.
바구니가 보이지 않으면 place는 이동 없이 대기합니다. 수동 티칭: place --teach view|center.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    value = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    sim = value('sim').lower() in ('true', '1')
    robot = ['--robot-namespace', value('robot_namespace'),
             '--gripper-ip', '127.0.0.1' if sim else value('gripper_ip')]
    place = robot
    if sim:
        from ament_index_python.packages import get_package_share_directory
        place = robot+['--config', f'{get_package_share_directory("vision_project")}/resource/place_sim.json']
    common = dict(package='vision_project', output='screen', emulate_tty=True,
                  additional_env={'PYTHONUNBUFFERED': '1'})
    actions = [Node(executable='supervisor', arguments=robot, **common),
               Node(executable='worker', arguments=['--headless', '--coarse-backend', value('coarse_backend')]+robot,
                    **common),
               Node(executable='place', arguments=place, **common)]
    if value('bridge').lower() in ('true', '1'):
        actions.append(Node(executable='bridge', **common))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_namespace', default_value='/dsr01/dsr_controller2/'),
        DeclareLaunchArgument('gripper_ip', default_value='192.168.1.1'),
        DeclareLaunchArgument('sim', default_value='false', description='MuJoCo sim_robot: local RG2, simulated box.'),
        DeclareLaunchArgument('bridge', default_value='true', description='Start the web command bridge.'),
        DeclareLaunchArgument('coarse_backend', default_value='dino-reference',
                              choices=['dino-clip', 'dino-reference', 'sam3', 'direct'],
                              description='Inventory category scan; fine counting uses SAM3. Ordered picks stay direct.'),
        OpaqueFunction(function=nodes),
    ])
