"""restock 전용: supervisor, worker(/restock, FoundationPose), emergency(실기 기본), restock 클라이언트를 함께 실행합니다.
    ros2 launch vision_project restock.launch.py                                   # 실기, 진열 대상 전부
    ros2 launch vision_project restock.launch.py products:='cola pepsi'            # 일부 상품만
    ros2 launch vision_project restock.launch.py start:=false                      # 노드만 (나중에 ros2 run vision_project restock)
    ros2 launch vision_project restock.launch.py emergency:=false                  # 손 감지 연동 없이
먼저: 두산 bringup(dsr_controller2), RealSense(aligned depth), rokey_interfaces source.
클라이언트는 supervisor가 HOME_J에서 idle이 된 뒤 restock을 보내고, 결과를 받으면 끝납니다 (place · bridge는 띄우지 않음).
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
    emergency = value('emergency').lower()
    emergency = emergency in ('true', '1') or (emergency == 'auto' and not sim)
    if emergency:
        robot += ['--emergency']
    common = dict(package='vision_project', output='screen', emulate_tty=True,
                  additional_env={'PYTHONUNBUFFERED': '1'})
    mesh = ['--mesh-grasp-config', value('mesh_grasp_config')] if value('mesh_grasp_config') else []
    worker = ['--headless', '--coarse-backend', value('coarse_backend'), '--no-normal',
              '--grasp-backend', 'foundationpose', '--observe-speed', value('observe_speed')]+robot+mesh
    # place 노드를 띄우지 않으므로 supervisor는 worker 게이트만 손 감지 확인에 넣습니다.
    supervisor = robot+(['--emergency-roles', 'worker'] if emergency else [])
    actions = [Node(executable='supervisor', arguments=supervisor, **common),
               Node(executable='worker', arguments=worker, **common)]
    if emergency:
        monitor = ['--control', '--robot-namespace', value('robot_namespace'),
                   '--stop-mm', value('hand_stop_mm'), '--resume-mm', value('hand_resume_mm'),
                   '--clear-seconds', value('hand_clear_seconds')]
        if value('hand_model'):
            monitor += ['--hand-model', value('hand_model')]
        actions.append(Node(executable='emergency', arguments=monitor, **common))
    if value('start').lower() in ('true', '1'):
        actions.append(Node(executable='restock', arguments=['--products', *value('products').split(),
                                                             '--wait', value('wait')], **common))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('products', default_value='cola pepsi pepero cup_ramen spam_can',
                              description='Space-separated products.json ids to restock.'),
        DeclareLaunchArgument('start', default_value='true',
                              description='Send the restock job once the supervisor is idle (false: nodes only).'),
        DeclareLaunchArgument('wait', default_value='900',
                              description='Seconds the client waits for the supervisor to become idle.'),
        DeclareLaunchArgument('robot_namespace', default_value='/dsr01/dsr_controller2/'),
        DeclareLaunchArgument('gripper_ip', default_value='192.168.1.1'),
        DeclareLaunchArgument('observe_speed', default_value='3.0'),
        DeclareLaunchArgument('coarse_backend', default_value='dino-reference',
                              choices=['dino-clip', 'dino-reference', 'sam3', 'direct']),
        DeclareLaunchArgument('mesh_grasp_config', default_value='', description='Optional mesh policy JSON path.'),
        DeclareLaunchArgument('sim', default_value='false', description='MuJoCo sim_robot: local RG2.'),
        DeclareLaunchArgument('emergency', default_value='auto', choices=['auto', 'true', 'false'],
                              description='Hand pause/resume integration; auto enables it on the real robot.'),
        DeclareLaunchArgument('hand_model', default_value='', description='Optional Hand Landmarker model override.'),
        DeclareLaunchArgument('hand_stop_mm', default_value='150', description='Pause below this hand-to-robot distance.'),
        DeclareLaunchArgument('hand_resume_mm', default_value='200', description='Hand retreat distance required for resume.'),
        DeclareLaunchArgument('hand_clear_seconds', default_value='1',
                              description='Continuous hand absence or visible clearance duration before resume.'),
        OpaqueFunction(function=nodes),
    ])
