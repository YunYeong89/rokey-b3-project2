"""supervisor, worker(/pick_and_place · /inventory_check · /restock), place, emergency, bridge를 함께 실행합니다.

    ros2 launch vision_project robot.launch.py              # 실기 (SAM3.1 기본)
    ros2 launch vision_project robot.launch.py restock:=true                          # 시작 뒤 진열(restock) 한 번
    ros2 launch vision_project robot.launch.py restock:=true restock_products:='cola spam_can'
    ros2 launch vision_project robot.launch.py sim:=true    # simulation 브랜치 sim_robot: RG2 127.0.0.1,
                                                            # 봉투 = resource/place_sim.json (시뮬레이션 상자)
    ros2 launch vision_project robot.launch.py bridge:=false
먼저: 두산 bringup(dsr_controller2) 또는 sim_robot, RealSense(aligned depth), rokey_interfaces source,
restock은 worker가 FoundationPose 백엔드일 때 동작하고, 실행 중에도 언제든 ros2 run vision_project restock으로 보냅니다
(supervisor가 idle일 때 받음; 주문 · 재고 확인과 같은 대기열 규칙).
바구니 탐색은 주문의 첫 prepare에서만 실행합니다. HOME TCP를 base Z로 150 mm 올린 뒤 기존 고개 들기/좌우 탐색을 합니다.
launch 직후에는 바구니를 찾거나 탐색 이동하지 않습니다. 수동 티칭: place --teach view|center.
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
    emergency = ((emergency in ('true', '1') or (emergency == 'auto' and not sim)) and
                 value('dry_run').lower() not in ('true', '1'))
    if emergency:
        robot += ['--emergency']
    place = robot
    if sim:
        from ament_index_python.packages import get_package_share_directory
        place = robot+['--config', f'{get_package_share_directory("vision_project")}/resource/place_sim.json']
    common = dict(package='vision_project', output='screen', emulate_tty=True,
                  additional_env={'PYTHONUNBUFFERED': '1'})
    backend = value('grasp_backend')
    mesh = ['--mesh-grasp-config', value('mesh_grasp_config')] if value('mesh_grasp_config') else []
    if value('dry_run').lower() in ('true', '1'):
        if backend not in ('mesh', 'foundationpose'):
            raise ValueError('dry_run:=true requires grasp_backend:=mesh or foundationpose')
        arguments = ['--dry-run', '--headless', '--coarse-backend', value('coarse_backend'),
                     '--product-ids', *value('mesh_products').split(), '--grasp-backend', backend]+robot+mesh
        if value('stationary').lower() in ('true', '1'):
            arguments.append('--stationary')
        if value('mesh_output'):
            arguments += ['--output', value('mesh_output')]
        return [Node(executable='mesh_check', arguments=arguments, **common)]
    grasp = (['--normal'] if backend == 'normal' else ['--no-normal', '--grasp-backend', backend]+mesh)
    grasp += ['--observe-speed', value('observe_speed')]
    actions = [Node(executable='supervisor', arguments=robot, **common),
               Node(executable='worker', arguments=['--headless', '--coarse-backend', value('coarse_backend')]+robot+grasp,
                    **common),
               Node(executable='place', arguments=place, **common)]
    if emergency:
        monitor = ['--control', '--robot-namespace', value('robot_namespace'),
                   '--stop-mm', value('hand_stop_mm'), '--resume-mm', value('hand_resume_mm'),
                   '--clear-seconds', value('hand_clear_seconds')]
        if value('hand_model'):
            monitor += ['--hand-model', value('hand_model')]
        actions.append(Node(executable='emergency', arguments=monitor, **common))
    if value('bridge').lower() in ('true', '1'):
        actions.append(Node(executable='bridge', **common))
    if value('restock').lower() in ('true', '1'):
        if backend != 'foundationpose':
            raise ValueError('restock:=true requires grasp_backend:=foundationpose')
        actions.append(Node(executable='restock', arguments=['--products', *value('restock_products').split(),
                                                             '--wait', value('restock_wait')], **common))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_namespace', default_value='/dsr01/dsr_controller2/'),
        DeclareLaunchArgument('gripper_ip', default_value='192.168.1.1'),
        DeclareLaunchArgument('observe_speed', default_value='3.0',
                              description='SCAN to frontal observation speed scale (velocity x s, acceleration x s^2).'),
        DeclareLaunchArgument('sim', default_value='false', description='MuJoCo sim_robot: local RG2, simulated box.'),
        DeclareLaunchArgument('emergency', default_value='auto', choices=['auto', 'true', 'false'],
                              description='Hand pause/resume integration; auto enables it on the real robot.'),
        DeclareLaunchArgument('hand_model', default_value='', description='Optional Hand Landmarker model override.'),
        DeclareLaunchArgument('hand_stop_mm', default_value='150', description='Pause below this hand-to-robot distance.'),
        DeclareLaunchArgument('hand_resume_mm', default_value='200', description='Hand retreat distance required for resume.'),
        DeclareLaunchArgument('hand_clear_seconds', default_value='1',
                              description='Continuous hand absence or visible clearance duration before resume.'),
        DeclareLaunchArgument('bridge', default_value='true', description='Start the web command bridge.'),
        DeclareLaunchArgument('grasp_backend', default_value='foundationpose', choices=['normal', 'mesh', 'foundationpose'],
                              description='FoundationPose + cloud ICP (default), pointcloud mesh ICP, or bounding-box frontal grasp.'),
        DeclareLaunchArgument('mesh_grasp_config', default_value='', description='Optional mesh policy JSON path.'),
        DeclareLaunchArgument('dry_run', default_value='false',
                              description='Mesh diagnostics only; scan/category motion allowed, no grasp or RG2 commands.'),
        DeclareLaunchArgument('stationary', default_value='false', description='Dry run at the current pose; no observation motion.'),
        DeclareLaunchArgument('mesh_products', default_value='cola pepsi cup_ramen pepero',
                              description='Space-separated product IDs for mesh dry run.'),
        DeclareLaunchArgument('mesh_output', default_value='', description='Optional mesh report/artifact directory.'),
        DeclareLaunchArgument('coarse_backend', default_value='dino-reference',
                              choices=['dino-clip', 'dino-reference', 'sam3', 'direct'],
                              description='Inventory and ordered picks: category scan/approach, then fresh SAM3 product masks.'),
        DeclareLaunchArgument('restock', default_value='false',
                              description='Send one restock job once the supervisor is idle (FoundationPose worker).'),
        DeclareLaunchArgument('restock_products', default_value='cola pepsi pepero cup_ramen spam_can',
                              description='Space-separated products.json ids for restock:=true.'),
        DeclareLaunchArgument('restock_wait', default_value='900',
                              description='Seconds the restock client waits for the supervisor to become idle.'),
        OpaqueFunction(function=nodes),
    ])
