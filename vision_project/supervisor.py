"""supervisor 노드: 대기 상태(HOME_J) 로봇을 총괄하고, 명령마다 worker 액션을 하나씩 보냅니다.

state: starting(tool/TCP 설정 · HOME_J · 액션 서버 대기) -> idle -> busy -> idle
       | holding (상품을 쥔 채 멈춤) | error (HOME_J로 못 돌아감). holding · error는 reset까지 명령을 받지 않습니다.
/supervisor/command (RobotCommand): order {"product_ids", "new_bag"} -> /pick_and_place, inventory {"product_ids"} ->
/inventory_check, restock {"product_ids"} -> /restock (PickPlace 형식, 비우면 진열 대상 전부: ros2 run vision_project restock),
new_bag (다음 주문은 봉투 기록을 비우고 시작), status,
reset (holding/error에서: 직원이 상품을 받친 상태로 RG2를 다 연 뒤 HOME_J -> idle).
/robot_state (std_msgs/String JSON): state, job, event(started | feedback | result), feedback, result — 1초마다도 냄.
"""
import argparse
import json
import sys
from threading import Lock, Thread
import time

import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String

from vision_project.robot import HOME_J, ObservationRobot, spin


class Supervisor:
    def __init__(self, args):
        from rokey_interfaces.action import InventoryCheck, PickPlace
        from rokey_interfaces.srv import RobotCommand
        self.PickPlace, self.InventoryCheck = PickPlace, InventoryCheck
        self.node = rclpy.create_node('supervisor')
        group = ReentrantCallbackGroup()
        self.state, self.job, self.new_bag, self.message, self.lock = 'starting', None, True, '', Lock()
        self.publisher = self.node.create_publisher(String, 'robot_state', 10)
        self.actions = dict(order=ActionClient(self.node, PickPlace, 'pick_and_place', callback_group=group),
                            inventory=ActionClient(self.node, InventoryCheck, 'inventory_check', callback_group=group),
                            restock=ActionClient(self.node, PickPlace, 'restock', callback_group=group))
        self.node.create_service(RobotCommand, 'supervisor/command', self.command, callback_group=group)
        self.node.create_timer(1., lambda: self.publish(), callback_group=group)
        self.args, self.callback_group, self.robot = args, group, None
        self.emergency, self.emergency_at, self.gates = {}, 0., {}
        if args.emergency:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.emergency_sub = self.node.create_subscription(String, 'emergency/status', self.emergency_status,
                                                               qos, callback_group=group)
            self.gates_sub = self.node.create_subscription(String, 'emergency/gates', self.gate_status, 10,
                                                           callback_group=group)
            self.emergency_ack = self.node.create_publisher(String, 'emergency/supervisor_ack', 10)
            self.emergency_timer = self.node.create_timer(.1, self.acknowledge_emergency, callback_group=group)
        self.executor = spin(self.node)
        Thread(target=self.start, daemon=True).start()

    def emergency_status(self, message):
        try:
            status = json.loads(message.data)
            if not isinstance(status, dict) or status.get('protocol') != 1:
                return
        except (ValueError, TypeError):
            return
        with self.lock:
            self.emergency, self.emergency_at = status, time.monotonic()
            if (self.job or {}).get('kind') in ('order', 'restock') and self.state in ('busy', 'paused_safety'):
                state = 'paused_safety' if status.get('block_motion') else 'busy'
                changed = state != self.state
                self.state = state
                self.message = status.get('reason', '') if self.state == 'paused_safety' else ''
                if changed:
                    self.publish()

    def gate_status(self, message):
        try:
            status = json.loads(message.data)
            if not isinstance(status, dict) or status.get('protocol') != 1:
                return
            role = status.get('role')
            if role not in ('supervisor', 'worker', 'place'):
                return
        except (ValueError, TypeError):
            return
        with self.lock:
            self.gates[role] = status, time.monotonic()

    def acknowledge_emergency(self):
        with self.lock:
            now, pause_id = time.monotonic(), self.emergency.get('pause_id')
            # 실행 중인 모션 노드의 게이트만 확인합니다 (restock.launch.py에는 place가 없음: --emergency-roles worker).
            roles = ('supervisor', *self.args.emergency_roles)
            participants = [self.gates.get(role, ({}, 0.)) for role in roles]
            ready = all(now-received <= .6 and gate.get('ready') is True for gate, received in participants)
            closed = bool(ready and pause_id and all(gate.get('pause_id') == pause_id and
                          gate.get('gates_closed') and gate.get('timers_frozen') for gate, _ in participants))
            worker = self.gates.get('worker', ({}, 0.))[0]
            motion_known = ready and all(isinstance(gate.get('motion_active'), bool) for gate, _ in participants)
            data = dict(protocol=1, ready=ready, pause_id=pause_id,
                        gates_closed=closed, timers_frozen=closed,
                        motion_active=(any(gate['motion_active'] for gate, _ in participants) if motion_known else None),
                        worker_phase=worker.get('phase', 'unknown'),
                        worker_order_id=worker.get('order_id'),
                        pick_restart_pause_id=worker.get('pick_restart_pause_id'),
                        pick_restart_order_id=worker.get('order_id'))
        self.emergency_ack.publish(String(data=json.dumps(data)))

    def start(self, release=False):
        try:
            if self.robot is None:
                self.robot = ObservationRobot(self.node, self.callback_group, self.args.robot_namespace,
                                              self.args.motion_timeout, emergency=self.args.emergency,
                                              role='supervisor')  # tool/TCP 설정
            if release:
                self.open_gripper()
            self.robot.move(HOME_J)
            for name, client in self.actions.items():
                while not client.wait_for_server(timeout_sec=5.):
                    print(f'Supervisor: waiting for the worker {name} action', flush=True)
            self.set_state('idle', 'ready at HOME_J')
        except Exception as error:
            self.set_state('error', f'startup failed: {error}')

    def set_state(self, state, message=''):
        self.state, self.message = state, message
        print(f'Supervisor: {state} {message}', flush=True)
        self.publish()

    def publish(self, event=None, **data):
        self.publisher.publish(String(data=json.dumps(
            dict(state=self.state, message=self.message, job=self.job, new_bag=self.new_bag, event=event, **data),
            ensure_ascii=False)))

    def command(self, request, response):
        command, payload = request.command, json.loads(request.payload or '{}')
        response.accepted, response.message = True, command
        with self.lock:
            if command == 'status':
                response.message = json.dumps(dict(state=self.state, message=self.message, job=self.job))
            elif command == 'new_bag':
                self.new_bag = True
            elif command == 'reset':
                if self.state not in ('holding', 'error'):
                    response.accepted, response.message = False, f'nothing to reset ({self.state})'
                else:
                    self.state = 'starting'
                    Thread(target=self.start, args=(True,), daemon=True).start()
            elif command in self.actions:
                if self.state != 'idle':
                    response.accepted, response.message = False, f'busy: robot {self.state}'
                elif command in ('order', 'restock') and self.args.emergency and not (
                        time.monotonic()-self.emergency_at <= .5 and self.emergency.get('ready') and
                        self.emergency.get('proximity_state') == 'CLEAR' and
                        not self.emergency.get('block_motion')):
                    response.accepted, response.message = False, 'hand monitor is not ready or hand clearance is pending'
                else:
                    ids = [str(pid) for pid in payload.get('product_ids', [])]
                    if command == 'order':
                        goal = self.PickPlace.Goal(order_id=request.order_id, product_ids=ids,
                                                   new_bag=bool(payload.get('new_bag')) or self.new_bag)
                        self.new_bag = False
                    elif command == 'restock':
                        goal = self.PickPlace.Goal(order_id=request.order_id, product_ids=ids, new_bag=False)
                    else:
                        goal = self.InventoryCheck.Goal(product_ids=ids)
                    self.job = dict(kind=command, order_id=request.order_id, product_ids=ids)
                    self.state = 'busy'
                    self.actions[command].send_goal_async(goal, feedback_callback=self.feedback).add_done_callback(
                        self.goal_response)
                    self.publish('started')
            else:
                response.accepted, response.message = False, f'unknown command {command!r}'
        return response

    def goal_response(self, future):
        handle = future.result()
        if handle is None or not handle.accepted:
            return self.finish(dict(success=False, message='worker rejected the goal'), holding=False)
        handle.get_result_async().add_done_callback(lambda result: self.finish(self.fields(result.result().result)))

    def feedback(self, message):
        self.publish('feedback', feedback=self.fields(message.feedback))

    @staticmethod
    def fields(message):
        return {name: list(value) if not isinstance(value, (str, bool, int, float)) else value
                for name, value in ((name, getattr(message, name)) for name in message.get_fields_and_field_types())}

    def finish(self, result, holding=None):
        try:
            self.robot.gate.wait()
        except RuntimeError as error:
            self.publish('result', result=dict(result, success=False, message=str(error)))
            self.job = None
            return self.set_state('error', str(error))
        holding = bool(result.get('holding')) if holding is None else holding
        self.publish('result', result=result)
        job, self.job = self.job, None
        if holding:
            return self.set_state('holding', f'{job["kind"]} {job["order_id"]} stopped holding an item: reset after '
                                            'taking it from the gripper')
        try:  # worker는 HOME_J에서 끝냄; 아니면 대기 자세로
            if abs(np.asarray(self.robot.joints())-HOME_J).max() > 1.:
                self.robot.move(HOME_J)
            self.set_state('idle', result.get('message', ''))
        except Exception as error:
            self.set_state('error', f'HOME_J failed: {error}')

    def open_gripper(self):
        from vision_project.onrobot import RG
        rg = RG('rg2', self.args.gripper_ip, self.args.gripper_port)
        try:
            with self.robot.gate.command():
                rg.move_gripper(rg.max_width)
            time.sleep(2.)
        finally:
            rg.close_connection()


def main():
    parser = argparse.ArgumentParser(description='Robot state supervisor: HOME_J idle pose and worker action dispatch.')
    parser.add_argument('--robot-namespace', default='/dsr01/dsr_controller2/')
    parser.add_argument('--motion-timeout', type=float, default=120.)
    parser.add_argument('--emergency', action='store_true', help='Integrate the hand monitor with worker/place motion gates.')
    parser.add_argument('--emergency-roles', nargs='+', default=['worker', 'place'], choices=['worker', 'place'],
                        help='Motion gates (besides the supervisor) that must acknowledge the hand monitor; '
                             'restock.launch.py runs without place.')
    parser.add_argument('--gripper-ip', default='192.168.1.1')
    parser.add_argument('--gripper-port', type=int, default=502)
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    try:
        Supervisor(args)
        while rclpy.ok():
            time.sleep(.5)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
