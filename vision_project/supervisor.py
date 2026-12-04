"""supervisor 노드: 대기 상태(HOME_J) 로봇을 총괄하고, 명령마다 worker 액션을 하나씩 보냅니다.

state: starting(tool/TCP 설정 · HOME_J · 액션 서버 대기) -> idle -> busy -> idle
       | holding (상품을 쥔 채 멈춤) | error (HOME_J로 못 돌아감). holding · error는 reset까지 명령을 받지 않습니다.
/supervisor/command (RobotCommand): order {"product_ids", "new_bag"} -> /pick_and_place, inventory {"product_ids"} ->
/inventory_check, new_bag (다음 주문은 봉투 기록을 비우고 시작), status,
reset (holding/error에서: 직원이 상품을 받친 상태로 RG2를 다 연 뒤 HOME_J -> idle).
scan {"product_id", "side": "observe" | "up" | "down", "observation", "approved_plan"} -> /product_scan (product_scan_3d 스캔 노드,
  없으면 거절). 스캔이 HOME_J 밖에서 멈추면(at_home false) 움직이지 않고 error로 둔다.
  observe가 물건을 찾으면 scan_hold: 영역에 물건이 있으므로 scan_end까지 scan 말고 다른 작업(order 등)은 거절한다.
cancel (진행 중인 scan만 취소: 스캔 노드가 HOME_J로 돌아온다), scan_end (scan_hold를 푼다: 영역을 비웠을 때).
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
                            inventory=ActionClient(self.node, InventoryCheck, 'inventory_check', callback_group=group))
        self.optional, self.ProductScan = set(), None
        self.scan_hold, self.goal_handle = False, None  # 스캔 영역에 물건이 있음, 진행 중인 목표
        try:  # rokey_interfaces에 ProductScan이 있을 때만 scan 명령을 받는다
            from rokey_interfaces.action import ProductScan
            self.ProductScan = ProductScan
            self.actions['scan'] = ActionClient(self.node, ProductScan, 'product_scan', callback_group=group)
            self.optional.add('scan')  # 스캔 노드는 없어도 시작한다
        except ImportError:
            pass
        self.node.create_service(RobotCommand, 'supervisor/command', self.command, callback_group=group)
        self.node.create_timer(1., lambda: self.publish(), callback_group=group)
        self.executor = spin(self.node)
        self.args, self.callback_group, self.robot = args, group, None
        Thread(target=self.start, daemon=True).start()

    def start(self, release=False):
        try:
            if self.robot is None:
                self.robot = ObservationRobot(self.node, self.callback_group, self.args.robot_namespace,
                                              self.args.motion_timeout)  # tool/TCP 설정
            if release:
                self.open_gripper()
            self.robot.move(HOME_J)
            for name, client in self.actions.items():
                while name not in self.optional and not client.wait_for_server(timeout_sec=5.):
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
            dict(state=self.state, message=self.message, job=self.job, new_bag=self.new_bag, event=event,
                 scan_hold=self.scan_hold, **data),
            ensure_ascii=False)))

    def command(self, request, response):
        command, payload = request.command, json.loads(request.payload or '{}')
        response.accepted, response.message = True, command
        with self.lock:
            if command == 'status':
                response.message = json.dumps(dict(state=self.state, message=self.message, job=self.job,
                                                   scan_hold=self.scan_hold))
            elif command == 'new_bag':
                self.new_bag = True
            elif command == 'reset':
                if self.state not in ('holding', 'error'):
                    response.accepted, response.message = False, f'nothing to reset ({self.state})'
                else:
                    self.state = 'starting'
                    Thread(target=self.start, args=(True,), daemon=True).start()
            elif command == 'cancel':  # 스캔만: 다른 작업은 중간에 멈추면 상품을 쥔 채일 수 있다
                if not (self.job and self.job['kind'] == 'scan' and self.goal_handle is not None):
                    response.accepted, response.message = False, 'no scan to cancel'
                else:
                    self.goal_handle.cancel_goal_async()
            elif command == 'scan_end':
                self.scan_hold = False
                self.publish()
            elif command in self.actions:
                if self.state != 'idle':
                    response.accepted, response.message = False, f'busy: robot {self.state}'
                elif self.scan_hold and command != 'scan':
                    response.accepted, response.message = False, ('scan in progress: an object stands in the scan '
                                                                  'zone (scan_end when it is cleared)')
                elif command in self.optional and not self.actions[command].server_is_ready():
                    response.accepted, response.message = False, f'{command}: its node is not running'
                else:
                    ids = [str(pid) for pid in payload.get('product_ids', [])]
                    if command == 'order':
                        goal = self.PickPlace.Goal(order_id=request.order_id, product_ids=ids,
                                                   new_bag=bool(payload.get('new_bag')) or self.new_bag)
                        self.new_bag = False
                    elif command == 'scan':
                        ids = [str(payload.get('product_id') or (ids[0] if ids else ''))]
                        goal = self.ProductScan.Goal(product_id=ids[0], side=str(payload.get('side', '')),
                                                     observation=str(payload.get('observation', '')),
                                                     approved_plan=str(payload.get('approved_plan', '')))
                    else:
                        goal = self.InventoryCheck.Goal(product_ids=ids)
                    self.job = dict(kind=command, order_id=request.order_id, product_ids=ids)
                    if command == 'scan':
                        self.job['side'] = goal.side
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
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(lambda result: self.finish(self.fields(result.result().result)))

    def feedback(self, message):
        self.publish('feedback', feedback=self.fields(message.feedback))

    @staticmethod
    def fields(message):
        return {name: list(value) if not isinstance(value, (str, bool, int, float)) else value
                for name, value in ((name, getattr(message, name)) for name in message.get_fields_and_field_types())}

    def finish(self, result, holding=None):
        holding = bool(result.get('holding')) if holding is None else holding
        self.publish('result', result=result)
        job, self.job, self.goal_handle = self.job, None, None
        if job and job['kind'] == 'scan' and job.get('side') == 'observe' and result.get('success'):
            self.scan_hold = True  # 물건이 영역에 있다: scan_end까지 다른 작업 거절
        if job and job['kind'] == 'scan' and result.get('at_home') is False:  # 스캔 경로 밖: 충돌 검사 없이 움직이지 않음
            return self.set_state('error', f'scan stopped away from HOME_J: {result.get("message", "")}. '
                                           'Look at the robot, bring it to HOME_J with the pendant, then reset')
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
            rg.move_gripper(rg.max_width)
            time.sleep(2.)
        finally:
            rg.close_connection()


def main():
    parser = argparse.ArgumentParser(description='Robot state supervisor: HOME_J idle pose and worker action dispatch.')
    parser.add_argument('--robot-namespace', default='/dsr01/dsr_controller2/')
    parser.add_argument('--motion-timeout', type=float, default=120.)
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
