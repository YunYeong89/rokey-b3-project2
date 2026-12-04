"""bridge 노드: 웹 명령을 /robot_command (RobotCommand) 서비스로 받아 버퍼에 쌓고, supervisor가 idle일 때 하나씩 넘깁니다.

받은 명령은 바로 accepted로 답하고, 진행 · 결과는 웹(pickup_web)이 구독하는 토픽으로 냅니다:
  order     payload {"items": {상품 id: 개수}, "source": "web" | "voice", "plan": {"pack_ids": [...]}}
            -> 웹이 정한 담는 순서(plan)대로 /pick_and_place. 로봇 상품 표(resource/products.json)에 없는 상품은
               staff_items(직원 준비). 진행 /order_status: checking(대기) -> picking -> done | error
               done · error에는 "slot": 바구니를 밀어 둔 테이블 끝 칸 번호 (1 · 2, place /place/handoff), 못 밀었으면 null
  inventory -> /inventory_check, 결과 /vision_count {상품 id: 개수} (도달 못 한 상품은 뺌)
  new_bag   다음 주문은 봉투 기록을 비우고 시작 (웹 주문은 늘 새 봉투, voice는 이어 담기) -> /bag_status
  reset · status 는 버퍼를 거치지 않고 바로 supervisor로. 봉투에서 빼기(remove)는 아직 거절 (/bag_status ok false)
"""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import sys
from threading import Lock
import time

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String

from vision_project.model_loader import package_resource, products
from vision_project.robot import spin

MESSAGES = dict(preparing_place='봉투에 넣을 자리를 확인하고 있어요', picking='상품을 집고 있어요',
                placing='상품을 봉투에 담고 있어요', placed='상품을 봉투에 담았어요', skipped='상품 하나를 건너뛰었어요')


class Bridge:
    def __init__(self, args):
        from rokey_interfaces.srv import RobotCommand
        self.RobotCommand = RobotCommand
        self.products = products(args.products)
        self.node = rclpy.create_node('bridge')
        group = ReentrantCallbackGroup()
        self.queue, self.lock, self.sending, self.robot, self.active = deque(), Lock(), False, {}, {}
        self.slots = {}  # 주문 번호 -> 바구니를 밀어 둔 칸 번호 (place가 사진 뒤 handoff에서 냄)
        self.publishers = {name: self.node.create_publisher(String, name, 10)
                           for name in ('order_status', 'vision_count', 'bag_status')}
        self.node.create_subscription(String, 'robot_state', self.on_state, 10, callback_group=group)
        self.node.create_subscription(String, 'place/handoff', self.on_handoff, 10, callback_group=group)
        self.node.create_service(RobotCommand, 'robot_command', self.command, callback_group=group)
        self.client = self.node.create_client(RobotCommand, 'supervisor/command', callback_group=group)
        self.node.create_timer(.2, self.dispatch, callback_group=group)
        self.executor = spin(self.node)
        print('Bridge: /robot_command -> buffer -> /supervisor/command', flush=True)

    def send(self, topic, data):
        self.publishers[topic].publish(String(data=json.dumps(data, ensure_ascii=False)))

    # ------------------------------------------------------------------ 웹 -> 버퍼
    def command(self, request, response):
        command, oid = request.command, request.order_id
        payload = json.loads(request.payload or '{}')
        response.accepted, response.message = True, 'queued'
        if 'req_id' in payload and command in ('status', 'clear_returned'):  # 웹 봉투 명령 (내려놓는 곳은 아직 없음)
            self.send('bag_status', dict(req_id=payload['req_id'], ok=True, cmd=command, returned=0))
        elif command in ('status', 'reset'):
            self.forward(command, oid, payload)
            response.message = json.dumps(dict(robot=self.robot.get('state'), queued=len(self.queue)))
        elif command == 'order':
            job = self.order_job(oid, payload)
            if not job['product_ids']:
                self.send('order_status', dict(order_id=oid, state='done', done=0, total=0, picked={},
                                               staff_items=job['staff'], message='직원이 준비할 상품이에요'))
                response.message = 'no robot items'
            else:
                self.push(job)
                self.send('order_status', dict(order_id=oid, state='checking', done=0, total=len(job['product_ids']),
                                               message=f'로봇 대기 중 (앞 작업 {len(self.queue)-1}건)'))
        elif command in ('inventory', 'new_bag'):
            self.push(dict(command=command, order_id=oid, payload=payload,
                           product_ids=[str(p) for p in payload.get('product_ids', [])]))
        elif command == 'scan':  # 상품 3D 스캔: {"product_id", "side": "observe" | "up" | "down", "observation"}
            self.push(dict(command=command, order_id=oid, payload=payload,
                           product_ids=[str(payload.get('product_id', ''))], side=str(payload.get('side', '')),
                           observation=str(payload.get('observation', '')),
                           approved_plan=str(payload.get('approved_plan', ''))))
        else:
            response.accepted, response.message = False, f'{command} is not supported'
            if 'req_id' in payload:
                self.send('bag_status', dict(req_id=payload['req_id'], ok=False, cmd=command, error=response.message))
        print(f'Bridge: {command} {oid} {response.message}', flush=True)
        return response

    def order_job(self, oid, payload):
        """웹 plan의 담는 순서에서 로봇 상품만, 개수만큼 (plan에 없거나 모자라면 items 순서로 뒤에)"""
        items = {str(pid): int(n) for pid, n in (payload.get('items') or {}).items() if int(n) > 0}
        need = Counter({pid: n for pid, n in items.items() if pid in self.products})
        plan = payload.get('plan') or {}
        sequence = []
        for pid in plan.get('pack_ids') or plan.get('sequence_ids') or []:
            if need[pid] > 0:
                sequence.append(pid)
                need[pid] -= 1
        sequence += [pid for pid, n in need.items() for _ in range(n)]
        return dict(command='order', order_id=oid, product_ids=sequence,
                    staff={pid: n for pid, n in items.items() if pid not in self.products},
                    new_bag=payload.get('source', 'web') != 'voice')

    def push(self, job):
        with self.lock:
            self.queue.append(job)

    # ------------------------------------------------------------------ 버퍼 -> supervisor
    def forward(self, command, oid, payload, done=None):
        if not self.client.service_is_ready():
            if done:
                done(None)
            return
        future = self.client.call_async(self.RobotCommand.Request(
            command=command, order_id=int(oid), payload=json.dumps(payload, ensure_ascii=False)))
        if done:
            future.add_done_callback(lambda f: done(f.result()))

    def dispatch(self):
        with self.lock:
            if self.sending or not self.queue or self.robot.get('state') != 'idle':
                return
            job, self.sending = self.queue[0], True
        payload = dict(product_ids=job['product_ids'], new_bag=job.get('new_bag', False))
        if job['command'] == 'scan':
            payload.update(product_id=job['product_ids'][0], side=job['side'], observation=job['observation'],
                           approved_plan=job['approved_plan'])
        self.forward(job['command'], job['order_id'], payload, lambda reply: self.sent(job, reply))

    def sent(self, job, reply):
        with self.lock:
            self.sending = False
            if reply is None or (not reply.accepted and reply.message.startswith('busy')):
                return  # supervisor가 아직 못 받음: 버퍼에 두고 다시 시도
            self.queue.popleft()
            if job['command'] == 'order':
                self.active[job['order_id']] = job
        if job['command'] == 'new_bag' and 'req_id' in job['payload']:
            self.send('bag_status', dict(req_id=job['payload']['req_id'], ok=reply.accepted, cmd='new_bag',
                                         error=None if reply.accepted else reply.message))
        elif not reply.accepted:
            self.report(job, dict(success=False, message=reply.message))

    # ------------------------------------------------------------------ supervisor -> 웹 토픽
    def on_handoff(self, message):
        data = json.loads(message.data)
        self.slots[int(data['order_id'])] = int(data['slot'])

    def on_state(self, message):
        state = json.loads(message.data)
        self.robot = state
        job, event = state.get('job') or {}, state.get('event')
        if job.get('kind') != 'order' or event not in ('started', 'feedback'):
            if event == 'result' and job:
                self.report(dict(job, command=job['kind']), state.get('result') or {})
            return
        info = self.active.get(job['order_id'], {})
        feedback = state.get('feedback') or {}
        self.send('order_status', dict(
            order_id=job['order_id'], state='picking', current=feedback.get('current'),
            done=feedback.get('done', 0), total=feedback.get('total', len(job.get('product_ids', []))),
            picked=dict(Counter(feedback.get('picked', []))), staff_items=info.get('staff', {}),
            message=MESSAGES.get(feedback.get('state'), '주문을 시작했어요')))

    def report(self, job, result):
        if job['command'] == 'inventory':
            ids, counts = result.get('product_ids', []), result.get('counts', [])
            self.send('vision_count', {pid: int(n) for pid, n in zip(ids, counts) if int(n) >= 0})
            return
        if job['command'] != 'order':
            return
        info = self.active.pop(job['order_id'], job)
        slot = self.slots.pop(int(job['order_id']), None)
        picked = dict(Counter(result.get('picked', [])))
        skipped = [list(row) for row in zip(result.get('skipped', []), result.get('reasons', []))]
        if result.get('success'):
            message = '담기 완료! 픽업대에서 가져가세요' if not skipped else '일부만 담았어요 — ' + ', '.join(
                f'{pid}({why})' for pid, why in skipped)
            self.send('order_status', dict(order_id=job['order_id'], state='done', done=sum(picked.values()),
                                           total=len(info.get('product_ids', [])), picked=picked,
                                           staff_items=info.get('staff', {}), skipped=skipped, slot=slot,
                                           message=message))
        else:
            message = result.get('message', '로봇 오류')
            if result.get('holding'):
                message = f'로봇이 상품을 쥔 채 멈췄어요 — 직원이 받친 뒤 reset 해 주세요 ({message})'
            self.send('order_status', dict(order_id=job['order_id'], state='error', picked=picked, skipped=skipped,
                                           slot=slot, message=message))


def main():
    parser = argparse.ArgumentParser(description='Web command bridge: /robot_command service with a FIFO buffer.')
    parser.add_argument('--products', type=Path, default=package_resource('products.json'))
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    try:
        Bridge(args)
        while rclpy.ok():
            time.sleep(.5)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
