"""Emergency 상태를 공유하는 명령 게이트와 일시정지 시간을 제외한 작업 시계."""
import json
from contextlib import contextmanager
from threading import Condition
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


class MotionGate:
    def __init__(self, node, group, enabled=False, role=None):
        self.enabled, self.role = enabled, role or node.get_name()
        self.condition = Condition()
        self.status, self.received = {}, 0.
        self.blocked = bool(enabled)
        self.since = time.monotonic() if enabled else None
        self.paused_total = 0.
        self.commands = 0
        if enabled:
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.subscription = node.create_subscription(String, 'emergency/status', self.receive, qos,
                                                         callback_group=group)
            self.publisher = node.create_publisher(String, 'emergency/gates', 10)
            self.timer = node.create_timer(.1, self.publish, callback_group=group)

    def refresh(self, now):
        blocked = bool(self.enabled and (now-self.received > .5 or
                       not self.status.get('control_enabled') or self.status.get('block_motion', True)))
        if blocked != self.blocked:
            if blocked:
                self.since = now
            else:
                self.paused_total += now-self.since
                self.since = None
            self.blocked = blocked
            self.condition.notify_all()

    def receive(self, message):
        try:
            status = json.loads(message.data)
            if not isinstance(status, dict) or status.get('protocol') != 1:
                return
        except (ValueError, TypeError):
            return
        with self.condition:
            self.status, self.received = status, time.monotonic()
            self.refresh(self.received)

    def publish(self):
        with self.condition:
            self.refresh(time.monotonic())
            data = dict(protocol=1, role=self.role, ready=True, pause_id=self.status.get('pause_id'),
                        gates_closed=self.blocked and self.commands == 0, timers_frozen=self.blocked)
        self.publisher.publish(String(data=json.dumps(data)))

    def clock(self):
        with self.condition:
            now = time.monotonic()
            self.refresh(now)
            return now-self.paused_total-(now-self.since if self.since is not None else 0.)

    def wait(self):
        with self.condition:
            while True:
                self.refresh(time.monotonic())
                if self.enabled and self.received and time.monotonic()-self.received > .5:
                    raise RuntimeError('Emergency monitor heartbeat lost; motion cannot continue')
                if self.enabled and self.status.get('state') == 'fault':
                    raise RuntimeError(f'Emergency interlock fault: {self.status.get("reason")}')
                if not self.blocked:
                    return
                if not rclpy.ok():
                    raise RuntimeError('ROS shutdown while waiting for emergency clearance')
                self.condition.wait(.05)

    @contextmanager
    def command(self):
        while True:
            self.wait()
            with self.condition:
                self.refresh(time.monotonic())
                if self.blocked:
                    continue
                self.commands += 1
                break
        try:
            yield
        finally:
            with self.condition:
                self.commands -= 1
