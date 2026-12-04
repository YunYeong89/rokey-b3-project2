"""Emergency 상태를 공유하는 명령 게이트와 일시정지 시간을 제외한 작업 시계."""
import json
from contextlib import contextmanager
from threading import Condition
import time


class PickRestart(Exception):
    """컨트롤러의 이전 집기 이동이 취소됐으므로 현재 호출 스택을 벗어나 재검출합니다."""


class MotionGate:
    def __init__(self, node, group, enabled=False, role=None):
        self.enabled, self.role = enabled, role or node.get_name()
        self.condition = Condition()
        self.status, self.received = {}, 0.
        self.blocked = bool(enabled)
        self.since = time.monotonic() if enabled else None
        self.paused_total = 0.
        self.commands = 0
        self.motions = 0
        self.phase, self.order_id, self.restart_ack = 'idle', None, None
        # 재검출을 시작한 뒤에도 이전 spline 스레드의 늦은 완료/오류는 폐기합니다.
        self.pick_generation = 0
        if enabled:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from std_msgs.msg import String
            self.message_type = String
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.subscription = node.create_subscription(String, 'emergency/status', self.receive, qos,
                                                         callback_group=group)
            self.publisher = node.create_publisher(String, 'emergency/gates', 10)
            self.timer = node.create_timer(.1, self.publish, callback_group=group)

    def refresh(self, now):
        phase_pending = (self.role == 'worker' and self.phase in ('pick', 'place') and
                         (self.status.get('worker_phase') != self.phase or
                          self.status.get('worker_order_id') != self.order_id))
        blocked = bool(self.enabled and (now-self.received > .5 or
                       not self.status.get('control_enabled') or self.status.get('block_motion', True) or phase_pending))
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
            if (self.role == 'worker' and self.phase == 'pick' and status.get('pick_restart_id') and
                    status.get('pick_restart_id') != self.status.get('pick_restart_id') and
                    status.get('pick_restart_order_id') == self.order_id):
                self.pick_generation += 1
            self.status, self.received = status, time.monotonic()
            self.refresh(self.received)

    def publish(self):
        with self.condition:
            self.refresh(time.monotonic())
            data = dict(protocol=1, role=self.role, ready=True, pause_id=self.status.get('pause_id'),
                        gates_closed=self.blocked and self.commands == 0, timers_frozen=self.blocked,
                        motion_active=self.motions > 0,
                        phase=self.phase, order_id=self.order_id,
                        pick_restart_pause_id=(self.status.get('pause_id') if self.phase == 'pick' and
                                               self.status.get('hand_interrupted') else None))
            self.publisher.publish(self.message_type(data=json.dumps(data)))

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
                    if self.restart_pending():
                        raise PickRestart('Hand interrupted an uncommitted pick; discard the old plan')
                    return
                import rclpy
                if not rclpy.ok():
                    raise RuntimeError('ROS shutdown while waiting for emergency clearance')
                self.condition.wait(.05)

    def restart_pending(self):
        return bool(self.role == 'worker' and self.phase == 'pick' and
                    self.status.get('pick_restart_id') and
                    self.status.get('pick_restart_id') != self.restart_ack and
                    self.status.get('pick_restart_order_id') == self.order_id)

    def set_phase(self, phase, order_id=None):
        with self.condition:
            self.phase, self.order_id = phase, order_id
            self.refresh(time.monotonic())
        if self.enabled:
            self.publish()

    def set_motion(self, active):
        with self.condition:
            self.motions += 1 if active else -1
        if self.enabled:
            self.publish()

    def accept_restart(self):
        with self.condition:
            self.restart_ack = self.status.get('pick_restart_id')
            self.phase = 'recovering'
        if self.enabled:
            self.publish()

    def check_pick_generation(self, generation):
        if generation is not None and generation != self.pick_generation:
            raise PickRestart('An earlier pick motion was canceled by hand intervention')

    @contextmanager
    def command(self, pick_generation=None):
        while True:
            self.wait()
            with self.condition:
                self.refresh(time.monotonic())
                if self.blocked:
                    continue
                self.check_pick_generation(pick_generation)
                if self.restart_pending():
                    raise PickRestart('Pick plan invalidated before command dispatch')
                self.commands += 1
                break
        try:
            yield
        finally:
            with self.condition:
                self.commands -= 1
