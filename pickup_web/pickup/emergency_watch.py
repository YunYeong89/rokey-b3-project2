"""손 감지 일시정지 (/emergency/status) → 손님 진행 화면 안내 · 직원 화면 fault 배너

로봇 쪽 계약 (origin/package vision_project/emergency.py, 읽기만): std_msgs/String JSON 을 초당 20번
  pause_id     실제 일시정지 하나의 ID. 멈추기 시작 ~ 재개 확인까지 유지, 끝나면 null  ← "지금 멈춤" 판단
  pause_cause  'Hand within stop distance' (손) · 'Perception unavailable: …' · '… heartbeat unavailable' (안전 확인)
  state        … 'fault' = 자동으로 다시 움직이지 않는 정지 (직원 확인 필요)
  order_id     supervisor 작업의 주문 번호 (웹 주문 번호와 같음)
  would_pause · block_motion 은 쓰지 않음: 센서 준비 안 됨 · 로그 전용 모드에서도 true 라 "손으로 멈춤"을 가를 수 없음

손님 안내 (pause_for): 웹이 그 주문을 picking 중이고, 메시지의 order_id 가 같고, pause_id 가 있거나 fault 일 때만.
  풀린 뒤 HOLD 초 유지 · 메시지가 STALE 초 안 오면 해제 · 주문이 끝나면(done/error/cancelled) 해제
직원 배너 (fault_banner): fault 가 시작되면 켜고, fault 가 풀리거나 그 주문이 끝나면 끔.
  토픽이 끊겨도 배너는 남김 (노드가 죽은 것도 직원이 봐야 할 일 — 손님 안내와 다름)
시계는 웹이 받은 시각 (monotonic). 로봇 stamp_ns 는 다른 PC 시계일 수 있어 쓰지 않음
"""
import threading
import time

from .config import EMERGENCY_HOLD_SEC, EMERGENCY_STALE_SEC

HAND_CAUSE = "Hand"           # pause_cause 가 이것으로 시작하면 손
PAUSE_TEXT = {                # 손님 화면 문구 (제목, 설명) — static/js/index.js 도 같은 kind 로 그림
    "hand": ("매대에 손이 감지되어 잠시 멈췄어요", "손이 빠지면 이어서 담아요"),   # 보는 손님이 손을 넣은 사람이 아닐 수 있음
    "safety": ("잠시 멈췄어요", "안전을 확인한 뒤 이어서 담아요"),
    "fault": ("로봇이 멈췄어요", "직원이 확인하고 있어요"),
}


def _oid(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def fault_text(order_id):
    return f"⚠️ 로봇 정지 · 주문 #{order_id} · 확인 필요" if order_id is not None else "⚠️ 로봇 정지 · 확인 필요"


class EmergencyWatch:
    def __init__(self, clock=time.monotonic, hold=EMERGENCY_HOLD_SEC, stale=EMERGENCY_STALE_SEC):
        self.clock, self.hold, self.stale = clock, hold, stale
        self.lock = threading.Lock()
        self.msg, self.at = None, None       # 마지막 메시지와 받은 시각
        self.last_pause = None               # (kind, order_id, 시각): 마지막으로 멈춤을 본 때 (HOLD 용)
        self.fault = None                    # fault 진행 중이면 {"order_id", "dismissed"}
        self.ended = []                      # 끝난 주문 번호 (최근 20개): 늦게 온 멈춤 메시지가 다시 켜지 않게

    # ------------------------------------------------------------ 로봇 → 웹 (초당 20번이라 가볍게)
    def update(self, msg):
        """메시지 하나 반영 → 새 fault 가 시작됐으면 그 주문 번호 dict, 아니면 None"""
        if not isinstance(msg, dict) or msg.get("protocol", 1) != 1:
            return None
        now = self.clock()
        oid = _oid(msg.get("order_id"))
        with self.lock:
            self.msg, self.at = msg, now
            kind = self._kind(msg)
            if kind:
                self.last_pause = (kind, oid, now)
            if msg.get("state") == "fault":
                if self.fault is None:
                    self.fault = {"order_id": oid, "dismissed": False}
                    return {"order_id": oid}
                if self.fault["order_id"] is None and oid is not None:
                    self.fault["order_id"] = oid
            else:
                self.fault = None            # fault 가 풀림 → 배너 해제
        return None

    @staticmethod
    def _kind(msg):
        if msg.get("state") == "fault":
            return "fault"
        if msg.get("pause_id"):
            return "hand" if str(msg.get("pause_cause") or "").startswith(HAND_CAUSE) else "safety"
        return None

    def order_ended(self, oid):
        """웹 주문이 done · error · cancelled → 그 주문의 안내 · 배너 해제"""
        oid = _oid(oid)
        with self.lock:
            if oid is not None and oid not in self.ended:
                self.ended = (self.ended + [oid])[-20:]
            if self.last_pause and self.last_pause[1] == oid:
                self.last_pause = None
            if self.fault and self.fault["order_id"] in (oid, None):
                self.fault["dismissed"] = True   # 같은 fault 가 계속 와도 다시 띄우지 않음 (fault 가 풀리면 초기화)

    # ------------------------------------------------------------ 웹 화면
    def pause_for(self, robot_status):
        """손님 화면: 웹이 지금 picking 중인 주문에 붙일 {"kind", "title", "text"} 또는 None"""
        robot_status = robot_status or {}
        if robot_status.get("state") != "picking":
            return None
        oid = _oid(robot_status.get("order_id"))
        now = self.clock()
        with self.lock:
            if self.msg is None or now - self.at > self.stale or oid in self.ended:
                return None
            kind = self._kind(self.msg) if _oid(self.msg.get("order_id")) == oid else None
            if kind is None and self.last_pause:
                k, o, t = self.last_pause
                if o == oid and now - t <= self.hold:
                    kind = k
        if kind is None:
            return None
        title, text = PAUSE_TEXT[kind]
        return {"kind": kind, "title": title, "text": text}

    def fault_banner(self, robot_status=None):
        """직원 · 관리자 화면: {"order_id", "text"} 또는 None. 주문 번호를 모르면 웹이 처리 중인 주문으로"""
        with self.lock:
            if not self.fault or self.fault["dismissed"]:
                return None
            oid = self.fault["order_id"]
        if oid is None and (robot_status or {}).get("state") in ("checking", "picking", "need_choice"):
            oid = _oid(robot_status.get("order_id"))
        return {"order_id": oid, "text": fault_text(oid)}
