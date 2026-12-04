"""손 감지 → 로봇 정지 문 (robot_server --hand-guard 에서 씀). ROS 없이도 돈다 (메시지는 dict 로 넣음).

  gate = SafetyGate(stopper=부르면_move_stop)       # 가상 팔은 stopper 없이 (SimArm 이 스텝마다 tripped() 를 봄)
  arm.safety = gate
  /safety/hand 를 받을 때마다 gate.feed(json.loads(msg.data))

규칙
  - 한 번 켜지면(trip) 꺼지지 않음 (래치) — 재개 처리에서 reset() 해야 풀림. 손이 잠깐 사라졌다고 저절로 움직이지 않게.
  - 켜지는 순간 플래그를 먼저 세우고 stopper() (= move_stop) — 작업 스레드가 막 다음 이동을 보내도 '이동 전' 확인에 걸림.
  - /safety/hand 가 HAND_STALE_SEC 넘게 안 옴 (노드 · 카메라 멈춤, 아직 안 띄움) → 켜짐 ("guard_stale").
  - allow_blocked=False (상품을 쥐러 들어가거나 쥐고 있는 단계): lens_blocked 로는 안 멈추고, 재개도 손만 보고 판단.
    (상품이 카메라 최소 거리 안에 들어와 깊이가 비어 렌즈 가림처럼 보임)
  - wait_clear(): 최신 메시지이고, 손이 HAND_CLEAR_SEC 동안 계속 안 보일 때까지 기다림.
"""
import threading
import time
from contextlib import contextmanager

import config


class SafetyGate:
    def __init__(self, stopper=None, clock=time.monotonic, sleep=time.sleep, log=print):
        self.stopper, self.clock, self.sleep, self.log = stopper, clock, sleep, log
        self._trip = threading.Event()
        self._lock = threading.Lock()
        self.last, self.last_rx = {}, None      # 마지막 /safety/hand 와 받은 시각
        self.started = clock()
        self.allow_blocked = True
        self.reason = ""
        self.trips = 0
        self._bypass = 0

    # ---------------------------------------------------------------- 받기
    def feed(self, msg):
        with self._lock:
            self.last, self.last_rx = dict(msg), self.clock()
        if self._stop_for(msg):
            self.trip(msg.get("reason") or "hand")

    def _stop_for(self, msg):
        if not msg.get("present"):
            return False
        return msg.get("reason") != "lens_blocked" or self.allow_blocked

    def _stale(self, now):
        ref = self.last_rx if self.last_rx is not None else self.started
        return now - ref > config.HAND_STALE_SEC

    # ---------------------------------------------------------------- 정지
    def trip(self, reason):
        with self._lock:
            if self._trip.is_set():
                return
            self.reason = reason
            self._trip.set()
            self.trips += 1
        self.log(f"  ✋ 정지: {reason}")
        if self.stopper is not None:
            try:
                self.stopper()
            except Exception as e:                       # 정지 명령이 실패해도 플래그는 서 있음 (다음 이동은 안 보냄)
                self.log(f"  ⚠️ move_stop 실패: {e}")

    def tripped(self):
        """멈춰야 하는지 — 물러나는 동안(bypassed)은 False. 메시지가 끊겼으면 여기서 켬"""
        if self._bypass:
            return False
        if not self._trip.is_set() and self._stale(self.clock()):
            self.trip("guard_stale")
        return self._trip.is_set()

    def check(self):
        """메인 스레드 타이머에서 (이동 중 메시지가 끊긴 것도 바로 멈추게)"""
        return self.tripped()

    @contextmanager
    def bypassed(self):
        self._bypass += 1
        try:
            yield
        finally:
            self._bypass -= 1

    # ---------------------------------------------------------------- 재개
    def is_clear(self):
        now = self.clock()
        if self.last_rx is None or self._stale(now):
            return False
        m = self.last
        if self.allow_blocked:
            return not m.get("present") and float(m.get("clear_sec", 0.0)) >= config.HAND_CLEAR_SEC
        return float(m.get("hand_clear_sec", m.get("clear_sec", 0.0))) >= config.HAND_CLEAR_SEC

    def waiting_for(self):
        """지금 무엇을 기다리는지 (웹 · 로그 문구용)"""
        if self.last_rx is None or self._stale(self.clock()):
            return "guard_stale"
        return self.last.get("reason") or "clear_time"

    def wait_clear(self, on_change=None, poll=0.1, timeout=None):
        """손이 HAND_CLEAR_SEC 동안 안 보일 때까지 블록 → True (timeout 이면 False). on_change(기다리는 이유) — 이유가 바뀔 때마다"""
        start, why = self.clock(), None
        while not self.is_clear():
            w = self.waiting_for()
            if w != why:
                why = w
                if on_change:
                    on_change(w)
            if timeout is not None and self.clock() - start > timeout:
                return False
            self.sleep(poll)
        return True

    def reset(self):
        with self._lock:
            self._trip.clear()
            self.reason = ""
