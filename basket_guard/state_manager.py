"""상태 전이 + 가림(occlusion) 오탐 방지.

    STANDBY ──(ROI 에 사람 / 움직임 / 장바구니 이상)──▶ MONITORING ──(유효 QR · A 키)──▶ AUTHORIZED
       ▲                                                   │                              │
       └──────────(사람 없음 3초)───────────────────────────┘     (반출 후 사람 퇴장 · 시간 만료)
                                                           │
           미인증 상태에서 반출 확정 ──────────────────────▶ ALARM ──([경보 해제 / 리셋])──▶ STANDBY

반출 확정 (감시 중인 장바구니만 — 보관 구역에 ARM_STABLE_SEC 이상 보인 뒤부터 감시)
  1) 보이는 채로 이탈 : 장바구니 중심이 구역 + 여유폭 밖에서 OUT_CONFIRM_SEC 동안 계속 보임
  2) 안 보이게 됨     : 사람이 마지막 위치를 가리고 있으면(OCCLUDED) 시간 제한 없이 기다린다.
                        가린 사람이 비켜선 뒤에도(사람 이동) MISSING_GRACE_SEC 동안 안 보이면 반출.
                        사라질 무렵 사람·움직임이 전혀 없었다면 → 인식 문제(LOST)로 보고 경보하지 않는다.
  · 직전 위치에서 물리적으로 불가능하게 튄 검출(순간이동)은 오검출로 보고 버린다.
  · 인식이 끊겨도 마지막 자리가 아까 본 장바구니 모습 그대로면(present) 자리에 있는 것으로 본다.
  · 로봇이 상품을 담는 중(웹 로봇 상태 checking/picking)과 끝난 뒤 ROBOT_HOLD_AFTER_SEC 동안은 반출 판단을 보류한다.
  · 화면 전체 모습이 크게 바뀌면(카메라 흔들림 · 가림) 보류. CAMERA_MOVED_SEC 넘게 바뀌어 있으면 '카메라 확인' 알림을 남기고,
    화면이 안정된 뒤 CAMERA_RECHECK_SEC 안에 장바구니가 보관 구역에 보여야 한다 (안 보이면 경보 — 카메라를 가리고 가져가기 대비).

이 모듈은 카메라·GUI 를 모른다. 시각(t)과 상자 좌표만 받으므로 tests/ 에서 그대로 시험할 수 있다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import config
from detector import box_center, overlap_ratio, rect_distance


class State(str, Enum):
    STANDBY = "STANDBY"
    MONITORING = "MONITORING"
    AUTHORIZED = "AUTHORIZED"
    ALARM = "ALARM"


STATE_TEXT = {
    State.STANDBY: "대기 모드",
    State.MONITORING: "접근 감지 · 추적",
    State.AUTHORIZED: "QR 인증 완료",
    State.ALARM: "무단 반출 경보",
}


class Basket(str, Enum):
    UNARMED = "UNARMED"           # 보관 구역에 장바구니가 없음 → 감시 안 함
    ARMING = "ARMING"             # 보관 구역에서 보이기 시작함 (ARM_STABLE_SEC 대기)
    IN_ZONE = "IN_ZONE"
    OUT_PENDING = "OUT_PENDING"   # 구역 밖에서 보임, 확인 중
    OCCLUDED = "OCCLUDED"         # 사람에 가려짐 → 기다림
    MISSING = "MISSING"           # 안 보임, 유예 시간 중
    LOST = "LOST"                 # 사람·움직임 없이 사라짐 → 인식 문제 의심, 경보 안 함
    ROBOT = "ROBOT"               # 로봇이 바구니에 담는 중 → 판단 보류
    CAMERA = "CAMERA"             # 카메라 흔들림 · 가림 → 판단 보류
    REMOVED = "REMOVED"           # 반출됨


BASKET_TEXT = {
    Basket.UNARMED: "보관 구역에 없음 (감시 대기)",
    Basket.ARMING: "보관 구역에서 확인 중",
    Basket.IN_ZONE: "보관 구역 내 정상",
    Basket.OUT_PENDING: "구역 밖 이동 — 확인 중",
    Basket.OCCLUDED: "사람에 가려짐 — 기다리는 중",
    Basket.MISSING: "안 보임 — 유예 시간 중",
    Basket.LOST: "인식 끊김 (사람·움직임 없음) — 카메라/조명 확인",
    Basket.ROBOT: "로봇 작업 중 — 반출 판단 보류",
    Basket.CAMERA: "카메라 흔들림 · 가림 — 반출 판단 보류",
    Basket.REMOVED: "반출됨",
}


@dataclass
class Params:
    arm_sec: float = config.ARM_STABLE_SEC
    out_confirm_sec: float = config.OUT_CONFIRM_SEC
    missing_grace_sec: float = config.MISSING_GRACE_SEC
    occlusion_overlap: float = config.OCCLUSION_OVERLAP
    person_recent_sec: float = config.PERSON_RECENT_SEC
    person_in_roi_overlap: float = config.PERSON_IN_ROI_OVERLAP
    idle_sec: float = config.IDLE_TO_STANDBY_SEC
    motion_hold_sec: float = config.MOTION_HOLD_SEC
    auth_valid_sec: float = config.AUTH_VALID_SEC
    checkout_clear_sec: float = config.CHECKOUT_CLEAR_SEC
    zone_margin: float = config.ZONE_MARGIN              # × 화면 폭
    max_speed: float = config.BASKET_MAX_SPEED           # × 화면 폭 / 초
    jump_min: float = config.BASKET_JUMP_MIN             # × 화면 폭
    qr_reject_log_sec: float = config.QR_REJECT_LOG_SEC
    clear_on_return: bool = config.ALARM_CLEAR_ON_RETURN
    camera_moved_sec: float = config.CAMERA_MOVED_SEC
    camera_hold_after_sec: float = config.CAMERA_HOLD_AFTER_SEC
    camera_recheck_sec: float = config.CAMERA_RECHECK_SEC
    robot_hold_after_sec: float = config.ROBOT_HOLD_AFTER_SEC
    robot_hold_max_sec: float = config.ROBOT_HOLD_MAX_SEC


@dataclass
class Observation:
    t: float                              # time.monotonic()
    inferred: bool = True                 # 이번 프레임에 사람/장바구니 인식을 돌렸는지 (대기 모드는 가끔만)
    persons: list = field(default_factory=list)   # 사람 상자 (px)
    basket: tuple | None = None           # 장바구니 상자 (px)
    motion: bool = False
    qr_codes: list = field(default_factory=list)
    robot_busy: bool = False              # 웹 로봇 상태가 작업 중 (checking / picking)
    present: bool | None = None           # 인식이 끊겼을 때 마지막 자리에 장바구니 모습이 그대로인지 (None: 모름)
    scene_ok: bool = True                 # 화면 전체 모습이 기억한 것과 비슷한지 (False: 카메라 흔들림 · 이동 · 가림)
    basket_fresh: bool = True             # 이번 프레임에 장바구니 찾기 결과가 새로 나왔는지 (아니면 장바구니 판단은 건너뜀)


@dataclass
class Event:
    kind: str           # state / armed / alarm / authorized / auth_rejected / auth_expired / checkout_start /
                        # checkout / recovered / lost / returned / reset / zones
    message: str
    t: float
    level: str = "info"   # info / ok / warn / alarm
    data: dict = field(default_factory=dict)


NEVER = -math.inf


class StateManager:
    def __init__(self, basket_zone, alert_roi, frame_width, params=None, qr_validator=config.is_valid_qr):
        self.p = params or Params()
        self.zone, self.roi, self.frame_w = tuple(basket_zone), tuple(alert_roi), frame_width
        self.validate_qr = qr_validator
        self.state = State.STANDBY
        self.state_since = 0.0
        self.persons_in_roi = 0
        self.last_person_t = NEVER        # ROI 안에 사람이 마지막으로 보인 시각
        self.last_motion_t = NEVER
        self.alarm_info = None
        self.basket_in_zone_now = False
        self.present_only = False          # 인식은 끊겼지만 모습 비교로 자리에 있다고 본 상태
        self.robot_busy_since = None
        self.robot_hold_until = 0.0
        self._robot_overtime = False
        self.scene_bad_since = None
        self.camera_hold_until = 0.0
        self._camera_moved = False
        self.camera_recheck = False       # 카메라가 오래 흔들리거나 가려진 뒤: 장바구니를 다시 확인할 때까지
        self._qr_logged = {}
        self._reset_auth()
        self._reset_basket()

    # ---------------------------------------------------------- 초기화 도우미
    def _reset_auth(self):
        self.is_authorized = False
        self.auth_code = None
        self.auth_source = None
        self.auth_expires = 0.0
        self.authorized_removal = False

    def _reset_basket(self):
        self.armed = False
        self.basket_status = Basket.UNARMED
        self.last_box = None
        self.last_seen_t = None
        self.in_since = None
        self._returned_reported = False
        self._alarm_from_removal = False   # 실제 반출로 울린 경보인지 (테스트 경보는 자동 해제 안 함)
        self.camera_recheck = False
        self._clear_episode()

    def _clear_episode(self):
        self.out_since = None
        self.missing_since = None          # 안 보이기 시작한 시각
        self.missing_clear_since = None    # 가리는 사람 없이 안 보이기 시작한 시각
        self.occluded_since = None
        self.episode_person = False        # 이번에 안 보이는 동안 사람이 가렸었는지
        self._lost_reported = False

    def _set_state(self, new, t, ev):
        if new == self.state:
            return
        ev.append(Event("state", f"{STATE_TEXT[self.state]} → {STATE_TEXT[new]}", t,
                        "alarm" if new == State.ALARM else "info", {"from": self.state.value, "to": new.value}))
        self.state, self.state_since = new, t

    # ---------------------------------------------------------- 매 프레임
    def update(self, obs: Observation):
        ev = []
        t = obs.t
        if obs.motion:
            self.last_motion_t = t
        if obs.inferred:
            in_roi = [b for b in obs.persons if overlap_ratio(b, self.roi) >= self.p.person_in_roi_overlap]
            self.persons_in_roi = len(in_roi)
            if in_roi:
                self.last_person_t = t
        self._handle_qr(obs, ev)
        if obs.inferred and obs.basket_fresh:
            self._track_basket(obs, ev)
        self._update_state(t, ev)
        return ev

    def _handle_qr(self, obs, ev):
        t = obs.t
        for code in dict.fromkeys(c.strip() for c in obs.qr_codes if c and c.strip()):
            if self.state == State.AUTHORIZED:
                return
            if self.state == State.ALARM:
                self._log_qr(code, t, ev, f"경보 중 QR 제시 ({code}) — 관리자 확인 후 [경보 해제]")
            elif self.validate_qr(code):
                self.authorize(t, code, "QR", ev)
                return
            else:
                self._log_qr(code, t, ev, f"유효하지 않은 QR: {code}")

    def _log_qr(self, code, t, ev, message):
        if t - self._qr_logged.get(code, NEVER) >= self.p.qr_reject_log_sec:
            self._qr_logged[code] = t
            ev.append(Event("auth_rejected", message, t, "warn", {"code": code}))

    def _robot_hold(self, busy, t, ev):
        """로봇이 바구니에 담는 중이면 True (끝난 뒤 robot_hold_after_sec 까지). 너무 오래 '작업 중'이면 멈춘 것으로 보고 해제."""
        p = self.p
        if busy:
            if self.robot_busy_since is None:
                self.robot_busy_since = t
                ev.append(Event("robot", "로봇 작업 시작 — 반출 판단 보류", t))
            if t - self.robot_busy_since > p.robot_hold_max_sec:
                if not self._robot_overtime:
                    self._robot_overtime = True
                    ev.append(Event("robot", f"로봇 작업 상태가 {p.robot_hold_max_sec:.0f}초 넘게 계속됨 — 반출 감시 다시 시작",
                                    t, "warn"))
                return False
            self.robot_hold_until = t + p.robot_hold_after_sec
            return True
        if self.robot_busy_since is not None:
            self.robot_busy_since = None
            self._robot_overtime = False
            ev.append(Event("robot", f"로봇 작업 끝 — {p.robot_hold_after_sec:.0f}초 뒤 장바구니 다시 확인", t))
        return t < self.robot_hold_until

    def _camera_hold(self, scene_ok, t, ev):
        """화면 전체가 크게 바뀌면 True (멈춘 뒤 camera_hold_after_sec 까지). camera_moved_sec 넘게 계속이면 카메라 이동으로 보고 감시 재시작."""
        p = self.p
        if not scene_ok:
            if self.scene_bad_since is None:
                self.scene_bad_since = t
                ev.append(Event("camera", "화면 전체가 크게 바뀜 (카메라 흔들림 · 가림) — 반출 판단 보류", t, "warn"))
            self.camera_hold_until = t + p.camera_hold_after_sec
            if t - self.scene_bad_since >= p.camera_moved_sec and not self._camera_moved:
                self._camera_moved = True
                self.camera_recheck = self.armed
                ev.append(Event("camera_moved", "카메라가 움직였거나 가려졌습니다 — 화면이 안정되면 장바구니를 다시 확인합니다"
                                " (카메라 위치 · 보관 구역 확인 필요)", t, "warn"))
            return True
        if self.scene_bad_since is not None:
            self.scene_bad_since = None
            self._camera_moved = False
        return t < self.camera_hold_until

    def _track_basket(self, obs, ev):
        p, t, W = self.p, obs.t, self.frame_w
        box = obs.basket
        camera = self._camera_hold(obs.scene_ok, t, ev)
        hold = self._robot_hold(obs.robot_busy, t, ev) or camera
        self.present_only = False
        if box is None and obs.present and self.last_box is not None and self.state != State.ALARM:
            box = self.last_box                 # 인식은 끊겼지만 마지막 자리에 그 모습 그대로 → 자리에 있음
            self.present_only = True

        # 순간이동 거르기: 보관 구역에서 잘 보이던 장바구니가 물리적으로 불가능한 거리로 튀면 오검출
        if (box is not None and self.last_box is not None and self.last_seen_t is not None
                and self.basket_status in (Basket.IN_ZONE, Basket.ARMING)):
            jump = math.dist(box_center(box), box_center(self.last_box))
            if jump > (p.jump_min + p.max_speed * (t - self.last_seen_t)) * W:
                box = None

        if box is not None:
            d = rect_distance(box_center(box), self.zone)
            raw = "in" if d == 0 else ("out" if d > p.zone_margin * W else "border")
        else:
            covered = self.last_box is not None and any(
                overlap_ratio(self.last_box, b) >= p.occlusion_overlap for b in obs.persons)
            raw = "occluded" if covered else "missing"
        self.basket_in_zone_now = raw in ("in", "border")

        if self.state == State.ALARM:          # 경보 중: 제자리로 돌아오면 (시간과 상관없이) 자동 해제 → 대기 모드
            if box is not None:
                self.last_box, self.last_seen_t = box, t
            if raw == "in" or (raw == "border" and self.in_since is not None):
                if self.in_since is None:
                    self.in_since = t
                if not self._returned_reported:
                    self._returned_reported = True
                    ev.append(Event("returned", "장바구니가 보관 구역으로 돌아왔습니다", t, "ok"))
                if p.clear_on_return and self._alarm_from_removal and t - self.in_since >= p.arm_sec:
                    self._back_to_standby(t, ev, "장바구니 제자리 복귀 — 경보 자동 해제, 대기 모드로")
            else:
                self.in_since = None
            return

        if hold:                                # 로봇이 담는 중: 판단 보류 (끝나면 처음부터 다시 확인)
            if box is not None and raw == "in":
                self.last_box, self.last_seen_t = box, t
            if self.armed:
                self._clear_episode()
                self.basket_status = Basket.CAMERA if camera else Basket.ROBOT
            return

        if not self.armed:
            self._arm(raw, box, t, ev)
            return

        if box is not None:
            prev = self.basket_status
            self.last_box, self.last_seen_t = box, t
            if raw == "in" or (raw == "border" and prev != Basket.OUT_PENDING):
                self._recovered(prev, t, ev)
                self._clear_episode()
                self.camera_recheck = False
                self.basket_status = Basket.IN_ZONE
                return
            # 구역 밖에서 보임 (경계 띠 안이면 직전 판정 유지)
            self.missing_since = self.missing_clear_since = self.occluded_since = None
            if self.out_since is None:
                self.out_since = t
            self.basket_status = Basket.OUT_PENDING
            if t - self.out_since >= p.out_confirm_sec:
                self._removal(t, "장바구니가 보관 구역 밖으로 이동", self.out_since, ev)
            return

        # ---- 안 보임
        self.out_since = None
        if self.missing_since is None:
            self.missing_since = t
        if raw == "occluded":                  # 사람이 앞에 있음 → 가림으로 보고 기다림
            if self.basket_status != Basket.OCCLUDED:
                self.occluded_since = t
            self.basket_status = Basket.OCCLUDED
            self.missing_clear_since = None
            self.episode_person = True
            return
        if self.basket_status == Basket.LOST:
            return
        if self.missing_clear_since is None:    # 가리던 사람이 비켜섰는데도 안 보임 → 유예 시작
            self.missing_clear_since = t
        self.basket_status = Basket.MISSING
        grace = p.camera_recheck_sec if self.camera_recheck else p.missing_grace_sec
        if t - self.missing_clear_since < grace:
            return
        involved = (self.episode_person or self.camera_recheck
                    or self.last_person_t >= self.missing_since - p.person_recent_sec
                    or self.last_motion_t >= self.missing_since - 1.0)
        if involved:
            reason = ("카메라가 움직이거나 가려진 뒤 장바구니가 보이지 않음 — 카메라 · 보관 구역 확인" if self.camera_recheck
                      else "가린 사람이 비켜선 뒤에도 장바구니가 보이지 않음" if self.episode_person
                      else "장바구니가 보관 구역에서 사라짐")
            self._removal(t, reason, self.missing_since, ev)
        else:
            self.basket_status = Basket.LOST
            if not self._lost_reported:
                self._lost_reported = True
                ev.append(Event("lost", "사람·움직임 없이 장바구니 인식이 끊김 — 경보 대신 점검 필요 표시", t, "warn"))

    def _arm(self, raw, box, t, ev):
        if box is not None:
            self.last_box, self.last_seen_t = box, t
        if raw == "in" or (raw == "border" and self.in_since is not None):
            if self.in_since is None:
                self.in_since = t
            self.basket_status = Basket.ARMING
            if t - self.in_since >= self.p.arm_sec:
                if self.is_authorized and self.authorized_removal:   # 인증 반출 뒤 다시 놓음 → 남은 시간과 상관없이 끝
                    self._back_to_standby(t, ev, f"장바구니 반납 확인 ({self.auth_code}) — 인증 종료, 대기 모드로")
                    return
                self.armed = True
                self._clear_episode()
                self.basket_status = Basket.IN_ZONE
                ev.append(Event("armed", "장바구니 보관 확인 — 반출 감시 시작", t, "ok"))
        else:
            self.in_since = None
            self.basket_status = Basket.UNARMED

    def _back_to_standby(self, t, ev, message):
        """장바구니가 보관 구역에 다시 놓임 → 인증 · 경보를 끝내고 대기 모드 (바로 감시 재개). 사람이 아직 있으면 다음 판단에서 감시 중으로."""
        self._reset_auth()
        self.alarm_info = None
        self._alarm_from_removal = False
        self.armed = True
        self.in_since = None
        self._clear_episode()
        self.basket_status = Basket.IN_ZONE
        self._set_state(State.STANDBY, t, ev)
        ev.append(Event("reset", message, t, "ok"))

    def _recovered(self, prev, t, ev):
        """다시 보관 구역에서 보임 — 오탐 방지가 동작한 경우를 기록."""
        if prev == Basket.OCCLUDED or (prev == Basket.MISSING and self.episode_person):
            dur = t - (self.missing_since or t)
            ev.append(Event("recovered", f"가림 {dur:.1f}초 후 장바구니 재확인 — 경보 안 함 (오탐 방지)", t))
        elif prev == Basket.MISSING and self.missing_since is not None and t - self.missing_since >= 0.3:
            ev.append(Event("recovered", f"{t - self.missing_since:.1f}초 미감지 후 재확인 — 경보 안 함", t))
        elif prev == Basket.OUT_PENDING and self.out_since is not None:
            ev.append(Event("recovered", f"구역 밖 {t - self.out_since:.1f}초 후 복귀 — 경보 안 함", t))
        elif prev == Basket.LOST:
            ev.append(Event("recovered", "장바구니 인식 회복", t, "ok"))
        elif prev == Basket.ROBOT:
            ev.append(Event("recovered", "로봇 작업 후 장바구니 제자리 확인", t, "ok"))
        elif prev == Basket.CAMERA:
            ev.append(Event("recovered", "카메라 화면 안정 — 장바구니 제자리 확인", t, "ok"))

    def _removal(self, t, reason, evidence_t, ev):
        if self.camera_recheck and "카메라" not in reason:
            reason += " (카메라가 움직인 뒤 — 카메라 · 보관 구역 확인)"
        self.camera_recheck = False
        self.armed = False
        self.in_since = None
        self._clear_episode()
        self.basket_status = Basket.REMOVED
        if self.is_authorized:
            self.authorized_removal = True
            ev.append(Event("checkout_start", f"인증된 반출 진행 ({self.auth_code})", t, "ok", {"reason": reason}))
            return
        self.alarm_info = {"t": t, "reason": reason, "evidence_t": evidence_t}
        self._returned_reported = False
        self._alarm_from_removal = True
        self.in_since = None
        self._set_state(State.ALARM, t, ev)
        ev.append(Event("alarm", f"{config.ALARM_TITLE} — {reason}", t, "alarm",
                        {"reason": reason, "evidence_t": evidence_t}))

    def _update_state(self, t, ev):
        p = self.p
        if self.state == State.ALARM:
            return
        if self.state == State.AUTHORIZED:
            if self.authorized_removal and t - self.last_person_t >= p.checkout_clear_sec:
                ev.append(Event("checkout", f"인증 반출 완료 ({self.auth_code}) — 인증 초기화", t, "ok"))
                self._reset_auth()
            elif t >= self.auth_expires:
                done = " — 반출 완료 처리" if self.authorized_removal else ""
                ev.append(Event("auth_expired", f"인증 유효 시간 만료 ({self.auth_code}){done}", t, "warn"))
                self._reset_auth()
            else:
                return
        active = (t - self.last_person_t <= p.idle_sec
                  or t - self.last_motion_t <= p.motion_hold_sec
                  or self.basket_status in (Basket.ROBOT, Basket.CAMERA)
                  or (self.armed and self.basket_status in (Basket.OUT_PENDING, Basket.OCCLUDED, Basket.MISSING)))
        self._set_state(State.MONITORING if active else State.STANDBY, t, ev)

    # ---------------------------------------------------------- 관리자 / 외부 명령
    def authorize(self, t, code, source="QR", ev=None):
        ev = [] if ev is None else ev
        if self.state == State.ALARM:
            ev.append(Event("auth_rejected", "경보 중에는 인증할 수 없습니다 — 먼저 [경보 해제 / 리셋]", t, "warn"))
            return ev
        self.is_authorized = True
        self.auth_code, self.auth_source = code, source
        self.auth_expires = t + self.p.auth_valid_sec
        self.authorized_removal = False
        self._set_state(State.AUTHORIZED, t, ev)
        ev.append(Event("authorized", f"{source} 인증 완료: {code} — {self.p.auth_valid_sec:.0f}초 동안 반출 허용",
                        t, "ok", {"code": code, "source": source}))
        return ev

    def reset(self, t):
        ev = []
        self._reset_auth()
        self._reset_basket()      # 다시 ARM_STABLE_SEC 동안 보관 구역에서 보여야 감시 재개
        self.alarm_info = None
        self._set_state(State.STANDBY, t, ev)
        ev.append(Event("reset", "관리자 경보 해제 / 리셋 — 대기 모드로 복귀", t, "ok"))
        return ev

    def restore_alarm(self, t, reason, when=""):
        """프로그램이 다시 켜졌는데 해제 안 된 경보가 남아 있음 → 경보 상태로 이어서 (관리자가 해제할 때까지)."""
        ev = []
        self.armed = False
        self._alarm_from_removal = True
        self.alarm_info = {"t": t, "reason": reason, "evidence_t": t, "restored": when}
        self._set_state(State.ALARM, t, ev)
        ev.append(Event("alarm_restored", f"해제되지 않은 경보를 이어서 울립니다 ({when} 발생 · {reason})", t, "alarm"))
        return ev

    def force_alarm(self, t, reason="테스트 경보 (T 키)"):
        ev = []
        if self.state != State.ALARM:
            self.armed = False
            self._returned_reported = self.basket_in_zone_now   # 제자리에 있는 채로 울린 경보 → '복귀' 알림 · 음성 중지 안 함
            self.alarm_info = {"t": t, "reason": reason, "evidence_t": t}
            self._set_state(State.ALARM, t, ev)
            ev.append(Event("alarm", f"{config.ALARM_TITLE} — {reason}", t, "alarm",
                            {"reason": reason, "evidence_t": t}))
        return ev

    def set_geometry(self, basket_zone, alert_roi, frame_width, t):
        """구역 · 화면 크기 변경. 장바구니는 새 구역에서 다시 확인한 뒤 감시한다 (경보 중이면 경보 유지)."""
        changed = tuple(basket_zone) != self.zone
        self.zone, self.roi, self.frame_w = tuple(basket_zone), tuple(alert_roi), frame_width
        ev = []
        if changed and self.state != State.ALARM:
            self._reset_basket()
            ev.append(Event("zones", "보관 구역 변경 — 장바구니를 다시 확인한 뒤 감시를 시작합니다", t, "warn"))
        return ev

    # ---------------------------------------------------------- 화면 표시용
    def status(self, t):
        def since(v):
            return None if v is None else max(0.0, t - v)
        return {
            "state": self.state.value,
            "state_text": STATE_TEXT[self.state],
            "state_for": t - self.state_since,
            "is_authorized": self.is_authorized,
            "auth_code": self.auth_code,
            "auth_source": self.auth_source,
            "auth_remaining": max(0.0, self.auth_expires - t) if self.is_authorized else 0.0,
            "authorized_removal": self.authorized_removal,
            "armed": self.armed,
            "basket": self.basket_status.value,
            "basket_text": BASKET_TEXT[self.basket_status],
            "basket_in_zone_now": self.basket_in_zone_now,
            "present_only": self.present_only,
            "robot_hold": self.basket_status == Basket.ROBOT,
            "camera_hold": self.basket_status == Basket.CAMERA,
            "last_box": self.last_box,
            "missing_for": since(self.missing_since),
            "occluded_for": since(self.occluded_since),
            "out_for": since(self.out_since),
            "grace_left": (max(0.0, self.p.missing_grace_sec - (t - self.missing_clear_since))
                           if self.missing_clear_since is not None and self.basket_status == Basket.MISSING else None),
            "persons_in_roi": self.persons_in_roi,
            "alarm": self.alarm_info,
        }


# ==================================================================== 장바구니 여러 개 (1번 · 2번 구역 + 탁자 위 다른 곳)
@dataclass
class Track:
    id: int
    sm: StateManager
    last_det_t: float
    slot: str | None = None      # 지금 있는 가져가는 구역 ("1" / "2"), 없으면 None (작업대 등)

    @property
    def name(self):
        return f"{self.slot}번 구역" if self.slot else "작업대"


TRACK_EVENTS = {"armed", "recovered", "lost", "returned", "checkout_start", "checkout", "auth_expired", "reset"}
BUSY = (Basket.OUT_PENDING, Basket.OCCLUDED, Basket.MISSING, Basket.ROBOT, Basket.CAMERA)
SEVERITY = [Basket.REMOVED, Basket.OUT_PENDING, Basket.MISSING, Basket.OCCLUDED, Basket.CAMERA, Basket.ROBOT,
            Basket.LOST, Basket.ARMING, Basket.IN_ZONE, Basket.UNARMED]


class MultiGuard:
    """탁자 위 장바구니마다 StateManager 를 하나씩 두고(Track), 전체 상태 · 경보 · 인증을 하나로 묶는다.
    - 장바구니 찾기 결과가 나올 때마다 직전 위치에서 가까운 것끼리 짝지어 같은 장바구니로 이어 간다 (탁자 안에서 옮겨도 같은 것)
    - 어느 가져가는 구역(1번 · 2번)에 있는지가 그 장바구니의 이름 · 인증 기준. 키오스크 수령은 그 주문의 구역만 반출 허용
    - 하나라도 무단 반출이면 전체 경보 (관리자가 해제할 때까지)
    사람 · 움직임 · 로봇 · 카메라 판단(대기/감시 전환, 보류 알림)은 장바구니 없는 기준 StateManager(base) 하나가 맡는다."""

    def __init__(self, table_zone, alert_roi, frame_width, slots=None, params=None, qr_validator=config.is_valid_qr):
        self.p = params or Params()
        self.validate_qr = qr_validator
        self.base = StateManager(table_zone, alert_roi, frame_width, self.p, qr_validator)
        self.table, self.roi, self.frame_w = tuple(table_zone), tuple(alert_roi), frame_width
        self.slots = {str(k): tuple(v) for k, v in (slots or {}).items()}
        self.tracks = []
        self._next_id = 1
        self.state = State.STANDBY
        self.state_since = 0.0
        self.alarm_info = None
        self.slot_auth = {}          # "1" / "2" / "*"(구역 모름 → 전부) -> {"code", "source", "until"}

    # ---------------------------------------------------------- 도우미
    def slot_of(self, box):
        if box is None:
            return None
        c = box_center(box)                                   # 테이프에서 조금 벗어나 놓여도 그 구역 (화면 폭의 3%)
        near = [(rect_distance(c, r), k) for k, r in self.slots.items()]
        near = [x for x in near if x[0] <= 0.03 * self.frame_w]
        return min(near)[1] if near else None

    def _new_track(self, det_box, t):
        sm = StateManager(self.table, self.roi, self.frame_w, self.p, self.validate_qr)
        tr = Track(self._next_id, sm, t, self.slot_of(det_box))
        self._next_id += 1
        self.tracks.append(tr)
        return tr

    def _associate(self, boxes, t):
        """장바구니 상자들 → 기존 Track 과 짝 (직전 위치에서 움직일 수 있는 거리 안, 가까운 순). 탁자 위 새 상자는 새 Track."""
        p, W = self.p, self.frame_w
        pairs = []
        for tr in self.tracks:
            last = tr.sm.last_box
            if last is None:
                continue
            dt = max(0.0, t - (tr.sm.last_seen_t if tr.sm.last_seen_t is not None else t))
            limit = (p.jump_min + p.max_speed * dt) * W
            for j, b in enumerate(boxes):
                d = math.dist(box_center(b), box_center(last))
                if d <= limit:
                    pairs.append((d, tr.id, j))
        pairs.sort()
        assign, used = {}, set()
        for _, tid, j in pairs:
            if tid in assign or j in used:
                continue
            assign[tid] = boxes[j]
            used.add(j)
        alarmed = next((tr for tr in self.tracks if self.alarm_info and self.alarm_info.get("track") == tr.id
                        and tr.id not in assign), None)
        for j, b in enumerate(boxes):
            if j in used or rect_distance(box_center(b), self.table) != 0:
                continue
            if alarmed is not None:                     # 경보 중 탁자에 새로 보인 장바구니 → 가져갔던 그 장바구니가 돌아온 것
                assign[alarmed.id] = b
                alarmed = None
            else:
                assign[self._new_track(b, t).id] = b
        return assign

    def _set_state(self, new, t, ev):
        if new == self.state:
            return
        ev.append(Event("state", f"{STATE_TEXT[self.state]} → {STATE_TEXT[new]}", t,
                        "alarm" if new == State.ALARM else "info", {"from": self.state.value, "to": new.value}))
        self.state, self.state_since = new, t

    # ---------------------------------------------------------- 매 프레임
    def update(self, obs: Observation, boxes=None, present_fn=None):
        """boxes: 이번에 새로 나온 장바구니 상자들 (obs.basket_fresh 일 때만). present_fn(track) → 모습 비교 결과."""
        t = obs.t
        ev = []
        if obs.qr_codes:                                # 이 카메라로 QR 을 읽는 설정일 때 (기본은 웹 키오스크)
            for code in dict.fromkeys(c.strip() for c in obs.qr_codes if c and c.strip()):
                if self.validate_qr(code) and self.state not in (State.ALARM, State.AUTHORIZED):
                    self.authorize(t, code, "QR", None, ev)
                    break
        base_obs = Observation(t, obs.inferred, obs.persons, None, obs.motion, [], obs.robot_busy, None,
                               obs.scene_ok, obs.basket_fresh)
        ev += [e for e in self.base.update(base_obs) if e.kind != "state"]

        assign = self._associate(boxes or [], t) if (obs.inferred and obs.basket_fresh) else {}
        for k in [k for k, a in self.slot_auth.items() if t >= a["until"]]:
            del self.slot_auth[k]
        for tr in list(self.tracks):
            box = assign.get(tr.id)
            if box is not None:
                tr.last_det_t = t
            present = None
            if box is None and obs.basket_fresh and tr.sm.last_box is not None and present_fn is not None:
                present = present_fn(tr)
            tob = Observation(t, obs.inferred, obs.persons, box, obs.motion, [], obs.robot_busy, present,
                              obs.scene_ok, obs.basket_fresh)
            for e in tr.sm.update(tob):
                self._track_event(tr, e, t, ev)
            if tr.sm.last_box is not None and tr.sm.basket_status not in (Basket.REMOVED,):
                tr.slot = self.slot_of(tr.sm.last_box) if tr.sm.basket_in_zone_now else tr.slot
            # 키오스크 인증이 먼저 오고 장바구니가 나중에 보인 경우: 그 구역에 들어온 장바구니도 반출 허용
            a = self.slot_auth.get(tr.slot) or self.slot_auth.get("*")
            if a and not tr.sm.is_authorized and tr.sm.state not in (State.ALARM,) and tr.sm.armed:
                tr.sm.authorize(t, a["code"], a["source"])
        self._prune(t)
        self._update_state(t, ev)
        return ev

    def _track_event(self, tr, e, t, ev):
        if e.kind == "alarm":
            reason = f"{tr.name} 장바구니 — {e.data.get('reason', '')}"
            if self.alarm_info is None:
                self.alarm_info = {"t": t, "reason": reason, "evidence_t": e.data.get("evidence_t", t), "track": tr.id}
                ev.append(Event("alarm", f"{config.ALARM_TITLE} — {reason}", t, "alarm",
                                {"reason": reason, "evidence_t": e.data.get("evidence_t", t), "slot": tr.slot}))
            else:
                ev.append(Event("alarm_more", f"추가 반출: {reason}", t, "alarm", {"slot": tr.slot}))
            return
        if e.kind == "reset" and self.alarm_info and self.alarm_info.get("track") == tr.id:
            self.alarm_info = None                      # ALARM_CLEAR_ON_RETURN=True 로 제자리 복귀 자동 해제
            ev.append(Event("reset", f"{tr.name} {e.message}", t, "ok"))
            return
        if e.kind in ("checkout", "auth_expired") or (e.kind == "reset" and "반납" in e.message):
            self.slot_auth.pop(tr.slot, None)
        if e.kind in TRACK_EVENTS:
            ev.append(Event(e.kind, f"{tr.name}: {e.message}", t, e.level, {**e.data, "slot": tr.slot}))

    def _prune(self, t):
        """안 보이는 지 10초 넘은 감시 안 하는 장바구니는 정리 (경보 · 인증 중인 것은 남김)."""
        keep = []
        for tr in self.tracks:
            gone = t - tr.last_det_t > 10.0 and not tr.sm.armed and not tr.sm.is_authorized
            if gone and not (self.alarm_info and self.alarm_info.get("track") == tr.id):
                continue
            keep.append(tr)
        self.tracks = keep

    def _update_state(self, t, ev):
        if self.alarm_info is not None:
            target = State.ALARM
        elif self.slot_auth or any(tr.sm.is_authorized for tr in self.tracks):
            target = State.AUTHORIZED
        elif self.base.state == State.MONITORING or any(tr.sm.basket_status in BUSY for tr in self.tracks):
            target = State.MONITORING
        else:
            target = State.STANDBY
        self._set_state(target, t, ev)

    # ---------------------------------------------------------- 관리자 / 외부 명령
    def authorize(self, t, code, source="키오스크", slot=None, ev=None):
        """키오스크 수령 완료 등 → slot 구역 장바구니 반출 허용 (slot 이 없으면 전부)."""
        ev = [] if ev is None else ev
        if self.state == State.ALARM:
            ev.append(Event("auth_rejected", "경보 중에는 인증할 수 없습니다 — 먼저 [경보 해제 / 리셋]", t, "warn"))
            return ev
        key = str(slot) if slot not in (None, "", 0) else "*"
        self.slot_auth[key] = {"code": code, "source": source, "until": t + self.p.auth_valid_sec}
        for tr in self.tracks:
            if key == "*" or tr.slot == key:
                tr.sm.authorize(t, code, source)
        where = f"{key}번 구역 장바구니" if key != "*" else "장바구니"
        ev.append(Event("authorized", f"{source} 인증 완료: {code} — {where} {self.p.auth_valid_sec:.0f}초 동안 반출 허용",
                        t, "ok", {"code": code, "source": source, "slot": None if key == "*" else key}))
        self._update_state(t, ev)
        return ev

    def reset(self, t):
        ev = []
        for tr in self.tracks:
            tr.sm.reset(t)
        self.base.reset(t)
        self.alarm_info = None
        self.slot_auth.clear()
        self._set_state(State.STANDBY, t, ev)
        ev.append(Event("reset", "관리자 경보 해제 / 리셋 — 대기 모드로 복귀", t, "ok"))
        return ev

    def force_alarm(self, t, reason="테스트 경보 (T 키)"):
        ev = []
        if self.alarm_info is None:
            self.alarm_info = {"t": t, "reason": reason, "evidence_t": t, "track": None}
            self._set_state(State.ALARM, t, ev)
            ev.append(Event("alarm", f"{config.ALARM_TITLE} — {reason}", t, "alarm", {"reason": reason, "evidence_t": t}))
        return ev

    def restore_alarm(self, t, reason, when=""):
        ev = []
        self.alarm_info = {"t": t, "reason": reason, "evidence_t": t, "track": None, "restored": when}
        self._set_state(State.ALARM, t, ev)
        ev.append(Event("alarm_restored", f"해제되지 않은 경보를 이어서 울립니다 ({when} 발생 · {reason})", t, "alarm"))
        return ev

    def set_geometry(self, table_zone, alert_roi, frame_width, t, slots=None):
        ev = self.base.set_geometry(table_zone, alert_roi, frame_width, t)
        changed = tuple(table_zone) != self.table or (slots is not None and
                                                       {str(k): tuple(v) for k, v in slots.items()} != self.slots)
        self.table, self.roi, self.frame_w = tuple(table_zone), tuple(alert_roi), frame_width
        if slots is not None:
            self.slots = {str(k): tuple(v) for k, v in slots.items()}
        for tr in self.tracks:
            tr.sm.set_geometry(table_zone, alert_roi, frame_width, t)
        if changed and self.alarm_info is None:
            self.tracks = []                            # 구역이 바뀌면 장바구니를 처음부터 다시 확인
        return ev

    # ---------------------------------------------------------- 화면 표시용
    @property
    def last_box(self):
        return None

    @property
    def basket_status(self):
        sts = [tr.sm.basket_status for tr in self.tracks]
        return min(sts, key=SEVERITY.index) if sts else Basket.UNARMED

    def status(self, t):
        base = self.base.status(t)
        tracks = []
        for tr in sorted(self.tracks, key=lambda x: (x.slot is None, x.slot or "", x.id)):
            s = tr.sm.status(t)
            tracks.append({"id": tr.id, "name": tr.name, "slot": tr.slot, "status": s["basket"], "text": s["basket_text"],
                           "box": s["last_box"], "armed": s["armed"], "authorized": s["is_authorized"],
                           "in_zone": s["basket_in_zone_now"], "occluded_for": s["occluded_for"],
                           "grace_left": s["grace_left"], "present_only": s["present_only"],
                           "alarm": bool(self.alarm_info and self.alarm_info.get("track") == tr.id)})
        auth = sorted(self.slot_auth.items())
        if tracks:
            summary = " · ".join(f"{x['name']}: {x['text']}" for x in tracks)
        else:
            summary = BASKET_TEXT[Basket.UNARMED]
        alarm_track = next((x for x in tracks if x["alarm"]), None)
        return {
            **base,
            "state": self.state.value,
            "state_text": STATE_TEXT[self.state],
            "state_for": t - self.state_since,
            "is_authorized": bool(auth) or any(x["authorized"] for x in tracks),
            "auth_code": auth[0][1]["code"] if auth else None,
            "auth_source": auth[0][1]["source"] if auth else None,
            "auth_slot": (None if auth[0][0] == "*" else auth[0][0]) if auth else None,
            "auth_remaining": max(0.0, auth[0][1]["until"] - t) if auth else 0.0,
            "authorized_removal": any(tr.sm.authorized_removal for tr in self.tracks),
            "armed": any(x["armed"] for x in tracks),
            "basket": self.basket_status.value,
            "basket_text": summary,
            "basket_in_zone_now": bool(alarm_track and alarm_track["in_zone"]),
            "present_only": any(x["present_only"] for x in tracks),
            "robot_hold": base["robot_hold"] or any(x["status"] == "ROBOT" for x in tracks),
            "camera_hold": base["camera_hold"] or any(x["status"] == "CAMERA" for x in tracks),
            "last_box": None,
            "alarm": self.alarm_info,
            "tracks": tracks,
        }
