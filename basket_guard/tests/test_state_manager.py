"""상태 머신 · 가림 오탐 방지 시나리오 (카메라 없이 시각과 상자만으로).  cd basket_guard && python -m pytest tests"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from state_manager import Basket, Observation, Params, State, StateManager  # noqa: E402

W = 1280
ZONE = (700, 360, 1100, 660)          # 보관 구역
ROI = (380, 0, 1280, 720)             # 감시 구역
IN_BOX = (850, 450, 950, 550)         # 구역 안 장바구니
OUT_BOX = (300, 450, 400, 550)        # 구역 밖 (ROI 바깥쪽)
NEAR_OUT = (600, 450, 690, 550)       # 구역 바로 밖 (중심 645 → 구역까지 55px > 여유폭 25.6px)
PERSON_FRONT = (800, 150, 1000, 700)  # 장바구니 앞에 선 사람
PERSON_SIDE = (450, 100, 600, 700)    # ROI 안, 장바구니와 안 겹침
FPS = 10
DT = 1.0 / FPS


class Sim:
    def __init__(self, **params):
        self.sm = StateManager(ZONE, ROI, W, Params(**params), qr_validator=lambda c: c == "ORDER-0001")
        self.t = 0.0
        self.events = []

    def run(self, seconds, basket=IN_BOX, persons=(), motion=False, qr=(), robot=False, present=None, scene_ok=True):
        for _ in range(int(round(seconds * FPS))):
            self.t += DT
            self.events += self.sm.update(Observation(self.t, True, list(persons), basket, motion, list(qr),
                                                      robot_busy=robot, present=present, scene_ok=scene_ok))
        return self

    def kinds(self):
        return [e.kind for e in self.events]

    @property
    def state(self):
        return self.sm.state


def armed_sim(**params):
    s = Sim(**params).run(1.5)
    assert s.sm.armed and s.sm.basket_status == Basket.IN_ZONE
    return s


def test_arms_only_after_stable_in_zone():
    s = Sim().run(0.5)
    assert not s.sm.armed and s.sm.basket_status == Basket.ARMING
    s.run(0.7)
    assert s.sm.armed and "armed" in s.kinds()
    assert s.state == State.STANDBY


def test_no_basket_never_alarms():
    s = Sim().run(5, basket=None, persons=[PERSON_FRONT])
    assert s.state == State.MONITORING and "alarm" not in s.kinds()


def test_person_enters_roi_goes_monitoring_and_back_to_standby():
    s = armed_sim()
    s.run(0.2, persons=[PERSON_SIDE])
    assert s.state == State.MONITORING
    s.run(3.5)
    assert s.state == State.STANDBY


def test_motion_wakes_up_standby():
    s = armed_sim()
    s.run(0.1, motion=True)
    assert s.state == State.MONITORING


def test_short_occlusion_passing_person_no_alarm():
    """사람이 장바구니 앞을 지나가며 0.6초 가림 → 경보 없음."""
    s = armed_sim()
    s.run(0.3, persons=[PERSON_SIDE])
    s.run(0.6, basket=None, persons=[PERSON_FRONT])
    s.run(1.0, persons=[PERSON_SIDE])
    assert "alarm" not in s.kinds() and "recovered" in s.kinds()
    assert s.sm.basket_status == Basket.IN_ZONE


def test_long_occlusion_person_standing_no_alarm():
    """사람이 장바구니 앞에 10초 서 있어도(가림 계속) 경보 없음."""
    s = armed_sim()
    s.run(10, basket=None, persons=[PERSON_FRONT])
    assert s.sm.basket_status == Basket.OCCLUDED and s.state == State.MONITORING
    s.run(1, persons=[PERSON_SIDE])
    assert "alarm" not in s.kinds()


def test_occluder_leaves_and_basket_gone_alarms_after_grace():
    """가리던 사람이 비켜섰는데 장바구니가 없음 → 유예 0.8초 뒤 경보."""
    s = armed_sim()
    s.run(2, basket=None, persons=[PERSON_FRONT])
    s.run(0.7, basket=None, persons=[PERSON_SIDE])      # 비켜선 지 0.6초 — 아직 유예 중
    assert s.state != State.ALARM and s.sm.basket_status == Basket.MISSING
    s.run(0.3, basket=None, persons=[PERSON_SIDE])      # 0.9초 → 경보
    assert s.state == State.ALARM
    assert "가린 사람" in s.sm.alarm_info["reason"]


def test_visible_carry_out_alarms_after_confirm():
    s = armed_sim()
    s.run(0.3, persons=[PERSON_FRONT])
    s.run(0.4, basket=NEAR_OUT, persons=[PERSON_FRONT])  # 구역 밖 0.3초 — 확인 중
    assert s.state != State.ALARM and s.sm.basket_status == Basket.OUT_PENDING
    s.run(0.3, basket=NEAR_OUT, persons=[PERSON_FRONT])  # 0.6초 → 경보
    assert s.state == State.ALARM and "밖으로" in s.sm.alarm_info["reason"]


def test_brief_out_then_back_no_alarm():
    s = armed_sim()
    s.run(0.3, basket=NEAR_OUT, persons=[PERSON_FRONT])
    s.run(1.0, persons=[PERSON_FRONT])
    assert "alarm" not in s.kinds()


def test_border_jitter_no_alarm():
    """구역 경계 바로 바깥(여유폭 안)에서 흔들림 → 경보 없음."""
    s = armed_sim()
    border = (1060, 450, 1140, 550)      # 중심 x=1100 → 경계 위
    s.run(3, basket=border, persons=[PERSON_SIDE])
    assert "alarm" not in s.kinds()


def test_teleport_false_detection_rejected():
    """보관 구역 장바구니가 한 프레임에 멀리 튀는 오검출 → 무시."""
    s = armed_sim()
    for _ in range(3):
        s.run(0.1, basket=OUT_BOX)
        s.run(0.1)
    assert "alarm" not in s.kinds()


def test_vanish_without_any_person_is_lost_not_alarm():
    """사람·움직임 전혀 없이 인식만 끊김 → LOST (경보 아님). 나중에 사람이 와도 경보 안 함."""
    s = armed_sim()
    s.run(2, basket=None)
    assert s.sm.basket_status == Basket.LOST and "lost" in s.kinds()
    s.run(2, basket=None, persons=[PERSON_SIDE])
    assert "alarm" not in s.kinds()
    s.run(0.5)
    assert s.sm.basket_status == Basket.IN_ZONE


def test_vanish_with_motion_alarms():
    """사람은 못 잡았지만 사라질 때 움직임이 있었음 → 경보."""
    s = armed_sim()
    s.run(0.2, basket=None, motion=True)
    s.run(1.0, basket=None)
    assert s.state == State.ALARM


def test_qr_authorized_removal_no_alarm_then_checkout():
    s = armed_sim()
    s.run(0.5, persons=[PERSON_FRONT], qr=["ORDER-0001"])
    assert s.state == State.AUTHORIZED and s.sm.is_authorized
    s.run(1.0, basket=NEAR_OUT, persons=[PERSON_FRONT])
    assert s.sm.authorized_removal and "alarm" not in s.kinds()
    s.run(1.0, basket=None, persons=[PERSON_SIDE])
    assert s.state == State.AUTHORIZED
    s.run(2.5, basket=None)
    assert "checkout" in s.kinds() and not s.sm.is_authorized
    s.run(4, basket=None)
    assert s.state == State.STANDBY and not s.sm.armed and "alarm" not in s.kinds()


def test_invalid_qr_rejected_and_throttled():
    s = armed_sim()
    s.run(2, persons=[PERSON_SIDE], qr=["HELLO"])
    assert s.state == State.MONITORING and not s.sm.is_authorized
    assert s.kinds().count("auth_rejected") == 1


def test_auth_expires_without_removal():
    s = armed_sim(auth_valid_sec=2.0)
    s.run(0.1, persons=[PERSON_SIDE], qr=["ORDER-0001"])
    s.run(2.1, persons=[PERSON_SIDE])
    assert "auth_expired" in s.kinds() and s.state == State.MONITORING and not s.sm.is_authorized
    s.run(0.3, persons=[PERSON_FRONT])
    s.run(0.8, basket=NEAR_OUT, persons=[PERSON_FRONT])   # 첫 프레임은 순간이동 필터가 버림 (0.1초에 255px)
    assert s.state == State.ALARM


def test_alarm_stays_until_reset_then_standby():
    """ALARM_CLEAR_ON_RETURN=False 일 때: 제자리로 돌아와도 [경보 해제] 전까지 경보 유지."""
    s = armed_sim(clear_on_return=False)
    s.run(0.8, basket=NEAR_OUT, persons=[PERSON_FRONT])
    assert s.state == State.ALARM
    s.run(3, persons=[PERSON_SIDE], qr=["ORDER-0001"])
    assert s.state == State.ALARM and not s.sm.is_authorized
    assert "returned" in s.kinds()
    s.events += s.sm.reset(s.t)
    assert s.state == State.STANDBY and s.sm.alarm_info is None and not s.sm.armed
    s.run(0.1)
    assert s.state == State.MONITORING          # 방금까지 사람이 있었으니 바로 감시로
    s.run(3.5)
    assert s.sm.armed and s.state == State.STANDBY


def test_zone_change_rearms():
    s = armed_sim()
    s.events += s.sm.set_geometry((100, 100, 300, 300), ROI, W, s.t)
    assert not s.sm.armed
    s.run(3, basket=IN_BOX, persons=[PERSON_SIDE])
    assert "alarm" not in s.kinds()


def test_manual_auth_blocked_during_alarm():
    s = armed_sim()
    s.events += s.sm.force_alarm(s.t)
    s.events += s.sm.authorize(s.t, "MANUAL-TEST", "키보드")
    assert s.state == State.ALARM and not s.sm.is_authorized


@pytest.mark.parametrize("fps", [2.5, 10, 30])
def test_timing_independent_of_fps(fps):
    """대기 모드 저속 추론(2.5fps)이든 30fps 든 같은 판단."""
    global FPS, DT
    old = FPS, DT
    FPS, DT = fps, 1.0 / fps
    try:
        s = armed_sim()
        s.run(0.8, basket=None, persons=[PERSON_FRONT])
        s.run(2.0, persons=[PERSON_SIDE])
        assert "alarm" not in s.kinds()
        s.run(1.2, basket=NEAR_OUT, persons=[PERSON_FRONT])
        assert s.state == State.ALARM
    finally:
        FPS, DT = old


def test_test_alarm_with_basket_in_place_keeps_voice():
    """T 키 테스트 경보: 장바구니가 제자리여도 '복귀' 이벤트(→ 음성 중지)를 내지 않음."""
    s = armed_sim()
    s.events += s.sm.force_alarm(s.t)
    s.run(1)
    assert s.state == State.ALARM and "returned" not in s.kinds()


def test_real_alarm_then_basket_returned_reported_once():
    s = armed_sim()
    s.run(0.8, basket=NEAR_OUT, persons=[PERSON_FRONT])
    assert s.state == State.ALARM
    s.run(2, persons=[PERSON_SIDE])
    assert s.kinds().count("returned") == 1


# ---------------------------------------------------------------- 로봇팔 · 모습 비교
GRIPPER_ONLY = None   # 그리퍼가 상자 안에 들어가 상자 인식이 끊긴 상태 (사람 상자는 장바구니와 안 겹침)


def test_robot_placing_items_no_alarm():
    """로봇이 담는 동안 상자 인식이 끊기고 옆에 사람이 앉아 있어도 경보 없음 → 끝나면 제자리 확인."""
    s = armed_sim()
    s.run(6, basket=GRIPPER_ONLY, persons=[PERSON_SIDE], motion=True, robot=True)
    assert s.state != State.ALARM and s.sm.basket_status == Basket.ROBOT
    s.run(2, basket=GRIPPER_ONLY, persons=[PERSON_SIDE], robot=False)      # 끝난 뒤 3초는 계속 보류
    assert s.state != State.ALARM
    s.run(2, persons=[PERSON_SIDE])
    assert "alarm" not in s.kinds() and s.sm.basket_status == Basket.IN_ZONE
    assert "로봇 작업 후 장바구니 제자리 확인" in [e.message for e in s.events]


def test_robot_done_but_basket_gone_alarms():
    """로봇 작업이 끝났는데 장바구니가 없음 (그 사이 사람이 가져감) → 보류가 끝나고 유예 뒤 경보."""
    s = armed_sim()
    s.run(3, basket=None, persons=[PERSON_SIDE], robot=True)
    s.run(3.2, basket=None, persons=[PERSON_SIDE])     # 보류 3초 끝
    assert s.state != State.ALARM
    s.run(1.0, basket=None, persons=[PERSON_SIDE])     # + 유예 0.8초
    assert s.state == State.ALARM


def test_robot_status_stuck_resumes_guarding():
    s = armed_sim(robot_hold_max_sec=5.0)
    s.run(5.5, robot=True)
    s.run(1.5, basket=None, persons=[PERSON_SIDE], robot=True)
    assert s.state == State.ALARM
    assert any("넘게 계속" in e.message for e in s.events)


def test_presence_keeps_basket_when_detection_drops():
    """인식은 끊겼지만 마지막 자리 모습이 그대로 → 사람이 옆에 있어도 경보 없음."""
    s = armed_sim()
    s.run(5, basket=None, persons=[PERSON_SIDE], motion=True, present=True)
    assert "alarm" not in s.kinds() and s.sm.basket_status == Basket.IN_ZONE and s.sm.present_only


def test_presence_changed_still_alarms():
    s = armed_sim()
    s.run(1.2, basket=None, persons=[PERSON_SIDE], present=False)
    assert s.state == State.ALARM


# ---------------------------------------------------------------- 제자리로 돌아오면 대기 모드 · 반출 허용 30초
def test_auth_valid_default_30s():
    assert Params().auth_valid_sec == 30.0


def test_alarm_auto_clears_when_basket_returned():
    """ALARM_CLEAR_ON_RETURN=True 일 때만: 제자리로 돌아오면 경보 자동 해제."""
    s = armed_sim(clear_on_return=True)
    s.run(0.8, basket=NEAR_OUT, persons=[PERSON_FRONT])
    assert s.state == State.ALARM
    s.run(20, basket=None, persons=[PERSON_SIDE])          # 오래 밖에 있다가
    s.run(1.2)                                             # 다시 놓고 1초
    assert s.state != State.ALARM and s.sm.alarm_info is None and s.sm.armed
    assert any("경보 자동 해제" in e.message for e in s.events)
    assert any(e.kind == "state" and e.data["to"] == "STANDBY" for e in s.events)   # 대기 모드로 (사람이 방금 있었으면 곧 감시 중)
    s.run(3.5)
    assert s.state == State.STANDBY
    s.run(0.8, basket=NEAR_OUT, persons=[PERSON_FRONT])    # 바로 다시 감시
    assert s.state == State.ALARM


def test_test_alarm_not_auto_cleared():
    s = armed_sim()
    s.events += s.sm.force_alarm(s.t)
    s.run(3)
    assert s.state == State.ALARM


def test_authorized_return_ends_auth_regardless_of_time():
    """QR 인증 → 들고 나감 → 다시 놓음: 남은 시간이 있어도 인증 끝, 대기 모드. 다시 들고 나가면 경보."""
    s = armed_sim()
    s.run(0.3, persons=[PERSON_FRONT], qr=["ORDER-0001"])
    s.run(1.0, basket=NEAR_OUT, persons=[PERSON_FRONT])
    assert s.sm.authorized_removal and s.state == State.AUTHORIZED
    s.run(1.2, persons=[PERSON_FRONT])                      # 다시 놓음 (남은 인증 시간 ≈ 27초)
    assert not s.sm.is_authorized and s.sm.armed
    assert any("반납 확인" in e.message for e in s.events)
    assert "state" in s.kinds() and s.state in (State.STANDBY, State.MONITORING)
    s.run(0.8, basket=NEAR_OUT, persons=[PERSON_FRONT])
    assert s.state == State.ALARM


def test_authorized_without_leaving_keeps_timer():
    """인증만 하고 들고 나가지 않으면 30초 동안 인증 유지 (놓여 있는 걸 '반납'으로 보지 않음)."""
    s = armed_sim()
    s.run(0.3, persons=[PERSON_FRONT], qr=["ORDER-0001"])
    s.run(10, persons=[PERSON_FRONT])
    assert s.state == State.AUTHORIZED and s.sm.is_authorized


# ---------------------------------------------------------------- 경보는 관리자가 끌 때까지 · 다시 켜져도 이어서 · 카메라 흔들림
def test_alarm_keeps_ringing_until_admin_by_default():
    """기본값: 장바구니를 다시 놓아도 경보 유지 (관리자 [경보 해제] 전까지)."""
    s = armed_sim()
    s.run(0.8, basket=NEAR_OUT, persons=[PERSON_FRONT])
    s.run(10)
    assert s.state == State.ALARM and "returned" in s.kinds()
    s.events += s.sm.reset(s.t)
    assert s.state == State.STANDBY


def test_restore_alarm_after_restart():
    s = Sim()
    s.events += s.sm.restore_alarm(0.0, "장바구니가 보관 구역 밖으로 이동", "2026-12-04 11:41:28")
    assert s.state == State.ALARM and "alarm_restored" in s.kinds()
    s.run(5)                                   # 장바구니가 제자리에 있어도 유지
    assert s.state == State.ALARM
    s.events += s.sm.reset(s.t)
    assert s.state == State.STANDBY


def test_camera_shake_holds_judgement():
    """카메라가 1초 흔들리는 동안 장바구니가 안 보여도 경보 없음 → 안정되면 제자리 확인."""
    s = armed_sim()
    s.run(1.0, basket=None, persons=[PERSON_SIDE], scene_ok=False)
    s.run(0.5, basket=None, persons=[PERSON_SIDE])          # 흔들림 멈춘 뒤 1초 보류 중
    assert s.state != State.ALARM and s.sm.basket_status == Basket.CAMERA
    s.run(1.5, persons=[PERSON_SIDE])
    assert "alarm" not in s.kinds() and s.sm.basket_status == Basket.IN_ZONE


def test_camera_moved_then_basket_still_there_no_alarm():
    """카메라가 움직였다가(4초) 안정 → 장바구니가 구역에 보이면 경보 없이 계속 감시."""
    s = armed_sim()
    s.run(4, basket=None, persons=[PERSON_SIDE], scene_ok=False)
    assert "camera_moved" in s.kinds() and "alarm" not in s.kinds() and s.sm.armed
    s.run(2, persons=[PERSON_SIDE])
    assert "alarm" not in s.kinds() and s.sm.basket_status == Basket.IN_ZONE and not s.sm.camera_recheck


def test_camera_covered_then_basket_gone_alarms():
    """카메라를 4초 가리고 가져감 → 화면이 돌아온 뒤 3초 안에 장바구니가 안 보이면 경보 (가리고 가져가기 대비)."""
    s = armed_sim()
    s.run(4, basket=None, scene_ok=False)                   # 사람도 안 보임 (카메라가 가려짐)
    s.run(1.0 + 2.5, basket=None)                           # 보류 1초 + 재확인 2.5초
    assert s.state != State.ALARM
    s.run(1.0, basket=None)
    assert s.state == State.ALARM and "카메라" in s.sm.alarm_info["reason"]


def test_real_removal_without_camera_shake_still_alarms():
    s = armed_sim()
    s.run(0.3, basket=None, persons=[PERSON_FRONT])
    s.run(1.2, basket=None, persons=[PERSON_SIDE])
    assert s.state == State.ALARM
