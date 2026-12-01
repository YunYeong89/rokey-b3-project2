"""단단한 상자 벽 피하기 (logic/box_walls.py) — 실제 놓기 코드를 가상 팔로 (메시 검사는 sim/check_real.py)
  cd pickplace_sam3 && python3 -m pytest tests -q"""
import os
import sys
import warnings

import numpy as np
import pytest

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config                                                      # noqa: E402
from logic import box_walls as BW                                  # noqa: E402
from logic import pick_place as PP                                 # noqa: E402
from logic import sim_world as W                                   # noqa: E402
from logic.basket import BasketMap, Placed                         # noqa: E402
from robot import sim_arm as SA                                    # noqa: E402
from robot.robot_arm import MotionError, PlaceFailed               # noqa: E402


@pytest.fixture(autouse=True)
def _box(monkeypatch):
    monkeypatch.setattr(config, "BASKET_CENTER", [500.0, 6.0, 10.0, 0.0, 180.0, -90.0])
    monkeypatch.setattr(config, "BASKET_SIZE", (200.0, 150.0))
    monkeypatch.setattr(config, "BASKET_YAW", 90.0)
    monkeypatch.setattr(config, "BOX_WALL_HEIGHT", 200.0)
    monkeypatch.setattr(config, "UNTAUGHT_POSITIONS", [])
    monkeypatch.setattr(BasketMap, "draw", lambda self, *a, **k: "-")


def make():
    arm = SA.SimArm(speed=500)
    arm._sleep = lambda dt: None
    pp = PP.PickPlace(arm, None, None, PP.load_products())
    pp.scan_basket = lambda: W.virtual_map(pp.placed)
    pp.use_box_guard()
    return arm, pp


def record(arm):
    log = []
    arm.on_state = lambda q, w: log.append((list(q), w))
    return log


def worst(log, arm):
    """움직인 관절 전부에서 손(실제 벌린 폭) · 팔 ↔ 벽 최소 거리"""
    g = BW.BoxGuard(arm.guard.L if arm.guard else config.GRIPPER_LENGTH)
    prev, out = None, np.inf
    for q, w in log:
        if prev is not None and np.abs(np.array(q) - prev[0]).max() < 1 and abs(w - prev[1]) < 4:
            continue
        prev = (np.array(q), w)
        out = min(out, g._joints(np.array(q), min(w, 110)))
    return out


def put_top(arm, pp, pid):
    """위에서 쥔 채 대기 자세에 있는 상품을 실제 코드로 놓기"""
    if pp.prepare_basket(pid) is None:
        return False
    it = pp.item(pid)
    arm.home()
    arm.gripper.open_to(min(it.width + 16, 110))
    arm.target_item = {"pid": pid, "grip_width": min(it.width, 110)}
    arm.gripper.grip()
    pp.held_front, pp.held_height, pp.held_oriented = False, it.height, True
    pp.place_in_basket(pid)
    return True


@pytest.mark.parametrize("pid", ["tuna_can", "spam_can", "milk_pack", "pepero"])
@pytest.mark.parametrize("yaw", [90.0, 78.0])
def test_top_items_never_touch_walls(pid, yaw, monkeypatch):
    monkeypatch.setattr(config, "BASKET_YAW", yaw)
    arm, pp = make()
    log = record(arm)
    if yaw == 90.0:
        assert put_top(arm, pp, pid)
    else:
        put_top(arm, pp, pid)                                      # 비스듬하면 못 넣을 수는 있어도 닿으면 안 됨
    arm.home()
    assert worst(log, arm) >= config.BOX_GUARD_MARGIN - 0.5
    assert arm.held is None and len(pp.placed) in (0, 1)


@pytest.mark.parametrize("pid", ["cola", "cider", "cup_ramen"])
def test_front_items_lie_down_without_touching(pid):
    arm, pp = make()
    assert pp.prepare_basket(pid) is not None and pp.reserved_mode == "lying"
    it = pp.item(pid)
    arm.gripper.open_to(it.width + 16)
    arm.target_item = {"pid": pid, "grip_width": it.width}
    arm.gripper.grip()
    pp.held_front = True
    log = record(arm)
    pp.place_in_basket(pid)
    arm.home()
    assert worst(log, arm) >= config.BOX_GUARD_MARGIN - 0.5 and arm.held is None


def test_releases_only_a_little_inside_box():
    arm, pp = make()
    log = record(arm)
    put_top(arm, pp, "milk_pack")
    inside = [w for q, w in log if SA.fk(q)[2, 3] < BW.rim_z() - 20]
    assert inside and max(inside) <= 55 + config.BOX_RELEASE_OPEN + 16 + 0.5   # 예전에는 110mm 로 다 열었음


def test_sideways_motion_into_wall_is_refused_before_moving():
    arm, pp = make()
    z = 120.0
    q = arm.ik_nearest([330.0, 6.0, z, 0.0, 180.0, -90.0])
    arm.guard, g = None, arm.guard
    arm.movej(q)
    arm.guard = g
    before = list(arm.q)
    with pytest.raises(MotionError, match="움직이지 않"):
        arm.movel([500.0, 6.0, z, 0.0, 180.0, -90.0])
    assert arm.q == before


def test_joint_move_through_box_goes_around_or_refuses():
    arm, pp = make()
    arm.guard, g = None, arm.guard
    a = arm.ik_nearest([430.0, -250.0, 150.0, 0.0, 180.0, -90.0])
    arm.movej(a)
    b = arm.ik_nearest([430.0, 260.0, 150.0, 0.0, 180.0, -90.0])
    arm.guard = g
    assert g.path_gap(a, b, 110) < 0                               # 곧바로 가면 상자를 지남
    log = record(arm)
    try:
        arm.movej(b)
    except MotionError:
        assert not log                                             # 거부했으면 조금도 움직이지 않음
        return
    assert worst(log, arm) >= config.BOX_GUARD_MARGIN - 0.5


def test_from_inside_box_joint_move_is_refused_but_lifting_out_is_allowed():
    arm, pp = make()
    arm.gripper.open_to(40)
    pose = next(p for p in ([500.0, 6.0, 80.0, 0.0, 180.0, a] for a in (0.0, 90.0)) if BW.hand_fits(p, 40))
    arm.guard, g = None, arm.guard
    arm.movej(arm.ik_nearest(pose))
    arm.guard = g
    before = list(arm.q)
    with pytest.raises(MotionError):
        arm.movej([0, 0, 150, 0, 0, 90])
    assert arm.q == before
    arm.movel(pose[:2] + [300.0] + pose[3:])                       # 위로 빼내기는 됨
    arm.home()


def test_follows_recognized_box(monkeypatch):
    arm, pp = make()
    T = BW.pose_T([500.0, 6.0, 120.0, 0.0, 180.0, 0.0])
    a = BW.hand_gap(T, 60)
    config.BASKET_CENTER = [540.0, 6.0, 10.0, 0.0, 180.0, -90.0]   # 인식이 자리를 바꾸면 벽도 따라감
    assert BW.hand_gap(T, 60) < a


def test_unreachable_box_is_skipped_before_picking(monkeypatch):
    monkeypatch.setattr(config, "BASKET_CENTER", [700.0, 6.0, 10.0, 0.0, 180.0, -90.0])
    arm, pp = make()
    q = list(arm.q)
    assert pp.prepare_basket("cola") is None and arm.q == q


def test_horizontal_only_items_are_skipped(monkeypatch):
    arm, pp = make()
    assert pp.prepare_basket("pineapple") is None                  # 정면으로만 쥐고 눕힐 수 없음 → 벽 위에서 떨어뜨리지 않고 건너뜀


def test_box_under_ready_pose_is_refused(monkeypatch):
    monkeypatch.setattr(config, "BASKET_CENTER", [450.0, -40.0, 10.0, 0.0, 180.0, -90.0])   # 다 벌리면 괜찮지만 닫으면 손가락이 벽에 닿는 자리
    arm = SA.SimArm(speed=500)
    pp = PP.PickPlace(arm, None, None, PP.load_products())
    with pytest.raises(RuntimeError, match="대기 자세"):
        pp.use_box_guard()


def test_bad_tcp_is_refused(monkeypatch):
    arm = SA.SimArm(speed=500)
    monkeypatch.setattr(SA.SimArm, "current_posx", lambda self: SA.matrix_to_pose(SA.fk(self.q, tcp=0.0)))   # TCP 가 플랜지로 설정됨
    pp = PP.PickPlace(arm, None, None, PP.load_products())
    with pytest.raises(RuntimeError, match="TCP"):
        pp.use_box_guard()
    assert arm.guard is None


def test_place_failure_keeps_holding(monkeypatch):
    arm, pp = make()
    assert pp.prepare_basket("milk_pack") is not None
    arm.gripper.open_to(71)
    arm.target_item = {"pid": "milk_pack", "grip_width": 55}
    arm.gripper.grip()
    pp.held_front, pp.held_height, pp.held_oriented = False, 100.0, True
    monkeypatch.setattr(pp, "_box_choose", lambda *a, **k: None)   # 놓을 자세가 없어짐 (상자가 움직임 등)
    with pytest.raises(PlaceFailed):
        pp.place_in_basket("milk_pack")
    assert arm.held is not None and pp.placed == []                # 떨어뜨리지 않음


def test_remove_from_box_does_not_touch_walls():
    arm, pp = make()
    it = pp.item("milk_pack")
    put_top(arm, pp, "milk_pack")
    arm.home()
    log = record(arm)
    arm.always_grip = True
    try:
        pp.remove_from_bag("milk_pack", 1)
    except MotionError:
        pass                                                       # (내려놓는 곳 예시 좌표가 안 닿을 수 있음)
    assert worst(log, arm) >= config.BOX_GUARD_MARGIN - 0.5


def test_turned_off_is_old_behaviour(monkeypatch):
    monkeypatch.setattr(config, "BOX_WALL_HEIGHT", 0.0)
    arm, pp = make()
    assert arm.guard is None
    assert put_top(arm, pp, "milk_pack") and arm.gripper.width == 110


# ------------------------------------------------------------ 실제 팔 클래스 (두산 API 는 가짜)
class FakeDR:
    """movej · movel 을 그대로 따라가는 가짜 두산 (부른 것을 적음)"""

    def __init__(self):
        self.q, self.calls = list(config.JREADY), []

    def get_current_posj(self):
        return list(self.q)

    def get_current_posx(self):
        return (SA.matrix_to_pose(SA.fk(self.q)), 0)

    def movej(self, q, vel, acc):
        self.calls.append(("j", list(q)))
        self.q = list(q)
        return 0

    def movel(self, p, vel, acc):
        self.calls.append(("l", list(p)))
        q = SA.ik(SA.pose_to_matrix(p), self.q)
        assert q is not None
        self.q = list(q)
        return 0

    def mwait(self):
        pass

    def ikin(self, p, sol):
        if sol:
            return None
        s = SA.SimArm(speed=500, start=self.q)
        q = s.ik_nearest(p)
        return None if q is None else list(q)


class FakeGripper:
    width = 110.0

    def __init__(self):
        self.calls = []

    def release(self):
        self.width = 110.0
        self.calls.append("open")

    def open_to(self, w):
        self.width = w
        self.calls.append(round(w))

    def grip(self, force=None):
        return True


def real(taught=True):
    config.UNTAUGHT_POSITIONS = [] if taught else ["봉투 바닥 중심"]
    from robot.robot_arm import DoosanArm
    arm = DoosanArm.__new__(DoosanArm)
    arm.dr, arm.gripper = FakeDR(), FakeGripper()
    pp = PP.PickPlace(arm, None, None, PP.load_products())
    pp.scan_basket = lambda: W.virtual_map(pp.placed)
    pp.use_box_guard()
    return arm, pp


def test_real_arm_class_places_and_never_crosses_walls():
    arm, pp = real()
    assert arm.guard is not None and abs(arm.guard.L - config.GRIPPER_LENGTH) < 1
    assert pp.prepare_basket("cola") is not None
    arm.gripper.open_to(82)
    pp.held_front = True
    arm.dr.calls.clear()
    q = [list(arm.dr.q)]
    pp.place_in_basket("cola")
    assert [c[0] for c in arm.dr.calls][-3:] == ["l", "l", "l"]     # 벽 위 → 수직으로 내려감 → 수직으로 올라옴
    down, up = arm.dr.calls[-2][1], arm.dr.calls[-1][1]
    assert down[:2] == pytest.approx(up[:2]) and up[2] > BW.rim_z() + 30 and down[2] < 80
    assert arm.gripper.calls[-1] == 76                              # 66 + 10mm 만 벌림
    assert arm.guard.held is None


def test_real_arm_with_untaught_box_is_refused():
    with pytest.raises(RuntimeError, match="티칭하지 않아"):
        real(taught=False)


def test_real_arm_class_refuses_without_sending_commands():
    arm, pp = real()
    q = SA.SimArm(speed=500).ik_nearest([330.0, 6.0, 120.0, 0.0, 180.0, -90.0])
    arm.dr.q = list(q)
    arm.dr.calls.clear()
    with pytest.raises(MotionError):
        arm.movel([500.0, 6.0, 120.0, 0.0, 180.0, -90.0])
    assert arm.dr.calls == []                                       # 로봇에 아무 명령도 안 감
