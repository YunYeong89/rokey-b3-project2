"""손 감지로 멈춤 → 물러남 → 이어서 하기 (robot_server.SimBackend + 가상 팔, ROS · 카메라 없이)
  cd pickplace_sam2 && python3 -m pytest tests/test_pause_resume.py -q        (1~2분)

- 가짜 문(FakeGate)이 N 번째 안전 확인에서 켜짐 → 동작 단계마다 (시작 · 가운데) 한 번씩 끊어 봄
- 끊지 않은 결과와 같아야 함: 넣은 상품 · 봉투 자리 · 그리퍼를 연 횟수 (봉투 밖에서 놓지 않음) · 끝에 빈손
- SafetyGate (logic/safety.py) 와 실제 팔 코드(DoosanArm.movel, 가짜 DSR)의 정지도 따로 봄
"""
import contextlib
import io
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config                                                      # noqa: E402
from logic.safety import SafetyGate                                # noqa: E402
from robot import robot_arm                                        # noqa: E402
from robot.robot_arm import DoosanArm, HumanIntrusion, MotionError  # noqa: E402


@pytest.fixture(autouse=True)
def sim_config(monkeypatch):
    # robot_server --sim (가상 매대 시연) 과 같은 설정, LLM 안 씀
    monkeypatch.setattr(config, "PICK_PRIORITY", "weight")
    monkeypatch.setattr(config, "BOX_WALL_HEIGHT", 0.0)
    monkeypatch.setattr(config, "BASKET_SIZE", (200.0, 200.0))
    from robot.sim_arm import SimArm
    monkeypatch.setattr(SimArm, "_sleep", lambda self, dt: None)


class FakeGate:
    """n 번째 확인에서 켜짐 (trip_at) / 또는 이 단계에 있으면 늘 켜짐 (trip_in). wait_clear 는 바로 끝남"""

    def __init__(self, arm, trip_at=(), trip_in=(), on_wait=None, repeat=False):
        self.arm, self.trip_at, self.trip_in, self.on_wait = arm, set(trip_at), set(trip_in), on_wait
        self.repeat = repeat        # trip_in: 그 단계에 올 때마다 (False → 한 번만)
        self.n, self.on, self.trips, self.waits, self._bypass = 0, False, 0, 0, 0
        self.reason, self.allow_blocked = "", True
        self.seen = []              # 확인할 때마다 (단계, 쥐고 있음)
        self.at_trip = []           # 켜질 때의 (단계, 팔 관절)

    def tripped(self):
        if self._bypass:
            return False
        self.n += 1
        ph = self.arm.phase
        self.seen.append((ph["name"], ph["holding"]))
        if not self.on and (self.n in self.trip_at or ph["name"] in self.trip_in):
            self.on, self.reason = True, "hand"
            self.trips += 1
            self.at_trip.append((ph["name"], list(self.arm.q)))
            if not self.repeat:
                self.trip_in = set()
        return self.on

    @contextlib.contextmanager
    def bypassed(self):
        self._bypass += 1
        try:
            yield
        finally:
            self._bypass -= 1

    def wait_clear(self, on_change=None):
        self.waits += 1
        if self.on_wait:
            self.on_wait()
        return True

    def reset(self):
        self.on, self.reason = False, ""


def make_backend():
    import robot_server as RS
    return RS.SimBackend(1000.0, lambda q, f: None)


def run(order, **gate_kw):
    b = make_backend()
    gate = FakeGate(b.arm, **gate_kw)
    b.arm.safety = gate
    events = []
    b.on_pause = lambda st, **kw: events.append((st, kw.get("reason")))
    with contextlib.redirect_stdout(io.StringIO()):
        done, skipped = b.pack(order, lambda *a, **k: None)
    return b, gate, done, skipped, events


def outcome(b, done, skipped):
    return {"done": done, "skipped": skipped, "released": len(b.arm.released), "held": b.arm.held,
            "placed": [(p.pid, round(p.x, 1), round(p.y, 1), round(p.base, 1)) for p in b.pp.placed]}


def trip_points(seen):
    """단계가 바뀌는 첫 확인 + 그 단계의 가운데 (1부터 셈)"""
    starts = [i for i in range(len(seen)) if i == 0 or seen[i] != seen[i - 1]] + [len(seen)]
    pts = []
    for a, b_ in zip(starts, starts[1:]):
        pts += [a + 1, (a + b_) // 2 + 1]
    return sorted(set(pts))


@pytest.mark.parametrize("order", [{"cup_ramen": 1},      # 정면 집기 → 관절 보간으로 봉투에
                                   {"snack_bag": 1}])     # 위에서 집기 → 직선으로 봉투에
def test_trip_at_every_phase_resumes_same_result(order):
    b, gate, done, skipped, _ = run(order)
    base = outcome(b, done, skipped)
    assert base["done"] == order and base["released"] == 1 and base["held"] is None
    phases = {name for name, _ in gate.seen}
    assert {"enter", "lift", "pull_out", "descend", "released"} <= phases
    for n in trip_points(gate.seen):
        b2, g2, done2, skipped2, events = run(order, trip_at=[n])
        assert g2.trips == 1 and g2.waits == 1, n
        assert events[0] == ("paused", "hand") and events[-1][0] == "resuming", n
        assert outcome(b2, done2, skipped2) == base, f"{n} 번째 확인 ({g2.at_trip[0][0]} 단계) 에서 끊었을 때"


def test_lift_phase_does_not_move_while_waiting():
    """쥐고 들어 올리는 중에 멈추면 제자리 (뒤로 빼면 선반 위 상품을 끔) → 기다린 뒤 마저 들고 뺌"""
    order = {"cup_ramen": 1}
    pos = {}
    b = make_backend()

    def snap():
        pos["wait"] = list(b.arm.q)
    gate = FakeGate(b.arm, trip_in=("lift",), on_wait=snap)
    b.arm.safety = gate
    with contextlib.redirect_stdout(io.StringIO()):
        done, _ = b.pack(order, lambda *a, **k: None)
    assert done == order and gate.trips == 1
    name, q_trip = gate.at_trip[0]
    assert name == "lift"
    assert max(abs(a - c) for a, c in zip(q_trip, pos["wait"])) < 1e-6


def test_trip_again_while_finishing_pull_out():
    """쥐고 들다 멈춤 → 재개해서 마저 빼는 중에 또 멈춤 → 그 자리부터 다시, 결과는 같음"""
    b, gate, done, skipped, _ = run({"cup_ramen": 1})
    base = outcome(b, done, skipped)
    b2 = make_backend()
    g2 = FakeGate(b2.arm, trip_in=("lift",))
    first = {}

    def again():                                        # 첫 대기 뒤: 마저 빼는 길(pull_out)에서 한 번 더
        if not first:
            first["done"] = True
            g2.trip_in = {"pull_out"}
    g2.on_wait = again
    b2.arm.safety = g2
    with contextlib.redirect_stdout(io.StringIO()):
        done2, skipped2 = b2.pack({"cup_ramen": 1}, lambda *a, **k: None)
    assert g2.trips == 2 and [n for n, _ in g2.at_trip] == ["lift", "pull_out"]
    assert outcome(b2, done2, skipped2) == base


def test_enter_phase_backs_out_along_approach():
    """선반 안으로 들어가다 멈추면 들어온 길로 (approach 반대) back 자세까지 물러남 — 그리퍼 방향은 그대로"""
    import numpy as np
    from robot.robot_arm import tool_z
    b = make_backend()
    seen = {}

    def snap():
        seen["wait"] = b.arm.current_posx()
    gate = FakeGate(b.arm, trip_in=("enter",), on_wait=snap)
    b.arm.safety = gate
    real_retreat = b.arm.retreat

    def retreat(phase=None):
        seen["stop"] = b.arm.current_posx()
        seen["phase"] = phase
        return real_retreat(phase)
    b.arm.retreat = retreat
    with contextlib.redirect_stdout(io.StringIO()):
        done, _ = b.pack({"cup_ramen": 1}, lambda *a, **k: None)
    assert done == {"cup_ramen": 1}
    stop, wait = np.array(seen["stop"]), np.array(seen["wait"])
    assert np.allclose(wait[:3], seen["phase"]["escape"][:3], atol=1.0)        # back 자세에 도착
    move = wait[:3] - stop[:3]
    if np.linalg.norm(move) > 1.0:                                               # 카메라 광축(도구 z)의 반대쪽으로
        assert float(move @ tool_z(seen["stop"])) < -0.9 * np.linalg.norm(move)
    assert np.allclose(tool_z(seen["stop"]), tool_z(seen["wait"]), atol=0.02)   # 방향 그대로 (카메라가 계속 그쪽을 봄)


def test_repeated_pauses_skip_item_and_put_back():
    b = make_backend()
    before = b.shelf.counts()["cup_ramen"]
    gate = FakeGate(b.arm, trip_in=("enter",), repeat=True)
    b.arm.safety = gate
    with contextlib.redirect_stdout(io.StringIO()):
        done, skipped = b.pack({"cup_ramen": 1}, lambda *a, **k: None)
    assert done == {} and skipped == [("cup_ramen", "손 감지로 반복 중단")]
    assert gate.trips == config.MAX_PAUSES_PER_ITEM + 1
    assert b.shelf.counts()["cup_ramen"] == before and b.arm.held is None and not b.pp.placed


def test_item_taken_while_paused_is_skipped():
    """쥐고 빼다 멈춘 사이 사람이 상품을 빼 감 → 그 상품은 건너뛰고 다음 상품은 계속"""
    b = make_backend()
    gate = FakeGate(b.arm, trip_in=("pull_out",))

    def take_it():
        b.arm.held = None
    gate.on_wait = take_it
    b.arm.safety = gate
    with contextlib.redirect_stdout(io.StringIO()):
        done, skipped = b.pack({"cup_ramen": 1, "snack_bag": 1}, lambda *a, **k: None)
    assert done == {"snack_bag": 1}
    assert skipped == [("cup_ramen", "손 감지로 멈춘 사이 상품이 그리퍼에서 빠짐")]
    assert [p.pid for p in b.pp.placed] == ["snack_bag"]


# ==================================================================== SafetyGate
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


def msg(present=False, reason="", clear=0.0, hand_clear=None):
    return {"present": present, "reason": reason, "clear_sec": clear,
            "hand_clear_sec": clear if hand_clear is None else hand_clear}


def test_gate_latches_and_calls_stopper_once():
    clk, stops = Clock(), []
    g = SafetyGate(stopper=lambda: stops.append(clk.t), clock=clk, sleep=clk.sleep, log=lambda m: None)
    g.feed(msg(clear=10))
    assert not g.tripped()
    g.feed(msg(True, "hand"))
    g.feed(msg(True, "hand"))
    assert g.tripped() and g.reason == "hand" and stops == [0.0]
    g.feed(msg(False, "", clear=10))                    # 손이 나가도 래치 — reset 전엔 그대로
    assert g.tripped()
    g.reset()
    assert not g.tripped()


def test_gate_stale_trips_and_waits_for_fresh_clear():
    clk = Clock()
    g = SafetyGate(clock=clk, sleep=clk.sleep, log=lambda m: None)
    clk.t = config.HAND_STALE_SEC + 0.01                 # 노드를 아직 안 띄움
    assert g.tripped() and g.reason == "guard_stale" and g.waiting_for() == "guard_stale"
    assert not g.wait_clear(timeout=1.0)
    g.feed(msg(clear=config.HAND_CLEAR_SEC + 1))
    assert g.wait_clear(timeout=1.0)


def test_gate_lens_blocked_only_when_allowed():
    clk = Clock()
    g = SafetyGate(clock=clk, sleep=clk.sleep, log=lambda m: None)
    g.allow_blocked = False                             # 상품이 렌즈 앞인 단계
    g.feed(msg(True, "lens_blocked", clear=0.0, hand_clear=10.0))
    assert not g.tripped()
    assert g.is_clear()                                 # 재개도 손만 보고
    g.allow_blocked = True
    assert not g.is_clear()
    g.feed(msg(True, "lens_blocked"))
    assert g.tripped() and g.reason == "lens_blocked"


def test_gate_wait_clear_needs_full_clear_time():
    clk = Clock()
    g = SafetyGate(clock=clk, sleep=clk.sleep, log=lambda m: None)
    whys = []
    g.feed(msg(True, "hand"))
    assert g.tripped()

    def tick(dt):                                       # 기다리는 동안 노드가 계속 보냄 (손이 0.5초 뒤 나감)
        clk.t += dt
        g.feed(msg(False, "", clear=max(clk.t - 0.5, 0.0)) if clk.t > 0.5 else msg(True, "hand"))
    g.sleep = tick
    assert g.wait_clear(on_change=whys.append, poll=0.05)
    assert clk.t >= 0.5 + config.HAND_CLEAR_SEC - 0.06
    assert whys[0] == "hand" and "clear_time" in whys


def test_gate_bypass():
    clk = Clock()
    g = SafetyGate(clock=clk, sleep=clk.sleep, log=lambda m: None)
    g.feed(msg(True, "hand"))
    with g.bypassed():
        assert not g.tripped()
    assert g.tripped()


# ==================================================================== 실제 팔 코드 (가짜 DSR)
class FakeDR:
    """movel 을 보내면 move_stop 처럼 중간에 멈춘 자리에 서는 가짜 DSR (stop_mid=True)"""

    def __init__(self, gate, stop_mid):
        self.gate, self.stop_mid = gate, stop_mid
        self.pos = [400.0, 0.0, 300.0, 0.0, 180.0, 0.0]
        self.sent = []

    def movel(self, pose, vel=None, acc=None):
        self.sent.append(list(pose))
        if self.stop_mid:
            self.gate.trip("hand")                          # 움직이는 중 손 감지 → move_stop
            self.pos = [(a + b) / 2 for a, b in zip(self.pos, pose)]
        else:
            self.pos = list(pose)
        return 0

    def mwait(self):
        pass

    def get_current_posx(self):
        return (list(self.pos), 0)


def fake_arm(stop_mid):
    arm = object.__new__(DoosanArm)
    clk = Clock()
    gate = SafetyGate(clock=clk, sleep=clk.sleep, log=lambda m: None)
    gate.feed(msg(clear=10))
    arm.dr = FakeDR(gate, stop_mid)
    arm.safety = gate
    return arm, gate


def test_real_movel_stopped_raises_human_intrusion_not_motion_error():
    arm, gate = fake_arm(stop_mid=True)
    arm.set_phase("descend", escape=[400.0, 0.0, 300.0, 0.0, 180.0, 0.0], holding=True)
    with pytest.raises(HumanIntrusion) as e:
        arm.movel([400.0, 0.0, 200.0, 0.0, 180.0, 0.0])
    assert not isinstance(e.value, MotionError)
    assert e.value.phase["name"] == "descend" and e.value.phase["holding"]
    assert len(arm.dr.sent) == 1                         # '못 미침 → 한 번 더' 를 보내지 않음


def test_real_movel_not_sent_while_tripped():
    arm, gate = fake_arm(stop_mid=False)
    gate.trip("hand")
    with pytest.raises(HumanIntrusion):
        arm.movel([400.0, 0.0, 200.0, 0.0, 180.0, 0.0])
    assert arm.dr.sent == []


def test_real_retreat_moves_to_escape_with_gate_bypassed():
    arm, gate = fake_arm(stop_mid=False)
    gate.trip("hand")
    esc = [400.0, 0.0, 350.0, 0.0, 180.0, 0.0]
    arm.set_phase("descend", escape=esc, holding=True)
    assert arm.retreat()
    assert arm.dr.sent == [esc] and gate.tripped()       # 물러난 뒤에도 래치는 그대로
    arm.set_phase("lift", escape="stay", holding=True)
    assert not arm.retreat() and len(arm.dr.sent) == 1


def test_close_phases_ignore_lens_blocked():
    arm, gate = fake_arm(stop_mid=False)
    for name in robot_arm.CLOSE_PHASES:
        arm.set_phase(name)
        assert not gate.allow_blocked
    arm.set_phase("transit")
    assert gate.allow_blocked
