"""장바구니 여러 개 (1번 · 2번 가져가는 구역 + 작업대) — 구역별 인증 · 반출 경보."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from state_manager import MultiGuard, Observation, Params, State  # noqa: E402

W = 1280
TABLE = (0, 100, 620, 560)
ROI = (0, 0, 1280, 720)
SLOTS = {"1": (400, 120, 600, 300), "2": (400, 310, 600, 540)}
B1 = (450, 160, 550, 260)          # 1번 구역 장바구니
B2 = (450, 370, 550, 470)          # 2번 구역 장바구니
PACK = (100, 200, 250, 350)        # 작업대 (구역 밖, 탁자 위)
OUT1 = (700, 160, 800, 260)        # 1번에서 탁자 밖으로
OUT2 = (700, 370, 800, 470)
PERSON = (650, 100, 900, 700)      # 탁자 옆 사람 (장바구니와 안 겹침)
FPS, DT = 10, 0.1


class Sim:
    def __init__(self, **params):
        self.g = MultiGuard(TABLE, ROI, W, SLOTS, Params(**params))
        self.t, self.events = 0.0, []

    def run(self, seconds, boxes=(B1, B2), persons=(PERSON,), robot=False):
        for _ in range(int(round(seconds * FPS))):
            self.t += DT
            obs = Observation(self.t, True, list(persons), None, False, [], robot, None, True, True)
            self.events += self.g.update(obs, list(boxes))
        return self

    def kinds(self):
        return [e.kind for e in self.events]

    def msgs(self):
        return [e.message for e in self.events]


def armed():
    s = Sim().run(1.5)
    assert len(s.g.tracks) == 2 and all(tr.sm.armed for tr in s.g.tracks)
    assert sorted(tr.slot for tr in s.g.tracks) == ["1", "2"]
    return s


def test_unauthorized_removal_names_slot():
    s = armed()
    s.run(1.0, boxes=(OUT1, B2))
    assert s.g.state == State.ALARM and "1번 구역" in s.g.alarm_info["reason"]


def test_kiosk_slot_auth_only_that_slot():
    """2번 구역 주문 수령 → 2번 장바구니는 들고 나가도 됨, 1번 장바구니를 들고 나가면 경보."""
    s = armed()
    s.events += s.g.authorize(s.t, "A-017", "키오스크", slot=2)
    assert s.g.state == State.AUTHORIZED and any("2번 구역 장바구니" in m for m in s.msgs())
    s.run(1.0, boxes=(B1, OUT2))
    assert "alarm" not in s.kinds()
    s.run(1.0, boxes=(OUT1,))
    assert s.g.state == State.ALARM and "1번 구역" in s.g.alarm_info["reason"]


def test_auth_before_basket_seen_applies_when_it_arrives():
    s = Sim()
    s.events += s.g.authorize(0.0, "A-018", "키오스크", slot="2")
    s.run(1.5, boxes=(B2,))
    tr = s.g.tracks[0]
    assert tr.slot == "2" and tr.sm.is_authorized
    s.run(1.0, boxes=(OUT2,))
    assert "alarm" not in s.kinds()


def test_move_within_table_is_same_basket():
    """작업대에서 1번 구역으로 옮김 (탁자 안) → 같은 장바구니, 경보 없음."""
    s = Sim().run(1.5, boxes=(PACK,))
    assert s.g.tracks[0].slot is None and s.g.tracks[0].name == "작업대"
    steps = [(PACK[0] + dx, PACK[1] - dx // 8, PACK[2] + dx, PACK[3] - dx // 8) for dx in range(0, 360, 40)]
    for b in steps:
        s.run(0.1, boxes=(b,))
    s.run(1.0, boxes=(B1,))
    assert len(s.g.tracks) == 1 and s.g.tracks[0].slot == "1" and "alarm" not in s.kinds()


def test_shared_events_not_duplicated():
    s = armed()
    s.run(2.0, robot=True)
    assert s.msgs().count("로봇 작업 시작 — 반출 판단 보류") == 1


def test_reset_and_restore():
    s = armed()
    s.run(1.0, boxes=(OUT1, B2))
    s.events += s.g.reset(s.t)
    assert s.g.state != State.ALARM and s.g.alarm_info is None
    s.events += s.g.restore_alarm(s.t, "1번 구역 장바구니 — 장바구니가 보관 구역 밖으로 이동", "12:00:00")
    s.run(3.0)
    assert s.g.state == State.ALARM
    s.events += s.g.reset(s.t)
    assert s.g.state == State.STANDBY


def test_returned_event_prefixed_and_alarm_kept():
    s = armed()
    s.run(1.0, boxes=(OUT1, B2))
    s.run(2.0)
    assert s.g.state == State.ALARM
    assert any(e.kind == "returned" and e.message.startswith("1번 구역") for e in s.events)
