"""손 감지 일시정지 (/emergency/status) 테스트 (pickup/emergency_watch.py, service.handle_emergency, 손님 · 직원 API, RobotLink 구독)

실행: cd pickup_web && python3 -m pytest tests/test_emergency.py -v
(운영 데이터와 분리된 임시 폴더, 로봇 · ROS 없음, OpenAI 호출 없음)

지키는 것: 멈춤 → 손님 화면 안내 / 풀림 → 1초 뒤 사라짐 / 토픽 끊김 → 3초 뒤 해제 / picking 이 아닌 주문 · 다른 주문에는 안 붙음 /
done · error 면 해제 / fault → 직원 배너 표시 · 해제 / PICKUP_EMERGENCY_TOPIC=off 면 아무 영향 없음
"""
import shutil
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import isolate_env  # noqa: E402,F401  (맨 먼저 — 임시 RUNTIME)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup import config  # noqa: E402
from pickup import robot as robot_mod  # noqa: E402
from pickup.api import pickup as pickup_api  # noqa: E402
from pickup.api import staff as staff_api  # noqa: E402
from pickup.config import BAG_PHOTO_DIR, RUNTIME  # noqa: E402
from pickup.emergency_watch import EmergencyWatch, fault_text  # noqa: E402
from pickup.service import PickupService  # noqa: E402

HAND = "Hand within stop distance"


class Clock:
    def __init__(self):
        self.t = 1000.0
    def __call__(self):
        return self.t
    def tick(self, s):
        self.t += s


def msg(oid=3, pause_id=None, cause="", state="running"):
    return {"protocol": 1, "state": state, "order_id": oid, "pause_id": pause_id, "pause_cause": cause,
            "would_pause": bool(pause_id), "block_motion": bool(pause_id), "reason": cause or "Clear"}


PICKING = {"order_id": 3, "state": "picking", "done": 1, "total": 3}


class WatchTest(unittest.TestCase):
    """판단 규칙만 (시계를 직접 움직임)"""

    def setUp(self):
        self.clock = Clock()
        self.w = EmergencyWatch(clock=self.clock, hold=1.0, stale=3.0)

    def test_no_message_no_pause(self):
        self.assertIsNone(self.w.pause_for(PICKING))

    def test_hand_pause_shows_then_clears_after_hold(self):
        self.w.update(msg(pause_id="p1", cause=HAND))
        p = self.w.pause_for(PICKING)
        self.assertEqual(p["kind"], "hand")
        self.assertEqual((p["title"], p["text"]), ("매대에 손이 감지되어 잠시 멈췄어요", "손이 빠지면 이어서 담아요"))
        self.clock.tick(0.2)
        self.w.update(msg())                       # 풀림
        self.clock.tick(0.5)
        self.assertEqual(self.w.pause_for(PICKING)["kind"], "hand")   # 1초 동안 유지 (깜빡임 방지)
        self.clock.tick(0.6)                       # 마지막 멈춤 메시지에서 1.3초
        self.w.update(msg())
        self.assertIsNone(self.w.pause_for(PICKING))

    def test_short_gap_does_not_flicker(self):
        self.w.update(msg(pause_id="p1", cause=HAND))
        self.clock.tick(0.05)
        self.w.update(msg())                       # 한 번만 풀렸다가
        self.assertIsNotNone(self.w.pause_for(PICKING))
        self.clock.tick(0.05)
        self.w.update(msg(pause_id="p2", cause=HAND))   # 바로 다시 멈춤
        self.assertEqual(self.w.pause_for(PICKING)["kind"], "hand")

    def test_other_cause_is_safety(self):
        self.w.update(msg(pause_id="p1", cause="Perception unavailable: Hand depth is unreliable"))
        self.assertEqual(self.w.pause_for(PICKING)["kind"], "safety")
        self.w.update(msg(pause_id="p1", cause="Supervisor heartbeat unavailable"))
        self.assertEqual(self.w.pause_for(PICKING)["kind"], "safety")

    def test_fault_kind_and_text(self):
        self.w.update(msg(pause_id="p1", cause=HAND, state="fault"))
        p = self.w.pause_for(PICKING)
        self.assertEqual((p["kind"], p["title"], p["text"]), ("fault", "로봇이 멈췄어요", "직원이 확인하고 있어요"))

    def test_would_pause_alone_is_not_pause(self):
        """pause_id 없이 would_pause · block_motion 만 true (센서 준비 안 됨 · 로그 전용) → 안내 없음"""
        m = msg()
        m.update(would_pause=True, block_motion=True)
        self.w.update(m)
        self.assertIsNone(self.w.pause_for(PICKING))

    def test_stale_topic_clears(self):
        self.w.update(msg(pause_id="p1", cause=HAND))
        self.clock.tick(2.9)
        self.assertIsNotNone(self.w.pause_for(PICKING))
        self.clock.tick(0.2)                       # 3초 넘게 안 옴 (노드가 죽음)
        self.assertIsNone(self.w.pause_for(PICKING))

    def test_only_picking_order(self):
        self.w.update(msg(pause_id="p1", cause=HAND))
        for st in ("checking", "need_choice", "done", "error", "idle"):
            self.assertIsNone(self.w.pause_for(dict(PICKING, state=st)), st)
        self.assertIsNone(self.w.pause_for(dict(PICKING, order_id=4)))     # 다른 주문 (restock 번호가 겹쳐도)
        self.assertIsNone(self.w.pause_for(None))

    def test_message_for_other_order_ignored(self):
        self.w.update(msg(oid=9, pause_id="p1", cause=HAND))
        self.assertIsNone(self.w.pause_for(PICKING))

    def test_order_end_clears_hold(self):
        self.w.update(msg(pause_id="p1", cause=HAND))
        self.w.update(msg())
        self.w.order_ended(3)
        self.assertIsNone(self.w.pause_for(PICKING))

    def test_fault_banner_lifecycle(self):
        self.assertIsNone(self.w.fault_banner(PICKING))
        self.assertEqual(self.w.update(msg(pause_id="p1", state="fault")), {"order_id": 3})
        self.assertIsNone(self.w.update(msg(pause_id="p1", state="fault")))     # 같은 fault 는 한 번만 '시작'
        self.assertEqual(self.w.fault_banner(PICKING), {"order_id": 3, "text": "⚠️ 로봇 정지 · 주문 #3 · 확인 필요"})
        self.clock.tick(10)                        # 토픽이 끊겨도 배너는 남음
        self.assertIsNotNone(self.w.fault_banner(PICKING))
        self.w.update(msg())                       # fault 풀림
        self.assertIsNone(self.w.fault_banner(PICKING))

    def test_fault_banner_dismissed_by_order_end(self):
        self.w.update(msg(pause_id="p1", state="fault"))
        self.w.order_ended(3)
        self.assertIsNone(self.w.fault_banner(PICKING))
        self.w.update(msg(pause_id="p1", state="fault"))   # 같은 fault 가 계속 와도 다시 안 뜸
        self.assertIsNone(self.w.fault_banner(PICKING))
        self.w.update(msg())
        self.assertIsNotNone(self.w.update(msg(oid=4, pause_id="p2", state="fault")))   # 새 fault 는 다시
        self.assertEqual(self.w.fault_banner()["order_id"], 4)

    def test_fault_without_order_uses_web_order(self):
        self.w.update(msg(oid=None, pause_id="p1", state="fault"))
        self.assertEqual(self.w.fault_banner(PICKING)["order_id"], 3)
        self.assertEqual(self.w.fault_banner({"state": "idle"})["text"], fault_text(None))


class FakeRobot:
    mode = "mock"
    def send_order(self, *a, **k): pass
    def send_choice(self, *a, **k): pass
    def request_scan(self): pass
    def send_pickup(self, *a, **k): pass


def clean_runtime():
    isolate_env.check_runtime()
    shutil.rmtree(BAG_PHOTO_DIR, ignore_errors=True)
    for p in Path(RUNTIME).glob("*"):
        if p.is_file():
            p.unlink()


def tearDownModule():
    clean_runtime()


class ServiceApiTest(unittest.TestCase):
    """service.handle_emergency → 손님 /api/pickup/order · 직원 /api/robot_alert · 알림 목록"""

    def setUp(self):
        clean_runtime()
        self.svc = PickupService(expire_min=30)
        self.svc.robot = FakeRobot()
        self.clock = Clock()
        self.svc.emergency = EmergencyWatch(clock=self.clock, hold=1.0, stale=3.0)
        self.routes = {r.path: r.endpoint for r in pickup_api.build(self.svc).routes}
        self.staff = {r.path: r.endpoint for r in staff_api.build(self.svc).routes}
        self.o = self.svc.place_order({"tuna_can": 1})
        self.oid = self.o["order_id"]
        self.svc.handle_status({"order_id": self.oid, "state": "picking", "current": "tuna_can", "done": 0, "total": 1,
                                "message": "상품을 집고 있어요"})

    def view(self):
        return self.routes["/api/pickup/order/{order_id}"](order_id=self.oid, secret=self.o["client_secret"])

    def banner(self):
        return self.staff["/api/robot_alert"]()["fault"]

    def test_customer_sees_pause_and_progress_untouched(self):
        self.svc.handle_emergency(msg(oid=self.oid, pause_id="p1", cause=HAND))
        robot = self.view()["robot"]
        self.assertEqual(robot["hand_pause"]["kind"], "hand")
        self.assertEqual((robot["state"], robot["done"], robot["total"]), ("picking", 0, 1))   # 진행은 그대로
        self.assertNotIn("hand_pause", self.svc.store.status)        # 전역 로봇 상태(직원 · 키오스크)는 그대로
        self.assertNotIn("hand_pause", self.staff["/api/inventory"]()["robot"])
        self.clock.tick(1.5)
        self.svc.handle_emergency(msg(oid=self.oid))
        self.assertNotIn("hand_pause", self.view()["robot"])

    def test_done_and_error_clear(self):
        for final in ("done", "error"):
            with self.subTest(final=final):
                self.setUp()
                self.svc.handle_emergency(msg(oid=self.oid, pause_id="p1", cause=HAND))
                self.svc.handle_status({"order_id": self.oid, "state": final, "done": 0, "total": 1, "picked": {},
                                        "message": "x"})
                self.assertNotIn("robot", self.view())
                self.assertIsNone(self.svc.emergency.pause_for(dict(self.svc.store.status, state="picking")))  # 1초 유지도 끝

    def test_fault_banner_show_and_clear(self):
        self.assertIsNone(self.banner())
        self.svc.handle_emergency(msg(oid=self.oid, pause_id="p1", cause=HAND, state="fault"))
        b = self.banner()
        self.assertEqual(b["text"], f"⚠️ 로봇 정지 · 주문 #{self.oid} · 확인 필요")
        self.assertEqual(self.view()["robot"]["hand_pause"]["kind"], "fault")
        alerts = [a for a in self.svc.store.alerts if a["text"] == b["text"]]
        self.assertEqual((len(alerts), alerts[0]["level"]), (1, "error"))     # 기존 직원 알림 목록에도 한 줄
        for _ in range(5):
            self.svc.handle_emergency(msg(oid=self.oid, pause_id="p1", state="fault"))
        self.assertEqual(len([a for a in self.svc.store.alerts if a["text"] == b["text"]]), 1)   # 반복 메시지에 한 번만
        self.svc.handle_emergency(msg(oid=self.oid))     # fault 풀림
        self.assertIsNone(self.banner())

    def test_fault_banner_cleared_by_order_error(self):
        self.svc.handle_emergency(msg(oid=self.oid, pause_id="p1", state="fault"))
        self.assertIsNotNone(self.banner())
        self.svc.handle_status({"order_id": self.oid, "state": "error", "message": "로봇 정지"})
        self.assertIsNone(self.banner())

    def test_fault_banner_cleared_by_order_done(self):
        self.svc.handle_emergency(msg(oid=self.oid, pause_id="p1", state="fault"))
        self.svc.handle_status({"order_id": self.oid, "state": "done", "done": 1, "total": 1, "picked": {"tuna_can": 1}})
        self.assertIsNone(self.banner())

    def test_topic_off_no_effect(self):
        with mock.patch.object(config, "EMERGENCY_TOPIC", "off"):
            self.svc.handle_emergency(msg(oid=self.oid, pause_id="p1", cause=HAND))
            self.svc.handle_emergency(msg(oid=self.oid, pause_id="p1", state="fault"))
        self.assertNotIn("hand_pause", self.view()["robot"])
        self.assertIsNone(self.banner())
        self.assertFalse(any("로봇 정지" in a["text"] for a in self.svc.store.alerts))


class RobotLinkTest(unittest.TestCase):
    """RobotLink 구독 (rclpy 없이: 가짜 node)"""

    def link(self):
        calls = []
        link = robot_mod.RobotLink.__new__(robot_mod.RobotLink)
        link.node = SimpleNamespace(create_subscription=lambda *a: calls.append(a) or "sub")
        link.String = object
        link.svc = SimpleNamespace(handle_emergency=lambda d: calls.append(("handled", d)))
        return link, calls

    def test_subscribes_default_topic(self):
        link, calls = self.link()
        with mock.patch.object(config, "EMERGENCY_TOPIC", "/emergency/status"):
            self.assertEqual(link._subscribe_emergency(), "sub")
        self.assertEqual(calls[0][1], "/emergency/status")
        link._on_emergency(SimpleNamespace(data='{"protocol": 1, "pause_id": "p"}'))
        link._on_emergency(SimpleNamespace(data="not json"))    # 깨진 메시지는 버림
        self.assertEqual(calls[1], ("handled", {"protocol": 1, "pause_id": "p"}))
        self.assertEqual(len(calls), 2)

    def test_off_does_not_subscribe(self):
        link, calls = self.link()
        with mock.patch.object(config, "EMERGENCY_TOPIC", "off"):
            self.assertIsNone(link._subscribe_emergency())
        self.assertEqual(calls, [])


class MockRobotTest(unittest.TestCase):
    """PICKUP_MOCK_HAND_PAUSE: mock 이 보내는 메시지 모양 (짧게)"""

    def test_mock_pause_messages(self):
        got = []
        bot = robot_mod.MockRobot.__new__(robot_mod.MockRobot)
        bot.svc = SimpleNamespace(handle_emergency=got.append)
        with mock.patch.object(robot_mod.time, "sleep"):
            self.assertTrue(bot._mock_pause(5, "hand", seconds=1, hz=5))
            self.assertFalse(bot._mock_pause(5, "fault", seconds=2, hz=5))
        hand = got[:10]
        self.assertTrue(all(m["order_id"] == 5 for m in got))
        self.assertTrue(all(m["pause_id"] and m["pause_cause"].startswith("Hand") for m in hand[:5]))
        self.assertTrue(all(m["pause_id"] is None for m in hand[5:]))
        self.assertIn("fault", [m["state"] for m in got[10:]])
        w = EmergencyWatch()
        for m in hand[:5]:
            w.update(m)
        self.assertEqual(w.pause_for({"order_id": 5, "state": "picking"})["kind"], "hand")


if __name__ == "__main__":
    unittest.main()
