"""잡기 키워드 ROS2 서비스 호출 (pickup/keywords_service.py · RobotLink) — rclpy · 실제 팀원 코드 없이 가짜 클라이언트로

실행: cd pickup_web && python3 -m pytest tests/test_keywords_service.py -q
"""
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

os.environ.setdefault("PICKUP_RUNTIME_DIR", tempfile.mkdtemp(prefix="pickup_kwsrv_test_"))   # pickup import 전에
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup import keywords_service as KS  # noqa: E402
from pickup.config import RUNTIME  # noqa: E402
from pickup.robot import MockRobot, RobotLink, connect_robot  # noqa: E402
from pickup.service import PickupService  # noqa: E402


class FakeSrv:
    class Request:
        def __init__(self):
            self.keywords, self.order_id = [], 0


class FakeFuture:
    def __init__(self):
        self.cbs, self.res, self.exc = [], None, None

    def add_done_callback(self, cb):
        self.cbs.append(cb)

    def result(self):
        if self.exc:
            raise self.exc
        return self.res

    def finish(self, success=True, message="ok"):
        self.res = types.SimpleNamespace(success=success, message=message)
        for cb in self.cbs:
            cb(self)


class FakeClient:
    """ready: 매번 service_is_ready 에 돌려줄 값 목록 (마지막 값을 계속). reply: None(답 없음) / (success, message)"""

    def __init__(self, ready=(True,), reply=(True, "2개 받음")):
        self.ready, self.reply, self.requests, self.checks = list(ready), reply, [], 0

    def service_is_ready(self):
        self.checks += 1
        return self.ready.pop(0) if len(self.ready) > 1 else self.ready[0]

    def call_async(self, req):
        self.requests.append(req)
        fut = FakeFuture()
        if self.reply is not None:
            threading.Timer(0.02, fut.finish, args=self.reply).start()
        return fut


class FakeNode:
    def __init__(self, client):
        self.client, self.created = client, []

    def create_client(self, typ, name):
        self.created.append((typ, name))
        return self.client


def caller(client, **kw):
    got, ev = [], threading.Event()

    def report(oid, res):
        got.append((oid, res))
        ev.set()
    c = KS.KeywordsCaller(FakeNode(client), report, srv_type=FakeSrv, log=lambda *a: None,
                          timeout=kw.get("timeout", 1.0), retry_sec=kw.get("retry_sec", 0.05))
    return c, got, ev


class KeywordsCallerTest(unittest.TestCase):
    def test_service_ready_sends_keywords_in_order(self):
        cl = FakeClient()
        c, got, ev = caller(cl)
        self.assertTrue(c.send(7, ["coke", "coke", "cupnoodle"]))
        self.assertTrue(ev.wait(2))
        self.assertEqual(cl.requests[0].keywords, ["coke", "coke", "cupnoodle"])
        self.assertEqual(cl.requests[0].order_id, 7)
        self.assertEqual((got[0][0], got[0][1]["status"], got[0][1]["message"]), (7, "ok", "2개 받음"))

    def test_no_service_retries_once_then_reports(self):
        cl = FakeClient(ready=(False,))
        c, got, ev = caller(cl)
        t0 = time.monotonic()
        c.send(8, ["coke"])                                       # 바로 돌아옴 (웹이 멈추지 않음)
        self.assertLess(time.monotonic() - t0, 0.05)
        self.assertTrue(ev.wait(2))
        self.assertEqual(got[0][1]["status"], "no_service")
        self.assertEqual(cl.checks, 2)                              # 처음 + 다시 1번
        self.assertEqual(cl.requests, [])

    def test_service_appears_on_retry(self):
        cl = FakeClient(ready=(False, True))
        c, got, ev = caller(cl)
        c.send(9, ["sprite"])
        self.assertTrue(ev.wait(2))
        self.assertEqual(got[0][1]["status"], "ok")

    def test_timeout_is_recorded_only(self):
        cl = FakeClient(reply=None)                                 # 답이 오지 않음
        c, got, ev = caller(cl, timeout=0.1)
        c.send(10, ["coke"])
        self.assertTrue(ev.wait(2))
        self.assertEqual(got[0][1]["status"], "timeout")
        time.sleep(0.2)
        self.assertEqual(len(got), 1)                               # 한 번만 기록

    def test_server_says_failure(self):
        c, got, ev = caller(FakeClient(reply=(False, "못 잡음")))
        c.send(11, ["coke"])
        self.assertTrue(ev.wait(2))
        self.assertEqual((got[0][1]["status"], got[0][1]["message"]), ("failed", "못 잡음"))

    def test_empty_keywords_not_sent(self):
        cl = FakeClient()
        c, got, ev = caller(cl)
        self.assertFalse(c.send(12, []))
        self.assertEqual(cl.requests, [])

    def test_missing_interface_package_disables(self):
        logs = []
        old = KS.SRV_TYPE
        KS.SRV_TYPE = "no_such_pkg/srv/Nope"
        try:
            c = KS.KeywordsCaller(FakeNode(FakeClient()), lambda *a: None, log=logs.append)
        finally:
            KS.SRV_TYPE = old
        self.assertFalse(c.enabled)
        self.assertFalse(c.send(1, ["coke"]))
        self.assertTrue(any("불러오지 못해" in l for l in logs))


class WebFlowTest(unittest.TestCase):
    def setUp(self):
        os.environ["PICKUP_PLAN_PRIORITY"] = "weight"
        for f in Path(RUNTIME).glob("*"):
            f.unlink()
        self.svc = PickupService(expire_min=30)

    def link(self, client):
        """rclpy 없이 RobotLink (발행 기록 + 가짜 서비스 클라이언트)"""
        link, events = RobotLink.__new__(RobotLink), []
        link.svc = self.svc
        link.String = lambda data: types.SimpleNamespace(data=data)
        link.pub_order = types.SimpleNamespace(publish=lambda m: events.append(("order", json.loads(m.data))))
        link.keywords = KS.KeywordsCaller(FakeNode(client), self.svc.handle_keywords_result, srv_type=FakeSrv,
                                          log=lambda *a: None, timeout=1.0, retry_sec=0.05)
        orig = link.keywords.send
        link.keywords.send = lambda oid, kws: (events.append(("service", oid, list(kws))), orig(oid, kws))[1]
        self.svc.robot = link
        return events

    def wait_record(self, oid, timeout=2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self.svc.store.lock:
                kc = self.svc.orders.get(oid).get("keywords_call")
            if kc:
                return kc
            time.sleep(0.02)
        return None

    def test_order_publishes_then_calls_service_and_records(self):
        cl = FakeClient()
        events = self.link(cl)
        o = self.svc.place_order({"cup_ramen": 1, "cola": 2})
        self.assertEqual([e[0] for e in events], ["order", "service"])          # /order 먼저, 그다음 서비스
        self.assertEqual(events[1][2], ["coke", "coke", "cupnoodle"])
        kc = self.wait_record(o["order_id"])
        self.assertEqual(kc["status"], "ok")
        self.assertEqual(cl.requests[0].keywords, ["coke", "coke", "cupnoodle"])

    def test_no_service_order_still_goes_and_staff_alert(self):
        self.link(FakeClient(ready=(False,)))
        o = self.svc.place_order({"cola": 1})
        with self.svc.store.lock:
            self.assertEqual(self.svc.orders.get(o["order_id"])["status"], "in_progress")   # 주문은 그대로
        kc = self.wait_record(o["order_id"])
        self.assertEqual(kc["status"], "no_service")
        with self.svc.store.lock:
            self.assertTrue(any("잡기 서비스 연결 안 됨" in a["text"] for a in self.svc.store.alerts))

    def test_mock_robot_never_calls_service(self):
        robot = connect_robot(self.svc, mock=True)
        self.assertIsInstance(robot, MockRobot)
        self.assertFalse(hasattr(robot, "keywords"))
        self.svc.robot = robot
        self.svc.place_order({"cola": 1})                                       # 예외 없이 (서비스 호출 없음)


if __name__ == "__main__":
    unittest.main()


class CompletionModeTest(unittest.TestCase):
    """완료 모드 (PICKUP_COMPLETE_BY_SERVICE=1): 로봇 서버 없이 잡기 서비스 응답으로 웹이 주문을 끝냄"""

    def setUp(self):
        os.environ["PICKUP_PLAN_PRIORITY"] = "weight"
        for f in Path(RUNTIME).glob("*"):
            f.unlink()
        self.svc = PickupService(expire_min=30)
        self.svc.complete_by_service = True

    def link(self, client, srv_type=FakeSrv):
        link = RobotLink.__new__(RobotLink)
        link.svc = self.svc
        link.String = lambda data: types.SimpleNamespace(data=data)
        link.pub_order = types.SimpleNamespace(publish=lambda m: None)
        link.send_choice = lambda data: None
        link.keywords = KS.KeywordsCaller(FakeNode(client), self.svc.handle_keywords_result, srv_type=srv_type,
                                          log=lambda *a: None, timeout=0.3, retry_sec=0.05)
        self.svc.robot = link
        return link

    def wait_status(self, oid, want, timeout=2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self.svc.store.lock:
                o = self.svc.orders.get(oid)
                if o["status"] == want:
                    return o
            time.sleep(0.02)
        with self.svc.store.lock:
            return self.svc.orders.get(oid)

    def stock(self, pid):
        with self.svc.store.lock:
            return self.svc.store.get(pid)["stock"]

    def test_ok_completes_order(self):
        self.link(FakeClient(reply=(True, "3개 잡음")))
        before = self.stock("cola")
        o = self.svc.place_order({"cola": 2, "pineapple": 1, "water": 1})   # 파인애플 = 키워드 없음, 생수 = 직원 상품
        done = self.wait_status(o["order_id"], "ready_for_pickup")
        self.assertEqual(done["status"], "ready_for_pickup")
        self.assertEqual(done["picked"], {"cola": 2})
        self.assertEqual(done["staff_items"], {"water": 1, "pineapple": 1})
        self.assertEqual(self.stock("cola"), before - 2)
        self.assertTrue(done["pickup_code"])

    def test_picking_state_while_waiting(self):
        cl = FakeClient(reply=None)                                          # 답이 늦음
        self.link(cl)
        o = self.svc.place_order({"cola": 1})
        with self.svc.store.lock:
            st = dict(self.svc.store.status)
        self.assertEqual(st["state"], "picking")
        self.assertIn("잡기 코드가 상품을 잡고 있어요", st["message"])
        self.assertEqual(self.wait_status(o["order_id"], "error")["status"], "error")   # 0.3초 응답 없음 → 오류

    def test_no_service_errors_and_next_order_allowed(self):
        self.link(FakeClient(ready=(False,)))
        o = self.svc.place_order({"cola": 1})
        err = self.wait_status(o["order_id"], "error")
        self.assertEqual(err["status"], "error")
        self.assertIn("잡기 서비스 연결 안 됨", err["message"])
        with self.svc.store.lock:
            self.assertTrue(any("잡기 서비스 연결 안 됨" in a["text"] for a in self.svc.store.alerts))
        self.link(FakeClient())
        o2 = self.svc.place_order({"cola": 1})                              # 다음 주문은 받음
        self.assertEqual(self.wait_status(o2["order_id"], "ready_for_pickup")["status"], "ready_for_pickup")

    def test_failed_reply_errors(self):
        self.link(FakeClient(reply=(False, "콜라를 못 찾음")))
        o = self.svc.place_order({"cola": 1})
        err = self.wait_status(o["order_id"], "error")
        self.assertIn("콜라를 못 찾음", err["message"])

    def test_no_keywords_completes_as_staff(self):
        self.link(FakeClient())
        o = self.svc.place_order({"pineapple": 1})                           # 키워드 표에 없음 → 보낼 것 없음
        done = self.wait_status(o["order_id"], "ready_for_pickup")
        self.assertEqual((done["picked"], done["staff_items"]), ({}, {"pineapple": 1}))

    def test_missing_service_type_errors(self):
        link = self.link(FakeClient())
        link.keywords.client = None                                          # rokey_interfaces 를 못 불러온 것처럼
        o = self.svc.place_order({"cola": 1})
        self.assertIn("잡기 서비스를 쓸 수 없어요", self.wait_status(o["order_id"], "error")["message"])

    def test_mock_robot_ignores_completion_mode(self):
        self.svc.robot = MockRobot(self.svc)
        self.assertFalse(self.svc._service_mode())
