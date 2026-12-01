"""웹 주문 때 담는 순서 계획 (pickup/planner.py → 로봇 쪽 order_keywords) — 실제 OpenAI 없이 (가짜 LLM)

실행: cd pickup_web && python3 -m pytest tests -q
"""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

os.environ.setdefault("PICKUP_RUNTIME_DIR", tempfile.mkdtemp(prefix="pickup_plan_test_"))   # pickup import 전에
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup import planner  # noqa: E402
from pickup.config import RUNTIME  # noqa: E402
from pickup.robot import RobotLink  # noqa: E402
from pickup.service import PickupService  # noqa: E402


class FakeClient:
    """client.chat.completions.create(...) 만 흉내 — 답(문자열) 또는 예외. 받은 인자를 기록"""

    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if isinstance(self.reply, Exception):
            raise self.reply
        msg = types.SimpleNamespace(content=self.reply, refusal=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


def answer(*pids):
    return json.dumps({"steps": [{"product_id": p, "reason": f"{p} 이유"} for p in pids], "notes": ""})


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.env = os.environ.get("PICKUP_PLAN_PRIORITY")
        os.environ["PICKUP_PLAN_PRIORITY"] = "llm"
        pl = planner._order_keywords().PP._packing_planner()                  # 실제 OpenAI 클라이언트를 만들면 실패
        self.pl, self.orig = pl, (pl.make_client, pl.load_api_key)
        pl.make_client = lambda *a, **k: self.fail("실제 OpenAI 클라이언트를 만들려고 함")
        pl.load_api_key = lambda *a, **k: "test-key"

    def tearDown(self):
        self.pl.make_client, self.pl.load_api_key = self.orig
        if self.env is None:
            os.environ.pop("PICKUP_PLAN_PRIORITY", None)
        else:
            os.environ["PICKUP_PLAN_PRIORITY"] = self.env

    def plan(self, items, reply):
        client = FakeClient(reply)
        return planner.make_plan(items, client=client, log_file=None), client

    def test_weight_counts_skipped_and_staff_items(self):
        os.environ["PICKUP_PLAN_PRIORITY"] = "weight"
        p = planner.make_plan({"cola": 2, "cup_ramen": 1, "pineapple": 1, "water": 3})   # water = 직원 준비 상품
        self.assertEqual(p["keywords"], ["coke", "coke", "cupnoodle"])
        self.assertEqual(p["sequence_ids"], ["cola", "cola", "cup_ramen"])
        self.assertEqual(p["names_ko"], ["콜라", "콜라", "컵라면"])
        self.assertEqual(p["pack_ids"], ["cola", "cola", "cup_ramen", "pineapple"])
        self.assertEqual([(s["id"], s["count"]) for s in p["skipped"]], [("pineapple", 1)])
        self.assertEqual((p["source"], p["origin"]), ("weight", "web"))
        self.assertNotIn("water", p["pack_ids"])
        self.assertEqual(planner.describe_ko(p), "담는 순서: 콜라 → 콜라 → 컵라면 → 파인애플")

    def test_no_robot_items_no_plan(self):
        self.assertIsNone(planner.make_plan({"water": 1}))

    def test_llm_success_and_timeout_value(self):
        p, c = self.plan({"cola": 2, "cider": 1}, answer("cider", "cola", "cola"))
        self.assertEqual((p["source"], p["keywords"]), ("llm", ["sprite", "coke", "coke"]))
        self.assertEqual([r["id"] for r in p["reasons"]], ["cider", "cola", "cola"])
        self.assertEqual(c.calls[0]["timeout"], 10.0)                             # 웹은 10초
        self.assertEqual(len(c.calls), 1)

    def test_llm_timeout_falls_back_to_weight(self):
        p, _ = self.plan({"cola": 2, "cider": 1}, TimeoutError("10초 넘음"))
        self.assertEqual((p["source"], p["sequence_ids"]), ("weight", ["cola", "cola", "cider"]))
        self.assertIn("TimeoutError", p["llm_error"])

    def test_llm_failure_and_wrong_count_fall_back(self):
        p, _ = self.plan({"cola": 2, "cider": 1}, RuntimeError("서버 오류"))
        self.assertEqual(p["source"], "weight")
        p, _ = self.plan({"cola": 2, "cider": 1}, answer("cola", "cider"))         # 콜라 1개 빠짐
        self.assertEqual((p["source"], p["sequence_ids"]), ("weight", ["cola", "cola", "cider"]))
        self.assertIn("개수", p["llm_error"])

    def test_no_key_falls_back_immediately(self):
        self.pl.load_api_key = lambda *a, **k: None
        p = planner.make_plan({"cola": 1, "cider": 1})
        self.assertEqual(p["source"], "weight")
        self.assertIn("키 없음", p["llm_error"])


class FakeRobot:
    mode = "mock"

    def __init__(self):
        self.sent = []

    def send_order(self, oid, items, source="web", stock=None, plan=None):
        self.sent.append({"oid": oid, "items": items, "plan": plan})

    def send_choice(self, data): pass
    def request_scan(self): pass
    def send_pickup(self, oid, code): pass
    def send_bag(self, data): pass


class OrderPlanTest(unittest.TestCase):
    def setUp(self):
        os.environ["PICKUP_PLAN_PRIORITY"] = "weight"
        for f in Path(RUNTIME).glob("*"):
            f.unlink()
        self.svc = PickupService(expire_min=30)
        self.robot = FakeRobot()
        self.svc.robot = self.robot

    def test_plan_saved_with_order_and_sent(self):
        o = self.svc.place_order({"cup_ramen": 1, "cola": 2})
        sent = self.robot.sent[-1]
        self.assertEqual(sent["plan"]["pack_ids"], ["cola", "cola", "cup_ramen"])
        with self.svc.store.lock:
            saved = self.svc.orders.get(o["order_id"])
        self.assertEqual(saved["plan"], sent["plan"])
        reloaded = json.loads(Path(self.svc.orders.path).read_text(encoding="utf-8"))["orders"][str(o["order_id"])]
        self.assertEqual(reloaded["plan"]["keywords"], ["coke", "coke", "cupnoodle"])

    def test_order_returns_before_plan_and_sends_later(self):
        """주문 응답은 바로 (손님 화면이 '재고 확인 중' 을 바로 띄움), 담는 순서 계획 · /order 는 뒤에서"""
        import time
        from pickup import service as S
        orig = S.make_plan

        def slow_plan(items):
            time.sleep(0.5)                                                   # LLM 이 오래 걸리는 것처럼
            return orig(items)
        S.make_plan = slow_plan
        self.svc.plan_async = True
        try:
            t0 = time.monotonic()
            o = self.svc.place_order({"cola": 1, "cup_ramen": 1})
            self.assertLess(time.monotonic() - t0, 0.3)
            with self.svc.store.lock:
                st = dict(self.svc.store.status)
                self.assertIsNone(self.svc.orders.get(o["order_id"])["plan"])
            self.assertEqual((st["state"], st["message"]), ("checking", "담는 순서를 정하고 있어요"))
            self.assertEqual(self.robot.sent, [])
            with self.assertRaises(S.BusyError):                               # 계획 중에는 다른 주문을 받지 않음
                self.svc.place_order({"cola": 1})
            for _ in range(50):
                if self.robot.sent:
                    break
                time.sleep(0.05)
            self.assertEqual(self.robot.sent[-1]["plan"]["keywords"], ["coke", "cupnoodle"])
            with self.svc.store.lock:
                self.assertEqual(self.svc.orders.get(o["order_id"])["plan"]["keywords"], ["coke", "cupnoodle"])
                self.assertEqual(self.svc.store.status["message"], "주문을 로봇에게 보냈어요")
        finally:
            S.make_plan = orig
            self.svc.plan_async = False

    def test_plan_off_sends_without_plan(self):
        os.environ["PICKUP_PLAN_PRIORITY"] = "off"
        self.svc.place_order({"cola": 1})
        self.assertIsNone(self.robot.sent[-1]["plan"])

    def test_ros_order_message_keeps_fields_and_adds_plan(self):
        link = RobotLink.__new__(RobotLink)                                      # rclpy 없이 메시지만
        sent = []
        link.String = lambda data: types.SimpleNamespace(data=data)
        link.pub_order = types.SimpleNamespace(publish=lambda m: sent.append(json.loads(m.data)))
        plan = planner.make_plan({"cola": 1})
        link.send_order(5, {"cola": 1}, "web", {"cola": 3}, plan=plan)
        link.send_order(6, {"cola": 1}, "web", {"cola": 3})
        self.assertEqual(set(sent[0]), {"order_id", "items", "source", "stock", "plan"})
        self.assertEqual(sent[0]["plan"]["keywords"], ["coke"])
        self.assertEqual(set(sent[1]), {"order_id", "items", "source", "stock"})   # plan 이 없으면 예전 그대로


if __name__ == "__main__":
    unittest.main()
