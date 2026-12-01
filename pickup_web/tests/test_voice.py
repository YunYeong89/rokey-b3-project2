"""음성 주문 (웹 경유) 테스트 — 운영 데이터와 분리된 임시 폴더, 로봇 명령은 기록만

실행: cd pickup_web && python3 -m pytest tests -q
"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("PICKUP_RUNTIME_DIR", tempfile.mkdtemp(prefix="pickup_voice_test_"))   # pickup import 전에
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup.config import RUNTIME  # noqa: E402
from pickup.service import BusyError, PickupService  # noqa: E402


class FakeRobot:
    """보낸 것만 기록. bag_reply 를 정하면 send_bag 에 바로 그 답을 돌려줌 (로봇 서버 흉내)"""
    mode = "mock"

    def __init__(self):
        self.sent, self.svc, self.bag_reply = [], None, None

    def send_order(self, oid, items, source="web", stock=None, plan=None): self.sent.append(("order", oid, items, source)); self.stock = stock; self.plan = plan
    def send_choice(self, data): self.sent.append(("choice", data))
    def request_scan(self): pass
    def send_pickup(self, oid, code): self.sent.append(("pickup", oid, code))

    def send_bag(self, data):
        self.sent.append(("bag", data))
        if self.bag_reply is not None:
            self.svc.handle_bag_status(dict(self.bag_reply, req_id=data["req_id"], cmd=data["cmd"]))


class VoiceTest(unittest.TestCase):
    def setUp(self):
        for f in Path(RUNTIME).glob("*"):
            f.unlink()
        self.svc = PickupService(expire_min=30)
        self.robot = FakeRobot()
        self.robot.svc = self.svc
        self.svc.robot = self.robot

    def stock(self, pid):
        with self.svc.store.lock:
            p = self.svc.store.get(pid)
            return p["stock"], p["warehouse"]

    def test_voice_order_is_a_web_order(self):
        o = self.svc.place_order({"cola": 2, "tuna_can": 1, "cider": 0}, source="voice")
        self.assertEqual(o["source"], "voice")
        self.assertEqual(self.robot.sent[0], ("order", o["order_id"], {"cola": 2, "tuna_can": 1}, "voice"))
        self.assertEqual(self.svc.orders.get(o["order_id"])["items"], {"cola": 2, "tuna_can": 1})
        self.assertEqual(self.robot.stock, {"cola": self.stock("cola")[0], "tuna_can": self.stock("tuna_can")[0]})   # 장부 진열 재고도 보냄
        with self.assertRaises(BusyError):                                     # 로봇이 바쁘면 다음 주문은 거절
            self.svc.place_order({"cider": 1}, source="voice")

    def test_bad_orders(self):
        with self.assertRaises(ValueError):
            self.svc.place_order({}, source="voice")
        with self.assertRaises(ValueError):
            self.svc.place_order({"없는상품": 1}, source="voice")

    def test_new_robot_products(self):
        with self.svc.store.lock:
            for pid in ("cola", "cup_ramen", "cider", "pepero"):
                self.assertTrue(self.svc.store.get(pid)["robot"], pid)

    def test_voice_shortage_chooses_partial_automatically(self):
        o = self.svc.place_order({"cola": 3}, source="voice")
        self.svc.handle_status({"order_id": o["order_id"], "state": "need_choice", "shortage": {"id": "cola", "want": 3, "have": 1}})
        self.assertIn(("choice", {"order_id": o["order_id"], "choice": "partial", "substitute": None}), self.robot.sent)

    def test_web_shortage_waits_for_customer(self):
        o = self.svc.place_order({"cola": 3})
        self.svc.handle_status({"order_id": o["order_id"], "state": "need_choice", "shortage": {"id": "cola", "want": 3, "have": 1}})
        self.assertFalse([s for s in self.robot.sent if s[0] == "choice"])

    def test_done_status_kept_for_voice_client(self):
        o = self.svc.place_order({"cola": 2, "tuna_can": 1}, source="voice")
        before = self.stock("cola")[0]
        done = {"order_id": o["order_id"], "state": "done", "done": 2, "total": 3, "picked": {"cola": 2},
                "staff_items": {}, "skipped": [["tuna_can", "봉투 자리 없음"]], "in_bag": {"cola": 2},
                "plan": [{"product_id": "cola", "reason": "무거운 캔"}]}
        self.svc.handle_status(done)
        st = self.svc.last_status[o["order_id"]]
        self.assertEqual((st["skipped"], st["in_bag"]), ([["tuna_can", "봉투 자리 없음"]], {"cola": 2}))
        self.assertEqual(self.svc.orders.get(o["order_id"])["status"], "ready_for_pickup")
        self.assertEqual(self.stock("cola")[0], before - 2)                   # 담은 만큼 재고 차감 (웹 주문과 같음)

    def test_bag_remove_restocks_warehouse(self):
        self.robot.bag_reply = {"ok": True, "removed": 1, "note": "", "in_bag": {}}
        shelf, wh = self.stock("tuna_can")
        reply = self.svc.bag_command("remove", "tuna_can", 1, timeout=1)
        self.assertTrue(reply["ok"] and reply["removed"] == 1)
        self.assertEqual(self.stock("tuna_can"), (shelf, wh + 1))
        self.assertTrue(any("음성 빼기" in a["text"] for a in self.svc.store.alerts))
        self.assertEqual(self.robot.sent[-1][1]["cmd"], "remove")

    def test_bag_command_timeout(self):
        t = time.time()
        reply = self.svc.bag_command("new_bag", timeout=0.2)
        self.assertFalse(reply["ok"])
        self.assertLess(time.time() - t, 2)
        self.assertEqual(self.svc.bag_pending, {})


if __name__ == "__main__":
    unittest.main()
