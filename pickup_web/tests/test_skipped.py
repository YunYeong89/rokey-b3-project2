"""로봇이 건너뛴 상품(skipped) 테스트 (pickup/skip_reasons.py, service.handle_status, MockRobot PICKUP_MOCK_SKIP)

실행: cd pickup_web && python3 -m pytest tests/test_skipped.py -v
(운영 데이터와 분리된 임시 폴더, 로봇 · ROS 없음, OpenAI 호출 없음)

지키는 것: done 의 skipped 를 상품별 개수 + 손님용 이유로 주문에 저장 / 같은 done 이 두 번 와도 재고 · 매출 · 기록은 한 번 /
건너뛴 상품은 직원이 대신 전달 — 직원 준비 상품처럼 done 때 재고에서 빼고 판매 · 구매 이력으로 /
robot_logs 에 kind='skip' / 손님 화면에는 로봇 원문(skip_raw)을 보내지 않음
"""
import shutil
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import isolate_env  # noqa: E402,F401  (맨 먼저 — 임시 RUNTIME, 무게 순서 계획(OpenAI 안 부름), 샘플 사진 끔)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup import robot as robot_mod  # noqa: E402
from pickup.api import pickup as pickup_api  # noqa: E402
from pickup.api import staff as staff_api  # noqa: E402
from pickup.api.schemas import VerifyReq  # noqa: E402
from pickup.config import BAG_PHOTO_DIR, QR_PREFIX, RUNTIME  # noqa: E402
from pickup.orders import Orders  # noqa: E402
from pickup.robot import parse_mock_skip  # noqa: E402
from pickup.service import PickupService  # noqa: E402
from pickup.skip_reasons import UNKNOWN, classify, group, to_ko  # noqa: E402

NO_ROOM = "No room in the bag for spam_can"
NOT_SEEN = "Requested object was not segmented at this observation pose (5 frames)"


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


class ReasonTest(unittest.TestCase):
    """로봇 이유 문장 (origin/package vision_project 에서 실제로 나오는 것) → 분류 · 손님 문구"""

    CASES = [
        ("not a robot product", "not_robot"),
        ("ghost_item is not in products.json", "not_robot"),
        ("No room in the bag for spam_can", "bag_full"),
        ("No bag spot for cola after moving an object; check the bag", "bag_full"),
        ("No reserved bag spot for cola", "bag_full"),
        ("No feasible place path for cola at (12, 30): ik; contacts=[]", "bag_path"),
        ("No wall-clear release pose for the actual grasp of cola", "bag_path"),
        ("No collision-free path to move bag object #2: []", "bag_path"),
        ("no collision-free view above the basket", "bag_path"),
        ("Basket search failed: no box", "bag_path"),
        ("Basket localization unavailable: worker /place/locate is not running", "bag_path"),
        ("basket turned 40 deg from the table axes; not pushing it", "bag_path"),
        ("No free handoff slot: A left: busy", "bag_path"),
        ("No controller IK for a vertical view above (1, 2) mm", "bag_path"),
        ("Requested object was not segmented at this observation pose (5 frames)", "not_found"),
        ("No feasible grasp pose: {'evaluated': 3}", "no_grasp"),
        ("No feasible pre-grasp observation pose: {}", "no_grasp"),
        ("Too few measured points for geometric reconstruction", "no_grasp"),
        ("No observed target thickness: side views are needed for geometric completion", "no_grasp"),
        ("Measured geometry does not support a closed volume", "no_grasp"),
        ("Normal grasp needs at least 10 valid masked depth pixels", "no_grasp"),
        ("Orbit target has no usable measured depth", "no_grasp"),
        ("Continuous observation target has no measured depth", "no_grasp"),
        ("Pick final did not reach its target: 12.0 mm / 3.0 deg", "motion"),
        ("RG2 safety status: 3", "motion"),
        ("RG2 did not finish its command", "motion"),
        ("Robot moved during the still RGB-D capture", "motion"),
        ("Robot moved after grasp planning; request a fresh plan", "motion"),
        ("Place failed after reaching the bag: timeout", "motion"),
    ]

    def test_every_robot_reason(self):
        for reason, key in self.CASES:
            self.assertEqual(classify(reason), key, reason)
            self.assertNotEqual(to_ko(reason), UNKNOWN, reason)

    def test_texts(self):
        self.assertEqual(to_ko(NO_ROOM), "봉투가 꽉 찼어요")
        self.assertEqual(to_ko(NOT_SEEN), "매대에서 상품을 찾지 못했어요")
        self.assertEqual(to_ko("not a robot product"), "로봇이 다루지 않는 상품이에요")

    def test_unknown(self):
        for r in ("something new", "", None, "Pickup flew away"):
            self.assertEqual(classify(r), "unknown")
            self.assertEqual(to_ko(r), "로봇이 담지 못했어요")

    def test_group(self):
        skipped, reasons, raw = group([["spam_can", NO_ROOM], ["cola", NOT_SEEN], ["spam_can", NOT_SEEN],
                                       "tuna_can", None, [], ["", "x"]])
        self.assertEqual(skipped, {"spam_can": 2, "cola": 1, "tuna_can": 1})
        self.assertEqual(reasons, {"spam_can": "봉투가 꽉 찼어요", "cola": "매대에서 상품을 찾지 못했어요",
                                   "tuna_can": "로봇이 담지 못했어요"})   # 이유가 여럿이면 첫 번째
        self.assertEqual(len(raw), 4)
        self.assertEqual(group(None), ({}, {}, []))

    def test_parse_mock_skip(self):
        self.assertEqual(parse_mock_skip("spam_can"), ({"spam_can"}, 0.0))
        self.assertEqual(parse_mock_skip(" spam_can , cola "), ({"spam_can", "cola"}, 0.0))
        self.assertEqual(parse_mock_skip("random:0.3"), (set(), 0.3))
        self.assertEqual(parse_mock_skip("random:7"), (set(), 1.0))
        self.assertEqual(parse_mock_skip(""), (set(), 0.0))


class SkippedFlowTest(unittest.TestCase):
    def setUp(self):
        clean_runtime()
        self.svc = PickupService(expire_min=30)
        self.svc.robot = FakeRobot()
        self.routes = {r.path: r.endpoint for r in pickup_api.build(self.svc).routes}
        self.staff = {r.path: r.endpoint for r in staff_api.build(self.svc).routes}

    # ---------------------------------------------------------------- 도우미
    def new_order(self, items, customer_id=None):
        with self.svc.store.lock:
            return self.svc.orders.new(items, customer_id=customer_id)

    def stock(self, pid):
        return self.svc.store.get(pid)["stock"]

    def done(self, o, picked, skipped=(), staff=None, state="done"):
        self.svc.handle_status({"order_id": o["order_id"], "state": state, "done": sum(picked.values()),
                                "total": sum(o["items"].values()), "picked": picked, "staff_items": staff or {},
                                "skipped": [list(r) for r in skipped], "slot": 1,
                                "message": "일부만 담았어요 — " + ", ".join(f"{p}({w})" for p, w in skipped)})
        return self.svc.orders.get(o["order_id"])

    def db(self, sql, *args):
        return self.svc.analytics.db.query(sql, args)

    def items_row(self, o, pid):
        uid = o["uid"]
        rows = self.db("SELECT * FROM order_items WHERE order_uid=? AND product_id=?", uid, pid)
        return rows[0] if rows else None

    def skip_logs(self, o):
        return self.db("SELECT product_id, error_type, message FROM robot_logs WHERE kind='skip' AND order_id=?",
                       o["order_id"])

    def my_view(self, o):
        return self.routes["/api/pickup/order/{order_id}"](order_id=o["order_id"], secret=o["client_secret"])

    def claim(self, o):
        req = SimpleNamespace(client=SimpleNamespace(host="test"))
        return self.routes["/api/pickup/verify"](VerifyReq(token=QR_PREFIX + o["pickup_token"]), req)

    # ---------------------------------------------------------------- 없음 / 일부 / 전부
    def test_no_skipped(self):
        before = self.stock("cola")
        o = self.done(self.new_order({"cola": 2}), {"cola": 2})
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertEqual((o["skipped"], o["skip_reasons"], o["skip_raw"]), ({}, {}, []))
        self.assertEqual(self.stock("cola"), before - 2)
        self.assertEqual(self.skip_logs(o), [])
        self.assertEqual(self.svc.store.status["message"], "일부만 담았어요 — ")   # 건너뛴 게 없으면 손대지 않음

    def test_partial(self):
        b_cola, b_spam = self.stock("cola"), self.stock("spam_can")
        o = self.done(self.new_order({"cola": 1, "spam_can": 2}), {"cola": 1},
                      [("spam_can", NO_ROOM), ("spam_can", NOT_SEEN)])
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertEqual(o["skipped"], {"spam_can": 2})
        self.assertEqual(o["skip_reasons"], {"spam_can": "봉투가 꽉 찼어요"})
        # 재고: 직원이 대신 전달 → 직원 준비 상품처럼 done 때 뺌
        self.assertEqual((self.stock("cola"), self.stock("spam_can")), (b_cola - 1, b_spam - 2))
        # 매출: 직원이 대신 전달한 판매
        row = self.items_row(o, "spam_can")
        self.assertEqual((row["sold_qty"], row["handled_by"]), (2, "staff_skip"))
        self.assertEqual(self.items_row(o, "cola")["handled_by"], "robot")
        # 분석: 건너뛴 상품 한 줄씩, 원문 그대로
        logs = self.skip_logs(o)
        self.assertEqual([(r["product_id"], r["error_type"]) for r in logs],
                         [("spam_can", "bag_full"), ("spam_can", "not_found")])
        self.assertEqual(logs[0]["message"], NO_ROOM)
        # 손님에게 보이는 상태 메시지는 한국어, 로봇 원문은 robot_message 로
        self.assertEqual(self.svc.store.status["message"], "일부 상품은 직원이 전달해요")
        self.assertIn("No room", self.svc.store.status["robot_message"])
        # 직원 알림
        self.assertTrue(any("로봇이 담지 못함" in a["text"] for a in self.svc.store.alerts))

    def test_all_skipped(self):
        o = self.done(self.new_order({"spam_can": 1, "cola": 1}), {},
                      [("spam_can", NO_ROOM), ("cola", "brand-new failure")])
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertEqual(o["picked"], {})
        self.assertEqual(o["skipped"], {"spam_can": 1, "cola": 1})
        self.assertEqual(o["skip_reasons"]["cola"], "로봇이 담지 못했어요")
        self.assertEqual(self.items_row(o, "cola")["sold_qty"], 1)
        self.assertEqual({r["error_type"] for r in self.skip_logs(o)}, {"bag_full", "unknown"})

    def test_same_done_twice(self):
        b_spam = self.stock("spam_can")
        o = self.new_order({"cola": 1, "spam_can": 1})
        first = self.done(o, {"cola": 1}, [("spam_can", NO_ROOM)])
        code = first["pickup_code"]
        again = self.done(o, {"cola": 1}, [("spam_can", NO_ROOM), ("cola", NOT_SEEN)])   # 내용이 달라도 첫 것만
        self.assertEqual(again["pickup_code"], code)
        self.assertEqual(again["skipped"], {"spam_can": 1})
        self.assertEqual(self.stock("spam_can"), b_spam - 1)
        self.assertEqual(self.items_row(o, "spam_can")["sold_qty"], 1)
        self.assertEqual(len(self.skip_logs(o)), 1)
        self.assertEqual(sum("로봇이 담지 못함" in a["text"] for a in self.svc.store.alerts), 1)

    def test_purchase_history_includes_skipped(self):
        o = self.done(self.new_order({"cola": 1, "spam_can": 1}, customer_id="user1"), {"cola": 1},
                      [("spam_can", NO_ROOM)])
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertEqual(self.svc.hist("stats", "user1")["counts"], {"cola": 1, "spam_can": 1})

    def test_error_keeps_skipped_in_analytics(self):
        o = self.done(self.new_order({"cola": 1, "spam_can": 1}), {}, [("spam_can", NO_ROOM)], state="error")
        self.assertEqual(o["status"], "error")
        self.assertEqual([r["product_id"] for r in self.skip_logs(o)], ["spam_can"])

    # ---------------------------------------------------------------- 화면용 API
    def test_customer_view_hides_raw(self):
        o = self.done(self.new_order({"cola": 1, "spam_can": 1}), {"cola": 1}, [("spam_can", NO_ROOM)])
        v = self.my_view(o)
        self.assertEqual(v["skipped"], {"spam_can": 1})
        self.assertEqual(v["skip_reasons"], {"spam_can": "봉투가 꽉 찼어요"})
        self.assertNotIn("skip_raw", v)
        self.assertNotIn("skip_raw", Orders.view(o, 0))
        r = self.claim(o)                                        # 키오스크 수령 성공: 같은 목록
        self.assertTrue(r["ok"])
        self.assertEqual(r["order"]["skipped"], {"spam_can": 1})
        self.assertNotIn("skip_raw", r["order"])

    def test_staff_pickups(self):
        o = self.done(self.new_order({"cola": 1, "spam_can": 2}), {"cola": 1},
                      [("spam_can", NO_ROOM), ("spam_can", NO_ROOM)])
        rows = self.staff["/api/pickups"]()["orders"]
        row = next(r for r in rows if r["order_id"] == o["order_id"])
        self.assertEqual(row["skipped_count"], 2)
        self.assertEqual(row["count"], 3)                         # 손님이 받는 개수에 건너뛴 것(직원 전달) 포함
        self.assertEqual(row["skip_raw"][0], ["spam_can", NO_ROOM])

    def test_old_orders_without_skip_fields(self):
        """이 기능 전에 저장된 주문 (skipped 키 없음) 도 화면 · 직원 API 가 그대로"""
        o = self.done(self.new_order({"cola": 1}), {"cola": 1})
        for k in ("skipped", "skip_reasons", "skip_raw"):
            o.pop(k, None)
        row = next(r for r in self.staff["/api/pickups"]()["orders"] if r["order_id"] == o["order_id"])
        self.assertEqual((row["count"], row["skipped_count"]), (1, 0))

    # ---------------------------------------------------------------- 로봇 집기 기록
    def test_pick_log_marks_skipped_item_failed(self):
        o = self.new_order({"cola": 1, "spam_can": 1})
        oid = o["order_id"]
        st = lambda **kw: self.svc.handle_status({"order_id": oid, **kw})
        st(state="checking", done=0, total=2)
        st(state="picking", current="cola", done=0, total=2)
        st(state="picking", current="spam_can", done=1, total=2)            # cola 성공
        st(state="done", done=1, total=2, picked={"cola": 1}, staff_items={},
           skipped=[["spam_can", NO_ROOM]], message="일부만 담았어요")     # 마지막 spam_can 은 건너뜀
        picks = self.db("SELECT product_id, success, error_type FROM robot_logs WHERE kind='pick' AND order_id=?"
                        " ORDER BY id", oid)
        self.assertEqual([(r["product_id"], r["success"], r["error_type"]) for r in picks],
                         [("cola", 1, None), ("spam_can", 0, "skip")])

    def test_pick_log_skip_then_next_item(self):
        o = self.new_order({"spam_can": 1, "cola": 1})
        oid = o["order_id"]
        st = lambda **kw: self.svc.handle_status({"order_id": oid, **kw})
        st(state="picking", current="spam_can", done=0, total=2)
        st(state="picking", current="cola", done=0, total=2)                # spam_can 건너뛰고 다음 상품
        st(state="done", done=1, total=2, picked={"cola": 1}, staff_items={}, skipped=[["spam_can", NOT_SEEN]])
        picks = self.db("SELECT product_id, success FROM robot_logs WHERE kind='pick' AND order_id=? ORDER BY id", oid)
        self.assertEqual([(r["product_id"], r["success"]) for r in picks], [("spam_can", 0), ("cola", 1)])

    # ---------------------------------------------------------------- MockRobot (PICKUP_MOCK_SKIP)
    def run_mock(self, o, skip):
        with mock.patch.object(robot_mod, "MOCK_SKIP", skip):
            bot = robot_mod.MockRobot(self.svc)
        self.svc.robot = bot
        bot.choice_evt.wait = lambda timeout=None: True
        with mock.patch.object(robot_mod.time, "sleep", lambda s: None):
            bot._run(o["order_id"], dict(o["items"]))
        return self.svc.orders.get(o["order_id"])

    def test_mock_robot_skips_spam_can(self):
        b_spam = self.stock("spam_can")
        o = self.run_mock(self.new_order({"cola": 1, "spam_can": 2, "bread": 1}), "spam_can")
        self.assertEqual(o["status"], "ready_for_pickup")
        self.assertEqual(o["picked"], {"cola": 1})
        self.assertEqual(o["skipped"], {"spam_can": 2})
        self.assertEqual(o["staff_items"], {"bread": 1})          # 가상 상품은 그대로 직원 준비
        self.assertNotEqual(o["skip_reasons"]["spam_can"], UNKNOWN)
        self.assertEqual(self.stock("spam_can"), b_spam - 2)
        self.assertEqual(len(self.skip_logs(o)), 2)

    def test_mock_robot_random_and_off(self):
        o = self.run_mock(self.new_order({"cola": 1}), "random:1")
        self.assertEqual((o["picked"], o["skipped"]), ({}, {"cola": 1}))
        o = self.run_mock(self.new_order({"cider": 1}), "")           # 재고가 남은 다른 상품 (재고 부족이면 취소됨)
        self.assertEqual((o["status"], o["picked"], o["skipped"]), ("ready_for_pickup", {"cider": 1}, {}))


if __name__ == "__main__":
    unittest.main()
