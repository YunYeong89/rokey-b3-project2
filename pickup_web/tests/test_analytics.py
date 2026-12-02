"""Analytics 테스트 (운영 데이터와 분리된 임시 폴더 사용, 로봇 명령 없음)

실행: cd pickup_web && python3 -m unittest discover -s tests -v
"""
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import isolate_env  # noqa: E402,F401  (맨 먼저 — 실제 data/runtime · plan_log.jsonl 을 건드리지 않게)
TMP = tempfile.mkdtemp(prefix="pickup_analytics_test_")
os.environ["PICKUP_RUNTIME_DIR"] = TMP            # pickup 패키지를 import 하기 전에 정해야 함
os.environ.setdefault("PACKING_RESULTS_DIR", str(Path(TMP) / "no_packing_results"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup.analytics.common import Filters, kst_date  # noqa: E402
from pickup.config import RUNTIME  # noqa: E402
from pickup.service import PickupService  # noqa: E402


class FakeRobot:
    """로봇 명령을 보내지 않는 테스트용 (보낸 것만 기록)"""
    mode = "mock"

    def __init__(self):
        self.sent = []

    def send_order(self, oid, items, source="web", stock=None): self.sent.append(("order", oid, items))
    def send_choice(self, data): self.sent.append(("choice", data))
    def request_scan(self): pass
    def send_pickup(self, oid, code): self.sent.append(("pickup", oid, code))


def new_service():
    svc = PickupService(expire_min=30)
    svc.robot = FakeRobot()
    return svc


def place(svc, items, customer=None, rec_attrib=None):
    """api/shop.py order() 와 같은 순서 (HTTP 없이)"""
    with svc.store.lock:
        o = svc.orders.new(items, customer_id=customer, rec_attrib=rec_attrib or {})
        svc.track("order_created", o)
    return o


def status(svc, **st):
    svc.handle_status(st)


def run_robot(svc, oid, picked, staff=None, step=0.0):
    """MockRobot 과 같은 순서로 상태를 보냄"""
    total = sum(picked.values())
    status(svc, order_id=oid, state="checking", done=0, total=total)
    done, got = 0, {}
    for pid, n in picked.items():
        for _ in range(n):
            status(svc, order_id=oid, state="picking", current=pid, done=done, total=total, picked=dict(got))
            time.sleep(step)
            got[pid] = got.get(pid, 0) + 1
            done += 1
    status(svc, order_id=oid, state="done", done=done, total=total, picked=got, staff_items=staff or {})


def F(**kw):
    return Filters.parse(**{"range": "all", **kw})


class AnalyticsTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)

    def setUp(self):
        for f in Path(TMP).glob("*"):
            f.unlink()
        self.svc = new_service()
        self.an = self.svc.analytics

    def price(self, pid):
        return self.svc.store.get(pid)["price"]

    # 1, 3
    def test_runtime_dir_is_isolated(self):
        self.assertEqual(RUNTIME, Path(TMP).resolve())
        self.assertNotIn("data/runtime", str(self.an.db.path))

    def test_empty_db_all_tabs(self):
        rows, reserved = self.svc.store.rows(), {}
        f = F()
        ov = self.an.overview(f, rows, reserved)
        self.assertTrue(ov["empty"])
        self.assertEqual(set(ov["kpi"]), {"today_revenue", "today_orders", "robot_success", "low_stock"})   # KPI 4개
        self.assertEqual(ov["kpi"]["today_revenue"], 0)
        self.assertIsNone(ov["kpi"]["robot_success"])
        sa = self.an.sales(f)
        self.assertTrue(sa["empty"])
        self.assertEqual(sa["customers"]["status"], "collecting")
        self.assertIsNone(sa["kpi"]["repeat_rate"])
        inv = self.an.inventory(f, rows, reserved)
        self.assertEqual(len(inv["rows"]), len(rows))
        self.assertFalse(inv["enough_history"])
        self.assertEqual(inv["mismatch"], [])
        self.assertNotIn("models", inv)                     # 수요 예측 모델 상태 패널은 뺌
        ex = self.an.experiments(f)
        self.assertEqual(ex["llm"]["status"], "collecting")  # PACKING_RESULTS_DIR 이 없는 폴더
        self.assertEqual(ex["rec"]["status"], "ok")          # 저장소의 analysis/recommender 결과 파일
        self.assertEqual({r["key"]: r["hit3"] for r in ex["rec"]["rows"]}["R"], 0.6293662577166523)
        self.assertTrue(self.an.robot(f)["empty"])
        rc = self.an.recommendations(f)
        self.assertTrue(rc["empty"])
        self.assertEqual(rc["lift"]["status"], "collecting")

    # 4, 5, 6
    def test_completed_order_revenue_and_refresh(self):
        v0 = self.an.version()
        o = place(self.svc, {"tuna_can": 2, "cola": 1}, customer="user1")
        run_robot(self.svc, o["order_id"], {"tuna_can": 2}, {"cola": 1})
        self.assertNotEqual(v0, self.an.version())        # 데이터 버전이 바뀌어 대시보드가 다시 불러옴
        s = self.an.sales(F())
        expect = 2 * self.price("tuna_can") + self.price("cola")
        self.assertEqual(s["kpi"]["revenue"], expect)
        self.assertEqual(s["kpi"]["orders"], 1)
        self.assertEqual(s["kpi"]["units"], 3)
        row = self.an.db.order_row(o["uid"])
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["source"], "mock")
        tx = self.an.db.query("SELECT product_id, shelf_change FROM inventory_transactions WHERE kind='sale'")
        self.assertEqual({r["product_id"]: r["shelf_change"] for r in tx}, {"tuna_can": -2, "cola": -1})

    # 7
    def test_cancelled_and_error_excluded(self):
        a = place(self.svc, {"spam_can": 1})
        status(self.svc, order_id=a["order_id"], state="checking", done=0, total=1)
        status(self.svc, order_id=a["order_id"], state="cancelled", message="주문이 취소되었어요")
        b = place(self.svc, {"tuna_can": 1})
        status(self.svc, order_id=b["order_id"], state="picking", current="tuna_can", done=0, total=1)
        status(self.svc, order_id=b["order_id"], state="error", message="tuna_can 집기 실패 - 직원 확인 필요")
        s = self.an.sales(F())
        self.assertEqual(s["kpi"]["revenue"], 0)
        self.assertEqual(s["kpi"]["cancelled"], 1)
        self.assertEqual(s["kpi"]["error"], 1)
        rb = self.an.robot(F())
        self.assertEqual(rb["kpi"]["error"], 1)
        self.assertEqual(rb["grasp"]["rows"][0]["rate"], 0.0)
        self.assertEqual(rb["error_types"][0]["type"], "grasp_fail")

    # 8
    def test_partial_and_substitute(self):
        o = place(self.svc, {"tuna_can": 2})
        status(self.svc, order_id=o["order_id"], state="need_choice", shortage={"id": "tuna_can", "want": 2, "have": 1})
        status(self.svc, order_id=o["order_id"], state="need_choice", shortage={"id": "tuna_can", "want": 2, "have": 1})
        run_robot(self.svc, o["order_id"], {"tuna_can": 1, "spam_can": 1})   # 1개 + 대체 상품 1개
        row = self.an.db.order_row(o["uid"])
        self.assertEqual(row["status"], "partial")
        self.assertEqual(row["sold_qty"], 2)
        self.assertEqual(row["amount"], self.price("tuna_can") + self.price("spam_can"))
        so = self.an.db.query("SELECT * FROM stockout_events WHERE kind='shortage'")
        self.assertEqual(len(so), 1)                        # 같은 부족 알림이 두 번 와도 한 번
        self.assertEqual(so[0]["unmet_qty"], 1)

    # 9
    def test_duplicate_done_not_double_counted(self):
        o = place(self.svc, {"milk_pack": 1})
        run_robot(self.svc, o["order_id"], {"milk_pack": 1})
        stock_after = self.svc.store.get("milk_pack")["stock"]
        status(self.svc, order_id=o["order_id"], state="done", done=1, total=1, picked={"milk_pack": 1}, staff_items={})
        self.svc.store.status = {"state": "idle"}            # done 사이에 다른 상태가 끼어도
        status(self.svc, order_id=o["order_id"], state="done", done=1, total=1, picked={"milk_pack": 1}, staff_items={})
        s = self.an.sales(F())
        self.assertEqual(s["kpi"]["units"], 1)
        self.assertEqual(s["kpi"]["revenue"], self.price("milk_pack"))
        self.assertEqual(len(self.an.db.query("SELECT * FROM robot_logs WHERE kind='order'")), 1)
        self.assertEqual(self.svc.store.get("milk_pack")["stock"], stock_after)   # 재고도 한 번만 차감
        self.assertEqual(len(self.an.db.query("SELECT * FROM inventory_transactions WHERE kind='sale'")), 1)

    def test_price_snapshot(self):
        o = place(self.svc, {"cola": 2})
        old = self.price("cola")
        self.svc.store.get("cola")["price"] = old + 1000    # 주문 뒤 가격이 바뀌어도
        run_robot(self.svc, o["order_id"], {}, {"cola": 2})
        self.assertEqual(self.an.sales(F())["kpi"]["revenue"], 2 * old)
        self.svc.store.get("cola")["price"] = old

    def test_expired_excluded(self):
        o = place(self.svc, {"bread": 1})
        run_robot(self.svc, o["order_id"], {}, {"bread": 1})
        self.assertEqual(self.an.sales(F())["kpi"]["orders"], 1)
        with self.svc.store.lock:
            self.svc.orders.sweep(time.time() + 31 * 60)
        self.assertEqual(self.an.sales(F())["kpi"]["orders"], 0)
        self.assertEqual(self.an.db.order_row(o["uid"])["pickup_status"], "expired")

    # 10
    def test_restart_keeps_data_and_reconciles(self):
        o = place(self.svc, {"water": 3})
        run_robot(self.svc, o["order_id"], {}, {"water": 3})
        p = place(self.svc, {"tuna_can": 1})                 # 담는 중에 서버 종료
        status(self.svc, order_id=p["order_id"], state="checking", done=0, total=1)
        rev = self.an.sales(F())["kpi"]["revenue"]
        self.an.db.db.close()
        self.svc.history.db.close()
        svc2 = new_service()
        self.assertEqual(svc2.analytics.sales(F())["kpi"]["revenue"], rev)
        self.assertEqual(svc2.analytics.db.order_row(p["uid"])["status"], "error")

    # 11
    def test_filters(self):
        a = place(self.svc, {"cola": 1, "cookie": 2})
        run_robot(self.svc, a["order_id"], {}, {"cola": 1, "cookie": 2})
        s = self.an.sales(F(product="cookie"))
        self.assertEqual(s["kpi"]["units"], 2)
        self.assertEqual(s["kpi"]["revenue"], 2 * self.price("cookie"))
        self.assertEqual(self.an.sales(F(category="음료"))["kpi"]["units"], 1)
        self.assertEqual(self.an.sales(F(range="today"))["kpi"]["orders"], 1)
        self.assertEqual(self.an.sales(F(source="robot"))["kpi"]["orders"], 0)   # mock 데이터와 실제 데이터 구분
        old = self.an.sales(F(range="custom", start="2020-01-01", end="2020-01-31"))
        self.assertEqual(old["kpi"]["orders"], 0)
        self.assertEqual(old["period"]["days"], 31)
        with self.assertRaises(ValueError):
            F(range="custom", start="2020-13-01")

    def test_rec_event_source_filter(self):
        """추천 기록의 출처: 기록한 모드 그대로, 출처 없는 예전 기록은 unknown (전체에서만)"""
        self.svc.serve_rec("home", None, lambda: self.svc.rec.home())         # FakeRobot.mode = mock
        self.svc.history.db.execute("INSERT INTO rec_events (ts, slot, algo, product_id, event) VALUES (?,?,?,?,?)",
                                    (time.time(), "home", "popular", "cola", "impression"))
        self.svc.history.db.commit()
        mock_n = self.an.recommendations(F(source="mock"))["kpi"]["impression"]
        self.assertGreater(mock_n, 0)
        self.assertEqual(self.an.recommendations(F())["kpi"]["impression"], mock_n + 1)
        self.assertTrue(self.an.recommendations(F(source="robot"))["empty"])
        self.assertFalse(self.an.recommendations(F())["replay"])

    def test_recommendation_attribution(self):
        o = place(self.svc, {"cola": 1, "water": 1}, rec_attrib={"water": {"slot": "cart", "algo": "S", "rec_id": "x", "rank": 1}})
        run_robot(self.svc, o["order_id"], {}, {"cola": 1, "water": 1})
        r = self.an.recommendations(F())
        self.assertEqual(r["kpi"]["rec_revenue"], self.price("water"))
        self.assertEqual(r["kpi"]["purchase"], 1)
        algo = {x["key"]: x for x in r["by_algo"]}
        self.assertEqual(algo["S"]["revenue"], self.price("water"))

    def test_customers_and_inventory(self):
        for cid, items in (("user1", {"cola": 1, "cookie": 1}), ("user1", {"cola": 1}), ("user2", {"cookie": 1})):
            o = place(self.svc, items, customer=cid)
            run_robot(self.svc, o["order_id"], {}, items)
        s = self.an.sales(F())
        c = s["customers"]
        self.assertEqual(c["active"], 2)
        self.assertEqual((c["first"], c["repeat"]), (1, 1))  # user1 은 2번, user2 는 1번
        self.assertEqual(s["kpi"]["repeat_rate"], 0.5)
        self.assertEqual({p["id"]: p["qty"] for p in s["by_revenue"]}, {"cola": 2, "cookie": 2})
        self.assertEqual(self.an.recommendations(F())["lift"]["status"], "collecting")   # 주문 3건 < 10건
        reserved = {"cola": 1}
        inv = self.an.inventory(F(), self.svc.store.rows(), reserved)
        cola = next(r for r in inv["rows"] if r["id"] == "cola")
        self.assertEqual(cola["position"], cola["on_hand"] + cola["incoming"] - 1)
        self.assertEqual(cola["reorder"], max(0, cola["target_applied"] - cola["position"]))
        self.assertEqual(cola["target_basis"], "config")

    def test_inventory_camera_mismatch_and_turnover(self):
        rows = [dict(r) for r in self.svc.store.rows()]
        rows[0]["vision"] = rows[0]["stock"] + 1             # 카메라가 장부보다 1개 더 셈
        rows[1]["vision"] = rows[1]["stock"]                 # 같으면 불일치 아님
        inv = self.an.inventory(F(), rows, {})
        self.assertEqual([m["id"] for m in inv["mismatch"]], [rows[0]["id"]])
        self.assertEqual(inv["low_count"], inv["reorder_count"] + inv["out_count"])
        self.assertEqual(inv["held"]["status"], "ok")        # 서버 시작 때 재고 스냅샷
        self.assertEqual(inv["held"]["turnover"], 0.0)       # 판매 없음

    def test_external_forecast_used_first(self):
        today = kst_date(time.time())
        self.an.db.save_forecasts([{"product_id": "cola", "target_date": today, "qty": 3, "model": "lightgbm",
                                    "model_version": "test"}])
        cola = next(r for r in self.an.inventory(F(), self.svc.store.rows(), {})["rows"] if r["id"] == "cola")
        self.assertEqual((cola["forecast_model"], cola["forecast_daily"]), ("lightgbm", 3))

    def test_robot_pick_timing_and_events(self):
        o = place(self.svc, {"tuna_can": 2})
        oid = o["order_id"]
        status(self.svc, order_id=oid, state="checking", done=0, total=2)
        status(self.svc, order_id=oid, state="picking", current="tuna_can", done=0, total=2,
               event={"type": "place", "product_id": "tuna_can", "success": False})
        time.sleep(0.05)
        status(self.svc, order_id=oid, state="picking", current="tuna_can", done=1, total=2)
        status(self.svc, order_id=oid, state="done", done=2, total=2, picked={"tuna_can": 2}, staff_items={})
        r = self.an.robot(F())
        self.assertEqual(r["kpi"]["success_rate"], 1.0)
        g = r["grasp"]["rows"][0]
        self.assertEqual((g["attempts"], g["rate"]), (2, 1.0))
        self.assertEqual((g["place_attempts"], g["place_rate"]), (1, 0.0))   # 집기 · 놓기를 한 표에
        self.assertTrue(r["grasp"]["place_collected"])
        self.assertEqual(r["kpi"]["errors"], 1)
        self.assertEqual(r["error_types"][0]["type"], "place_fail")
        self.assertNotIn("motion_plan", r)                  # MoveIt 경로 계획 지표는 뺌

    def test_robot_place_not_collected_and_move_error(self):
        o = place(self.svc, {"cola": 1})
        status(self.svc, order_id=o["order_id"], state="picking", current="cola", done=0, total=1)
        status(self.svc, order_id=o["order_id"], state="error", message="로봇 오류: 목표 [1, 2, 3] 에 도달하지 못함")
        r = self.an.robot(F())
        self.assertFalse(r["grasp"]["place_collected"])
        self.assertIsNotNone(r["place_note"])
        self.assertEqual(r["error_types"][0]["type"], "move_fail")

    def test_demo_seed(self):
        """--demo 더미 데이터: 별도 폴더에 만들고, 두 번째는 그대로 둠"""
        from pickup.analytics.demo import seed_if_empty
        from pickup.analytics.db import AnalyticsDB
        demo = Path(tempfile.mkdtemp(prefix="pickup_demo_test_"))   # setUp 이 지우는 TMP 와 따로
        self.addCleanup(shutil.rmtree, demo, True)
        self.assertTrue(seed_if_empty(demo))
        self.assertFalse(seed_if_empty(demo))
        db = AnalyticsDB(demo / "customer_history.db")
        self.assertGreater(db.query("SELECT COUNT(*) AS n FROM orders")[0]["n"], 300)
        self.assertGreater(db.query("SELECT COUNT(*) AS n FROM rec_events WHERE event='purchase'")[0]["n"], 0)
        self.assertEqual({r["source"] for r in db.query("SELECT DISTINCT source FROM orders")}, {"mock"})
        db.db.close()

    def test_instacart_replay(self):
        """Instacart 손님 재생: 작은 Instacart 형식 데이터(매핑 파일의 실제 product_id)로 실제 웹 코드를 돌림"""
        import csv as _csv
        import random as _random
        from pickup.analytics.common import KST
        from pickup.analytics.replay import load_customers, load_mapping, replay
        mp = load_mapping()
        by_ours = {}
        for ic, ours in mp.items():
            by_ours.setdefault(ours, ic)
        pool = [by_ours[p] for p in ("cola", "snack_bag", "milk_pack", "bread", "cup_ramen", "water", "yogurt")]
        d = Path(tempfile.mkdtemp(prefix="pickup_instacart_test_"))
        self.addCleanup(shutil.rmtree, d, True)
        rnd = _random.Random(1)
        orders, prior, train = [], [], []
        oid = 0
        for u in range(1, 16):
            fav = rnd.sample(pool, 3)
            for k in range(1, 6):
                oid += 1
                ev = "train" if k == 5 else "prior"
                orders.append([oid, u, ev, k, rnd.randint(0, 6), rnd.randint(8, 21), "" if k == 1 else 7])
                items = fav[:2] + ([999999] if u % 5 else [])       # 999999 = 매핑 없는 상품 (버려짐)
                if u == 15 and ev == "train":
                    items = [fav[0]]                                # 마지막 주문이 우리 상품 1개 -> 이 손님 제외
                (train if ev == "train" else prior).extend([[oid, p, i + 1, 0] for i, p in enumerate(items)])

        def w(name, head, rows):
            with open(d / name, "w", newline="") as f:
                _csv.writer(f).writerows([head, *rows])
        w("orders.csv", ["order_id", "user_id", "eval_set", "order_number", "order_dow", "order_hour_of_day",
                         "days_since_prior_order"], orders)
        w("order_products__prior.csv", ["order_id", "product_id", "add_to_cart_order", "reordered"], prior)
        w("order_products__train.csv", ["order_id", "product_id", "add_to_cart_order", "reordered"], train)

        cs = load_customers(d, n=12, seed=3, log=lambda *a: None)
        self.assertEqual(len(cs), 12)
        self.assertNotIn(15, [c["user_id"] for c in cs])
        target = {f"ic{c['user_id']}": set(c["target"]["items"]) for c in cs}
        st = replay(self.svc, cs, days=30, seed=3, log=lambda *a: None)
        self.assertEqual(st["replayed_orders"], 12)
        self.assertEqual(st["history_orders"], 12 * 4)
        db = self.an.db
        self.assertEqual({r["source"] for r in db.query("SELECT DISTINCT source FROM orders")}, {"replay"})
        for r in db.query("SELECT customer_id, product_id FROM rec_events WHERE event='click'"):
            self.assertIn(r["product_id"], target[r["customer_id"]])    # 클릭은 실제로 산 상품만
        n = {r["event"]: r["n"] for r in db.query("SELECT event, COUNT(*) AS n FROM rec_events GROUP BY event")}
        self.assertGreater(n["impression"], n.get("click", 0))
        self.assertEqual(n.get("click", 0), n.get("purchase", 0))           # 클릭한 상품은 모두 담겨 팔림
        self.assertGreater(n.get("click", 0), 0)
        # 재생 주문 시각: 최근 30일 · Instacart 요일과 시간
        now = time.time()
        when = {f"ic{c['user_id']}": (c["target"]["dow"], c["target"]["hour"]) for c in cs}
        from datetime import datetime as _dt
        for o in self.svc.orders.orders.values():
            self.assertTrue(now - 31 * 86400 < o["created_at"] < now)
            self.assertEqual(o["status"], "picked_up")
            t = _dt.fromtimestamp(o["created_at"], KST)
            dow, hour = when[o["customer_id"]]
            self.assertEqual(((t.weekday() + 1) % 7, t.hour), (dow, hour))   # Instacart 0 = 일요일
        rows = db.query("SELECT created_at FROM orders WHERE order_uid NOT LIKE 'replay-%'")
        self.assertEqual(len(rows), 12)
        s = self.an.sales(F(source="replay"))
        self.assertTrue(s["replay"])
        self.assertGreater(s["kpi"]["orders"], 12)                          # 재생 주문 + 과거 주문(최근 30일 안)
        self.assertEqual(self.an.sales(F(source="robot"))["kpi"]["orders"], 0)
        self.assertFalse(self.an.sales(F(source="robot"))["replay"])
        # 로봇: replay 는 기록하지 않고, replay 를 고르면 안내만
        self.assertEqual(db.query("SELECT COUNT(*) AS n FROM robot_logs")[0]["n"], 0)
        rb = self.an.robot(F(source="replay"))
        self.assertTrue(rb["replay_only"])
        self.assertIn("로봇 기록이 없어요", rb["note"])
        self.assertIsNone(self.an.robot(F())["kpi"]["success_rate"])
        self.assertFalse(self.an.robot(F())["replay"])                       # 로봇 탭에는 띠 없음
        # 추천: 출처 필터
        self.assertEqual({r["s"] for r in db.query("SELECT DISTINCT source AS s FROM rec_events")}, {"replay"})
        self.assertTrue(self.an.recommendations(F(source="replay"))["replay"])
        self.assertGreater(self.an.recommendations(F(source="replay"))["kpi"]["impression"], 0)
        self.assertTrue(self.an.recommendations(F(source="robot"))["empty"])


if __name__ == "__main__":
    unittest.main()
