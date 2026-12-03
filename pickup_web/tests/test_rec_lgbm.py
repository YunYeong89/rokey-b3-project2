"""첫 화면 LightGBM 옵션 테스트 (pickup/rec_lgbm.py, recommender.home 의 home_model="lgbm")

실행: cd pickup_web && python3 -m unittest tests.test_rec_lgbm -v
lightgbm 이 없는 환경에서는 모델 점수 테스트만 건너뜀 (특징 계산 · R 대체 테스트는 그대로)
"""
import math
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import isolate_env  # noqa: E402,F401  (맨 먼저 — 실제 data/runtime · plan_log.jsonl 을 건드리지 않게)
TMP = tempfile.mkdtemp(prefix="pickup_lgbm_test_")
os.environ.setdefault("PICKUP_RUNTIME_DIR", TMP)
os.environ.setdefault("PACKING_RESULTS_DIR", str(Path(TMP) / "no_packing_results"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup import rec_lgbm  # noqa: E402
from pickup.analytics.replay import history_times  # noqa: E402
from pickup.rec_lgbm import LGBMHome, day_gap, history_features, user_orders  # noqa: E402
from pickup.recommender import Recommender  # noqa: E402

try:
    import lightgbm  # noqa: F401
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

D = 86400
T0 = 1_700_000_000.0          # 기준 시각 (아무 날)


def hand_orders():
    """주문 4번 — 간격 5 · 7 · 18일, 지금은 마지막 주문 10일 뒤
        주문1(0일) A B    주문2(5일) B    주문3(12일) A B    주문4(30일) B C      D 는 산 적 없음"""
    return [(T0, {"A", "B"}), (T0 + 5 * D, {"B"}), (T0 + 12 * D, {"A", "B"}), (T0 + 30 * D, {"B", "C"})]


class FeatureTest(unittest.TestCase):
    """노트북 history_arrays 정의와 손 계산이 같은지
       cum_days = [0, 5, 12, 30], 지금 = 40,  지금 주문 번호 = 5"""

    def setUp(self):
        self.h, self.u = history_features(hand_orders(), T0 + 40 * D, ["A", "B", "C", "D"])

    def test_item_bought_twice(self):
        a = self.h["A"]
        self.assertEqual(a["cnt"], 2)
        self.assertEqual(a["R"], 2 / 4)
        self.assertEqual(a["last_gap"], 5 - 3)                 # 지금 주문 번호 - 마지막으로 산 주문 번호
        self.assertEqual(a["days_since"], 40 - 12)
        self.assertEqual(a["mean_interval"], (12 - 0) / (2 - 1))
        self.assertAlmostEqual(a["due_ratio"], 28 / 12)

    def test_item_bought_every_order(self):
        b = self.h["B"]
        self.assertEqual((b["cnt"], b["R"], b["last_gap"], b["days_since"]), (4, 1.0, 1, 10))
        self.assertEqual(b["mean_interval"], (30 - 0) / 3)
        self.assertEqual(b["due_ratio"], 1.0)

    def test_item_bought_once(self):
        c = self.h["C"]
        self.assertEqual((c["cnt"], c["R"], c["last_gap"], c["days_since"]), (1, 0.25, 1, 10))
        self.assertTrue(math.isnan(c["mean_interval"]) and math.isnan(c["due_ratio"]))   # 2번 이상 산 경우만

    def test_item_never_bought(self):
        d = self.h["D"]
        self.assertEqual((d["cnt"], d["R"]), (0, 0.0))
        for k in ("last_gap", "days_since", "mean_interval", "due_ratio"):
            self.assertTrue(math.isnan(d[k]), k)

    def test_user_features(self):
        self.assertEqual(self.u["n_prior_orders"], 4)
        self.assertEqual(self.u["user_mapped_per_order"], (2 + 1 + 2 + 2) / 4)   # 모델 상품군 줄 수 / 주문 수
        self.assertEqual(self.u["days_since_prior_order"], 10)

    def test_mean_interval_zero_gives_nan_due(self):
        h, _ = history_features([(T0, {"A"}), (T0 + 3600, {"A"})], T0 + 2 * D, ["A"])   # 같은 날 두 번
        self.assertEqual(h["A"]["mean_interval"], 0)
        self.assertTrue(math.isnan(h["A"]["due_ratio"]))     # mean_interval > 0 일 때만

    def test_day_gap_rounding_and_cap(self):
        self.assertEqual(day_gap(T0, T0 + 0.4 * D), 0)
        self.assertEqual(day_gap(T0, T0 + 1.6 * D), 2)
        self.assertEqual(day_gap(T0, T0 + 45 * D), 30)        # Instacart days_since_prior_order 최댓값
        h, u = history_features([(T0, {"A"}), (T0 + 45 * D, {"B"})], T0 + 50 * D, ["A", "B"])
        self.assertEqual(h["A"]["days_since"], 30 + 5)        # 간격마다 30 에서 자르고 누적
        self.assertEqual(u["days_since_prior_order"], 5)

    def test_dow_is_instacart_sunday_zero(self):
        from datetime import datetime
        sunday = datetime(2026, 11, 29, 12, 0, tzinfo=rec_lgbm.KST).timestamp()   # 2026-11-29 일요일
        self.assertEqual(rec_lgbm.instacart_dow(sunday), 0)
        self.assertEqual(rec_lgbm.instacart_dow(sunday + D), 1)

    def test_keep_gaps_replay_times_reproduce_instacart_gaps(self):
        gaps_after = [5, 0, 7, 30, 3]                         # 과거 주문 5개, 마지막 과거 주문 -> 재생 주문 3일
        t = T0 + 100 * D
        times = history_times(t, gaps_after, 5, keep_gaps=True)
        got = [day_gap(a, b) for a, b in zip(times, times[1:] + [t])]
        self.assertEqual(got, gaps_after)


class FakeHistory:
    """CustomerHistory 처럼 lock · db 만 (user_orders 테스트용)"""

    def __init__(self, rows):
        import sqlite3
        import threading
        self.lock = threading.Lock()
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE purchases (customer_id, order_id, order_uid, product_id, quantity, purchased_at, order_status)")
        self.db.executemany("INSERT INTO purchases VALUES (?,?,?,?,?,?,?)", rows)


class UserOrdersTest(unittest.TestCase):
    def test_groups_orders_and_skips_unfinished(self):
        h = FakeHistory([("u", 1, "a", "cola", 1, T0, "completed"), ("u", 1, "a", "water", 2, T0, "completed"),
                         ("u", 2, "b", "cola", 1, T0 + D, "picked_up"), ("u", 3, "c", "milk_pack", 1, T0 + 2 * D, "expired"),
                         ("v", 4, "d", "bread", 1, T0, "completed")])
        self.assertEqual(user_orders(h, "u"), [(T0, {"cola", "water"}), (T0 + D, {"cola"})])
        self.assertEqual(user_orders(None, "u"), [])
        self.assertEqual(user_orders(h, None), [])


def history_stats(orders):
    counts, last = {}, {}
    for t, items in orders:
        for p in items:
            counts[p] = counts.get(p, 0) + 1
            last[p] = t
    return {"n_orders": len(orders), "counts": counts, "last": last}


class FallbackTest(unittest.TestCase):
    """lightgbm · 모델 파일이 없으면 경고만, 첫 화면은 R"""

    def orders(self):
        return [(T0, {"cola", "water"}), (T0 + 5 * D, {"cola"}), (T0 + 9 * D, {"milk_pack", "cola"})]

    def home(self, rec):
        o = self.orders()
        return rec.home(history=history_stats(o), customer_id="u", now=T0 + 12 * D)

    def test_missing_model_dir_falls_back_to_r(self):
        self.assertIsNone(LGBMHome.load(model_dir=Path(TMP) / "no_model"))
        with mock.patch.object(LGBMHome, "load", classmethod(lambda cls, *a, **k: None)):
            rec = Recommender(home_model="lgbm", orders_fn=lambda cid: self.orders())
        self.assertIsNone(rec.lgbm)
        items = self.home(rec)
        self.assertEqual([it["algo"] for it in items[:3]], ["R", "R", "R"])

    def test_no_lightgbm_falls_back_to_r(self):
        with mock.patch.dict(sys.modules, {"lightgbm": None}):     # import lightgbm -> ImportError
            self.assertIsNone(LGBMHome.load())
            rec = Recommender(home_model="lgbm", orders_fn=lambda cid: self.orders())
        self.assertIsNone(rec.lgbm)
        self.assertEqual(self.home(rec)[0]["algo"], "R")

    def test_default_is_r(self):
        rec = Recommender(orders_fn=lambda cid: self.orders())
        self.assertEqual(rec.home_model, "r")
        self.assertIsNone(rec.lgbm)
        self.assertEqual(self.home(rec)[0]["algo"], "R")

    def test_score_error_falls_back_to_r(self):
        class Broken:
            index = {}

            def score(self, *a, **k):
                raise RuntimeError("boom")
        rec = Recommender(home_model="lgbm", lgbm=Broken(), orders_fn=lambda cid: self.orders())
        self.assertEqual(self.home(rec)[0]["algo"], "R")

    def test_no_orders_fn_or_customer_uses_r(self):
        rec = Recommender(home_model="lgbm", lgbm=object())
        self.assertEqual(self.home(rec)[0]["algo"], "R")


@unittest.skipUnless(HAS_LGBM, "lightgbm 없음")
class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lg = LGBMHome.load()

    def test_loaded_and_features_match_spec(self):
        self.assertIsNotNone(self.lg)
        self.assertEqual(len(self.lg.item_ids), 27)
        self.assertEqual(self.lg.models["full"].feature_name(), self.lg.features)

    def test_home_lgbm_slots_and_reason(self):
        orders = [(T0, {"cola", "water"}), (T0 + 5 * D, {"cola"}), (T0 + 9 * D, {"milk_pack", "cola"})]
        for eb in ("zero", "fill"):
            rec = Recommender(home_model="lgbm", empty_basket=eb, lgbm=self.lg, orders_fn=lambda cid: orders)
            items = rec.home(history=history_stats(orders), customer_id="u", now=T0 + 12 * D)
            self.assertEqual([it["algo"] for it in items], ["L", "L", "L", "popular", "popular"], eb)
            self.assertEqual(len({it["id"] for it in items}), 5)
            bought = [it for it in items if it["algo"] == "L" and it["basis"]["cnt"]]
            self.assertTrue(bought)
            self.assertTrue(bought[0]["reason"].startswith("지난번 구매 후 "))
            self.assertEqual(items[0]["basis"]["empty_basket"], eb)
            scores = [it["score"] for it in items[:3]]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_empty_basket_modes_differ(self):
        orders = [(T0, {"cola"}), (T0 + 5 * D, {"cola"})]
        z = self.lg.score(orders, T0 + 9 * D, empty_basket="zero")
        f = self.lg.score(orders, T0 + 9 * D, empty_basket="fill")
        self.assertEqual(z["water"][1]["basket_size"], 0.0)
        self.assertAlmostEqual(f["water"][1]["basket_size"], 2.431)
        self.assertNotEqual(z["water"][0], f["water"][0])

    def test_basket_features_match_notebook_matrices(self):
        """장바구니 특징: 노트북 sm · cm · se · ce · lv · same 정의 (같은 코너 / 다른 코너)"""
        (src, tgt), score = next(iter(self.lg.s_pairs.items()))
        f = self.lg.basket_features(tgt, [src])
        self.assertEqual((f["S"], f["S_evidence"], f["same_aisle_in_basket"], f["basket_size"]), (score, 1.0, 1.0, 1.0))
        self.assertEqual((f["C"], f["C_evidence"], f["lift_max"]), (0.0, 0.0, 0.0))
        a, b = next((x, y) for x in self.lg.item_ids for y in self.lg.item_ids
                    if (self.lg.aisle[x], self.lg.aisle[y]) in self.lg.c_pairs and (self.lg.aisle[x], self.lg.aisle[y]) in self.lg.lift)
        f = self.lg.basket_features(b, [a])
        key = (self.lg.aisle[a], self.lg.aisle[b])
        self.assertEqual((f["C"], f["C_evidence"], f["lift_max"]), (self.lg.c_pairs[key], 1.0, self.lg.lift[key]))
        self.assertEqual(f["same_aisle_in_basket"], 0.0)

    def test_cold_model_runs(self):
        sc = self.lg.score([(T0, {"cola"})], T0 + D, model="cold")
        self.assertEqual(len(sc), 27 + 3)                                 # + proxy 상품 cider, pepsi, pepero
        self.assertTrue(math.isnan(sc["cola"][1]["last_gap"]))

    def test_service_logs_algo_l(self):
        tmp = tempfile.mkdtemp(prefix="pickup_lgbm_svc_")
        self.addCleanup(shutil.rmtree, tmp, True)
        from pickup.history import CustomerHistory
        h = CustomerHistory(Path(tmp) / "h.db")
        now = time.time()
        h.record_order("u1", 1, "o1", {"cola": 1, "water": 1}, now - 10 * D, "picked_up")
        h.record_order("u1", 2, "o2", {"cola": 1}, now - 3 * D, "picked_up")
        rec = Recommender(home_model="lgbm", lgbm=self.lg, orders_fn=lambda cid: user_orders(h, cid))
        # 실제 PickupService.serve_rec 으로 노출 기록 (서비스 전체를 켜지 않고 필요한 것만)
        import threading
        from types import SimpleNamespace
        from pickup.service import PickupService
        fake = SimpleNamespace(store=SimpleNamespace(lock=threading.RLock()), mode="web",
                               hist=lambda m, *a, **k: getattr(h, m)(*a, **k))
        items, rid = PickupService.serve_rec(fake, "home", "u1", lambda: rec.home(history=h.stats("u1"), customer_id="u1"))
        algos = [r[0] for r in h.db.execute("SELECT algo FROM rec_events WHERE rec_id=? ORDER BY rank", (rid,))]
        self.assertEqual(algos, ["L", "L", "L", "popular", "popular"])


class CartModeTest(unittest.TestCase):
    """장바구니 3칸 A / B / C / D (config.REC_CART_MODE, 기본 A)"""
    ORDERS = [(T0, {"milk_pack", "cereal"}), (T0 + 10 * D, {"milk_pack", "bread"}), (T0 + 25 * D, {"cola", "snack_bag"})]

    def cart(self, mode, cid="u", lgbm=None):
        rec = Recommender(cart_mode=mode, lgbm=lgbm, orders_fn=lambda c: self.ORDERS)
        return rec.for_basket(["water"], customer_id=cid, now=T0 + 30 * D)

    def test_default_a_same_without_customer(self):
        rec = Recommender(orders_fn=lambda c: self.ORDERS)
        self.assertEqual(rec.cart_mode, "A")
        self.assertEqual(self.cart("A"), Recommender().for_basket(["water"]))
        self.assertEqual(self.cart("C", cid=None), Recommender().for_basket(["water"]))   # 비회원은 A

    def test_b_bought_first(self):
        items = self.cart("B")
        self.assertEqual([it["algo"] for it in items], ["R", "R", "R"])
        self.assertEqual(items[0]["id"], "milk_pack")                    # R 2/3 이 가장 높음

    def test_c_slots(self):
        items = self.cart("C")
        bought = {p for _, its in self.ORDERS for p in its}
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["algo"], "R")
        self.assertIn(items[0]["id"], {"cola", "snack_bag"})              # 가장 최근 주문의 상품
        self.assertIn(items[1]["algo"], ("S", "C"))
        self.assertEqual(items[2]["algo"], "popular")
        self.assertNotIn(items[2]["id"], bought)                          # 안 사 본 인기 상품

    @unittest.skipUnless(HAS_LGBM, "lightgbm 없음")
    def test_d_lgbm_first_slot(self):
        items = self.cart("D", lgbm=LGBMHome.load())
        bought = {p for _, its in self.ORDERS for p in its}
        self.assertEqual(items[0]["algo"], "L")
        self.assertIn(items[0]["id"], bought)
        self.assertEqual(items[2]["algo"], "popular")
        self.assertNotIn(items[2]["id"], bought)

    def test_d_without_lgbm_uses_recent(self):
        with mock.patch.object(LGBMHome, "load", classmethod(lambda cls, *a, **k: None)):
            items = self.cart("D")
        self.assertEqual(items[0]["algo"], "R")

    def test_home_stays_r_when_only_cart_d(self):
        rec = Recommender(cart_mode="D", lgbm=object(), orders_fn=lambda c: self.ORDERS)
        h = history_stats(self.ORDERS)
        self.assertEqual(rec.home(history=h, customer_id="u")[0]["algo"], "R")


class ProxyTest(unittest.TestCase):
    """모델 27개에 없는 상품: proxy (cider · pepsi → cola, pepero → choco_box) / 없으면 R 끼워 넣기 (pineapple, new_item)"""

    def test_products_json_proxies(self):
        from pickup.catalog import PRODUCTS
        got = {p["id"]: p["lgbm_proxy"] for p in PRODUCTS if p.get("lgbm_proxy")}
        self.assertEqual(got, {"cider": "cola", "pepsi": "cola", "pepero": "choco_box"})

    @unittest.skipUnless(HAS_LGBM, "lightgbm 없음")
    def test_proxy_features_group_from_proxy_history_from_self(self):
        lg = LGBMHome.load()
        self.assertEqual(lg.proxy, {"cider": "cola", "pepsi": "cola", "pepero": "choco_box"})
        orders = [(T0, {"cider", "bread"}), (T0 + 4 * D, {"cola"}), (T0 + 9 * D, {"cider"})]
        f = lg.rows(orders, T0 + 12 * D)
        self.assertEqual(f["cider"]["item"], f["cola"]["item"])           # 상품군 특징은 proxy 것
        self.assertEqual(f["cider"]["popularity"], f["cola"]["popularity"])
        self.assertEqual(f["pepsi"]["item"], f["cola"]["item"])           # 펩시도 콜라 상품군 (이력은 없음)
        self.assertEqual((f["cider"]["cnt"], f["cider"]["last_gap"], f["cider"]["days_since"]), (2.0, 1.0, 3.0))  # 이력은 자기 것
        self.assertEqual((f["cola"]["cnt"], f["cola"]["last_gap"], f["cola"]["days_since"]), (1.0, 2.0, 8.0))
        self.assertEqual(f["cola"]["user_mapped_per_order"], (2 + 1 + 1) / 3)   # 상품군 단위 (사이다 = 콜라 상품군)

    @unittest.skipUnless(HAS_LGBM, "lightgbm 없음")
    def test_proxy_basket_features(self):
        lg = LGBMHome.load()
        self.assertEqual(lg.basket_features("pepero", ["snack_bag"]), lg.basket_features("choco_box", ["snack_bag"]))
        # 같은 상품군을 담음: 장바구니에서 뺌 (학습 때 후보 상품군은 장바구니에 없었음)
        self.assertEqual(lg.basket_features("cider", ["cola"]), lg.basket_features("cider", []))
        self.assertEqual(lg.basket_features("cider", ["cola"], "fill"), lg.basket_features("cider", [], "fill"))
        self.assertEqual(lg.basket_features("cola", ["cider", "orange_soda"]), lg.basket_features("cola", ["orange_soda"]))

    @unittest.skipUnless(HAS_LGBM, "lightgbm 없음")
    def test_tie_between_proxy_and_original(self):
        """이력이 없어 특징이 같으면 점수도 같음 → 인기도(같음) → 재고 → 상품 id"""
        lg = LGBMHome.load()
        orders = [(T0, {"bread"}), (T0 + 5 * D, {"bread"})]
        sc = lg.score(orders, T0 + 9 * D)
        self.assertEqual(sc["cider"][0], sc["cola"][0])
        stock = {"cider": 2, "cola": 7}
        rec = Recommender(stock_fn=lambda p: stock.get(p, 5))
        order = [p for p in rec.lgbm_order(sc) if p in ("cider", "cola")]
        self.assertEqual(order, ["cola", "cider"])                         # 재고 많은 쪽
        stock.update(cider=9)
        self.assertEqual([p for p in rec.lgbm_order(sc) if p in ("cider", "cola")], ["cider", "cola"])
        stock.update(cider=7)
        self.assertEqual([p for p in rec.lgbm_order(sc) if p in ("cider", "cola")], ["cider", "cola"])   # 같으면 id 순


class FakeLGBM:
    """점수를 정해 둔 LGBM (R 끼워 넣기 테스트)"""
    group = {p: p for p in ("milk_pack", "bread", "cola", "yogurt")}
    proxy = {}

    def __init__(self, scores):
        self.scores = scores

    def score(self, orders, now=None, exclude=(), **k):
        return {p: (s, {"R": r, "cnt": 1.0 if r else 0.0, "last_gap": 1.0 if r else NAN_, "days_since": 1.0,
                        "due_ratio": NAN_, "popularity": 0.1})
                for p, (s, r) in self.scores.items() if p not in exclude}


NAN_ = float("nan")


class RInsertTest(unittest.TestCase):
    def home(self, counts, n):
        lg = FakeLGBM({"milk_pack": (3.0, 0.5), "bread": (2.0, 0.25), "cola": (1.0, 0.0), "yogurt": (0.5, 0.0)})
        rec = Recommender(home_model="lgbm", lgbm=lg, orders_fn=lambda c: [(T0, set(counts))])
        return rec.home(history={"n_orders": n, "counts": counts, "last": {}}, customer_id="u", now=T0 + D)[:3]

    def test_higher_r_replaces_lowest_r_l(self):
        items = self.home({"milk_pack": 2, "bread": 1, "pineapple": 2}, 4)   # pineapple R 0.5 > cola R 0
        self.assertEqual([it["id"] for it in items], ["milk_pack", "bread", "pineapple"])
        self.assertEqual(items[2]["algo"], "R")

    def test_lower_r_does_not_replace(self):
        items = self.home({"milk_pack": 4, "bread": 4, "pineapple": 1}, 4)
        lg = [it["id"] for it in items]
        self.assertNotIn("pineapple", lg[:2])
        self.assertEqual(lg[:2], ["milk_pack", "bread"])

    def test_equal_r_does_not_replace(self):
        lg = FakeLGBM({"milk_pack": (3.0, 0.5), "bread": (2.0, 0.5), "cola": (1.0, 0.5)})
        rec = Recommender(home_model="lgbm", lgbm=lg, orders_fn=lambda c: [(T0, {"pineapple"})])
        items = rec.home(history={"n_orders": 2, "counts": {"milk_pack": 1, "bread": 1, "cola": 1, "pineapple": 1},
                                  "last": {}}, customer_id="u", now=T0 + D)[:3]
        self.assertEqual([it["algo"] for it in items], ["L", "L", "L"])


def tearDownModule():
    shutil.rmtree(TMP, True)


if __name__ == "__main__":
    unittest.main()
