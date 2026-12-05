"""장바구니 밴딧 (pickup/rec_bandit.py, PICKUP_REC_CART_MODE=bandit) 테스트 — 임시 폴더, 로봇 명령은 기록만

- LinUCB: 오프라인 bandit_loop.LinUCB 와 같은 입력이면 같은 θ · 같은 선택, warm_start.json 내용
- 특징 · 보상(새 상품 판정) · 노출 하나는 한 번만 업데이트 · 30분 미사용 마감 · 학습 끔 + ε 0 (시연)
- LightGBM 없는 환경: D 를 빼고 동작
- 서비스 · API: 로그인 → 담기 → 클릭 → 주문 → bandit_state 바뀜, 관리자 조회 · 초기화
- CART_MODE=A: 장바구니 추천 · rec_events 기록이 예전과 같음 (밴딧 칸은 NULL)
"""
import json
import random
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import isolate_env  # noqa: E402,F401  (맨 먼저)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup import history as hist_mod  # noqa: E402
from pickup import rec_bandit as rb  # noqa: E402
from pickup.config import BANDIT_WARM_FILE, RUNTIME  # noqa: E402
from pickup.history import CustomerHistory  # noqa: E402

try:
    import numpy as np
except ImportError:                    # 오프라인 비교만 건너뜀
    np = None

DAY = 86400.0


def _clear_runtime():
    for f in Path(RUNTIME).glob("*"):
        if f.is_file():
            f.unlink()


class FakeRec:
    """for_basket 만 있는 팔 (고정 목록)"""
    def __init__(self, pids):
        self.pids = pids

    def for_basket(self, basket, customer_id=None, now=None):
        return [{"id": p, "algo": "S"} for p in self.pids if p not in basket]


class FakeRobot:
    mode = "mock"

    def __init__(self):
        self.sent = []

    def send_order(self, oid, items, source="web", stock=None, plan=None): self.sent.append(("order", oid, items))
    def send_choice(self, data): pass
    def request_scan(self): pass
    def send_pickup(self, oid, code): pass
    def send_bag(self, data): pass


# ------------------------------------------------------------------ LinUCB
class LinUCBTest(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy 없음")
    def test_same_theta_and_choice_as_offline(self):
        from pickup.analytics import bandit_loop as bl
        arms = list(rb.ARMS)
        rng = np.random.default_rng(0)
        X = np.column_stack([np.ones(300), rng.integers(0, 2, 300), rng.random((300, 4))])
        off = bl.LinUCB(arms, X, alpha=0.2, lam=3.5)
        web = rb.LinUCB(arms, alpha=0.2, lam=3.5)
        for i in range(300):
            k = int(rng.integers(len(arms)))
            imp, clk, new = int(rng.integers(1, 10)), int(rng.integers(0, 3)), int(rng.integers(0, 2))
            off.update(i, k, clk, new, imp)
            web.update(arms[k], list(X[i]), clk / imp, new / imp)
        for k, a in enumerate(arms):
            np.testing.assert_allclose(web.theta(a), off.theta[k], atol=1e-9)
        for i in range(300):
            m, s = off._mean_sd(X[i])
            want = arms[int(np.argmax(m + 0.2 * s))]
            got, p, sc = web.select(list(X[i]), random.Random(i), eps=0.0)
            self.assertEqual(got, want)
            self.assertEqual(p, 1.0)
            self.assertAlmostEqual(sc[got][2], float((m + 0.2 * s).max()), places=9)

    def test_warm_start_file_is_only_matrices(self):
        w = json.loads(Path(BANDIT_WARM_FILE).read_text(encoding="utf-8"))
        self.assertEqual(set(w), {"version", "policy", "arms", "features", "scale", "ridge", "alpha", "lam", "reward",
                                  "A", "b_click", "b_new", "n_updates", "theta_check", "source"})
        self.assertEqual(w["arms"], list(rb.ARMS))
        self.assertEqual(w["features"], rb.FEATURES)
        self.assertEqual(set(w["source"]), {"prior_customers", "warm_passes", "note"})
        for a in w["arms"]:
            self.assertEqual([len(r) for r in w["A"][a]], [6] * 6)
            self.assertEqual(len(w["b_click"][a]), 6)
            self.assertEqual(len(w["b_new"][a]), 6)
        m = rb.LinUCB.from_warm(w, lam=w["lam"])
        for a in w["arms"]:
            for got, want in zip(m.theta(a), w["theta_check"][a]):
                self.assertAlmostEqual(got, want, places=9)

    def test_epsilon_propensity(self):
        m = rb.LinUCB(["A", "B"])
        m.update("A", [1, 0, 0, 0, 0, 0], 1.0, 0.0)       # A 가 확실히 좋음
        x = [1, 0, 0, 0, 0, 0]
        arm, p, _ = m.select(x, random.Random(0), eps=0.0)
        self.assertEqual((arm, p), ("A", 1.0))
        seen = {}
        for s in range(200):
            arm, p, _ = m.select(x, random.Random(s), eps=0.5)
            seen[arm] = p
        self.assertAlmostEqual(seen["A"], 0.5 + 0.25)      # (1-ε) + ε/2
        self.assertAlmostEqual(seen["B"], 0.25)            # ε/2

    def test_features(self):
        now = 100 * DAY
        orders = [(90 * DAY, {"cola", "water"}), (95 * DAY, {"cola"}), (98 * DAY, {"cola", "bread", "egg_pack"})]
        x = rb.features(orders, now)
        # n = 2 (상품 1개 주문은 뺌), avg = 2.5, cola 2/2, 지난 주문(95일 주문 포함) 뒤 2일
        self.assertEqual(x[:2], [1.0, 1.0])
        self.assertAlmostEqual(x[2], __import__("math").log1p(2) / 3)
        self.assertAlmostEqual(x[3], 2.5 / 5)
        self.assertAlmostEqual(x[4], 1.0)
        self.assertAlmostEqual(x[5], 2 / 30)
        self.assertEqual(rb.features([], now), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(rb.features([(0.0, {"a", "b"})], 1000 * DAY)[5], 1.0)        # 30일에서 자름


# ------------------------------------------------------------------ 세션 · 보상
class EpisodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "h.db"
        self.hist = CustomerHistory(self.path)                       # rec_events (+ arm, episode_id) 테이블
        self.hist.record_order("kim", 1, "u1", {"cola": 1, "water": 1}, purchased_at=1000.0)
        self.now = [1000.0 + DAY]
        self.orders = {"kim": [(1000.0, {"cola", "water"})]}

    def tearDown(self):
        self.bandit.db.close()
        self.hist.db.close()
        self.tmp.cleanup()

    def make(self, learn=True, eps=0.0, arms=("A", "B"), warm=None):
        recs = {a: FakeRec(["cola", "bread", "egg_pack"]) for a in arms}
        self.bandit = rb.CartBandit(self.path, recs, lambda cid: self.orders.get(cid, []), eps=eps, learn=learn, warm=warm,
                                    lam=3.5, idle_min=30, clock=lambda: self.now[0], rng=random.Random(1), log=lambda *a: None)
        return self.bandit

    def serve(self, b, cid="kim", basket=("water",)):
        items, info = b.serve(cid, list(basket), now=self.now[0])
        rid = f"r{self.now[0]}"
        self.hist.log_events([{"customer_id": cid, "rec_id": rid, "slot": "cart", "algo": "S", "product_id": it["id"],
                               "rank": i + 1, "event": "impression", **info} for i, it in enumerate(items)])
        return items, info, rid

    def test_reward_new_item_and_update_once(self):
        b = self.make()
        items, info, rid = self.serve(b)
        self.assertEqual([it["id"] for it in items], ["cola", "bread", "egg_pack"])
        arm = info["arm"]
        n0 = b.model.n[arm]
        self.assertEqual(b.click("kim", rid, "cola"), info)               # 산 적 있음 → 새 상품 아님
        b.click("kim", rid, "bread")                                       # 새 상품
        b.click("kim", rid, "bread")                                       # 같은 상품 두 번째 → 보상에 안 넣음
        self.assertIsNone(b.click("kim", rid, "tuna_can"))                 # 노출 안 된 상품
        self.assertIsNone(b.click("lee", rid, "cola"))                     # 다른 손님
        self.serve(b, basket=("water", "cola"))                            # 같은 세션 (팔 고정): 노출 +2
        self.assertTrue(b.close_customer("kim", "order"))
        ep = b.db.execute("SELECT * FROM bandit_episodes").fetchone()
        self.assertEqual((ep["imp"], ep["clk"], ep["new_clk"], ep["status"], ep["learned"]), (5, 2, 1, "closed", 1))
        self.assertAlmostEqual(ep["reward"], (2 + 3.5 * 1) / 5)
        self.assertEqual(json.loads(ep["known_json"]), ["cola", "water"])
        self.assertEqual(b.model.n[arm], n0 + 1)
        # 다시 마감 · 마감 뒤 클릭 → 업데이트 없음
        self.assertFalse(b.close_customer("kim", "order"))
        b.click("kim", rid, "egg_pack")
        self.assertFalse(b._close(ep, "order", self.now[0]))
        self.assertEqual(b.model.n[arm], n0 + 1)
        # 저장된 상태가 다시 켜도 같음
        st = b.db.execute("SELECT n_updates, b_json FROM bandit_state WHERE arm=?", (arm,)).fetchone()
        self.assertEqual(st["n_updates"], n0 + 1)
        b2 = rb.CartBandit(self.path, {"A": FakeRec([]), "B": FakeRec([])}, lambda c: [], log=lambda *a: None)
        self.assertEqual(b2.model.theta(arm), b.model.theta(arm))
        b2.db.close()

    def test_idle_closes_with_zero_reward(self):
        b = self.make()
        _, info, _ = self.serve(b)
        self.now[0] += 31 * 60                                             # 31분 뒤 다음 장바구니 추천
        _, info2, _ = self.serve(b)
        self.assertNotEqual(info["episode_id"], info2["episode_id"])
        ep = b.db.execute("SELECT * FROM bandit_episodes WHERE id=?", (info["episode_id"],)).fetchone()
        self.assertEqual((ep["status"], ep["close_reason"], ep["reward"], ep["learned"]), ("closed", "idle", 0.0, 1))
        self.now[0] += 31 * 60
        self.assertEqual(b.sweep(), 1)                                     # 관리자 조회 때도 정리
        self.assertEqual(b.sweep(), 0)

    def test_demo_mode_no_learning_no_random(self):
        b = self.make(learn=False, eps=0.0, warm=rb.load_warm())   # 시연은 사전 학습 값으로 (시작값 0 이면 팔이 모두 동점 → 무작위)
        before = {a: b.model.arm_dict(a) for a in b.model.arms}
        arms = set()
        for i in range(5):
            _, info, rid = self.serve(b)
            b.click("kim", rid, "bread")
            b.close_customer("kim")
            arms.add(info["arm"])
        self.assertEqual(len(arms), 1)                                     # 같은 손님 → 항상 같은 팔
        self.assertEqual({a: b.model.arm_dict(a) for a in b.model.arms}, before)
        rows = b.db.execute("SELECT propensity, learned, status FROM bandit_episodes").fetchall()
        self.assertTrue(all((r["propensity"], r["learned"], r["status"]) == (1.0, 0, "closed") for r in rows))

    def test_reset_returns_to_warm(self):
        w = rb.load_warm()
        b = self.make(warm=w)
        _, info, rid = self.serve(b)
        b.click("kim", rid, "bread")
        b.close_customer("kim")
        n_warm = w["n_updates"][info["arm"]]
        self.assertEqual(b.model.n[info["arm"]], n_warm + 1)
        b.reset()
        self.assertEqual(b.model.n[info["arm"]], n_warm)
        st = b.db.execute("SELECT n_updates FROM bandit_state WHERE arm=?", (info["arm"],)).fetchone()[0]
        self.assertEqual(st, n_warm)


# ------------------------------------------------------------------ LightGBM 없음
class NoLightGBMTest(unittest.TestCase):
    def test_arms_without_lightgbm(self):
        with mock.patch("pickup.rec_lgbm.LGBMHome.load", return_value=None):
            recs, missing = rb.make_arms(lambda p: 5, lambda c: [], log=lambda *a: None)
        self.assertNotIn("D", recs)
        self.assertEqual(missing, {"D": "LightGBM 없음"})
        self.assertEqual(set(recs), {"A", "B", "C", "A+newpop", "R+newpop"})
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / "h.db"
        h = CustomerHistory(path)
        b = rb.CartBandit(path, recs, lambda c: [], missing=missing, warm=rb.load_warm(), eps=1.0,
                          rng=random.Random(0), log=lambda *a: None)
        picked = set()
        for i in range(60):                                                # ε=1: 고를 수 있는 팔에서만 무작위
            items, info = b.serve(f"c{i}", ["cola"])
            picked.add(info["arm"])
            self.assertTrue(items)
        self.assertNotIn("D", picked)
        self.assertEqual(picked, set(recs))
        st = {r["arm"]: r for r in b.stats()["arms"]}
        self.assertEqual((st["D"]["available"], st["D"]["why"]), (False, "LightGBM 없음"))
        b.db.close()
        h.db.close()
        tmp.cleanup()

    def test_open_session_on_missing_arm_is_closed(self):
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / "h.db"
        h = CustomerHistory(path)
        b = rb.CartBandit(path, {"D": FakeRec(["cola"])}, lambda c: [], log=lambda *a: None)
        b.serve("kim", ["water"])                                          # D 세션 열림
        b.db.close()
        b2 = rb.CartBandit(path, {"A": FakeRec(["bread"])}, lambda c: [], log=lambda *a: None)   # 다시 켰더니 D 없음
        items, info = b2.serve("kim", ["water"])
        self.assertEqual((info["arm"], items[0]["id"]), ("A", "bread"))
        r = b2.db.execute("SELECT close_reason FROM bandit_episodes WHERE arm='D'").fetchone()
        self.assertEqual(r["close_reason"], "arm_unavailable")
        b2.db.close()
        h.db.close()
        tmp.cleanup()


# ------------------------------------------------------------------ 서비스 · API
def _service(mode):
    from pickup.service import PickupService
    _clear_runtime()
    with mock.patch("pickup.service.REC_CART_MODE", mode):
        svc = PickupService(expire_min=30)
    svc.robot = FakeRobot()
    return svc


def _client(svc):
    from fastapi.testclient import TestClient
    from pickup.api import create_app
    return TestClient(create_app(svc))


def _login(c, user, pw):
    r = c.post("/api/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


class ServiceBanditTest(unittest.TestCase):
    def setUp(self):
        self.svc = _service("bandit")
        self.svc.bandit.eps = 0.0
        hist_mod.seed(self.svc.history, heavy=True)
        for u in ("user2", "user3", "user4"):
            self.svc.accounts.set_user(u, "user1234", "user")
        self.c = _client(self.svc)

    def tearDown(self):
        self.svc.bandit.db.close()

    def test_demo_customers_get_expected_arms(self):
        got = {}
        for u in ("user1", "user2", "user3", "user4"):
            r = self.c.get("/api/recommend?basket=cola", headers=_login(self.c, u, "user1234")).json()
            got[u] = r["arm"]
            self.assertEqual(len(r["items"]), 3)
        self.assertEqual(got, {"user1": "A+newpop", "user2": "A+newpop", "user3": "A+newpop", "user4": "B"})
        guest = self.c.get("/api/recommend?basket=cola").json()             # 비회원: A, 팔 표시 없음
        self.assertNotIn("arm", guest)
        self.assertEqual([it["id"] for it in guest["items"]],
                         [it["id"] for it in self.svc.rec.for_basket(["cola"])])

    def test_login_cart_click_order_updates_state(self):
        h = _login(self.c, "user1", "user1234")
        r1 = self.c.get("/api/recommend?basket=cola", headers=h).json()
        arm = r1["arm"]
        pid = r1["items"][0]["id"]
        self.c.post("/api/rec_event", headers=h, json={"event": "click", "slot": "cart", "product_id": pid,
                                                       "algo": r1["items"][0]["algo"], "rec_id": r1["rec_id"], "rank": 1})
        r2 = self.c.get(f"/api/recommend?basket=cola,{pid}", headers=h).json()
        self.assertEqual(r2["arm"], arm)                                    # 같은 세션 → 같은 팔
        n0 = self.svc.bandit.model.n[arm]
        before = self.svc.bandit.db.execute("SELECT b_json FROM bandit_state WHERE arm=?", (arm,)).fetchone()[0]
        o = self.c.post("/api/order", headers=h, json={"items": {"cola": 1, pid: 1}}).json()
        self.assertIn("order_id", o)
        st = self.svc.bandit.db.execute("SELECT b_json, n_updates FROM bandit_state WHERE arm=?", (arm,)).fetchone()
        self.assertEqual(st["n_updates"], n0 + 1)
        self.assertNotEqual(st["b_json"], before)
        ep = self.svc.bandit.db.execute("SELECT * FROM bandit_episodes").fetchone()
        self.assertEqual((ep["status"], ep["close_reason"], ep["clk"], ep["imp"]),
                         ("closed", "order", 1, len(r1["items"]) + len(r2["items"])))
        # rec_events 에 팔 · 세션이 같이 남음 (노출 · 클릭)
        rows = self.svc.history.db.execute("SELECT event, arm, episode_id FROM rec_events WHERE slot='cart'").fetchall()
        self.assertTrue(rows and all((r["arm"], r["episode_id"]) == (arm, ep["id"]) for r in rows))
        self.assertIn("click", {r["event"] for r in rows})
        # 관리자 조회 · 초기화
        admin = _login(self.c, "admin", "admin1234")
        self.assertEqual(self.c.get("/api/bandit", headers=h).status_code, 403)
        s = self.c.get("/api/bandit", headers=admin).json()
        row = {a["arm"]: a for a in s["arms"]}[arm]
        self.assertEqual((row["sessions"], row["clk"], row["learned"]), (1, 1, 1))
        self.assertEqual(self.c.post("/api/bandit/reset", headers=h).status_code, 403)
        self.assertTrue(self.c.post("/api/bandit/reset", headers=admin).json()["ok"])
        self.assertEqual(self.svc.bandit.model.n[arm], n0)


class CartModeATest(unittest.TestCase):
    """밴딧을 켜지 않으면(기본 A) 장바구니 추천 · rec_events 기록이 예전과 같음"""

    def test_same_items_and_events_as_before(self):
        svc = _service("A")
        self.assertIsNone(svc.bandit)
        hist_mod.seed(svc.history, heavy=True)
        svc.accounts.set_user("user4", "user1234", "user")
        c = _client(svc)
        from pickup.recommender import Recommender
        from pickup.rec_lgbm import user_orders
        ref = Recommender(stock_fn=svc.store.stock, orders_fn=lambda cid: user_orders(svc.history, cid))  # 예전 서비스와 같은 생성
        self.assertEqual(ref.cart_mode, "A")
        cases = [(None, "cola"), ("user1", "cola"), ("user1", "milk_pack,cereal"), ("user4", "bread"), (None, "tuna_can,water")]
        want_rows = []
        for user, basket in cases:
            h = _login(c, user, "user1234") if user else {}
            r = c.get(f"/api/recommend?basket={basket}", headers=h).json()
            self.assertNotIn("arm", r)
            with svc.store.lock:
                expect = ref.for_basket(basket.split(","), customer_id=user)
            self.assertEqual(r["items"], expect)
            want_rows += [(user, r["rec_id"], "cart", it["algo"], it["id"], i + 1, "impression", None, "mock", None, None)
                          for i, it in enumerate(r["items"])]
            if r["items"] and user:
                c.post("/api/rec_event", headers=h, json={"event": "click", "slot": "cart", "product_id": r["items"][0]["id"],
                                                          "algo": r["items"][0]["algo"], "rec_id": r["rec_id"], "rank": 1})
                want_rows.append((user, r["rec_id"], "cart", r["items"][0]["algo"], r["items"][0]["id"], 1, "click",
                                  None, "mock", None, None))
        rows = svc.history.db.execute("SELECT customer_id, rec_id, slot, algo, product_id, rank, event, order_id, source,"
                                      " arm, episode_id FROM rec_events ORDER BY id").fetchall()
        self.assertEqual([tuple(r) for r in rows], want_rows)
        tables = {r[0] for r in sqlite3.connect(str(Path(RUNTIME) / "customer_history.db"))
                  .execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertNotIn("bandit_episodes", tables)                         # 밴딧 표도 만들지 않음


if __name__ == "__main__":
    unittest.main()
