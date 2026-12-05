"""추천 방식 밴딧 테스트 (pickup/bandit.py · pickup/analytics/bandit_sim.py) — Instacart 원본 · lightgbm 없이

실행: cd pickup_web && python3 -m pytest tests/test_bandit.py -v
"""
import os
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import isolate_env  # noqa: E402,F401  (맨 먼저 — 실제 data/runtime 을 건드리지 않게)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pickup.bandit import BetaBandit  # noqa: E402


class BetaBanditTest(unittest.TestCase):
    def test_update_and_mean(self):
        b = BetaBandit(["A", "B"])
        b.update("A", 3, 7)
        self.assertEqual(b.params("A"), (4.0, 8.0))
        self.assertAlmostEqual(b.mean("A"), 4 / 12)
        self.assertEqual(b.params("B"), (1.0, 1.0))
        with self.assertRaises(KeyError):
            b.update("Z", 1, 0)
        with self.assertRaises(ValueError):
            b.update("A", -1, 0)

    def test_groups_are_separate(self):
        b = BetaBandit(["A", "B"])
        b.update("A", 5, 0, group="long")
        self.assertEqual(b.params("A", "long"), (6.0, 1.0))
        self.assertEqual(b.params("A", "short"), (1.0, 1.0))
        self.assertEqual(b.params("A"), (1.0, 1.0))

    def test_prior(self):
        b = BetaBandit(["A", "B"], prior={"A": (6, 96)})
        self.assertEqual(b.params("A"), (6.0, 96.0))
        self.assertEqual(b.params("B"), (1.0, 1.0))

    def test_discount_shrinks_old_counts(self):
        b = BetaBandit(["A", "B"], discount=0.5)
        b.update("A", 4, 4)
        b.update("B", 2, 0)                        # A 기록이 반으로
        self.assertEqual(b.counts()["A"], [2.0, 2.0])
        self.assertEqual(b.counts()["B"], [2.0, 0.0])
        with self.assertRaises(ValueError):
            BetaBandit(["A"], discount=0)

    def test_save_load_roundtrip(self):
        b = BetaBandit(["A", "B"], policy="epsilon", prior={"B": (2, 3)}, discount=0.99, epsilon=0.2)
        b.update("A", 1, 2, group="new")
        b.update("B", 3, 4)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub" / "bandit.json"
            b.save(p)
            c = BetaBandit.load(p)
            self.assertFalse(p.with_suffix(".json.tmp").exists())
        self.assertEqual(c.to_dict(), b.to_dict())
        d = b.to_dict()
        d["arms"] = ["B", "C"]                    # 팔이 바뀌면: 없어진 A 기록은 버리고 새 C 는 prior 에서
        c = BetaBandit.from_dict(d)
        self.assertEqual(c.params("B"), (5.0, 7.0))
        self.assertEqual(c.params("C"), (1.0, 1.0))

    def test_select_restricted_arms(self):
        b = BetaBandit(["A", "B", "C"], policy="uniform")
        rng = random.Random(0)
        self.assertEqual({b.select(rng, arms=["C"]) for _ in range(20)}, {"C"})

    def _converge(self, policy):
        p = {"A": 0.03, "B": 0.06, "C": 0.045}
        b = BetaBandit(list(p), policy=policy, epsilon=0.1)
        rng = random.Random(42)
        picks = []
        for _ in range(4000):
            a = b.select(rng)
            s = sum(rng.random() < p[a] for _ in range(3))     # 주문 1건 = 카드 3장
            b.update(a, s, 3 - s)
            picks.append(a)
        return picks[-1000:].count("B") / 1000

    def test_thompson_finds_best_arm(self):
        self.assertGreater(self._converge("thompson"), 0.8)

    def test_epsilon_greedy_finds_best_arm(self):
        self.assertGreater(self._converge("epsilon"), 0.7)

    def test_uniform_stays_uniform(self):
        self.assertLess(abs(self._converge("uniform") - 1 / 3), 0.06)


def fake_customers(n=6, seed=1):
    """load_customers() 형식 손님 (실제 상품 id). 이력 0 · 짧음 · 김 이 섞이게"""
    rnd = random.Random(seed)
    pool = ["cola", "snack_bag", "milk_pack", "bread", "cup_ramen", "water", "yogurt", "cookie", "juice", "nuts"]
    out = []
    for u in range(1, n + 1):
        fav = rnd.sample(pool, 4)
        n_hist = [0, 2, 6][u % 3]
        hist = [{"dow": rnd.randint(0, 6), "hour": rnd.randint(9, 20), "gap": 7.0, "num": k + 1,
                 "items": rnd.sample(fav, 2 + rnd.randint(0, 1))} for k in range(n_hist)]
        target = {"dow": rnd.randint(0, 6), "hour": rnd.randint(9, 20), "gap": 5.0, "num": n_hist + 1,
                  "items": fav[:2] + rnd.sample(pool, 2)}
        target["items"] = list(dict.fromkeys(target["items"]))
        out.append({"user_id": 900000 + u, "target": target, "history": hist,
                    "gaps_after": [7.0] * max(n_hist - 1, 0) + ([5.0] if n_hist else [])})
    return out


class SimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pickup.analytics import bandit_sim as bs
        cls.bs = bs
        cls.cs = fake_customers()
        cls.arms = bs.ArmSet(use_lgbm=False, log=lambda *a: None)
        cls.table = bs.build_table(cls.cs, cls.arms, log=lambda *a: None)

    def test_table_shape_and_groups(self):
        t = self.table
        self.assertEqual(len(t["ctx"]), len(self.cs))
        self.assertEqual(set(t["home"]), {"R", "POP"})                     # lightgbm 없이 → LGBM 빠짐
        self.assertNotIn("D", t["cart"])
        self.assertEqual({c["home_group"] for c in t["ctx"]}, {"new", "short", "long"})
        for part in ("home", "cart"):
            for rows in t[part].values():
                for r in rows:
                    self.assertLessEqual(r["clk"], r["imp"])
                    self.assertLessEqual(r["new_clk"], r["clk"])

    def test_new_customer_home_arms_identical(self):
        for i, c in enumerate(self.table["ctx"]):
            if c["n"] == 0:
                self.assertEqual(self.table["home"]["R"][i], self.table["home"]["POP"][i])

    def test_fixed_policy_reward_equals_arm_total(self):
        bs = self.bs
        order = bs.order_sequence(self.cs, 1)
        r = bs.simulate(self.table, "cart_click", bs.Fixed("A"), order, 1)
        self.assertEqual(r["reward"], sum(x["clk"] for x in self.table["cart"]["A"]))
        best = r["best_arm"]
        self.assertEqual(r["regret"], sum(x["clk"] for x in self.table["cart"][best]) - r["reward"])
        self.assertGreaterEqual(r["regret"], 0)

    def test_all_policies_run(self):
        bs = self.bs
        for exp in bs.EXPS:
            part, key, lam = bs.EXPS[exp]
            prior = None if lam else bs.prior_from_table(self.table, part, key)
            for name, make in bs.policy_specs(list(self.table[part]), exp, prior):
                r = bs.simulate(self.table, exp, make(self.table["ctx"]), bs.order_sequence(self.cs, 2), 2)
                self.assertEqual(sum(r["picks"].values()), len(self.cs), name)

    def test_lambda_reward_and_group_oracle(self):
        bs = self.bs
        r = self.table["cart"]["A"][0]
        self.assertEqual(bs.reward("cart_lam3", r), r["clk"] + 3 * r["new_clk"])
        self.assertEqual(bs.reward("cart_new", r), r["new_clk"])
        hs = bs.hindsight(self.table, "cart_click")
        self.assertGreaterEqual(hs["group_oracle"], max(v["reward"] for v in hs["all"].values()))

    def test_same_clicks_as_web_replay(self):
        """메모리 재생 보상표 == 실제 웹 코드 재생 (replay(), 첫 화면 R · 장바구니 A)"""
        from pickup.analytics import Analytics  # noqa: F401
        from pickup.analytics.replay import replay
        from pickup.config import RUNTIME
        from pickup.service import PickupService
        shutil.rmtree(RUNTIME, ignore_errors=True)
        os.makedirs(RUNTIME, exist_ok=True)
        svc = PickupService(expire_min=30)
        svc.rec.home_model, svc.rec.cart_mode, svc.rec.newitem_mode = "r", "A", "sc"
        replay(svc, self.cs, days=30, seed=5, log=lambda *a: None, keep_gaps=True)
        rows = svc.analytics.db.query(
            "SELECT slot, SUM(event='impression') AS imp, SUM(event='click') AS clk FROM rec_events GROUP BY slot")
        web = {r["slot"]: (r["imp"], r["clk"]) for r in rows}
        mem_home = (sum(r["imp"] for r in self.table["home"]["R"]), sum(r["clk"] for r in self.table["home"]["R"]))
        mem_cart = (sum(r["imp"] for r in self.table["cart"]["A"]), sum(r["clk"] for r in self.table["cart"]["A"]))
        self.assertEqual(web["home"], mem_home)
        self.assertEqual(web["cart"], mem_cart)
        self.assertGreater(mem_home[1], 0)


if __name__ == "__main__":
    unittest.main()
