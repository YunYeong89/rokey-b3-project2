"""장바구니 칸3 '새 상품 칸' 테스트 (pickup/rec_newitem.py, NEWITEM_MODE)

실행: cd pickup_web && python3 -m unittest tests.test_rec_newitem -v
특징 일치: 06번 노트북의 score_table / maxpool / cosine_to 를 numpy 로 그대로 옮긴 참조 함수와 웹 특징이 1e-5 안으로 같은지
"""
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import isolate_env  # noqa: E402,F401  (맨 먼저 — 실제 data/runtime · plan_log.jsonl 을 건드리지 않게)
TMP = tempfile.mkdtemp(prefix="pickup_newitem_test_")
os.environ.setdefault("PICKUP_RUNTIME_DIR", TMP)
os.environ.setdefault("PACKING_RESULTS_DIR", str(Path(TMP) / "no_packing_results"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from pickup import rec_lgbm  # noqa: E402
from pickup.config import CROSS_FILE, HYBRID_FILE, SAME_FILE  # noqa: E402
from pickup.rec_newitem import NEWITEM_DIR, NewItemRanker  # noqa: E402
from pickup.recommender import Recommender  # noqa: E402

try:
    import lightgbm  # noqa: F401
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

D = 86400
T0 = 1_700_000_000.0


# ------------------------------------------------------------------ 노트북 참조 (06 cell 3 · 8 을 그대로)
def notebook_tables():
    hy = json.loads(Path(HYBRID_FILE).read_text(encoding="utf-8"))
    spec = json.loads((NEWITEM_DIR / "newitem_features.json").read_text(encoding="utf-8"))
    ids = spec["item_ids"]
    m = len(ids)
    aisle = hy["item_aisle"]
    MIN_COUNT, S_SCOPE, C_SCOPE, LIFT_WEIGHT = 200, "aisles_1_5", "aisles_2_5", .5

    def pair_scores(rows, scope):
        out = {}
        for r in rows:
            if r["scope"] == scope and r["observed"] and r["count"] >= MIN_COUNT:
                out[(r["source"], r["target"])] = (1 - LIFT_WEIGHT) * r["confidence"] + LIFT_WEIGHT * (1 - 1 / max(r["lift"], 1))
        return out
    same_rows = json.loads(Path(SAME_FILE).read_text(encoding="utf-8"))
    cross_rows = json.loads(Path(CROSS_FILE).read_text(encoding="utf-8"))
    s_pairs, c_pairs = pair_scores(same_rows, S_SCOPE), pair_scores(cross_rows, C_SCOPE)
    lift_lookup = {(r["source"], r["target"]): r["lift"] for r in cross_rows
                   if r["scope"] == C_SCOPE and r["observed"] and r["count"] >= MIN_COUNT}
    sm = np.zeros((m, m)); cm = sm.copy(); se = sm.copy(); ce = sm.copy(); lv = sm.copy(); same = sm.copy()
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if a == b:
                continue
            if aisle[a] == aisle[b]:
                same[i, j] = 1
                if (a, b) in s_pairs:
                    sm[i, j] = s_pairs[a, b]; se[i, j] = 1
            else:
                if (aisle[a], aisle[b]) in c_pairs:
                    cm[i, j] = c_pairs[aisle[a], aisle[b]]; ce[i, j] = 1
                lv[i, j] = lift_lookup.get((aisle[a], aisle[b]), 0)
    vec = json.loads((NEWITEM_DIR / "item_vectors.json").read_text(encoding="utf-8"))
    E = np.array([vec["vectors"][x] for x in ids], dtype=float)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    sim = E @ E.T
    np.fill_diagonal(sim, 0)
    new_pop = json.loads((NEWITEM_DIR / "item_new_pop.json").read_text(encoding="utf-8"))
    pop = np.array([hy["popularity"][x] for x in ids])
    return dict(ids=ids, m=m, sm=sm, cm=cm, se=se, ce=ce, lv=lv, same=same, E=E, sim=sim, pop=pop,
                item_new_pop=np.array([new_pop[x] for x in ids]), features=spec["features"])


def maxpool(mask, M, m):                       # 노트북 그대로
    out = np.zeros((len(mask), m))
    for i in range(m):
        out = np.maximum(out, np.where(mask[:, i, None], M[i], 0))
    return out


def cosine_to(vecs, E):                        # 노트북 그대로
    v = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
    return v @ E.T


def score_table(t, b, r, user):
    """노트북 score_table: b (n, m) bool 장바구니, r (n, m) R, user = [{n_prior, new_rate, dsp, dow, hour}]"""
    n, m = b.shape
    rs = np.maximum(r.sum(1, keepdims=True), 1e-9)
    den = b.sum(1)[:, None]
    full = lambda v: np.broadcast_to(np.asarray(v, dtype=float)[:, None], (n, m))  # noqa: E731
    return dict(item=np.broadcast_to(np.arange(m), (n, m)), popularity=np.broadcast_to(t["pop"], (n, m)),
                item_new_pop=np.broadcast_to(t["item_new_pop"], (n, m)),
                S=(b @ t["sm"]) / den, C=(b @ t["cm"]) / den, S_evidence=b @ t["se"], C_evidence=b @ t["ce"],
                lift_max=maxpool(b, t["lv"], m), same_aisle_in_basket=b @ t["same"], basket_size=full(b.sum(1)),
                hist_S=(r @ t["sm"]) / rs, hist_C=(r @ t["cm"]) / rs, hist_lift_max=maxpool(r > 0, t["lv"], m),
                emb_basket=cosine_to(b.astype(float) @ t["E"], t["E"]), emb_basket_max=maxpool(b, t["sim"], m),
                emb_user=cosine_to(r.astype(float) @ t["E"], t["E"]),
                n_prior_orders=full([u["n_prior"] for u in user]), user_distinct=full((r > 0).sum(1)),
                user_new_rate=full([u["new_rate"] for u in user]),
                days_since_prior_order=full([u["dsp"] for u in user]), dow=full([u["dow"] for u in user]),
                hour=full([u["hour"] for u in user]))


GROUP = {"cider": "cola", "pepsi": "cola", "pepero": "choco_box"}    # products.json lgbm_proxy


def reference(t, orders, basket, now):
    """손님 하나: 노트북 입력(r, b, 손님 값)을 정의대로 만들어 score_table"""
    idx = {x: i for i, x in enumerate(t["ids"])}
    g = lambda p: GROUP.get(p, p)  # noqa: E731
    n = len(orders)
    r = np.zeros((1, t["m"]))
    cnt = {}
    for _, items in orders:
        for x in {g(p) for p in items if g(p) in idx}:
            cnt[x] = cnt.get(x, 0) + 1
    for x, c in cnt.items():
        r[0, idx[x]] = c / n
    b = np.zeros((1, t["m"]), bool)
    for p in basket:
        b[0, idx[g(p)]] = True
    dsp = rec_lgbm.day_gap(orders[-1][0], now) if orders else float("nan")
    from datetime import datetime
    loc = datetime.fromtimestamp(now, rec_lgbm.KST)
    user = [{"n_prior": n, "new_rate": (len(cnt) / sum(cnt.values())) if cnt else 1.0, "dsp": dsp,
             "dow": (loc.weekday() + 1) % 7, "hour": loc.hour}]
    return score_table(t, b, r, user), idx, b


CASES = [
    ("단골 · 장바구니 2개", [(T0, {"milk_pack", "cereal", "bread"}), (T0 + 6 * D, {"milk_pack", "cola"}),
                         (T0 + 13 * D, {"snack_bag", "milk_pack"}), (T0 + 20 * D, {"yogurt", "cereal"})],
     ["water", "cookie"], T0 + 27 * D + 5 * 3600),
    ("새 손님 · 장바구니 1개", [], ["cola"], T0 + 3 * D),
    ("같은 코너 장바구니 (S 근거)", [(T0, {"egg_pack"}), (T0 + 40 * D, {"egg_pack", "juice"})],
     ["choco_box", "snack_bag", "yogurt"], T0 + 45 * D),
    ("proxy 상품 이력 · 장바구니", [(T0, {"cider", "pineapple"}), (T0 + 2 * D, {"tuna_can"})],
     ["pepero", "ice_cream"], T0 + 9 * D),
]


class FeatureMatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = notebook_tables()
        cls.nr = NewItemRanker.load(need_model=False)

    def test_features_match_notebook(self):
        self.assertEqual(self.nr.features, self.t["features"])
        for name, orders, basket, now in CASES:
            ref, idx, b = reference(self.t, orders, basket, now)
            cands = self.nr.candidates(orders, basket, [], lambda p: True)
            self.assertTrue(cands, name)
            web = self.nr.features_for(orders, basket, cands, now)
            checked = 0
            for pid in cands:
                j = idx[GROUP.get(pid, pid)]
                if b[0, j]:              # 후보 상품군이 장바구니에 있음 (proxy 짝) — 노트북에는 없는 경우
                    continue
                for k in self.t["features"]:
                    want, got = float(np.asarray(ref[k])[0, j]), web[pid][k]
                    if math.isnan(want):
                        self.assertTrue(math.isnan(got), f"{name} {pid} {k}")
                    else:
                        self.assertAlmostEqual(got, want, delta=1e-5, msg=f"{name} {pid} {k}")
                checked += 1
            self.assertGreater(checked, 5, name)

    def test_new_customer_history_embedding_zero(self):
        _, orders, basket, now = CASES[1]
        web = self.nr.features_for(orders, basket, ["yogurt", "bread"], now)
        for k in ("hist_S", "hist_C", "hist_lift_max", "emb_user", "user_distinct", "n_prior_orders"):
            self.assertEqual(web["yogurt"][k], 0.0, k)
        self.assertEqual(web["yogurt"]["user_new_rate"], 1.0)
        self.assertNotEqual(web["yogurt"]["emb_basket"], 0.0)         # 장바구니 임베딩은 계산함


class CandidateTest(unittest.TestCase):
    def test_no_bought_basket_shown_or_soldout(self):
        nr = NewItemRanker.load(need_model=False)
        orders = [(T0, {"milk_pack", "cider"}), (T0 + D, {"bread"})]
        basket = ["water", "cookie"]
        stock = {"yogurt": 0, "cereal": 0}
        cands = nr.candidates(orders, basket, ["juice"], lambda p: stock.get(p, 5) > 0)
        for bad in ("milk_pack", "cider", "bread", "water", "cookie", "juice", "yogurt", "cereal"):
            self.assertNotIn(bad, cands)
        self.assertNotIn("pineapple", cands)                            # 데이터 없음 (proxy 없음)
        self.assertNotIn("new_item", cands)
        self.assertIn("cola", cands)                                    # 사이다를 샀어도 콜라는 산 적 없는 상품
        self.assertIn("pepero", cands)

    def test_recommender_slot3_never_bought_basket_or_soldout(self):
        orders = [(T0, {"milk_pack", "cereal", "snack_bag"}), (T0 + 5 * D, {"cola", "juice"})]
        stock = {"yogurt": 0, "bread": 0}
        for mode in ("sc_new", "newpop", "lgbm"):
            rec = Recommender(newitem_mode=mode, orders_fn=lambda c: orders, stock_fn=lambda p: stock.get(p, 5))
            for basket in (["water"], ["water", "egg_pack"], ["choco_box", "ice_cream", "cookie"]):
                items = rec.for_basket(basket, customer_id="u", now=T0 + 9 * D)
                self.assertEqual(len(items), 3)
                s3 = items[2]
                self.assertEqual(s3["algo"], "N", (mode, basket))
                self.assertNotIn(s3["id"], {"milk_pack", "cereal", "snack_bag", "cola", "juice"})
                self.assertNotIn(s3["id"], basket)
                self.assertGreater(stock.get(s3["id"], 5), 0)
                self.assertNotIn(s3["id"], [it["id"] for it in items[:2]])

    def test_sc_default_unchanged(self):
        orders = [(T0, {"milk_pack"})]
        a = Recommender(orders_fn=lambda c: orders)
        self.assertEqual(a.newitem_mode, "sc")
        self.assertIsNone(a.newitem)
        self.assertEqual(a.for_basket(["water", "bread"], customer_id="u"), Recommender().for_basket(["water", "bread"]))

    def test_slots_1_2_same_in_all_modes(self):
        orders = [(T0, {"milk_pack", "cereal"})]
        base = Recommender(orders_fn=lambda c: orders).for_basket(["water", "bread"], customer_id="u")
        for mode in ("sc_new", "newpop", "lgbm"):
            got = Recommender(newitem_mode=mode, orders_fn=lambda c: orders).for_basket(["water", "bread"], customer_id="u")
            self.assertEqual(got[:2], base[:2], mode)

    def test_no_candidates_falls_back_to_sc_and_counts(self):
        everything = {p for p in NewItemRanker.load(need_model=False).group}
        orders = [(T0, everything)]
        rec = Recommender(newitem_mode="newpop", orders_fn=lambda c: orders)
        base = Recommender(orders_fn=lambda c: orders).for_basket(["water"], customer_id="u")
        self.assertEqual(rec.for_basket(["water"], customer_id="u"), base)
        self.assertEqual(rec.newitem_fallback, 1)

    def test_tie_order_popularity_stock_id(self):
        nr = NewItemRanker.load(need_model=False)
        stock = {"cola": 3, "cider": 8}
        ranked = nr.rank("newpop", [], ["water"], ["cola", "cider"], T0, lambda p: stock[p])
        self.assertEqual(ranked[0][1], ranked[1][1])                    # 같은 상품군 → 같은 점수 · 인기도
        self.assertEqual([p for p, _, _ in ranked], ["cider", "cola"])  # 재고 많은 쪽
        stock.update(cider=3)
        self.assertEqual([p for p, _, _ in nr.rank("newpop", [], ["water"], ["cola", "cider"], T0, lambda p: stock[p])],
                         ["cider", "cola"])                             # 재고도 같으면 id 순


class FallbackTest(unittest.TestCase):
    def test_no_lightgbm_uses_newpop(self):
        with mock.patch.dict(sys.modules, {"lightgbm": None}):
            nr = NewItemRanker.load()
            rec = Recommender(newitem_mode="lgbm", newitem=nr, orders_fn=lambda c: [])
        self.assertIsNone(nr.model)
        cands = nr.candidates([], ["water"], [], lambda p: True)
        self.assertEqual(nr.rank("lgbm", [], ["water"], cands, T0, lambda p: 5),
                         nr.rank("newpop", [], ["water"], cands, T0, lambda p: 5))
        s3 = rec.for_basket(["water"])[2]
        self.assertEqual(s3["basis"]["newitem_mode"], "newpop")

    def test_no_lightgbm_logs_one_line(self):
        rec_lgbm._warned.clear()
        with mock.patch.dict(sys.modules, {"lightgbm": None}), mock.patch("builtins.print") as p:
            NewItemRanker.load()
            NewItemRanker.load()
        lines = [c.args[0] for c in p.call_args_list if "newpop" in str(c.args[0])]
        self.assertEqual(len(lines), 1)

    def test_missing_data_keeps_sc(self):
        with mock.patch.object(NewItemRanker, "load", classmethod(lambda cls, *a, **k: None)):
            rec = Recommender(newitem_mode="newpop")
        self.assertEqual(rec.newitem_mode, "sc")

    @unittest.skipUnless(HAS_LGBM, "lightgbm 없음")
    def test_lgbm_model_loaded_and_ranks(self):
        nr = NewItemRanker.load()
        self.assertIsNotNone(nr.model)
        self.assertEqual(nr.model.num_trees(), 57)
        orders = CASES[0][1]
        cands = nr.candidates(orders, ["water"], [], lambda p: True)
        ranked = nr.rank("lgbm", orders, ["water"], cands, T0 + 30 * D)
        self.assertEqual(len(ranked), len(cands))
        scores = [s for _, s, _ in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))


class RPlusTest(unittest.TestCase):
    """장바구니 R+ 방식: R 1칸 (세 모드 같음) + 새 상품 2칸"""
    MODES = ("R+sc_new", "R+newpop", "R+lgbm")
    ORDERS = [(T0, {"milk_pack", "cereal", "snack_bag"}), (T0 + 5 * D, {"milk_pack", "juice"}),
              (T0 + 9 * D, {"cola", "juice", "bread"})]
    BASKETS = (["water"], ["water", "milk_pack"], ["choco_box", "ice_cream", "cookie"], ["juice", "egg_pack"])

    def recs(self, stock=None, orders=None):
        stock = stock or {}
        orders = self.ORDERS if orders is None else orders
        return {m: Recommender(cart_mode=m, orders_fn=lambda c: orders, stock_fn=lambda p: stock.get(p, 5))
                for m in self.MODES}

    def test_r_slot_same_in_three_modes(self):
        recs = self.recs()
        for basket in self.BASKETS:
            first = {m: r.for_basket(basket, customer_id="u", now=T0 + 12 * D)[0] for m, r in recs.items()}
            self.assertEqual({it["algo"] for it in first.values()}, {"R"}, basket)
            self.assertEqual(len({it["id"] for it in first.values()}), 1, basket)
        r = recs["R+newpop"].for_basket(["water"], customer_id="u")[0]
        self.assertEqual(r["id"], "milk_pack")                           # R 2/3 (juice 도 2/3 → 인기도)
        self.assertEqual(recs["R+newpop"].for_basket(["water", "milk_pack"], customer_id="u")[0]["id"], "juice")

    def test_r_tie_popularity_stock_id(self):
        orders = [(T0, {"cola", "cider"})]                                # R 같음 (1/1)
        recs = self.recs(stock={"cola": 2, "cider": 9}, orders=orders)
        # 인기도: cola 0.085 > cider 0 (자기 인기도) → cola
        self.assertEqual(recs["R+newpop"].for_basket(["water"], customer_id="u")[0]["id"], "cola")

    def test_new_slots_never_bought_basket_soldout_or_r(self):
        bought = {p for _, its in self.ORDERS for p in its}
        stock = {"yogurt": 0, "egg_pack": 0, "tuna_can": 0}
        for m, rec in self.recs(stock).items():
            for basket in self.BASKETS:
                items = rec.for_basket(basket, customer_id="u", now=T0 + 12 * D)
                self.assertEqual(len(items), 3)
                self.assertEqual(len({it["id"] for it in items}), 3)
                for it in items[1:]:
                    self.assertEqual(it["algo"], "N", (m, basket))
                    self.assertNotIn(it["id"], bought)
                    self.assertNotIn(it["id"], basket)
                    self.assertGreater(stock.get(it["id"], 5), 0)
                    self.assertNotEqual(it["id"], items[0]["id"])

    def test_no_r_candidate_fills_with_new_and_counts(self):
        for m, rec in self.recs(orders=[]).items():                       # 새 손님
            items = rec.for_basket(["water"], customer_id="u")
            self.assertEqual([it["algo"] for it in items], ["N", "N", "N"], m)
            self.assertEqual(rec.r_fallback, 1)
        rec = self.recs(orders=[(T0, {"water"})])["R+newpop"]           # 산 상품이 장바구니에만 있음
        self.assertEqual([it["algo"] for it in rec.for_basket(["water"], customer_id="u")], ["N", "N", "N"])
        self.assertEqual(rec.r_fallback, 1)

    def test_new_slots_follow_method(self):
        recs = self.recs()
        nr = recs["R+newpop"].newitem
        basket = ["water"]
        items = recs["R+newpop"].for_basket(basket, customer_id="u", now=T0 + 12 * D)
        cands = nr.candidates(self.ORDERS, basket, [items[0]["id"]], lambda p: True)
        want = [p for p, _, _ in nr.rank("newpop", self.ORDERS, basket, cands, T0 + 12 * D, lambda p: 5)][:2]
        self.assertEqual([it["id"] for it in items[1:]], want)
        items = recs["R+sc_new"].for_basket(basket, customer_id="u", now=T0 + 12 * D)
        want = [p for p, _, _ in nr.rank("sc_new", self.ORDERS, basket, cands, T0 + 12 * D, lambda p: 5)][:2]
        self.assertEqual([it["id"] for it in items[1:]], want)

    def test_default_a_unchanged(self):
        rec = Recommender(orders_fn=lambda c: self.ORDERS)
        self.assertEqual(rec.cart_mode, "A")
        self.assertIsNone(rec.rplus)
        self.assertIsNone(rec.newitem)
        for basket in self.BASKETS:
            self.assertEqual(rec.for_basket(basket, customer_id="u"), Recommender().for_basket(basket))


if __name__ == "__main__":
    unittest.main()
