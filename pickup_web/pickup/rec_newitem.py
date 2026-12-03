"""장바구니 '새 상품 칸'(칸3) 순위 — Colab 06번 (analysis/06_NewItem_Embedding_LightGBM.ipynb, newitem_v1)

  nr = NewItemRanker.load()                                   # 데이터 읽기 (lightgbm 없어도 됨 — lgbm 모드만 못 씀)
  nr.candidates(orders, basket, shown, stock_fn, sellable)    # 새 상품 후보
  nr.rank(mode, orders, basket, cands, now, stock_fn)         # [(상품, 점수, 특징)] 좋은 순

모드 (config.NEWITEM_MODE): sc 칸3 = 장바구니 전체 S→C (지금 그대로, 이 모듈 안 씀)
  sc_new  새 상품 후보 중 S×100 + C + 0.001×인기 (노트북의 'S→C (지금 웹)' 점수)
  newpop  새 상품 후보 중 item_new_pop (첫 주문이 아닌 주문에서 처음 산 비율)
  lgbm    새 상품 후보 중 model_newitem.txt 점수 (lightgbm 을 못 불러오면 newpop, 경고 한 줄)
새 상품 후보: 손님이 산 적 없고, 장바구니에 없고, 재고 있고, 칸1 · 칸2 에 나오지 않은 상품 중 점수를 낼 수 있는 것
  (모델 27개 상품군 + proxy 상품 cider · pepsi → cola, pepero → choco_box. pineapple · new_item 은 데이터가 없어 빠짐)
동점: 인기도(상품군 popularity) → 재고 많은 쪽 → 상품 id

특징 22개 (newitem_features.json 순서, 노트북 score_table 과 같은 정의). 상품은 모두 모델 상품군으로 바꿔서 계산 (proxy)
  r = 상품군별 R (그 상품군을 산 주문 수 / 주문 수, 웹 구매 이력),  b = 장바구니 상품군 (후보 상품군은 뺌)
  item · popularity · item_new_pop          상품군 번호(범주형), 인기도, 새 상품 인기
  S · C · S_evidence · C_evidence · lift_max · same_aisle_in_basket · basket_size   rec_lgbm.LGBMHome.basket_features 재사용
  hist_S = Σ r_i·sm[i,g] / Σ r,  hist_C = Σ r_i·cm[i,g] / Σ r,  hist_lift_max = max(0, 산 상품군 i 의 lv[i,g])
  emb_basket = cos(Σ_b E_b, E_g),  emb_basket_max = max(0, 장바구니 상품군과의 cos, 자기 자신 0),  emb_user = cos(Σ r_i E_i, E_g)
  n_prior_orders = 주문 수,  user_distinct = 산 상품군 수,  user_new_rate = 산 상품군 수 / Σ 상품군별 산 주문 수 (이력 없으면 1)
  days_since_prior_order · dow · hour = rec_lgbm 규칙 (이력 없으면 days_since_prior_order 는 NaN)
이력 없는 손님: hist_* · emb_user 는 0 (노트북 공식 그대로 — r 이 0 벡터), user_distinct 0, user_new_rate 1
"""
import json
import math
import threading
import time
from pathlib import Path

from .config import CROSS_FILE, HYBRID_FILE, REC_DATA
from .rec_lgbm import LGBMHome, _warn, history_features

NEWITEM_DIR = REC_DATA / "newitem_v1"
MODES = ("sc", "sc_new", "newpop", "lgbm")


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / max(n, 1e-9) for x in v]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class NewItemRanker:
    def __init__(self, spec, model, vectors, new_pop, hybrid, cross_rows, proxies=None):
        self.spec, self.model = spec, model                      # model: lightgbm Booster 또는 None
        self.features = list(spec["features"])
        # 상품군 · proxy · 장바구니 특징 · 인기도는 rec_lgbm 과 같은 계산 (모델 없이 표만 씀)
        self.tab = LGBMHome(spec, {}, {}, hybrid, cross_rows, proxies)
        self.item_ids, self.index, self.group = self.tab.item_ids, self.tab.index, self.tab.group
        self.new_pop = {g: float(new_pop.get(g, 0.0)) for g in self.item_ids}
        self.vec = {g: list(vectors["vectors"].get(g) or [0.0] * vectors["dim"]) for g in self.item_ids}
        self.lock = threading.Lock()

    @classmethod
    def load(cls, model_dir=NEWITEM_DIR, hybrid_file=HYBRID_FILE, cross_file=CROSS_FILE, proxies=None, need_model=True):
        """데이터 읽기 → NewItemRanker 또는 None. lightgbm 을 못 불러오면 model=None (lgbm 모드는 newpop 으로)"""
        model_dir = Path(model_dir)
        try:
            spec = json.loads((model_dir / "newitem_features.json").read_text(encoding="utf-8"))
            vectors = json.loads((model_dir / "item_vectors.json").read_text(encoding="utf-8"))
            new_pop = json.loads((model_dir / "item_new_pop.json").read_text(encoding="utf-8"))
            hybrid = json.loads(Path(hybrid_file).read_text(encoding="utf-8"))
            cross = json.loads(Path(cross_file).read_text(encoding="utf-8"))
        except Exception as e:
            _warn(f"새 상품 데이터 읽기 실패 ({type(e).__name__}: {e}) → 새 상품 칸은 sc")
            return None
        if proxies is None:
            from .catalog import PRODUCTS
            proxies = {p["id"]: p["lgbm_proxy"] for p in PRODUCTS if p.get("lgbm_proxy")}
        model = None
        if need_model:
            try:
                import lightgbm as lgb
                model = lgb.Booster(model_file=str(model_dir / "model_newitem.txt"))
                if model.feature_name() != spec["features"]:
                    _warn("model_newitem.txt 특징 이름이 newitem_features.json 과 다름 → 새 상품 칸 lgbm 대신 newpop")
                    model = None
            except Exception as e:
                _warn(f"lightgbm / model_newitem.txt 를 불러오지 못함 ({type(e).__name__}: {e}) → 새 상품 칸 lgbm 대신 newpop")
                model = None
        return cls(spec, model, vectors, new_pop, hybrid, cross, proxies)

    # -------------------------------------------------------------- 후보
    def candidates(self, orders, basket, shown, sellable):
        """산 적 없고 · 장바구니에 없고 · 재고 있고(sellable) · 칸1·칸2 에 없고 · 점수를 낼 수 있는(모델 상품군/proxy) 상품"""
        bought = set().union(*(items for _, items in orders)) if orders else set()
        skip = bought | set(basket) | set(shown)
        return [p for p in self.group if p not in skip and sellable(p)]

    # -------------------------------------------------------------- 특징
    def _r(self, orders):
        """상품군별 R (그 상품군 상품이 든 주문 수 / 주문 수)와 산 주문 수"""
        n = len(orders)
        cnt = {}
        for _, items in orders:
            for g in {self.group[p] for p in items if p in self.group}:
                cnt[g] = cnt.get(g, 0) + 1
        return {g: c / n for g, c in cnt.items()} if n else {}, cnt

    def features_for(self, orders, basket, cands, now):
        """{상품: 특징 dict} — 노트북 score_table 과 같은 정의"""
        tab = self.tab
        r, cnt = self._r(orders)
        rs = max(sum(r.values()), 1e-9)
        _, user = history_features(orders, now, [], self.group)        # days_since_prior_order · dow · hour
        bgroups = list(dict.fromkeys(self.group[b] for b in basket if b in self.group))
        distinct = len(cnt)
        events = sum(cnt.values())
        u = {"n_prior_orders": float(len(orders)), "user_distinct": float(distinct),
             "user_new_rate": distinct / events if events else 1.0,
             "days_since_prior_order": user["days_since_prior_order"], "dow": user["dow"], "hour": user["hour"]}
        user_vec = [0.0] * len(next(iter(self.vec.values())))
        for g, w in r.items():
            user_vec = [a + w * x for a, x in zip(user_vec, self.vec[g])]
        user_vec = _unit(user_vec)
        out = {}
        for pid in cands:
            g = self.group[pid]
            a = tab.aisle.get(g)
            ev = self.vec[g]
            hs = hc = 0.0
            hl = 0.0
            for i, w in r.items():
                if i == g:
                    continue
                ai = tab.aisle.get(i)
                if ai == a:
                    hs += w * tab.s_pairs.get((i, g), 0.0)
                else:
                    hc += w * tab.c_pairs.get((ai, a), 0.0)
                    if w > 0:
                        hl = max(hl, tab.lift.get((ai, a), 0.0))
            bg = [b for b in bgroups if b != g]
            bvec = [0.0] * len(ev)
            for b in bg:
                bvec = [x + y for x, y in zip(bvec, self.vec[b])]
            emb_b = _dot(_unit(bvec), ev)
            emb_bmax = max([0.0] + [_dot(self.vec[b], ev) for b in bg])
            f = {"item": float(self.index[g]), "popularity": tab.pop[g], "item_new_pop": self.new_pop[g],
                 **tab.basket_features(pid, basket),
                 "hist_S": hs / rs, "hist_C": hc / rs, "hist_lift_max": hl,
                 "emb_basket": emb_b, "emb_basket_max": emb_bmax, "emb_user": _dot(user_vec, ev), **u}
            out[pid] = f
        return out

    # -------------------------------------------------------------- 순위
    def rank(self, mode, orders, basket, cands, now=None, stock_fn=None):
        """[(상품, 점수, 특징)] 점수 큰 순, 동점은 인기도 → 재고 → id. lgbm 인데 모델이 없으면 newpop"""
        if not cands:
            return []
        now = time.time() if now is None else now
        stock_fn = stock_fn or (lambda p: 0)
        feats = self.features_for(orders, basket, cands, now)
        if mode == "lgbm" and self.model is None:
            mode = "newpop"
        if mode == "lgbm":
            import numpy as np
            X = np.array([[feats[p][k] for k in self.features] for p in cands], dtype=float)
            with self.lock:
                sc = dict(zip(cands, map(float, self.model.predict(X))))
        elif mode == "newpop":
            sc = {p: feats[p]["item_new_pop"] for p in cands}
        elif mode == "sc_new":
            sc = {p: feats[p]["S"] * 100 + feats[p]["C"] + 1e-3 * feats[p]["popularity"] for p in cands}
        else:
            raise ValueError(f"모드 {mode}")
        order = sorted(cands, key=lambda p: (-sc[p], -feats[p]["popularity"], -stock_fn(p), p))
        return [(p, sc[p], feats[p]) for p in order]
