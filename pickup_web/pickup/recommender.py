"""
상품 추천 (서버 pickup/service.py 에서 사용)

추천 목적별로 알고리즘을 나눔 (Switching Hybrid)
  첫 화면  home()       기존 고객: R(재구매) Top 3 + 인기 상품 2개  "평소 자주 구매하시는 상품"
                        신규 고객: Popularity Top 3 "인기 상품 추천"
                        R 후보가 3개가 안 되면 인기 상품으로 보충. 뒤에 붙는 인기 상품은 R 에 약한 새 상품 탐색용
  장바구니 for_basket() 방금 담은 상품의 연관 상품 2개 + 장바구니 전체를 본 연관 상품 1개 (모자라면 인기 상품)
                        연관 상품은 S(같은 코너 상품) -> C(다른 코너) 순
                        "함께 구매하면 좋은 상품"
  재고 부족 substitute() 대체 상품 (our_recs.json, 기존과 같음)

오프라인 실험(Instacart 76,781건, Hit@3): R 62.94% > Popularity 35.92% > S 32.70% > C 23.04%,
Grid Search 최적 가중치 R=1, S=0, C=0 -> 가중합 대신 화면별로 나눠서 사용.
R 은 재구매에 강하고(75.91%) 새 상품에 약함(4.01%) -> 새 상품 탐색은 장바구니의 S, C 가 맡음.

입력
  data/products.json                 판매 상품 (id, name, emoji, stock, aisle, robot ...)
  data/recommend/hybrid_scores_optimized.json  Colab 분석 결과 (pattern_analysis_v3)
      item_aisle {pid: Instacart aisle_id}, popularity {pid: 주문 비율},
      s_pairs [{"source": pid, "target": pid, "score"}]        같은 코너 상품 -> 상품
      c_pairs [{"source": aisle_id, "target": aisle_id, "score"}] 다른 코너 -> 코너
      score = (1 - lift_weight) * confidence + lift_weight * max(0, 1 - 1/lift)   (lift_weight = 0.5)
      동시 구매 min_count(=200) 건 이상인 관계만 들어 있음
  data/recommend/same_aisle_scores.json, cross_aisle_scores.json  관계별 confidence, lift (추천 이유 표시, lift > 1 거르기)
  data/recommend/our_recs.json       대체 상품, (hybrid 파일이 없을 때) 인기도

R(재구매) 은 Instacart 고객이 아니라 이 웹의 실제 고객 이력(pickup/history.py)으로 계산해서
home(history=...) 로 넘겨 받음. 재고는 서버의 실시간 값을 써야 하므로 stock_fn(pid) -> int 로 받음.

선택 옵션 config.REC_HOME_MODEL = "lgbm": 단골 손님 첫 화면의 R 자리(3개)를 LightGBM 랭킹 점수 순서로 (algo "L", pickup/rec_lgbm.py).
  인기 상품 2개는 그대로, 처음 온 손님은 지금처럼 인기순. 모델 27개 상품군에 없는 상품은 점수 없이 그 뒤에 R 순서로.
  home(..., customer_id=) 와 orders_fn(customer_id) -> [(시각, {상품})] 가 있어야 하고, 없거나 모델을 못 읽으면 R 로 동작

데이터 파일이 없거나 깨져도 예외 없이 인기 상품(그것도 없으면 재고 순)으로 동작.
점수·순서는 _rank() 하나에 모여 있어서, 나중에 밴딧(클릭/구매 반응으로 보정)을 붙일 때 여기만 바꾸면 됨.
"""
import json
import random
import time
from pathlib import Path

from .catalog import PRODUCTS
from .config import CROSS_FILE, HYBRID_FILE, NEWITEM_MODE, REC_CART_MODE, REC_HOME_MODEL, REC_LGBM_EMPTY_BASKET, RECS_FILE, SAME_FILE

TOP_K = 3
BASKET_LAST_K = 2            # 장바구니 추천 중 방금 담은 상품 기준으로 고르는 수 (나머지는 장바구니 전체 기준)
HOME_POPULAR_WITH_R = 2      # 구매 이력 있는 고객의 첫 화면: R 뒤에 붙이는 인기 상품 수 (R 이 모자라면 TOP_K 까지는 더 채움)
NEW_ITEM = "new_item"        # 콜드 스타트 실험용 상품 (분석 데이터에 없음)
NEW_ITEM_RATE = 0.0          # 홈 추천에 new_item 을 끼워 넣을 확률 (예전 0.2. 새 방식은 Top 3 을 그대로 보여 주므로 꺼 둠)
MIN_C_LIFT = 1.0             # C(다른 코너)는 lift 가 이보다 큰 관계만 (lift < 1 은 오히려 같이 안 사는 관계)
ALGO_RANK = {"L": 3, "R": 3, "S": 2, "C": 1, "N": 0, "popular": 0}   # 같은 목록 안에서의 순서
LEVEL = {"L": "personal", "R": "personal", "S": "strong", "C": "weak", "N": "popular",
         "popular": "popular"}  # 화면 색 (index.html .chip.*). N = 장바구니 새 상품 칸 (NEWITEM_MODE)
NEWITEM_REASON = {"sc_new": "처음 보는 상품 · 장바구니와 함께 사요", "newpop": "처음 보는 상품 · 새로 많이 사는 상품",
                  "lgbm": "처음 보는 상품 · 장바구니와 취향으로 골랐어요"}


def _load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"[recommender] {Path(path).name} 없음 -> 이 데이터 없이 동작")
    except (ValueError, OSError) as e:
        print(f"[recommender] {Path(path).name} 읽기 실패 ({e}) -> 이 데이터 없이 동작")
    return default


def _wa(word):
    """'콜라' -> '와', '참치캔' -> '과' (받침 여부)"""
    ch = word[-1] if word else ""
    return "과" if "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 else "와"


class Recommender:
    def __init__(self, recs_file=RECS_FILE, stock_fn=None, rng=None,
                 hybrid_file=HYBRID_FILE, same_file=SAME_FILE, cross_file=CROSS_FILE,
                 orders_fn=None, home_model=None, empty_basket=None, lgbm=None, cart_mode=None,
                 newitem_mode=None, newitem=None):
        self.products = {p["id"]: p for p in PRODUCTS}   # 판매 상품 (pickup/catalog.py)
        self.recs = _load_json(recs_file, {})        # substitute, 예전 인기도
        hy = _load_json(hybrid_file, {})
        self.stock_fn = stock_fn or (lambda pid: self.products.get(pid, {}).get("stock", 0))
        self.rng = rng or random.Random()   # NEW_ITEM_RATE 로 new_item 을 끼워 넣을 때 사용

        # 인기도: 분석 결과(27종) 우선, 없으면 our_recs.json
        self.pop = {pid: v for pid, v in (hy.get("popularity") or {}).items() if v}
        for pid, r in self.recs.items():
            if pid not in self.pop and (r or {}).get("popularity"):
                self.pop[pid] = r["popularity"]

        # 상품 -> Instacart 코너 id, 코너 -> 판매 상품들
        self.item_aisle = {pid: a for pid, a in (hy.get("item_aisle") or {}).items() if pid in self.products}
        self.aisle_items = {}
        for pid, a in self.item_aisle.items():
            self.aisle_items.setdefault(a, []).append(pid)

        # 관계별 confidence / lift (추천 이유, C 의 lift > 1 거르기)
        def index(path, scope):
            return {(r["source"], r["target"]): r for r in _load_json(path, [])
                    if isinstance(r, dict) and r.get("scope") == scope}
        same = index(same_file, hy.get("s_scope", "aisles_1_5"))
        cross = index(cross_file, hy.get("c_scope", "aisles_2_5"))

        # S: 상품 -> [(상품, score, conf, lift)]   C: 코너 -> [(코너, score, conf, lift)]
        self.s_pairs, self.c_pairs = {}, {}
        for p in hy.get("s_pairs") or []:
            r = same.get((p["source"], p["target"]), {})
            if p["source"] in self.products and p["target"] in self.products:
                self.s_pairs.setdefault(p["source"], []).append(
                    (p["target"], p["score"], r.get("confidence"), r.get("lift")))
        for p in hy.get("c_pairs") or []:
            r = cross.get((p["source"], p["target"]), {})
            if r.get("lift") is not None and r["lift"] <= MIN_C_LIFT:
                continue
            self.c_pairs.setdefault(p["source"], []).append((p["target"], p["score"], r.get("confidence"), r.get("lift")))

        # 선택 옵션: 첫 화면 LGBM (못 읽으면 None → R)
        self.orders_fn = orders_fn                        # customer_id -> [(시각, {상품})] (rec_lgbm.user_orders)
        self.home_model = home_model or REC_HOME_MODEL
        self.empty_basket = empty_basket or REC_LGBM_EMPTY_BASKET
        self.lgbm = lgbm
        self.cart_mode = cart_mode or REC_CART_MODE
        if (self.home_model == "lgbm" or self.cart_mode == "D") and self.lgbm is None:
            from .rec_lgbm import LGBMHome
            self.lgbm = LGBMHome.load()
            if self.lgbm is not None:
                print(f"[recommender] LightGBM 사용: 첫 화면 {self.home_model}, 장바구니 {self.cart_mode}"
                      f" (빈 장바구니 {self.empty_basket})")
        if self.cart_mode != "A":
            print(f"[recommender] 장바구니 추천 방식 {self.cart_mode}")
        # 장바구니 칸3 새 상품 칸 (NEWITEM_MODE). 데이터를 못 읽으면 sc
        self.newitem_mode = newitem_mode or NEWITEM_MODE
        self.newitem = newitem
        self.newitem_fallback = 0                         # 새 상품 후보가 0개라 칸3을 sc 로 채운 횟수
        # 장바구니 R+ 방식 (REC_CART_MODE = "R+sc_new" / "R+newpop" / "R+lgbm"): R 1칸 + 새 상품 2칸
        self.rplus = self.cart_mode[2:] if self.cart_mode.startswith("R+") else None
        self.r_fallback = 0                               # R 후보가 없어 R 칸을 새 상품으로 채운 횟수
        self.new_short = 0                                # 새 상품 후보가 모자라 A 방식으로 채운 칸 수
        if self.rplus and self.newitem is None:
            from .rec_newitem import NewItemRanker
            self.newitem = NewItemRanker.load(need_model=(self.rplus == "lgbm" or self.newitem_mode == "lgbm"))
            if self.newitem is None:
                print(f"[recommender] 새 상품 데이터가 없어 장바구니 {self.cart_mode} 대신 A")
                self.cart_mode, self.rplus = "A", None
            else:
                used = "newpop" if self.rplus == "lgbm" and self.newitem.model is None else self.rplus
                print(f"[recommender] 장바구니 R+ 새 상품 방법: {used}" + (" (lgbm 대신)" if used != self.rplus else ""))
        if self.newitem_mode != "sc" and self.newitem is None:
            from .rec_newitem import NewItemRanker
            self.newitem = NewItemRanker.load(need_model=(self.newitem_mode == "lgbm"))
            if self.newitem is None:
                self.newitem_mode = "sc"
        if self.newitem_mode != "sc" and self.newitem is not None:
            used = "newpop" if self.newitem_mode == "lgbm" and self.newitem.model is None else self.newitem_mode
            print(f"[recommender] 장바구니 칸3 새 상품 칸: {used}"
                  + (" (lgbm 대신)" if used != self.newitem_mode else ""))

    # ------------------------------------------------------------ 도우미
    def stock(self, pid):
        try:
            return self.stock_fn(pid) if pid in self.products else 0
        except Exception:
            return 0

    def popularity(self, pid):
        return self.pop.get(pid, 0.0)

    def sellable(self, pid, seen=()):
        """웹에서 팔고 있고, 재고가 있고, 이미 담거나 추천한 상품이 아님"""
        return pid in self.products and pid not in seen and self.stock(pid) > 0

    @staticmethod
    def _rank(algo, score, context=None):
        """추천 후보 하나의 순서 키 (클수록 앞). 밴딧을 붙일 때 여기만 바꾸면 됨.
        algo : R / S / C / popular,  score : R 점수, S·C 연관 점수, 인기도
        context : {"page": "home"} 또는 {"basket": [...]} - 지금은 안 쓰지만 밴딧에서 사용"""
        return (ALGO_RANK.get(algo, 0), score)

    def _item(self, pid, algo, reason, score=None, basis=None):
        p = self.products[pid]
        return {"id": pid, "name": p["name"], "emoji": p["emoji"], "reason": reason,
                "level": LEVEL[algo], "algo": algo, "score": score, "basis": basis or {}}

    def _popular(self, k, seen, used_aisles=None, ctx=None):
        """인기 상품으로 k 개 채우기. 인기도 데이터가 아예 없으면 재고 많은 순"""
        if k <= 0:
            return []
        cands = [pid for pid in self.products if pid != NEW_ITEM and self.sellable(pid, seen)
                 and (self.popularity(pid) > 0 or not self.pop)]
        cands.sort(key=lambda pid: (self._rank("popular", self.popularity(pid), ctx), self.stock(pid)), reverse=True)
        out = []
        for pid in cands:
            a = self.item_aisle.get(pid)
            if used_aisles is not None and a is not None and a in used_aisles:
                continue
            out.append(self._item(pid, "popular", "인기 상품", round(self.popularity(pid), 4)))
            seen.add(pid)
            if used_aisles is not None and a is not None:
                used_aisles.add(a)
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------ 첫 화면
    def home(self, k=TOP_K, history=None, exclude=(), customer_id=None, now=None):
        """첫 화면 추천. history = customer_history.stats() 결과 {"n_orders", "counts", "last"} 또는 None
        이력이 있으면 R(재구매) 순 + 인기 상품 HOME_POPULAR_WITH_R 개 (R 이 k 개보다 적으면 k 개까지 인기로 채움),
        이력이 없으면 인기 상품 k 개. 결과의 algo 로 어떤 방식인지 알 수 있음
        home_model="lgbm" 이고 customer_id 가 있으면 R 자리를 LightGBM 점수 순서로 (algo "L")"""
        ctx = {"page": "home"}
        seen = set(exclude)
        out = []
        n = (history or {}).get("n_orders") or 0
        if n and self.home_model == "lgbm" and self.lgbm is not None and customer_id and self.orders_fn is not None:
            out = self._home_lgbm(k, history, seen, customer_id, now)
        if n and not out:
            counts = history.get("counts") or {}
            last = history.get("last") or {}
            # R 점수 높은 순, 같으면 최근에 산 것, 그다음 인기 상품 순
            ranked = sorted(counts, reverse=True, key=lambda pid: (
                self._rank("R", counts[pid] / n, ctx), last.get(pid, 0), self.popularity(pid)))
            for pid in ranked:
                if not self.sellable(pid, seen):
                    continue
                c = counts[pid]
                out.append(self._item(pid, "R", f"주문 {n}번 중 {c}번 구매", round(c / n, 4),
                                      {"orders_with_item": c, "orders": n}))
                seen.add(pid)
                if len(out) >= k:
                    break
        if out:  # R 이 있으면 인기 상품을 덧붙임. 새 상품 탐색용이라 이미 산 적 있는 상품은 뺌
            pop_seen = seen | set(history.get("counts") or {})
            out += self._popular(max(k - len(out), HOME_POPULAR_WITH_R), pop_seen, ctx=ctx)
            seen.update(it["id"] for it in out)
        else:
            out += self._popular(k, seen, ctx=ctx)
        if NEW_ITEM_RATE and self.sellable(NEW_ITEM, seen) and out and self.rng.random() < NEW_ITEM_RATE:
            out = out[:max(len(out), k) - 1]   # 한 자리를 new_item 으로 바꿈
            out.insert(self.rng.randrange(len(out) + 1), self._item(NEW_ITEM, "popular", "새로 들어왔어요"))
        return out

    def lgbm_order(self, scored):
        """LGBM 점수 순서. 점수가 같으면 (proxy 상품과 원래 상품의 특징이 같을 때) 인기도(특징의 popularity) → 재고 → 상품 id"""
        return sorted(scored, key=lambda p: (-scored[p][0], -scored[p][1].get("popularity", 0.0), -self.stock(p), p))

    def _home_lgbm(self, k, history, seen, customer_id, now=None):
        """단골 손님 첫 화면 k 자리: LGBM 점수 순 (모델 상품군 + proxy 상품)
        → 모델에도 proxy 에도 없는 산 상품(pineapple, new_item)은 R 로 끼워 넣기:
          LGBM 자리 중 R 이 가장 낮은 상품보다 R 이 높으면 그 자리를 바꿈 (LGBM 이 k 개를 못 채우면 R 순으로 채움)
        실패하면 [] (→ R)"""
        try:
            orders = self.orders_fn(customer_id)
            if not orders:
                return []
            scored = self.lgbm.score(orders, now=now or time.time(), exclude=seen, empty_basket=self.empty_basket)
        except Exception as e:                              # 모델 문제로 첫 화면이 멈추면 안 됨
            print(f"[recommender] LGBM 점수 실패 ({type(e).__name__}: {e}) → R")
            return []
        from .rec_lgbm import reason
        out = []
        for pid in self.lgbm_order(scored):
            if len(out) >= k:
                break
            if not self.sellable(pid, seen):
                continue
            score, f = scored[pid]
            basis = {"model": "lgbm_v1", "empty_basket": self.empty_basket,
                     **{x: (None if v != v else round(v, 3)) for x, v in f.items()
                        if x in ("R", "cnt", "last_gap", "days_since", "mean_interval", "due_ratio")}}
            if pid in getattr(self.lgbm, "proxy", {}):
                basis["proxy"] = self.lgbm.proxy[pid]
            out.append(self._item(pid, "L", reason(f), round(score, 4), basis))
            seen.add(pid)
        n, counts, last = history["n_orders"], history.get("counts") or {}, history.get("last") or {}
        known = getattr(self.lgbm, "group", None) or getattr(self.lgbm, "index", {})
        rest = sorted((p for p in counts if p not in known), reverse=True,
                      key=lambda p: (counts[p] / n, last.get(p, 0), self.popularity(p)))
        for pid in rest:                                    # 모델 · proxy 에 없는 상품: R 로 끼워 넣기
            if not self.sellable(pid, seen):
                continue
            r = counts[pid] / n
            item = self._item(pid, "R", f"주문 {n}번 중 {counts[pid]}번 구매", round(r, 4),
                              {"orders_with_item": counts[pid], "orders": n})
            if len(out) < k:
                out.append(item)
                seen.add(pid)
                continue
            lows = [(it["basis"].get("R") or 0.0, i) for i, it in enumerate(out) if it["algo"] == "L"]
            if lows and r > min(lows)[0]:
                i = min(lows, key=lambda x: (x[0], -x[1]))[1]     # R 이 가장 낮은 L (같으면 뒤쪽)
                seen.discard(out[i]["id"])
                out[i] = item
                seen.add(pid)
        return out

    # ------------------------------------------------------------ 장바구니
    def for_basket(self, basket_ids, k=TOP_K, n_last=BASKET_LAST_K, customer_id=None, now=None):
        """'함께 구매하면 좋은 상품' Top k. basket_ids 는 담은 순서 (마지막 = 방금 담은 상품)
        1) 방금 담은 상품의 연관 상품 n_last 개  (담을 때마다 추천이 바로 바뀌게)
        2) 장바구니 전체를 본 연관 상품으로 k 개까지 (여러 상품과 관련 있으면 점수를 더함)
        3) 근거가 모자라면 인기 상품
        연관 상품: S(같은 코너에서 함께 사는 상품, 예: 콜라 -> 오렌지 탄산음료) 먼저, 그다음 C(함께 사는 다른 코너의 인기 상품).
        결과에는 코너당 1개만. 장바구니에 상품이 하나면 예전(전체 기준 Top k)과 결과가 같음"""
        basket = [b for b in dict.fromkeys(basket_ids) if b in self.products]
        if not basket:
            return []
        ctx = {"basket": basket}
        if self.rplus and self.newitem is not None and k >= 3:
            got = self._basket_r_new(basket, k, customer_id, now)
            if got is not None:
                return got
        seen, used_aisles, out = set(basket), set(), []
        if self.cart_mode in ("B", "C", "D") and customer_id and self.orders_fn is not None:
            self._basket_history(basket, k, customer_id, now, seen, used_aisles, out, ctx)
        self._pick(self._related([basket[-1]], seen, ctx), n_last, seen, used_aisles, out)
        self._pick(self._related(basket, seen, ctx), k, seen, used_aisles, out)
        out += self._popular(k - len(out), seen, used_aisles, ctx)
        if self.cart_mode == "A" and self.newitem_mode != "sc" and self.newitem is not None and k >= 3:
            out = self._newitem_slot(out, basket, customer_id, now)
        return out

    def _newitem_slot(self, out, basket, customer_id, now=None):
        """칸1 · 칸2 는 그대로, 칸3 을 새 상품 후보 중 NEWITEM_MODE 1위로. 후보가 없거나 오류면 칸3 은 sc 그대로"""
        head = out[:2]
        try:
            orders = (self.orders_fn(customer_id) or []) if (customer_id and self.orders_fn) else []
            shown = [it["id"] for it in head]
            cands = self.newitem.candidates(orders, basket, shown, lambda p: self.sellable(p))
            ranked = self.newitem.rank(self.newitem_mode, orders, basket, cands, now or time.time(), self.stock)
        except Exception as e:
            print(f"[recommender] 새 상품 칸 실패 ({type(e).__name__}: {e}) → sc")
            ranked = []
        if not ranked:
            self.newitem_fallback += 1
            return out
        pid, score, f = ranked[0]
        mode = "newpop" if self.newitem_mode == "lgbm" and self.newitem.model is None else self.newitem_mode
        basis = {"newitem_mode": mode, "item_new_pop": round(f["item_new_pop"], 4)}
        if pid in self.newitem.tab.proxy:
            basis["proxy"] = self.newitem.tab.proxy[pid]
        return head + [self._item(pid, "N", NEWITEM_REASON[mode], round(score, 4), basis)] + out[3:]

    def _basket_r_new(self, basket, k, customer_id, now=None):
        """장바구니 R+ 방식: 칸1 = R 1위 (장바구니에 없고 재고 있는 산 상품, 동점 인기 → 재고 → id),
        나머지 = 새 상품 후보(산 적 없음 · 장바구니에 없음 · 재고 있음 · R 칸 상품 아님) 중 self.rplus 방법 순.
        R 후보가 없으면 그 칸도 새 상품으로 (r_fallback), 새 상품이 모자라면 A 방식으로 채움 (new_short). 오류면 None (→ A)"""
        try:
            orders = (self.orders_fn(customer_id) or []) if (customer_id and self.orders_fn) else []
            n, counts = len(orders), {}
            for _, items in orders:
                for p in items:
                    counts[p] = counts.get(p, 0) + 1
            rc = [p for p in counts if p not in basket and self.sellable(p)]
            rc.sort(key=lambda p: (-counts[p] / n, -self.popularity(p), -self.stock(p), p))
            out = []
            if rc:
                p = rc[0]
                out.append(self._item(p, "R", f"주문 {n}번 중 {counts[p]}번 구매", round(counts[p] / n, 4),
                                      {"orders_with_item": counts[p], "orders": n}))
            else:
                self.r_fallback += 1
            shown = [it["id"] for it in out]
            cands = self.newitem.candidates(orders, basket, shown, lambda p: self.sellable(p))
            mode = "newpop" if self.rplus == "lgbm" and self.newitem.model is None else self.rplus
            for pid, score, f in self.newitem.rank(mode, orders, basket, cands, now or time.time(), self.stock):
                if len(out) >= k:
                    break
                basis = {"newitem_mode": mode, "item_new_pop": round(f["item_new_pop"], 4)}
                if pid in self.newitem.tab.proxy:
                    basis["proxy"] = self.newitem.tab.proxy[pid]
                out.append(self._item(pid, "N", NEWITEM_REASON[mode], round(score, 4), basis))
        except Exception as e:
            print(f"[recommender] 장바구니 {self.cart_mode} 실패 ({type(e).__name__}: {e}) → A")
            return None
        if len(out) < k:                                  # 새 상품이 모자람: A 방식 결과에서 아직 없는 상품으로
            ids = {it["id"] for it in out}
            saved, self.rplus = self.rplus, None
            try:
                extra = [it for it in self.for_basket(basket, k, customer_id=customer_id, now=now) if it["id"] not in ids]
            finally:
                self.rplus = saved
            self.new_short += min(k - len(out), len(extra))
            out += extra[:k - len(out)]
        return out

    def _basket_history(self, basket, k, customer_id, now, seen, used_aisles, out, ctx):
        """장바구니 B · C · D: 손님 구매 이력으로 칸을 먼저 채움 (못 채운 칸은 for_basket 이 A 방식으로)"""
        try:
            orders = self.orders_fn(customer_id) or []
        except Exception as e:
            print(f"[recommender] 구매 이력 읽기 실패 ({e}) → 장바구니 A")
            return
        if not orders:
            return
        n, counts, last = len(orders), {}, {}
        for t, items in orders:
            for p in items:
                counts[p] = counts.get(p, 0) + 1
                last[p] = max(last.get(p, 0), t)
        now = now or time.time()

        def add(pid, algo, reason, score, basis):
            a = self.item_aisle.get(pid)
            if not self.sellable(pid, seen) or (a is not None and a in used_aisles):
                return False
            out.append(self._item(pid, algo, reason, score, basis))
            seen.add(pid)
            if a is not None:
                used_aisles.add(a)
            return True

        def r_item(pid, why):
            return add(pid, "R", why, round(counts[pid] / n, 4), {"orders_with_item": counts[pid], "orders": n})

        by_r = sorted(counts, reverse=True, key=lambda p: (counts[p] / n, last[p], self.popularity(p)))
        if self.cart_mode == "B":                     # 예전에 산 상품 무조건 먼저
            for pid in by_r:
                if len(out) >= k:
                    break
                r_item(pid, f"주문 {n}번 중 {counts[pid]}번 구매")
            return
        # C · D: 1칸 예전 구매
        first = None
        if self.cart_mode == "D" and self.lgbm is not None:
            try:
                sc = self.lgbm.score(orders, now=now, exclude=seen, basket=basket, empty_basket=self.empty_basket)
                from .rec_lgbm import reason
                for pid in self.lgbm_order(sc):
                    s, f = sc[pid]
                    if f["cnt"] > 0 and add(pid, "L", reason(f), round(s, 4), {"model": "lgbm_v1"}):
                        first = pid
                        break
            except Exception as e:
                print(f"[recommender] 장바구니 LGBM 실패 ({type(e).__name__}: {e}) → 최근 구매")
        if first is None:                             # C, 또는 D 에서 LGBM 이 없을 때: 가장 최근에 산 상품
            for pid in sorted(counts, reverse=True, key=lambda p: (last[p], counts[p])):
                days = int((now - last[pid]) // 86400)
                if r_item(pid, f"최근 구매 · {days}일 전" if days else "최근 구매 · 오늘"):
                    break
        # 1칸 S→C (방금 담은 상품 먼저, 없으면 장바구니 전체)
        upto = len(out) + 1
        self._pick(self._related([basket[-1]], seen, ctx), upto, seen, used_aisles, out)
        self._pick(self._related(basket, seen, ctx), upto, seen, used_aisles, out)
        # 1칸 안 사 본 인기 상품
        out.extend(self._popular(1, seen | set(counts), used_aisles, ctx))
        seen.update(it["id"] for it in out)

    def _related(self, items, seen, ctx):
        """items 와 함께 사는 상품 후보를 순서대로 [((pid, algo), {"score": 합, "best": (기여 점수, 근거)})]"""
        cand = {}

        def add(pid, algo, score, src, conf, lift):
            e = cand.setdefault((pid, algo), {"score": 0.0, "best": (-1, None)})
            e["score"] += score
            if score > e["best"][0]:
                e["best"] = (score, {"from": src, "confidence": conf, "lift": lift})

        for b in items:
            for t, score, conf, lift in self.s_pairs.get(b, []):
                if self.sellable(t, seen):
                    add(t, "S", score, b, conf, lift)
            for ta, score, conf, lift in self.c_pairs.get(self.item_aisle.get(b), []):
                # 다른 코너에서는 그 코너의 (재고 있는) 가장 인기 상품 하나
                cands = [t for t in self.aisle_items.get(ta, []) if self.sellable(t, seen)]
                if cands:
                    add(max(cands, key=lambda t: (self.popularity(t), self.stock(t))), "C", score, b, conf, lift)
        return sorted(cand.items(), key=lambda kv: self._rank(kv[0][1], kv[1]["score"], ctx), reverse=True)

    def _pick(self, ranked, upto, seen, used_aisles, out):
        """ranked 에서 out 이 upto 개가 될 때까지 담기 (이미 고른 상품·코너는 건너뜀)"""
        for (pid, algo), e in ranked:
            if len(out) >= upto:
                return
            a = self.item_aisle.get(pid)
            if pid in seen or (a is not None and a in used_aisles):
                continue
            basis = e["best"][1]
            out.append(self._item(pid, algo, self._reason(algo, basis), round(e["score"], 4), basis))
            seen.add(pid)
            if a is not None:
                used_aisles.add(a)

    def _reason(self, algo, basis):
        src = self.products.get(basis.get("from"), {}).get("name", "담은 상품")
        lift = basis.get("lift")
        times = f" {lift:.1f}배" if lift else ""
        if algo == "S":
            return f"{src}{_wa(src)} 같은 코너 · 함께 구매{times}"
        return f"{src}{_wa(src)} 함께 구매{times}"

    # ------------------------------------------------------------ 재고 부족 대체
    def substitute(self, pid):
        """재고 부족 시 대체 상품 후보 (재고 있는 것만, our_recs.json 순서)"""
        return [s for s in (self.recs.get(pid) or {}).get("substitute", [])
                if s in self.products and s != pid and self.stock(s) > 0]
