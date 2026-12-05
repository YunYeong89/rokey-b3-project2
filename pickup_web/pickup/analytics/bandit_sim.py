"""추천 방식 밴딧 재생 평가 (1단계: 시뮬레이션만, 웹 API 연결 없음). 실행: pickup_web/analysis/scripts/bandit_replay.py

1) 보상표   손님마다(= Instacart 마지막 주문 1건) 모든 팔을 메모리 재생으로 미리 돌려 칸을 채움
            웹 재생(pickup/analytics/replay.py _replay_order)과 같은 순서 · 같은 클릭 정의:
              - 첫 화면 추천 1번 → 카드가 실제 마지막 주문에 있고 아직 안 담겼으면 클릭(그 자리에서 담음)
              - 실제 담은 순서대로 하나씩 담으며 장바구니 추천 3개 → 같은 규칙으로 클릭 · 담음
              - 새 상품 = 그 손님 이전 구매 이력(우리 상품 2개 이상 주문)에 없는 상품
            SQLite · 분석 기록 없이 Recommender 를 바로 부름 (재고는 늘 있음 — 재생은 모자라면 채움)
            손님끼리는 서로 영향이 없음 (손님마다 주문 1건, 인기도는 고정 파일) → 팔마다 결과를 미리 만들어 둬도 같음
2) 밴딧     주문을 시간 순서(seed 로 정한 재생 시각)대로 꺼내 팔 하나를 고르고, 그 팔의 칸만 보고 배움
            다른 팔의 칸은 regret · 사후 최고 계산에만 씀
3) 실험     home       첫 화면 팔 R / LGBM / POP, 보상 = 첫 화면 카드 클릭 / 노출 (보조: 단골 자리 R·L 만)
            cart_click 장바구니 팔 A / B / C / D / A+newpop / R+newpop (첫 화면은 R 고정), 보상 = 클릭 / 노출
            cart_new   같은 팔, 보상 = 새 상품 클릭 / 노출 (같은 노출 수에서 새 상품을 얼마나 맞히나)
   Beta 업데이트: 성공 = 클릭 수, 실패 = 노출 - 클릭 수 (주문 1건에 카드가 여러 장)

주의: Instacart 에는 실제 날짜가 없음. 재생 시각은 최근 30일에 seed 로 펼친 것이라 주문 순서는 사실상 무작위
     → 시간에 따라 바뀌는 취향이 없고, discount(오래된 기록 할인)의 효과는 이 시뮬레이션에서 보이지 않음
"""
import json
import math
import os
import random
from collections import Counter, defaultdict
from datetime import datetime

from ..bandit import BetaBandit
from ..recommender import HOME_POPULAR_WITH_R, TOP_K, Recommender
from .common import KST
from .replay import MIN_ITEMS, history_times, target_time

FIXED_NOW = datetime(2026, 11, 30, tzinfo=KST).timestamp()   # 보상표 시각 기준 (요일 · 시간만 LGBM 특징에 쓰임)
DAYS = 30

HOME_ARMS = {"R": {"home_model": "r"}, "LGBM": {"home_model": "lgbm", "empty_basket": "zero"}, "POP": None}
CART_ARMS = {"A": {"cart_mode": "A", "newitem_mode": "sc"}, "B": {"cart_mode": "B", "newitem_mode": "sc"},
             "C": {"cart_mode": "C", "newitem_mode": "sc"}, "D": {"cart_mode": "D", "newitem_mode": "sc"},
             "A+newpop": {"cart_mode": "A", "newitem_mode": "newpop"},
             "R+newpop": {"cart_mode": "R+newpop", "newitem_mode": "sc"}}
NEED_LGBM = {"LGBM", "D"}
# 실험 → (부분, 보상 열, λ)  보상 = 열 + λ × 새 상품 클릭. cart_lam* 는 LinUCB 만 (보상이 노출보다 커질 수 있어 Beta 로는 안 됨)
EXPS = {"home": ("home", "clk", 0), "cart_click": ("cart", "clk", 0), "cart_new": ("cart", "new_clk", 0),
        "cart_lam1": ("cart", "clk", 1), "cart_lam3": ("cart", "clk", 3), "cart_lam5": ("cart", "clk", 5)}
MAIN_EXPS = ("home", "cart_click", "cart_new")


def reward(exp, r):
    _, key, lam = EXPS[exp]
    return r[key] + lam * r["new_clk"] if lam else r[key]
METRICS = ("imp", "clk", "new_imp", "new_clk", "p_imp", "p_clk")    # p_ = 단골 자리(R · L)만 (첫 화면)


# ------------------------------------------------------------------ 손님 문맥
def hist_group(n):
    return "new" if n == 0 else "short" if n <= 3 else "long"


def context(c):
    """이력 요약 · 그룹 · 시각 (웹 재생의 --keep-gaps 와 같은 시각 규칙, 요일 · 시간은 Instacart 그대로)"""
    t = target_time(c["target"], DAYS, random.Random(c["user_id"]), FIXED_NOW)
    hist = c["history"]
    times = history_times(t, c["gaps_after"], len(hist), keep_gaps=True)
    orders = [(ts, set(o["items"])) for o, ts in zip(hist, times) if len(o["items"]) >= MIN_ITEMS]
    counts, last = Counter(), {}
    for ts, its in orders:
        for p in its:
            counts[p] += 1
            last[p] = max(last.get(p, 0), ts)
    n = len(orders)
    stats = {"n_orders": n, "counts": dict(counts), "last": last} if n else {"n_orders": 0, "counts": {}, "last": {}}
    avg = sum(len(s) for _, s in orders) / n if n else 0.0
    hg = hist_group(n)
    size = "small" if avg <= 2 else "big"
    gap = c["target"].get("gap", 0) or 0
    return {"cid": f"ic{c['user_id']}", "t": t, "orders": orders, "stats": stats, "n": n,
            "home_group": hg, "cart_group": hg if n == 0 else f"{hg}|{size}",
            "x": [1.0, 1.0 if n else 0.0, math.log1p(n) / 3, avg / 5, max(counts.values()) / n if n else 0.0,
                  min(gap, 30) / 30]}


# ------------------------------------------------------------------ 보상표
class ArmSet:
    """팔 이름 → Recommender (모델은 한 번만 읽어 나눠 씀). lightgbm 이 없으면 LGBM · D 는 빠짐"""

    def __init__(self, use_lgbm=True, log=print):
        self.orders = {}
        fn = lambda cid: self.orders.get(cid, [])  # noqa: E731
        stock = lambda pid: 20  # noqa: E731
        base = Recommender(stock_fn=stock, orders_fn=fn, home_model="lgbm" if use_lgbm else "r",
                           cart_mode="A", newitem_mode="newpop")
        lgbm, newitem = base.lgbm, base.newitem
        self.missing = sorted(NEED_LGBM) if lgbm is None else []
        if self.missing:
            log(f"[bandit] LightGBM 없음 → {', '.join(self.missing)} 팔은 빼고 돌림 (pickup_web/.venv-rec 로 실행하면 포함)")
        self.home, self.cart = {}, {}
        for name, kw in HOME_ARMS.items():
            if name in self.missing:
                continue
            self.home[name] = base if kw is None else Recommender(stock_fn=stock, orders_fn=fn, lgbm=lgbm,
                                                                  newitem=newitem, cart_mode="A", **kw)
        self.r_home = self.home["R"]
        for name, kw in CART_ARMS.items():
            if name in self.missing:
                continue
            self.cart[name] = Recommender(stock_fn=stock, orders_fn=fn, lgbm=lgbm, newitem=newitem,
                                          home_model="r", **kw)

    def home_items(self, name, cx):
        if name == "POP":                   # 인기만: 이력 있으면 5장(단골 3 + 인기 2 와 같은 수), 처음 손님은 3장
            rec = self.home["R"]
            return rec._popular(TOP_K + HOME_POPULAR_WITH_R if cx["n"] else TOP_K, set(), ctx={"page": "home"})
        return self.home[name].home(history=cx["stats"], exclude=[], customer_id=cx["cid"], now=cx["t"])


def _score(items, want, basket, bought, row, personal=False):
    for it in items:
        pid = it["id"]
        new = pid not in bought
        row["imp"] += 1
        row["new_imp"] += new
        if personal and it.get("algo") in ("R", "L"):
            row["p_imp"] += 1
        if pid in want and pid not in basket:
            row["clk"] += 1
            row["new_clk"] += new
            if personal and it.get("algo") in ("R", "L"):
                row["p_clk"] += 1
            basket.append(pid)


def order_rows(arms, c, cx):
    """손님 1명 → {"home": {팔: row}, "cart": {팔: row}}  row = METRICS 개수"""
    arms.orders[cx["cid"]] = cx["orders"]
    want, target, bought = set(c["target"]["items"]), c["target"]["items"], set(cx["stats"]["counts"])
    out = {"home": {}, "cart": {}}
    for name in arms.home:
        row = dict.fromkeys(METRICS, 0)
        _score(arms.home_items(name, cx), want, [], bought, row, personal=True)
        out["home"][name] = row
    start = []                                   # 장바구니 실험: 첫 화면은 R 고정 (analysis/scripts/compare_rec_cart.py 와 같음)
    _score(arms.home_items("R", cx), want, start, bought, dict.fromkeys(METRICS, 0))
    for name, rec in arms.cart.items():
        basket, row = list(start), dict.fromkeys(METRICS, 0)
        for pid in target:
            if pid in basket:
                continue
            basket.append(pid)
            _score(rec.for_basket(list(basket), customer_id=cx["cid"], now=cx["t"]), want, basket, bought, row)
        out["cart"][name] = row
    arms.orders.pop(cx["cid"], None)
    return out


def build_table(customers, arms, log=print):
    """→ {"ctx": [문맥], "home": {팔: [row]}, "cart": {팔: [row]}}"""
    table = {"ctx": [], "home": defaultdict(list), "cart": defaultdict(list)}
    for i, c in enumerate(customers, 1):
        cx = context(c)
        rows = order_rows(arms, c, cx)
        table["ctx"].append({k: cx[k] for k in ("cid", "n", "home_group", "cart_group", "x")})
        for part in ("home", "cart"):
            for name, row in rows[part].items():
                table[part][name].append(row)
        if i % 5000 == 0:
            log(f"[bandit] 보상표 {i}/{len(customers)}")
    return table


def prior_from_table(table, part, key, strength=100):
    """기존 재생 손님 보상표 → 팔마다 Beta(1 + strength·CTR, 1 + strength·(1-CTR))"""
    out = {}
    for name, rows in table[part].items():
        imp = sum(r["imp"] for r in rows)
        ctr = sum(r[key] for r in rows) / imp if imp else 0.0
        out[name] = (1 + strength * ctr, 1 + strength * (1 - ctr))
    return out


# ------------------------------------------------------------------ 정책
class Fixed:
    def __init__(self, arm):
        self.arm = arm

    def choose(self, i, rng):
        return self.arm

    def update(self, i, arm, s, f):
        pass


class BanditPolicy:
    """BetaBandit (pickup/bandit.py) + 그룹 (None = 하나로)"""

    def __init__(self, arms, ctx, policy="thompson", prior=None, group_key=None, epsilon=0.1, discount=None):
        self.b = BetaBandit(arms, policy, prior, discount, epsilon)
        self.ctx, self.group_key = ctx, group_key

    def g(self, i):
        return self.ctx[i][self.group_key] if self.group_key else None

    def choose(self, i, rng):
        return self.b.select(rng, self.g(i))

    def update(self, i, arm, s, f):
        if s + f > 0:
            self.b.update(arm, s, f, self.g(i))


class LinUCB:
    """팔마다 선형 모델 (disjoint LinUCB). 보상 = 그 주문의 보상 / 노출 (s / (s + f)). 실험 파일에만 (상태가 행렬)"""

    def __init__(self, arms, ctx, alpha=0.5):
        import numpy as np
        self.np, self.arms, self.alpha = np, list(arms), alpha
        self.x = np.array([c["x"] for c in ctx], dtype=float)
        d = self.x.shape[1]
        self.Ainv = {a: np.eye(d) for a in self.arms}
        self.bv = {a: np.zeros(d) for a in self.arms}

    def choose(self, i, rng):
        x = self.x[i]
        best, top = [], -1e9
        for a in self.arms:
            Ai = self.Ainv[a]
            v = float(Ai.dot(self.bv[a]).dot(x) + self.alpha * math.sqrt(max(float(x.dot(Ai).dot(x)), 0.0)))
            if v > top + 1e-12:
                best, top = [a], v
            elif abs(v - top) <= 1e-12:
                best.append(a)
        return rng.choice(best)

    def update(self, i, arm, s, f):
        if s + f <= 0:
            return
        x = self.x[i]
        Ai = self.Ainv[arm]
        Ax = Ai.dot(x)
        self.Ainv[arm] = Ai - self.np.outer(Ax, Ax) / (1.0 + float(x.dot(Ax)))
        self.bv[arm] = self.bv[arm] + (s / (s + f)) * x


def policy_specs(arms, exp, prior):
    """(이름, 만드는 함수(ctx)) — 비교 기준 + 밴딧"""
    part = EXPS[exp][0]
    if EXPS[exp][2]:
        return [("LinUCB", lambda ctx: LinUCB(arms, ctx))]
    gk = "home_group" if part == "home" else "cart_group"
    fixed = [a for a in (["R", "LGBM"] if part == "home" else ["A", "B"]) if a in arms]
    specs = [(f"항상 {a}", lambda ctx, a=a: Fixed(a)) for a in fixed]
    specs += [("무작위", lambda ctx: BanditPolicy(arms, ctx, "uniform")),
              ("ε-greedy 0.1", lambda ctx: BanditPolicy(arms, ctx, "epsilon", epsilon=0.1)),
              ("ε-greedy 0.05", lambda ctx: BanditPolicy(arms, ctx, "epsilon", epsilon=0.05)),
              ("Thompson", lambda ctx: BanditPolicy(arms, ctx, "thompson")),
              ("Thompson(기존 결과 시작)", lambda ctx: BanditPolicy(arms, ctx, "thompson", prior=prior)),
              ("그룹 Thompson", lambda ctx: BanditPolicy(arms, ctx, "thompson", group_key=gk)),
              ("그룹 Thompson(기존 결과 시작)", lambda ctx: BanditPolicy(arms, ctx, "thompson", prior=prior, group_key=gk)),
              ("LinUCB", lambda ctx: LinUCB(arms, ctx))]
    return specs


# ------------------------------------------------------------------ 시뮬레이션
def order_sequence(customers, seed):
    """웹 재생과 같은 규칙: seed 로 최근 30일 중 요일 · 시간이 맞는 날을 골라 시각 순서 (실제 날짜 아님)"""
    rnd = random.Random(seed)
    ts = [target_time(c["target"], DAYS, rnd, FIXED_NOW) for c in customers]
    return sorted(range(len(customers)), key=lambda i: ts[i])


def simulate(table, exp, policy, order, seed, n_points=100):
    """한 정책 · 한 seed → 합계 · 곡선 · 팔 선택 · 그룹별 선택"""
    part = EXPS[exp][0]
    rows = table[part]
    arms = list(rows)
    ctx = table["ctx"]
    rng = random.Random(seed * 7919 + 17)
    n = len(order)
    totals = dict.fromkeys(METRICS, 0)
    best_arm = max(arms, key=lambda a: sum(reward(exp, r) for r in rows[a]))          # 사후 최고 (보상 합 기준)
    cum, cum_best, curve = 0, 0, []
    step = max(1, n // n_points)
    window = max(1, n // 50)
    share, win = [], Counter()
    by_group = defaultdict(list)                                               # 그룹 → 고른 팔 (순서대로)
    gk = "home_group" if part == "home" else "cart_group"
    for k, i in enumerate(order, 1):
        arm = policy.choose(i, rng)
        r = rows[arm][i]
        s = reward(exp, r)
        policy.update(i, arm, s, r["imp"] - s)          # λ 보상은 노출보다 클 수 있음 (LinUCB 만, 비율로 씀)
        for m in METRICS:
            totals[m] += r[m]
        cum += s
        cum_best += reward(exp, rows[best_arm][i])
        win[arm] += 1
        by_group[ctx[i][gk]].append(arm)
        if k % step == 0 or k == n:
            curve.append((k, cum, cum_best - cum, totals["imp"]))
        if k % window == 0 or k == n:
            tot = sum(win.values())
            share.append((k, {a: win[a] / tot for a in arms}))
            win = Counter()
    return {"totals": totals, "reward": cum, "regret": cum_best - cum, "best_arm": best_arm, "curve": curve,
            "share": share, "groups": {g: Counter(v[-max(1, len(v) // 4):]) for g, v in by_group.items()},
            "picks": Counter(a for v in by_group.values() for a in v)}


def hindsight(table, exp):
    """팔마다 전체 · 그룹별 보상 합과 CTR (사후 최고 찾기). group_oracle = 그룹마다 사후 최고 팔을 쓴 보상 합"""
    part = EXPS[exp][0]
    rows, ctx = table[part], table["ctx"]
    gk = "home_group" if part == "home" else "cart_group"
    out = {"all": {}, "groups": defaultdict(dict)}
    for a, rs in rows.items():
        imp = sum(r["imp"] for r in rs)
        rew = sum(reward(exp, r) for r in rs)
        out["all"][a] = {"reward": rew, "imp": imp, "ctr": rew / imp if imp else None,
                         "clk": sum(r["clk"] for r in rs), "new_clk": sum(r["new_clk"] for r in rs),
                         "p_imp": sum(r["p_imp"] for r in rs), "p_clk": sum(r["p_clk"] for r in rs)}
        acc = defaultdict(lambda: [0, 0, 0])
        for c, r in zip(ctx, rs):
            v = acc[c[gk]]
            v[0] += reward(exp, r)
            v[1] += r["imp"]
            v[2] += 1
        for g, (s, imp, n) in acc.items():
            out["groups"][g][a] = {"reward": s, "imp": imp, "n": n, "ctr": s / imp if imp else None}
    out["group_oracle"] = sum(max(v["reward"] for v in by.values()) for by in out["groups"].values())
    out["group_oracle_arms"] = {g: max(by, key=lambda a: by[a]["reward"]) for g, by in out["groups"].items()}
    return out


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)
