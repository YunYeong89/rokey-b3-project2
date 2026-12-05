"""장바구니 문맥 밴딧 반복 실험 (실험 전용, 웹 API 와 연결 없음). 실행: pickup_web/analysis/scripts/bandit_loop.py

bandit_sim.py 의 보상표(손님 × 팔 → 노출 · 클릭 · 새 상품 클릭)를 한 번 만들어 두고, 그 위에서 정책만 바꿔 가며 돌림.
- 특징 묶음 (FEATS): base = 지금 LinUCB 특징 (bandit_sim.context 의 x 그대로: 1, 이력 있음, log 주문 수, 평균 장바구니,
  최다 구매 비율, 지난 주문 뒤 날짜), time = + 시간 · 요일 (표준화), cross = + 조합 특징 (표준화) …
  표준화 평균 · 표준편차는 개발용 손님에서만 계산해 최종 확인용에도 그대로 씀
- 정책 (POLICIES): fixed, linucb, lints(선형 Thompson), logts(로지스틱 Thompson, 라플라스 근사)
  보상 = (클릭 + λ × 새 상품 클릭) / 노출 (선형), 로지스틱은 클릭 · 새 상품 클릭을 따로 예측해 p클릭 + λ·p새상품
- 요일: Instacart order_dow 0 = 일요일 (replay.target_time 과 같은 가정) → 주말 = 0, 6
"""
import math
import random

import numpy as np

from .replay import target_time
from .bandit_sim import DAYS, FIXED_NOW

EVENING = range(17, 23)          # 17~22시


# ------------------------------------------------------------------ 문맥 원본 → 특징
def raw_context(c, cx):
    """보상표에 같이 저장할 손님 원본 값 (특징은 나중에 FEATS 로 만듦)"""
    t = c["target"]
    x = cx["x"]
    return {"has": x[1], "logn": x[2], "avg": x[3], "maxf": x[4], "gap": x[5],
            "dow": int(t["dow"]), "hour": int(t["hour"]), "n": cx["n"]}


def _cols(raw):
    g = lambda k: np.array([r[k] for r in raw], dtype=float)  # noqa: E731
    dow, hour = g("dow"), g("hour")
    c = {"has": g("has"), "logn": g("logn"), "avg": g("avg"), "maxf": g("maxf"), "gap": g("gap"),
         "hsin": np.sin(2 * np.pi * hour / 24), "hcos": np.cos(2 * np.pi * hour / 24),
         "wkend": np.isin(dow, (0, 6)).astype(float),
         "dsin": np.sin(2 * np.pi * dow / 7), "dcos": np.cos(2 * np.pi * dow / 7),
         "eve": np.isin(hour, list(EVENING)).astype(float)}
    c.update({"wk_avg": c["wkend"] * c["avg"], "wk_logn": c["wkend"] * c["logn"],
              "eve_logn": c["eve"] * c["logn"], "eve_avg": c["eve"] * c["avg"],
              "wk_has": c["wkend"] * c["has"], "eve_maxf": c["eve"] * c["maxf"],
              "has_avg": c["has"] * c["avg"], "logn_maxf": c["logn"] * c["maxf"]})
    return c


BASE = ["has", "logn", "avg", "maxf", "gap"]
TIME = ["hsin", "hcos", "wkend", "dsin", "dcos"]
CROSS = ["wk_avg", "wk_logn", "eve_logn", "eve_avg", "wk_has", "eve_maxf"]
# 이름 → (표준화 안 하는 열, 표준화하는 열)  맨 앞에 상수 1 이 붙음
FEATS = {
    "base": (BASE, []),                        # 지금 LinUCB 와 같음
    "base_std": ([], BASE),
    "time": (BASE, TIME),
    "time_std": ([], BASE + TIME),
    "cross": (BASE, TIME + CROSS),
    "cross_std": ([], BASE + TIME + CROSS),
    "hist_cross": (BASE, ["has_avg", "logn_maxf"]),
}


def feature_matrix(raw, name, fit_idx):
    """손님 원본 → (N × d) 특징. fit_idx = 표준화 통계를 낼 손님 (개발용)"""
    keep, std = FEATS[name]
    c = _cols(raw)
    cols = [np.ones(len(raw))] + [c[k] for k in keep]
    for k in std:
        v = c[k]
        m, s = v[fit_idx].mean(), v[fit_idx].std()
        cols.append((v - m) / (s if s > 1e-9 else 1.0))
    return np.stack(cols, axis=1)


# ------------------------------------------------------------------ 정책
class Fixed:
    def __init__(self, arms, X, arm, **_):
        self.k = arms.index(arm)

    def choose(self, i, rng):
        return self.k

    def update(self, i, k, clk, new, imp):
        pass


class _Linear:
    """팔마다 릿지 회귀 (A = I + Σ x xᵀ), 보상 = (클릭 + λ·새 상품 클릭) / 노출"""

    def __init__(self, arms, X, lam=0.0, ridge=1.0, **_):
        self.X, self.lam = X, float(lam)
        K, d = len(arms), X.shape[1]
        self.Ainv = np.stack([np.eye(d) / ridge] * K)
        self.b = np.zeros((K, d))
        self.theta = np.zeros((K, d))

    def _mean_sd(self, x):
        mean = self.theta @ x
        sd = np.sqrt(np.maximum(np.einsum("kij,i,j->k", self.Ainv, x, x), 0.0))
        return mean, sd

    def update(self, i, k, clk, new, imp):
        if imp <= 0:
            return
        x = self.X[i]
        Ai = self.Ainv[k]
        Ax = Ai @ x
        self.Ainv[k] = Ai - np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[k] += (clk + self.lam * new) / imp * x
        self.theta[k] = self.Ainv[k] @ self.b[k]


def _argmax(v, rng):
    top = v.max()
    best = np.flatnonzero(v >= top - 1e-12)
    return int(best[0]) if len(best) == 1 else int(best[rng.integers(len(best))])


class LinUCB(_Linear):
    def __init__(self, arms, X, alpha=0.5, **kw):
        super().__init__(arms, X, **kw)
        self.alpha = float(alpha)

    def choose(self, i, rng):
        m, s = self._mean_sd(self.X[i])
        return _argmax(m + self.alpha * s, rng)


class LinTS(_Linear):
    """선형 Thompson: θ ~ N(θ̂, v²·A⁻¹). 문맥 하나에서 고르므로 θ·x ~ N(θ̂·x, v²·xᵀA⁻¹x) 를 바로 뽑아도 같음"""

    def __init__(self, arms, X, v=0.1, **kw):
        super().__init__(arms, X, **kw)
        self.v = float(v)

    def choose(self, i, rng):
        m, s = self._mean_sd(self.X[i])
        return _argmax(m + self.v * s * rng.standard_normal(len(m)), rng)


class _LogHead:
    """팔마다 베이즈 로지스틱 (라플라스 근사, 주문 1건 = 이항 관측 k / n 으로 뉴턴 한 걸음)"""

    def __init__(self, K, d, prior=1.0, bias0=-3.0):
        self.Hinv = np.stack([np.eye(d) / prior] * K)
        self.m = np.zeros((K, d))
        self.m[:, 0] = bias0                       # 시작 클릭률 ≈ 5%

    def sample(self, x, v, rng):
        mean = self.m @ x
        sd = np.sqrt(np.maximum(np.einsum("kij,i,j->k", self.Hinv, x, x), 0.0))
        z = mean + v * sd * rng.standard_normal(len(mean))
        return 1.0 / (1.0 + np.exp(-z))

    def update(self, k, x, hits, n):
        p = 1.0 / (1.0 + math.exp(-float(self.m[k] @ x)))
        w = n * p * (1 - p)
        Hi = self.Hinv[k]
        Hx = Hi @ x
        Hi = Hi - w * np.outer(Hx, Hx) / (1.0 + w * (x @ Hx))
        self.Hinv[k] = Hi
        self.m[k] = self.m[k] + Hi @ x * (hits - n * p)


class LogTS:
    def __init__(self, arms, X, v=1.0, lam=0.0, prior=1.0, **_):
        K, d = len(arms), X.shape[1]
        self.X, self.v, self.lam = X, float(v), float(lam)
        self.clk = _LogHead(K, d, prior)
        self.new = _LogHead(K, d, prior, bias0=-4.5) if self.lam else None

    def choose(self, i, rng):
        x = self.X[i]
        s = self.clk.sample(x, self.v, rng)
        if self.new is not None:
            s = s + self.lam * self.new.sample(x, self.v, rng)
        return _argmax(s, rng)

    def update(self, i, k, clk, new, imp):
        if imp <= 0:
            return
        x = self.X[i]
        self.clk.update(k, x, clk, imp)
        if self.new is not None:
            self.new.update(k, x, new, imp)


POLICIES = {"fixed": Fixed, "linucb": LinUCB, "lints": LinTS, "logts": LogTS}


def parse_spec(spec):
    """'linucb:feat=time,alpha=0.5,lam=3' → ('linucb', {'feat': 'time', 'alpha': '0.5', 'lam': '3'}); 'fixed:B'"""
    kind, _, rest = spec.partition(":")
    if kind == "fixed":
        return kind, {"arm": rest}
    kw = dict(p.split("=", 1) for p in rest.split(",") if p)
    return kind, kw


# ------------------------------------------------------------------ 시뮬레이션
def order_sequence(raw, idx, seed):
    """bandit_sim.order_sequence 와 같은 규칙 (요일 · 시간이 맞는 최근 30일 중 하루, seed 로) — 손님 부분집합용"""
    rnd = random.Random(seed)
    ts = [target_time({"dow": raw[i]["dow"], "hour": raw[i]["hour"]}, DAYS, rnd, FIXED_NOW) for i in idx]
    return [idx[j] for j in sorted(range(len(idx)), key=lambda j: ts[j])]


def simulate(R, arms, policy, order, seed):
    """R = {"clk","new","imp"}: (K × N) 배열. → 합계 · 팔 선택 비율"""
    rng = np.random.default_rng(seed * 7919 + 17)
    clk_a, new_a, imp_a = R["clk"], R["new"], R["imp"]
    tot = {"clk": 0, "new": 0, "imp": 0}
    picks = np.zeros(len(arms), dtype=int)
    for i in order:
        k = policy.choose(i, rng)
        c, n, m = int(clk_a[k, i]), int(new_a[k, i]), int(imp_a[k, i])
        policy.update(i, k, c, n, m)
        tot["clk"] += c
        tot["new"] += n
        tot["imp"] += m
        picks[k] += 1
    tot["picks"] = {a: round(float(picks[j]) / max(1, len(order)), 4) for j, a in enumerate(arms)}
    return tot
