"""추천 방식(팔) 고르기 밴딧 — 팔마다 성공 · 실패 수만 가지는 작은 모듈 (표준 라이브러리만, 웹 import 없음)

    b = BetaBandit(["A", "B", "C"], policy="thompson")          # 균등 시작 Beta(1, 1)
    arm = b.select(rng, group="short")                            # 그룹(손님 묶음)마다 따로 배움 (None = 하나로)
    b.update(arm, success=클릭 수, fail=노출 - 클릭 수, group="short")
    b.save(path) / BetaBandit.load(path)                          # json (쓰는 도중 꺼져도 안 깨지게 .tmp → 바꿔치기)

정책
  thompson   팔마다 Beta(prior_a + 성공, prior_b + 실패) 에서 하나씩 뽑아 가장 큰 팔
  epsilon    epsilon 확률로 무작위, 나머지는 평균(prior 포함)이 가장 큰 팔 (같으면 무작위)
  uniform    항상 무작위 (비교 기준)
prior      {팔: (a, b)} 시작 분포 (기존 재생 CTR 로 만들 수 있음). 없으면 (1, 1)
discount   0~1. update 할 때마다 그 그룹의 모든 팔 성공 · 실패 수에 곱함 (오래된 기록을 덜 믿음, None = 안 함)
           (실제 날짜가 있는 웹 기록에서 의미가 있음 — 순서를 섞은 재생 시뮬레이션에서는 효과가 드러나지 않음)

1단계(이번)는 재생 시뮬레이션(pickup/analytics/bandit_sim.py)에서만 씀. 웹 API 에는 아직 연결하지 않음
"""
import json
import random
from pathlib import Path

POLICIES = ("thompson", "epsilon", "uniform")
VERSION = 1


class BetaBandit:
    def __init__(self, arms, policy="thompson", prior=None, discount=None, epsilon=0.1):
        if not arms:
            raise ValueError("팔이 없어요")
        if policy not in POLICIES:
            raise ValueError(f"policy 는 {' / '.join(POLICIES)}")
        if discount is not None and not 0 < discount <= 1:
            raise ValueError("discount 는 0 초과 1 이하")
        self.arms = list(dict.fromkeys(arms))
        self.policy = policy
        self.prior = {a: tuple(map(float, (prior or {}).get(a, (1.0, 1.0)))) for a in self.arms}
        self.discount = discount
        self.epsilon = epsilon
        self.state = {}                    # 그룹 키(str) → {팔: [성공, 실패]} (prior 는 따로)

    @staticmethod
    def _key(group):
        return "*" if group is None else str(group)

    def counts(self, group=None):
        g = self.state.setdefault(self._key(group), {})
        for a in self.arms:
            g.setdefault(a, [0.0, 0.0])
        return g

    def params(self, arm, group=None):
        """(a, b) = prior + 성공 · 실패"""
        s, f = self.counts(group)[arm]
        a0, b0 = self.prior[arm]
        return a0 + s, b0 + f

    def mean(self, arm, group=None):
        a, b = self.params(arm, group)
        return a / (a + b)

    def select(self, rng=None, group=None, arms=None):
        """팔 하나. arms 로 이번에 고를 수 있는 팔만 줄 수 있음 (예: 모델이 없는 팔 빼기)"""
        rng = rng or random
        cand = [a for a in (arms or self.arms) if a in self.prior]
        if not cand:
            raise ValueError("고를 수 있는 팔이 없어요")
        if self.policy == "uniform" or (self.policy == "epsilon" and rng.random() < self.epsilon):
            return rng.choice(cand)
        if self.policy == "thompson":
            draws = [(rng.betavariate(*self.params(a, group)), a) for a in cand]
        else:
            draws = [(self.mean(a, group), a) for a in cand]
        best = max(d for d, _ in draws)
        return rng.choice([a for d, a in draws if d == best])

    def update(self, arm, success, fail, group=None):
        if arm not in self.prior:
            raise KeyError(arm)
        if success < 0 or fail < 0:
            raise ValueError("성공 · 실패 수는 0 이상")
        g = self.counts(group)
        if self.discount is not None and self.discount < 1:
            for v in g.values():
                v[0] *= self.discount
                v[1] *= self.discount
        g[arm][0] += success
        g[arm][1] += fail

    # ------------------------------------------------------------ 저장 · 불러오기
    def to_dict(self):
        return {"version": VERSION, "arms": self.arms, "policy": self.policy, "epsilon": self.epsilon,
                "discount": self.discount, "prior": {a: list(p) for a, p in self.prior.items()},
                "state": {g: {a: list(v) for a, v in arms.items()} for g, arms in self.state.items()}}

    @classmethod
    def from_dict(cls, d):
        b = cls(d["arms"], d.get("policy", "thompson"), {a: tuple(p) for a, p in d.get("prior", {}).items()},
                d.get("discount"), d.get("epsilon", 0.1))
        for g, arms in (d.get("state") or {}).items():
            for a, v in arms.items():
                if a in b.prior:                     # 그사이 빠진 팔의 기록은 버림, 새 팔은 prior 에서 시작
                    b.counts(None if g == "*" else g)[a] = [float(v[0]), float(v[1])]
        return b

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
