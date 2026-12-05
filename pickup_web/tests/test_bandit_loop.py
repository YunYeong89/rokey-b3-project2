"""bandit_loop 정책 · 특징 (실험 코드) — 작은 가짜 보상표로"""
import numpy as np

from pickup.analytics import bandit_loop as bl


def _raw(n, rng):
    return [{"has": float(i % 2), "logn": rng.random(), "avg": rng.random(), "maxf": rng.random(), "gap": rng.random(),
             "dow": i % 7, "hour": i % 24, "n": i % 5} for i in range(n)]


def test_feature_shapes_and_standardized():
    raw = _raw(200, np.random.default_rng(0))
    fit = np.arange(140)
    assert bl.feature_matrix(raw, "base", fit).shape == (200, 6)
    X = bl.feature_matrix(raw, "time", fit)
    assert X.shape == (200, 11)
    assert np.allclose(X[fit, 6:].mean(axis=0), 0, atol=1e-9)
    assert np.all(X[:, 0] == 1)
    assert bl.feature_matrix(raw, "cross", fit).shape == (200, 17)


def test_policies_learn_context_dependent_best_arm():
    """팔 0 은 has=1 손님에게, 팔 1 은 has=0 손님에게 잘 맞음 → 문맥 정책은 둘 다 고정 팔보다 좋아야 함"""
    rng = np.random.default_rng(1)
    raw = _raw(3000, rng)
    N = len(raw)
    has = np.array([r["has"] for r in raw])
    imp = np.full((2, N), 3)
    clk = np.zeros((2, N), dtype=int)
    clk[0] = rng.binomial(3, np.where(has == 1, 0.5, 0.05))
    clk[1] = rng.binomial(3, np.where(has == 1, 0.05, 0.5))
    R = {"clk": clk, "new": np.zeros_like(clk), "imp": imp}
    X = bl.feature_matrix(raw, "base", np.arange(N))
    order = list(range(N))
    fixed = max(clk[0].sum(), clk[1].sum())
    for kind, kw in (("linucb", {"alpha": 0.5}), ("lints", {"v": 0.2}), ("logts", {"v": 1.0})):
        tot = bl.simulate(R, ["a", "b"], bl.POLICIES[kind](["a", "b"], X, **kw), order, seed=1)
        assert tot["clk"] > fixed * 1.5, (kind, tot["clk"], fixed)


def test_simulate_deterministic():
    rng = np.random.default_rng(2)
    raw = _raw(300, rng)
    R = {"clk": rng.integers(0, 2, (3, 300)), "new": np.zeros((3, 300), dtype=int), "imp": np.full((3, 300), 3)}
    X = bl.feature_matrix(raw, "time", np.arange(300))
    a = bl.simulate(R, list("abc"), bl.LinTS(list("abc"), X, v=0.3), list(range(300)), 5)
    b = bl.simulate(R, list("abc"), bl.LinTS(list("abc"), X, v=0.3), list(range(300)), 5)
    assert a == b


def test_parse_spec():
    assert bl.parse_spec("fixed:B") == ("fixed", {"arm": "B"})
    assert bl.parse_spec("linucb:feat=time,alpha=0.5,lam=3") == ("linucb", {"feat": "time", "alpha": "0.5", "lam": "3"})
