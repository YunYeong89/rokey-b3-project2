#!/usr/bin/env python3
"""장바구니 밴딧(LinUCB) 사전 학습 값 내보내기 → data/recommend/bandit_v1/warm_start.json (웹 pickup/rec_bandit.py 가 읽음)

    cd pickup_web
    python3 analysis/scripts/bandit_export_warm.py --src <bandit_loop 결과 폴더>     # 기본 data/rec_compare/bandit_loop

입력 (git 제외, bandit_loop.py prepare-prior 가 만든 것):
  prior_table.npz   기존 재생 손님 2,962명 × 팔 6개의 노출 · 클릭 · 새 상품 클릭 수 (손님 ID 없음)
  prior_raw.json    같은 손님의 문맥 원본 (has, logn, avg, maxf, gap ...)
오프라인 bandit_loop 의 warm=1 과 똑같이: 손님마다 모든 팔을 한 번씩 업데이트 (A = I + Σ x xᵀ, b = Σ r x).
b 는 클릭 부분(b_click)과 새 상품 클릭 부분(b_new)을 따로 저장 → 웹에서 b = b_click + λ · b_new (λ 를 바꿔도 다시 내보낼 필요 없음)

내보내는 것: 팔별 6×6 행렬 A, 길이 6 벡터 b_click · b_new, 업데이트 수, 특징 스케일 규칙, 확인용 θ(λ=3.5).
손님 ID · 손님별 행은 넣지 않음 (합계 행렬만). 마지막에 오프라인 LinUCB(bandit_loop) 와 θ 가 같은지 확인.
"""
import argparse
import json
import os
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))         # pickup_web/analysis/scripts/
HERE = os.path.dirname(os.path.dirname(SCRIPTS))             # pickup_web/ (data/ · pickup 패키지 기준)
OUT = os.path.join(HERE, "data", "recommend", "bandit_v1", "warm_start.json")
FEATURES = ["bias", "has_history", "log_orders", "avg_basket", "max_repurchase", "gap_days"]
SCALE = {   # 웹 pickup/rec_bandit.features() 와 오프라인 bandit_sim.context() 의 x 가 같은 규칙
    "bias": "1",
    "has_history": "1 if n > 0 else 0",
    "log_orders": "log1p(n) / 3",
    "avg_basket": "(평균 주문당 상품 수) / 5",
    "max_repurchase": "max(상품별 산 주문 수) / n (n = 0 이면 0)",
    "gap_days": "min(마지막 주문 뒤 지난 날짜, 30) / 30",
    "n": "상품 2개 이상인 지난 주문 수 (replay.MIN_ITEMS)",
    "standardize": "없음 (평균 · 표준편차 표준화 안 함, 위 고정 상수만)",
}


def x_of(r):
    return [1.0, float(r["has"]), float(r["logn"]), float(r["avg"]), float(r["maxf"]), float(r["gap"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(HERE, "data", "rec_compare", "bandit_loop"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=3.5)
    a = ap.parse_args()

    z = np.load(os.path.join(a.src, "prior_table.npz"))
    arms = [str(x) for x in z["arms"]]
    clk, new, imp = z["clk"], z["new"], z["imp"]
    raw = json.load(open(os.path.join(a.src, "prior_raw.json"), encoding="utf-8"))
    X = np.array([x_of(r) for r in raw])
    K, N = clk.shape
    assert N == len(raw) and X.shape[1] == len(FEATURES)

    d = len(FEATURES)
    A = np.stack([np.eye(d)] * K)
    b_click, b_new = np.zeros((K, d)), np.zeros((K, d))
    n_up = np.zeros(K, dtype=int)
    for j in range(N):                               # 오프라인 run_spec(warm=1) 과 같은 순서 (손님 → 팔)
        for k in range(K):
            if imp[k, j] <= 0:
                continue
            x = X[j]
            A[k] += np.outer(x, x)
            b_click[k] += clk[k, j] / imp[k, j] * x
            b_new[k] += new[k, j] / imp[k, j] * x
            n_up[k] += 1
    theta = {arm: np.linalg.solve(A[k], b_click[k] + a.lam * b_new[k]) for k, arm in enumerate(arms)}

    # 오프라인 LinUCB(bandit_loop) 로 같은 업데이트를 해서 θ 가 같은지
    sys.path.insert(0, HERE)
    from pickup.analytics import bandit_loop as bl
    pol = bl.LinUCB(arms, X, alpha=a.alpha, lam=a.lam)
    for j in range(N):
        for k in range(K):
            pol.update(j, k, int(clk[k, j]), int(new[k, j]), int(imp[k, j]))
    diff = max(float(np.abs(pol.theta[k] - theta[arm]).max()) for k, arm in enumerate(arms))
    print(f"오프라인 LinUCB 와 θ 최대 차이 {diff:.2e}")
    assert diff < 1e-9, diff

    r6 = lambda v: [round(float(x), 12) for x in v]  # noqa: E731
    out = {
        "version": 1, "policy": "linucb", "arms": arms, "features": FEATURES, "scale": SCALE,
        "ridge": 1.0, "alpha": a.alpha, "lam": a.lam,
        "reward": "(클릭 + λ × 새 상품 클릭) / 노출, 장바구니 세션(주문) 하나에 한 번",
        "A": {arm: [r6(row) for row in A[k]] for k, arm in enumerate(arms)},
        "b_click": {arm: r6(b_click[k]) for k, arm in enumerate(arms)},
        "b_new": {arm: r6(b_new[k]) for k, arm in enumerate(arms)},
        "n_updates": {arm: int(n_up[k]) for k, arm in enumerate(arms)},
        "theta_check": {arm: r6(theta[arm]) for arm in arms},
        "source": {"prior_customers": int(N), "warm_passes": 1,
                   "note": "Instacart 재생 손님(평가 표본과 겹치지 않음)의 합계 행렬만. 손님 ID · 손님별 행 없음"},
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"저장 {a.out} · 팔 {arms} · 손님 {N}명 · 업데이트 {dict(zip(arms, n_up.tolist()))}")


if __name__ == "__main__":
    main()
