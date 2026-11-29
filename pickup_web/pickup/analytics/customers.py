"""고객 구매 행동 분석 (판매 · 고객 탭의 신규 · 재구매, 추천 탭의 상품 간 lift 히트맵)

고객 = 로그인 ID (customer_id). 비회원 주문은 고객을 이어서 알아볼 수 없으므로 고객별 지표에서는 빼고,
연관성(lift) 분석에만 넣음. 개인정보는 저장하지 않고 ID 별 집계만 반환 (원본 주문 목록은 내려보내지 않음).

재구매 고객 = 기간 안에 산 회원 중, 기간 끝까지 주문이 2번 이상인 회원 (기간 전 구매 포함)
연관성: lift(A,B) = n(A,B) * N / (n(A) * n(B))   (N = 기간 안 주문 수, 비회원 포함)
"""
from collections import Counter
from itertools import combinations

from .common import collecting
from .sales import first_order_ts, item_filter, load_orders, pname, sold_orders

MIN_CUSTOMERS = 2         # 고객 지표를 보여 주는 최소 회원 수
MIN_ASSOC_ORDERS = 10     # 연관성 분석 최소 주문 수 (적으면 lift 가 크게 흔들림)
HEATMAP_TOP = 8


def customers(db, f):
    """신규(첫 구매) · 재구매 회원 수와 재구매 고객 비율"""
    s_ts, e_ts, s, e = f.bounds(first_order_ts(db, f))
    keep = item_filter(f)
    period = sold_orders(load_orders(db, f, s_ts, e_ts), keep)
    before = sold_orders(load_orders(db, f, None, s_ts), keep)
    n_orders = Counter(o["customer_id"] for o in before + period if o["customer_id"])
    active = {o["customer_id"] for o in period if o["customer_id"]}
    if len(active) < MIN_CUSTOMERS:
        return collecting("고객을 이어서 알아볼 수 있는 회원 주문이 부족해요 (비회원 주문은 고객별 분석에서 제외)",
                          len(active), MIN_CUSTOMERS)
    repeat = sum(1 for c in active if n_orders[c] >= 2)
    return {"status": "ok", "active": len(active), "first": len(active) - repeat, "repeat": repeat,
            "repeat_rate": round(repeat / len(active), 4)}


def association(db, f):
    """판매 상위 상품끼리의 lift 히트맵 (이 웹의 실제 주문, 비회원 포함)"""
    s_ts, e_ts, _, _ = f.bounds(first_order_ts(db, f))
    period = sold_orders(load_orders(db, f, s_ts, e_ts), item_filter(f))
    n = len(period)
    if n < MIN_ASSOC_ORDERS:
        return collecting("연관성(lift)은 주문이 더 쌓여야 의미가 있어요", n, MIN_ASSOC_ORDERS)
    single, pair = Counter(), Counter()
    for o in period:
        ids = sorted({it["product_id"] for it in o["items"]})
        single.update(ids)
        pair.update(combinations(ids, 2))
    top = [pid for pid, _ in single.most_common(HEATMAP_TOP)]

    def lift(a, b):
        c = pair[tuple(sorted((a, b)))]
        return round(c * n / (single[a] * single[b]), 2) if c else 0

    return {"status": "ok", "orders": n, "ids": top, "names": [pname(p) for p in top],
            "lift": [[None if a == b else lift(a, b) for b in top] for a in top]}
