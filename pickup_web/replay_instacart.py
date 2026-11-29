#!/usr/bin/env python3
"""분석 탭 시뮬레이션 데이터: Instacart 손님 재생 (source='replay')

    python3 replay_instacart.py --instacart ~/data/instacart            # 손님 300명, 최근 30일
    python3 replay_instacart.py --instacart DIR --customers 500 --days 30 --seed 1 --fresh
    python3 web_server.py --replay                                       # 재생 결과로 분석 화면 보기

--instacart 폴더에 orders.csv, order_products__prior.csv, order_products__train.csv 가 있어야 함
(Kaggle psparks/instacart-market-basket-analysis. 원본 CSV 는 git 에 올리지 않음)
기록은 --out (기본 data/replay_runtime) 에만 씀 -> 운영 기록(data/runtime)과 섞이지 않음
방법은 pickup/analytics/replay.py 맨 위 설명
"""
import argparse
import os
import shutil
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "data", "replay_runtime")


def summary(db_path):
    """추천 유형별 노출 · 클릭 · 구매, CTR, 전환율"""
    db = sqlite3.connect(db_path)
    rows = db.execute("SELECT COALESCE(algo,'-'), event, COUNT(*) FROM rec_events GROUP BY 1, 2").fetchall()
    db.close()
    g = {}
    for algo, ev, n in rows:
        g.setdefault(algo, {"impression": 0, "click": 0, "purchase": 0})[ev] = n
    out = []
    for algo in ("R", "S", "C", "popular"):
        v = g.get(algo, {"impression": 0, "click": 0, "purchase": 0})
        imp = v["impression"]
        out.append((algo, imp, v["click"], v["purchase"], v["click"] / imp if imp else None,
                    v["purchase"] / imp if imp else None))
    return out


def main():
    ap = argparse.ArgumentParser(description="Instacart 손님 재생으로 분석 탭 시뮬레이션 데이터 만들기")
    ap.add_argument("--instacart", required=True, help="Instacart CSV 폴더 (orders.csv, order_products__prior/train.csv)")
    ap.add_argument("--customers", type=int, default=300, help="재생할 손님 수 (기본 300)")
    ap.add_argument("--days", type=int, default=30, help="재생 주문을 펼칠 최근 일 수 (기본 30)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=DEFAULT_OUT, help="기록 폴더 (PICKUP_RUNTIME_DIR, 기본 data/replay_runtime)")
    ap.add_argument("--fresh", action="store_true", help="--out 폴더를 지우고 새로 만듦")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    if os.path.abspath(os.path.join(HERE, "data", "runtime")) == out:
        sys.exit("운영 기록 폴더(data/runtime)에는 쓰지 않아요. --out 을 다른 폴더로")
    if args.fresh and os.path.isdir(out):
        shutil.rmtree(out)
    if os.path.exists(os.path.join(out, "customer_history.db")):
        sys.exit(f"{out} 에 이미 기록이 있어요. 새로 만들려면 --fresh")
    os.makedirs(out, exist_ok=True)
    os.environ["PICKUP_RUNTIME_DIR"] = out          # pickup 패키지를 import 하기 전에

    from pickup.analytics.replay import load_customers, replay
    from pickup.service import PickupService

    t0 = time.time()
    customers = load_customers(args.instacart, n=args.customers, seed=args.seed)
    svc = PickupService()
    st = replay(svc, customers, days=args.days, seed=args.seed)
    print(f"[replay] 끝 ({time.time() - t0:.0f}초): 재생 주문 {st.get('replayed_orders', 0)}건, "
          f"과거 주문 {st.get('history_orders', 0)}건, 추천 클릭 {st.get('clicks', 0)}건 -> {out}")
    print("\n추천 유형  노출  클릭  구매   CTR    전환율")
    for algo, imp, clk, pur, ctr, conv in summary(os.path.join(out, "customer_history.db")):
        f = lambda x: "-" if x is None else f"{x * 100:5.1f}%"
        print(f"{algo:8s} {imp:5d} {clk:5d} {pur:5d}  {f(ctr)}  {f(conv)}")
    print("\n분석 화면: python3 web_server.py --replay")


if __name__ == "__main__":
    main()
