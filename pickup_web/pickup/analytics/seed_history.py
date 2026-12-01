"""실제 기록 폴더(data/runtime)에 대시보드용 더미 기록 '어제까지 30일치'를 한 번만 채우기 / 지우기

    cd pickup_web
    python3 -m pickup.analytics.seed_history            # 넣기 (이미 더미가 있으면 넣지 않고 알려 줌)
    python3 -m pickup.analytics.seed_history --clear    # 더미만 지우기
    (다른 폴더: PICKUP_RUNTIME_DIR=<폴더> python3 -m pickup.analytics.seed_history)

서버를 끈 상태에서 실행하세요 (켜 둔 서버는 대시보드 캐시 때문에 다시 켜야 반영됨)

만드는 값은 --demo 와 같은 시뮬레이션(demo.py)이고, 실제 기록과 섞여도 구분되게 다음처럼 남김
  - 모든 기록 source='mock' (대시보드 '데이터' 필터에서 데모(mock)로 보임, 화면 위에 '시연 데이터 포함' 띠)
  - 표시: 주문 uid · 추천 rec_id 가 'seed-mock-' 로 시작 -> 확인 · 삭제는 이 표시가 있는 mock 행만
    (--mock 서버로 받은 테스트 주문도 source='mock' 이지만 표시가 없으므로 남음.
     history.py seed 의 'seed-user3-0' 같은 샘플 이력과도 안 겹침)
  - 주문 번호는 음수 (-1, -2, ...) -> orders.json 의 실제 주문 번호와 안 겹침
  - 더미 회원은 seed_cust01 ~ seed_cust40 (로그인 계정 users.json 에는 넣지 않음 -> 실제 회원의 R 추천에 영향 없음)
  - 오늘 날짜 기록은 만들지 않음 (오늘 매출 · 수령 대기는 실제 주문만)
  - inventory.json(현재 재고), orders.json, users.json, 카메라 개수는 건드리지 않음
  - inventory_history(하루 마지막 재고)는 실제 기록이 없는 (날짜, 상품) 칸만 채우고 source='mock'

쓰는 테이블 (customer_history.db): orders, order_items, rec_events, robot_logs, stockout_events, purchases,
  inventory_history  +  forecast_history 의 오늘 내장 예측(fixed_mean, moving_average)을 지워 다시 계산되게 함
"""
import argparse
import random
import sys
import time
from pathlib import Path

from ..config import RUNTIME
from .common import kst_date
from .db import AnalyticsDB
from .demo import DAYS, _Seeder

MARK = "seed-mock-"
CUST_PREFIX = "seed_cust"
_LIKE = MARK + "%"
_ORDERS = "SELECT order_uid FROM orders WHERE source='mock' AND order_uid LIKE ?"


def _open(runtime_dir):
    from ..history import CustomerHistory     # purchases · rec_events 테이블을 만들어 둠
    rt = Path(runtime_dir)
    rt.mkdir(parents=True, exist_ok=True)
    path = rt / "customer_history.db"
    return rt, CustomerHistory(path), AnalyticsDB(path)


def count(db):
    """지금 들어 있는 더미 기록 수 (테이블별)"""
    q = lambda sql, *a: db.query(sql, a)[0]["n"]
    return {
        "orders": q("SELECT COUNT(*) AS n FROM orders WHERE source='mock' AND order_uid LIKE ?", _LIKE),
        "order_items": q(f"SELECT COUNT(*) AS n FROM order_items WHERE order_uid IN ({_ORDERS})", _LIKE),
        "purchases": q(f"SELECT COUNT(*) AS n FROM purchases WHERE order_uid IN ({_ORDERS})", _LIKE),
        "rec_events": q("SELECT COUNT(*) AS n FROM rec_events WHERE source='mock' AND rec_id LIKE ?", _LIKE),
        "robot_logs": q("SELECT COUNT(*) AS n FROM robot_logs WHERE source='mock' AND order_uid LIKE ?", _LIKE),
        "stockout_events": q("SELECT COUNT(*) AS n FROM stockout_events WHERE source='mock' AND order_uid LIKE ?", _LIKE),
        "inventory_history": q("SELECT COUNT(*) AS n FROM inventory_history WHERE source='mock'"),
    }


def _drop_today_forecasts(db):
    """오늘 내장 예측은 대시보드를 처음 열 때 판매 기록으로 계산해 저장됨 -> 더미를 넣거나 뺀 뒤 다시 계산되게"""
    db._write("DELETE FROM forecast_history WHERE target_date=? AND model IN ('fixed_mean','moving_average')",
              (kst_date(time.time()),))


def seed(runtime_dir=RUNTIME, seed=42):
    """더미 넣기. 이미 있으면 (False, 지금 개수), 넣었으면 (True, 넣은 개수)"""
    rt, hist, db = _open(runtime_dir)
    try:
        have = count(db)
        if have["orders"] or have["rec_events"]:
            return False, have
        _Seeder(db, hist, rt, random.Random(seed), uid_prefix=MARK, order_sign=-1, cust_prefix=CUST_PREFIX,
                end_days_ago=1, inv_source="mock", save_inv=False).run()
        _drop_today_forecasts(db)
        return True, count(db)
    finally:
        db.db.close()
        hist.db.close()


def clear(runtime_dir=RUNTIME):
    """더미만 지우기 (seed-mock- 표시가 있는 mock 행 + source='mock' 인 inventory_history 칸). 지운 개수"""
    rt, hist, db = _open(runtime_dir)
    try:
        before = count(db)
        with db.lock, db.db:   # 한 번에 (중간에 실패하면 아무것도 안 지움)
            x = db.db.execute
            x(f"DELETE FROM order_items WHERE order_uid IN ({_ORDERS})", (_LIKE,))
            x(f"DELETE FROM purchases WHERE order_uid IN ({_ORDERS})", (_LIKE,))
            x("DELETE FROM orders WHERE source='mock' AND order_uid LIKE ?", (_LIKE,))
            x("DELETE FROM rec_events WHERE source='mock' AND rec_id LIKE ?", (_LIKE,))
            x("DELETE FROM robot_logs WHERE source='mock' AND order_uid LIKE ?", (_LIKE,))
            x("DELETE FROM stockout_events WHERE source='mock' AND order_uid LIKE ?", (_LIKE,))
            x("DELETE FROM inventory_history WHERE source='mock'")
        _drop_today_forecasts(db)
        return before
    finally:
        db.db.close()
        hist.db.close()


def _fmt(counts):
    return ", ".join(f"{k} {v}" for k, v in counts.items())


def main(argv=None):
    ap = argparse.ArgumentParser(description="대시보드용 더미 기록 (어제까지 30일치, source='mock') 넣기 / 지우기")
    ap.add_argument("--clear", action="store_true", help="더미 기록만 지우기 (--mock 테스트 기록은 남김)")
    ap.add_argument("--seed", type=int, default=42, help="난수 시드 (기본 42)")
    a = ap.parse_args(argv)
    print(f"[seed] 기록 폴더: {RUNTIME}")
    if a.clear:
        n = clear(RUNTIME)
        print(f"[seed] 더미 기록을 지웠어요: {_fmt(n)}" if any(n.values()) else "[seed] 지울 더미 기록이 없어요")
        return 0
    made, n = seed(RUNTIME, a.seed)
    if not made:
        print(f"[seed] 이미 더미 기록이 있어서 넣지 않았어요: {_fmt(n)}\n"
              "       다시 넣으려면 먼저: python3 -m pickup.analytics.seed_history --clear")
        return 1
    print(f"[seed] 어제까지 {DAYS}일치 더미 기록을 넣었어요: {_fmt(n)}\n"
          "       서버가 켜져 있으면 다시 켜야 대시보드에 반영돼요")
    return 0


if __name__ == "__main__":
    sys.exit(main())
