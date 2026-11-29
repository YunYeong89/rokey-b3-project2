"""재고 (보충 필요 · 품절 · 카메라 불일치 · 회전율, 현재 vs 목표 재고)

계산 구조
  보호기간          = 입고 소요 기간(lead_time_days) + 재고 검토 주기(review_period_days)
  목표 재고량       = 보호기간의 예상 수요 + 안전재고
  재고 포지션       = 현재 재고(진열 + 창고) + 입고 예정 - 아직 담지 않은 확정 주문 수량
  보충 필요 수량    = max(0, 목표 재고량 - 재고 포지션)
  - 재고는 로봇 done 때 차감됨(Store.apply_picked). 그래서 '아직 담지 않은 확정 주문' = 로봇이 처리 중인(in_progress) 주문뿐이고,
    수령 대기(ready_for_pickup) 주문은 이미 차감되었으므로 다시 빼지 않음

목표 재고는 두 가지를 따로 보여 줌
  설정 목표   data/inventory_policy.json (관리자 설정, 없으면 products.json 의 처음 재고)
  예측 목표   자체 판매 데이터로 만든 예측 (min_history_days 일 이상 쌓이기 전에는 '참고'로만, 적용은 설정 목표)

예측 목표에 쓰는 일 판매 예측
  fixed_mean, moving_average : 이 웹의 판매 기록 평균으로 서버가 직접 계산 (하루 한 번 forecast_history 에 저장)
  외부 모듈이 AnalyticsDB.save_forecasts() 로 다른 모델 결과를 넣으면 그 값을 먼저 씀
  (Holt-Winters · SARIMA · LightGBM 등은 구현돼 있지 않음)

장부 vs 카메라 불일치 = 로봇이 카메라로 센 개수(/vision_count)가 진열 재고와 다른 상품 수 (Store.rows 의 vision)
재고 회전율 = 기간 판매량 / 기간 평균 보유 재고 (inventory_history 의 하루 마지막 재고)
"""
import json
import math
from collections import Counter, defaultdict
from statistics import mean, pstdev

from ..catalog import PRODUCTS
from ..config import INVENTORY_POLICY_FILE
from .common import collecting, day_start, days_between, kst_date
from .sales import first_order_ts, load_orders, pname, sold_orders

BUILTIN_MODELS = ("fixed_mean", "moving_average")
DEFAULTS = {"lead_time_days": 2, "review_period_days": 1, "safety_stock": 2, "service_z": 1.65,
            "min_history_days": 14, "ma_window_days": 7}
INITIAL = {p["id"]: p.get("stock", 0) + p.get("warehouse", 0) for p in PRODUCTS}


def load_policy(path=INVENTORY_POLICY_FILE):
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    d = {**DEFAULTS, **(raw.get("defaults") or {})}
    per = raw.get("products") or {}
    return d, {pid: {**d, "target_stock": INITIAL.get(pid, 0), "incoming": 0, **(per.get(pid) or {})}
               for pid in INITIAL}


def daily_sales(db, f, s, e):
    """{pid: {date: 판매 수량}} (판매 완료 주문, 한국 날짜)"""
    out = defaultdict(Counter)
    for o in sold_orders(load_orders(db, f, day_start(s), day_start(e) + 86400), lambda pid: True):
        d = kst_date(o["created_at"])
        for it in o["items"]:
            out[it["product_id"]][d] += it["sold_qty"]
    return out


def ensure_forecasts(db, f, today):
    """오늘 날짜 예측이 없으면 서버 내장 모델(Fixed Mean, Moving Average)로 한 번 계산해 저장.
    재학습은 매 주문이 아니라 하루 한 번만 (같은 날 다시 불러도 UNIQUE 라 그대로)"""
    first = first_order_ts(db, f)
    if not first or kst_date(first) >= today:
        return
    have = db.query("SELECT 1 FROM forecast_history WHERE target_date=? AND model IN ('fixed_mean','moving_average')"
                    " LIMIT 1", (today,))
    if have:
        return
    pol, _ = load_policy()
    days = days_between(kst_date(first), today)[:-1]   # 오늘 전까지
    hist = daily_sales(db, f, days[0], days[-1])
    win = days[-int(pol["ma_window_days"]):]
    rows = []
    for pid in INITIAL:
        h = hist.get(pid, {})
        rows.append({"product_id": pid, "target_date": today, "model": "fixed_mean", "model_version": "builtin-1",
                     "qty": round(sum(h.get(d, 0) for d in days) / len(days), 3)})
        rows.append({"product_id": pid, "target_date": today, "model": "moving_average",
                     "model_version": f"builtin-ma{len(win)}", "qty": round(sum(h.get(d, 0) for d in win) / len(win), 3)})
    db.save_forecasts(rows)


def inventory(db, f, store_rows, reserved):
    """store_rows: Store.rows() (지금 재고), reserved: {pid: 로봇이 처리 중인 주문의 수량}"""
    pol, per = load_policy()
    today = kst_date(f.now)
    first = first_order_ts(db, f)
    start = kst_date(first) if first else today
    span_days = len(days_between(start, today))
    enough = first is not None and span_days - 1 >= pol["min_history_days"]   # 오늘 빼고 꽉 찬 날 수
    hist_days = days_between(start, today)
    hist = daily_sales(db, f, start, today)
    win = hist_days[-int(pol["ma_window_days"]) - 1:-1] or hist_days   # 최근 n일 (오늘 제외, 오늘만 있으면 오늘)

    latest = {}   # pid -> 오늘 날짜의 가장 최근 예측 (외부 모델 우선)
    for r in db.query("SELECT product_id, model, model_version, qty FROM forecast_history WHERE target_date=?"
                      " ORDER BY created_at", (today,)):
        latest.setdefault(r["product_id"], {})[r["model"]] = r

    rows = []
    for p in store_rows:
        pid = p["id"]
        cfg = per.get(pid, {**pol, "target_stock": 0, "incoming": 0})
        protect = cfg["lead_time_days"] + cfg["review_period_days"]
        h = hist.get(pid, {})
        series = [h.get(d, 0) for d in win]
        avg = round(mean(series), 3) if series else 0.0
        fc = latest.get(pid, {})
        ext = [m for m in fc if m not in BUILTIN_MODELS]
        model = ext[-1] if ext else "moving_average" if "moving_average" in fc else None
        daily_fc = fc[model]["qty"] if model else avg
        demand = round(daily_fc * protect, 2)
        sigma = pstdev(series) if len(series) > 1 else 0.0
        safety_fc = max(cfg["safety_stock"], math.ceil(cfg["service_z"] * sigma * math.sqrt(protect)))
        target_fc = math.ceil(demand + safety_fc)
        target_cfg = int(cfg["target_stock"])
        applied = target_fc if enough else target_cfg
        on_hand = p["stock"] + p["warehouse"]
        position = on_hand + int(cfg["incoming"]) - int(reserved.get(pid, 0))
        need = max(0, applied - position)
        state = "out" if on_hand == 0 else "reorder" if need > 0 else "ok"
        rows.append({"id": pid, "name": p["name"], "emoji": p.get("emoji"), "robot": p.get("robot"),
                     "stock": p["stock"], "warehouse": p["warehouse"], "on_hand": on_hand,
                     "avg_daily": avg, "forecast_daily": round(daily_fc, 3), "forecast_model": model or "recent_avg",
                     "forecast_protect": demand, "protect_days": protect,
                     "safety": cfg["safety_stock"], "safety_forecast": safety_fc,
                     "target_config": target_cfg, "target_forecast": target_fc, "target_applied": applied,
                     "target_basis": "forecast" if enough else "config",
                     "incoming": int(cfg["incoming"]), "reserved": int(reserved.get(pid, 0)),
                     "position": position, "reorder": need, "state": state})

    mismatch = [{"id": p["id"], "name": p["name"], "stock": p["stock"], "vision": p.get("vision")}
                for p in store_rows if p.get("vision") is not None and p["vision"] != p["stock"]]
    return {"today": today, "policy": pol, "history_days": span_days, "enough_history": enough,
            "history_note": None if enough else
            f"판매 기록 {max(0, span_days - 1)}일 / 필요 {pol['min_history_days']}일 - 예측 목표는 참고값, 적용은 설정 목표",
            "rows": rows,
            "low_count": sum(1 for r in rows if r["state"] != "ok"),
            "reorder_count": sum(1 for r in rows if r["state"] == "reorder"),
            "out_count": sum(1 for r in rows if r["state"] == "out"),
            "mismatch": mismatch}


def held_by_product(db, f):
    """상품별 평균 보유 재고와 회전율 (기간 안 하루 마지막 재고 평균)"""
    s_ts, e_ts, s, e = f.bounds(first_order_ts(db, f))
    rows = db.query("SELECT product_id, AVG(stock + warehouse) AS avg FROM inventory_history WHERE date BETWEEN ? AND ?"
                    " GROUP BY product_id", (s, e))
    hist = daily_sales(db, f, s, e)
    out = []
    for r in rows:
        sold = sum(hist.get(r["product_id"], {}).values())
        out.append({"id": r["product_id"], "name": pname(r["product_id"]), "avg_held": round(r["avg"], 2),
                    "sold": sold, "turnover": round(sold / r["avg"], 3) if r["avg"] else None})
    if not out:
        return collecting("재고 기록이 아직 없어요 (서버 시작·재고 변경 때 기록돼요)")
    held = sum(x["avg_held"] for x in out)
    return {"status": "ok", "turnover": round(sum(x["sold"] for x in out) / held, 3) if held else None,
            "rows": sorted(out, key=lambda x: -(x["turnover"] or 0))}
