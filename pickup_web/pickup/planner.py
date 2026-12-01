"""주문 시점에 담는 순서 정하기 — 로봇 쪽 코드(pickplace_LLM/pickplace_sam2/logic/order_keywords.py)를 그대로 import (복사 없음)

  plan = make_plan({"cola": 2, "cup_ramen": 1, "water": 1})
  → {"keywords": ["coke", "coke", "cupnoodle"], "sequence_ids": [...], "names_ko": [...], "source": "llm" | "weight",
     "skipped": [...], "reasons": [...], "pack_ids": [...], "origin": "web"}    (로봇 상품만 — 직원 준비 상품은 넣지 않음)

- 상품 무게 · 크기 · 담기 속성: 로봇 쪽 상품 표 (pickplace_sam2/data/products.json, config.PRODUCT_SPECS)
- 상자 크기: 로봇 설정값 그대로 (config.BASKET_SIZE 200x150, 평소 150 / 최대 200)
- LLM: PLAN_TIMEOUT 초 안에 답이 없거나, 실패 · 개수 불일치 · 키 없음이면 무게 순서 (packing_planner 규칙 그대로)
  OpenAI 키: pickplace_LLM/LLM_sam2/.env 또는 OPENAI_API_KEY (기존 방식)
- 로봇 코드를 불러오지 못하면 None → 로봇 서버가 스스로 정함 (지금처럼)

환경 변수: PICKUP_PLAN_PRIORITY (llm 기본 / weight / off), PICKUP_PLAN_TIMEOUT (기본 10초), PICKPLACE_DIR (로봇 코드 폴더)
"""
import os
import sys
import time
from pathlib import Path

from .catalog import NAMES, split_items

ROOT = Path(__file__).resolve().parent.parent.parent                       # 저장소 (pickup_web 의 부모)
PICKPLACE_DIR = Path(os.environ.get("PICKPLACE_DIR", ROOT / "pickplace_LLM" / "pickplace_sam2"))
PLAN_TIMEOUT = float(os.environ.get("PICKUP_PLAN_TIMEOUT", "10"))


def priority():
    return os.environ.get("PICKUP_PLAN_PRIORITY", "llm")


def _order_keywords():
    """로봇 쪽 order_keywords 모듈 (그 폴더를 sys.path 에). numpy · scipy · cv2 가 필요 — 웹 venv 는 --system-site-packages 로 시스템 것을 씀"""
    path = str(PICKPLACE_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    from logic import order_keywords
    return order_keywords


def make_plan(items, **llm_kw):
    """주문 {상품 id: 개수} → plan dict 또는 None (로봇 상품이 없거나 계획 끔 · 로봇 코드 없음)"""
    robot_items, _ = split_items({k: int(v) for k, v in items.items()})
    mode = priority()
    if not robot_items or mode == "off":
        return None
    try:
        ok = _order_keywords()
    except Exception as e:                                      # 로봇 코드가 없는 PC — 로봇 서버가 스스로 정함
        print(f"[web] 담는 순서 계획을 만들 수 없음 ({type(e).__name__}: {e}) → 로봇 서버가 정함")
        return None
    t0 = time.monotonic()
    ok.PP.config.PLANNER_TIMEOUT = PLAN_TIMEOUT                # 웹은 짧게 (이 프로세스의 로봇 설정값만 — 로봇 서버는 그대로)
    kw = ok.order_to_keywords(robot_items, priority=mode, **(llm_kw if mode == "llm" else {}))
    kw.pop("order_id", None)                                  # 주문 번호는 주문 기록 · /order 에 따로 있음
    kw.update(origin="web", seconds=round(time.monotonic() - t0, 2))
    print(f"[web] {ok.describe(kw)} ({kw['seconds']}s)")
    return kw


def describe_ko(plan):
    """'담는 순서: 콜라 → 콜라 → 컵라면' — 로봇이 담는 전체 순서 (키워드가 없는 상품도). plan 이 없으면 빈 문자열"""
    ids = (plan or {}).get("pack_ids") or (plan or {}).get("sequence_ids") or []
    return ("담는 순서: " + " → ".join(NAMES.get(pid, pid) for pid in ids)) if ids else ""
