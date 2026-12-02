"""웹이 주문 때 만드는 담는 순서 계획 확인 (웹 서버 · 로봇 없이)

  python3 plan_check.py cola=2 cup_ramen=1 pepsi=1                    # LLM (키: pickplace_LLM/LLM_sam2/.env 또는 OPENAI_API_KEY)
  python3 plan_check.py cola=2 cup_ramen=1 --priority weight          # LLM 없이 무게 순서
키 없음 · 실패 · 개수 불일치 · 10초 넘음 → 무게 순서 (source "weight", llm_error 에 이유). 직원 준비(가상) 상품은 계획에 넣지 않음
"""
import argparse
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description="주문 → 담는 순서 · 키워드 (웹 계획)")
    ap.add_argument("items", nargs="+", help="상품=개수 (예: cola=2 cup_ramen=1)")
    ap.add_argument("--priority", choices=["llm", "weight"], default="llm")
    ap.add_argument("--timeout", type=float, default=None, help="LLM 시간 제한(초, 기본 PICKUP_PLAN_TIMEOUT=10)")
    args = ap.parse_args(argv)
    os.environ["PICKUP_PLAN_PRIORITY"] = args.priority
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pickup import planner
    items = {}
    for s in args.items:
        k, v = s.split("=", 1)
        items[k] = items.get(k, 0) + int(v)
    if args.timeout:
        planner.PLAN_TIMEOUT = args.timeout
    plan = planner.make_plan(items)
    if plan is None:
        print("계획 없음 (로봇 상품이 없거나 로봇 코드를 불러오지 못함) — 로봇 서버가 정함")
        return None
    print(planner.describe_ko(plan) + f"  [{plan['source']}, {plan['seconds']}s]")
    for k in ("keywords", "sequence_ids", "names_ko", "pack_ids", "skipped"):
        print(f"  {k:<13}: {plan[k]}")
    if plan.get("llm_error"):
        print(f"  llm_error    : {plan['llm_error']}")
    for n, r in enumerate(plan["reasons"], 1):
        print(f"  {n}. {r['name']}({r['keyword']}) — {r['reason']}")
    print("  /order 의 plan: " + json.dumps(plan, ensure_ascii=False))
    return plan


if __name__ == "__main__":
    main()
