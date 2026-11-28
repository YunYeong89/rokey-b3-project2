"""로봇 없이 담는 순서 시험하기 (pickplace_LLM 폴더에서)

  python3 -m packing_planner "cola=2,egg_pack=1,snack_bag=1,spam_can=1"
  python3 -m packing_planner --dry "cola=2,egg_pack=1"     # API 호출 없이 LLM 에 줄 입력 JSON 만

상품 속성 · 무게 · 크기 · 봉투 크기는 pickplace_sam3 의 products.json / config.py 에서 (로봇이 쓰는 값 그대로) 읽는다.
"""
import argparse
import json
import os
import sys

from . import planner


def robot_side():
    """pickplace_sam3 의 상품 목록과 입력 만드는 함수 (pickplace_sam3/main.py 처럼 그 폴더를 sys.path 앞에)"""
    root = os.path.abspath(os.path.join(planner.HERE, "..", "pickplace_sam3"))
    if root not in sys.path:
        sys.path.insert(0, root)
    import config
    from logic import pick_place
    return config, pick_place


def parse_order(text):
    """'cola=2,egg_pack=1' → {"cola": 2, "egg_pack": 1} (개수를 안 쓰면 1)"""
    order = {}
    for part in [p.strip() for p in text.replace("，", ",").split(",") if p.strip()]:
        pid, _, n = part.partition("=")
        order[pid.strip()] = order.get(pid.strip(), 0) + (int(n) if n.strip() else 1)
    return order


def main():
    ap = argparse.ArgumentParser(prog="python3 -m packing_planner", description="주문의 담는 순서를 LLM 으로 정해 보기")
    ap.add_argument("order", help='예: "cola=2,egg_pack=1,snack_bag=1"')
    ap.add_argument("--dry", action="store_true", help="API 를 부르지 않고 LLM 에 줄 입력 JSON 만 출력")
    ap.add_argument("--model", default=None, help="모델 (기본: pickplace_sam3 config.PLANNER_MODEL)")
    ap.add_argument("--timeout", type=float, default=None, help="응답 대기 최대 초 (기본: config.PLANNER_TIMEOUT)")
    args = ap.parse_args()

    config, pick_place = robot_side()
    info = {p["id"]: p for p in pick_place.load_products()}
    order = parse_order(args.order)
    unknown = [pid for pid in order if pid not in info]
    if unknown:
        sys.exit(f"모르는 상품 id: {', '.join(unknown)}\n  로봇 상품: {', '.join(info)}")

    if args.dry:
        products, specs, bag = pick_place.planner_inputs(order, info)
        print(json.dumps(planner.build_input(order, products, specs, bag), ensure_ascii=False, indent=2))
        print(f"\n(지시문: {os.path.relpath(planner.PROMPT_FILE)})")
        return

    if args.model:
        config.PLANNER_MODEL = args.model
    if args.timeout:
        config.PLANNER_TIMEOUT = args.timeout
    plan = pick_place.llm_order(order, info)
    name = lambda pid: info[pid]["name"]
    print(f"주문: {', '.join(f'{name(p)} {n}' for p, n in order.items())}")
    print(f"결과: source={plan['source']}  model={plan['model']}  {plan['seconds']:.1f}s"
          + (f"\n오류: {plan['error']}" if plan["error"] else ""))
    print(f"\n{'순서':<4} {'상품':<10} 이유")
    print("-" * 60)
    for k, s in enumerate(plan["steps"], 1):
        print(f"{k:<5} {name(s['product_id']):<10} {s['reason']}")
    if plan.get("notes"):
        print(f"\n메모: {plan['notes']}")
    print(f"\n기록: {os.path.relpath(planner.LOG_FILE)}")


if __name__ == "__main__":
    main()
