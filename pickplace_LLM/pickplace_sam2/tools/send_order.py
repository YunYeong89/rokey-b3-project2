"""웹 없이 /order 를 한 번 보내기 (연결 테스트용) — 보낸 JSON 을 출력

  python3 tools/send_order.py cola=2 cup_ramen=1                 # plan.keywords 를 무게 순서로 만들어 보냄 (LLM 안 씀)
  python3 tools/send_order.py --keywords coke,coke,cupnoodle     # 키워드를 그 순서 그대로 (items 는 키워드에서 셈)
  python3 tools/send_order.py cola=1 --no-plan                   # plan 없이 (예전 /order 모양 — 받는 쪽이 스스로 정하는지 볼 때)
⚠️ 같은 ROS_DOMAIN_ID 에서 robot_server.py 가 켜져 있으면 이 주문으로 팔이 움직입니다 (연결 테스트 때는 robot_server 를 켜지 않기)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))                    # pickplace_sam2


def plan_from_keywords(keywords):
    from logic import pick_place as PP
    from logic import vision_labels
    ids = []
    for kw in keywords:
        pid = vision_labels.to_id(kw)
        if pid is None:
            sys.exit(f"키워드 표에 없는 키워드: {kw} (data/vision_labels.json: {sorted(vision_labels.load().values())})")
        ids.append(pid)
    info = {p["id"]: p for p in PP.load_products()}
    items = {}
    for pid in ids:
        items[pid] = items.get(pid, 0) + 1
    plan = {"keywords": list(keywords), "sequence_ids": ids, "names_ko": [info.get(p, {}).get("name", p) for p in ids],
            "source": "manual", "skipped": [], "reasons": [], "pack_ids": ids, "origin": "send_order"}
    return items, plan


def plan_from_items(items):
    from logic import order_keywords as OK
    plan = OK.order_to_keywords(items, priority="weight")      # LLM 안 씀
    plan.pop("order_id", None)
    plan["origin"] = "send_order"
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(description="웹 없이 /order 한 번 보내기")
    ap.add_argument("items", nargs="*", help="상품=개수 (예: cola=2 cup_ramen=1)")
    ap.add_argument("--keywords", help="키워드를 쉼표로 (예: coke,coke,cupnoodle) — 그 순서 그대로")
    ap.add_argument("--no-plan", action="store_true", help="plan 없이 보냄")
    ap.add_argument("--order-id", type=int, default=None, help="주문 번호 (기본: 지금 시각)")
    ap.add_argument("--source", default="web", choices=["web", "voice"])
    ap.add_argument("--wait", type=float, default=2.0, help="받는 쪽이 연결될 때까지 기다리는 최대 시간(초)")
    args = ap.parse_args(argv)
    if args.keywords:
        items, plan = plan_from_keywords([k.strip() for k in args.keywords.split(",") if k.strip()])
    else:
        if not args.items:
            ap.error("상품=개수 또는 --keywords 가 필요합니다")
        items = {}
        for s in args.items:
            k, v = s.split("=", 1)
            items[k.strip()] = items.get(k.strip(), 0) + int(v)
        plan = None if args.no_plan else plan_from_items(items)
    msg = {"order_id": args.order_id or int(time.time()) % 100000, "items": items, "source": args.source, "stock": {}}
    if plan is not None:
        msg["plan"] = plan

    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node("send_order_tool")
    pub = node.create_publisher(String, "/order", 10)
    t0 = time.time()
    while pub.get_subscription_count() == 0 and time.time() - t0 < args.wait:   # 받는 쪽이 연결될 시간
        rclpy.spin_once(node, timeout_sec=0.1)
    subs = pub.get_subscription_count()
    time.sleep(0.5)
    pub.publish(String(data=json.dumps(msg, ensure_ascii=False)))
    for _ in range(5):                                            # 보내기를 마칠 시간
        rclpy.spin_once(node, timeout_sec=0.1)
    print(f"[send_order] /order 보냄 (받는 쪽 {subs}개, ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')})")
    print(json.dumps(msg, ensure_ascii=False, indent=2))
    node.destroy_node()
    rclpy.shutdown()
    return msg


if __name__ == "__main__":
    main()
