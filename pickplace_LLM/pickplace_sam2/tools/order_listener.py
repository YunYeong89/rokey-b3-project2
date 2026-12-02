"""/order 를 받아 plan.keywords 를 출력만 하는 예시 — 팀원 잡기 코드에 붙일 때 참고용 (로봇은 움직이지 않음)

  python3 tools/order_listener.py
plan 이 있으면 plan.keywords (웹이 정한 담는 순서 그대로), 없으면 items 와 data/vision_labels.json 으로 키워드를 만듦
(items 에 적힌 순서, 같은 상품은 개수만큼 — 담는 순서를 정하지 않은 것). numpy 없이 돎 (config · vision_labels 만)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))                    # pickplace_sam2

from logic import vision_labels  # noqa: E402


def keywords_of(order):
    """/order dict → (키워드 목록, 어디서 왔는지, 키워드 없는 상품)"""
    plan = order.get("plan")
    if plan and plan.get("keywords") is not None:
        return list(plan["keywords"]), f"plan ({plan.get('source')}, {plan.get('origin', '?')})", [s.get("id") for s in plan.get("skipped", [])]
    kws, missing = [], []
    for pid, n in (order.get("items") or {}).items():
        kw = vision_labels.to_keyword(pid)
        if kw is None:
            missing.append(pid)
            continue
        kws += [kw] * int(n)
    return kws, "items (plan 없음 — 순서 미정)", missing


def on_order(order):
    """여기에 팀원 잡기 코드를 붙이면 됨: for kw in keywords: pick(kw)"""
    kws, where, missing = keywords_of(order)
    print(f"[order_listener] 주문 {order.get('order_id')}: {' → '.join(kws) or '(없음)'}   [{where}]"
          + (f"  키워드 없음: {missing}" if missing else ""), flush=True)
    return kws


def main():
    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node("order_listener")
    node.create_subscription(String, "/order", lambda m: on_order(json.loads(m.data)), 10)
    print(f"[order_listener] /order 기다리는 중 (ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}) — Ctrl+C 로 끝", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
