"""가짜 잡기 키워드 서비스 서버 — 팀원 잡기 코드 대신 띄워 웹 연결을 확인 (로봇은 움직이지 않음). 서버 쪽 예시 코드

  (먼저) cd ros_pkgs && colcon build --packages-select rokey_interfaces && source install/setup.bash
  python3 tools/keywords_service_dummy.py                    # /pick_keywords_srv (rokey_interfaces/srv/PickKeywords)
  python3 tools/keywords_service_dummy.py --delay 3          # 응답을 3초 늦게 (웹 응답 대기 시간 시험)
  python3 tools/keywords_service_dummy.py --fail             # success=False 로 답함
웹(pickup_web)은 /order 발행 뒤 이 서비스에 plan.keywords 를 보냄 (집을 순서대로, 같은 상품은 개수만큼)
"""
import argparse
import os
import time


def main(argv=None):
    ap = argparse.ArgumentParser(description="가짜 잡기 키워드 서비스 서버")
    ap.add_argument("--service", default=os.environ.get("PICKUP_KEYWORDS_SERVICE", "/pick_keywords_srv"))
    ap.add_argument("--delay", type=float, default=0.0, help="응답 전에 기다리는 시간(초) — 다 잡은 뒤 응답하는 방식 흉내")
    ap.add_argument("--fail", action="store_true", help="success=False 로 답함")
    args = ap.parse_args(argv)

    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from rokey_interfaces.srv import PickKeywords

    rclpy.init()
    node = rclpy.create_node("pick_keywords_dummy")

    def handle(req, res):
        # ↓ 여기서 팀원 잡기 코드가 req.keywords 를 순서대로 집으면 됨 (예: for kw in req.keywords: pick(kw))
        print(f"[dummy] 주문 {req.order_id}: {list(req.keywords)}", flush=True)
        if args.delay:
            time.sleep(args.delay)
        res.success = not args.fail
        res.message = f"{len(req.keywords)}개 받음" if res.success else "가짜 실패 (--fail)"
        return res

    node.create_service(PickKeywords, args.service, handle)
    print(f"[dummy] {args.service} (rokey_interfaces/srv/PickKeywords) 기다리는 중 — "
          f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}, Ctrl+C 로 끝", flush=True)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
