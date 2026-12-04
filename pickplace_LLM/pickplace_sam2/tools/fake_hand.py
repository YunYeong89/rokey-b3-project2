"""가짜 손 감지 — 카메라 없이 /safety/hand 를 보냄 (robot_server --hand-guard 시험용, hand_guard_node.py 대신).

  # 터미널 1
  python3 robot_server.py --sim --hand-guard           # 가상 팔 (RViz)
  # 터미널 2
  cd pickplace_sam2 && python3 tools/fake_hand.py
     Enter: 손 넣기 / 빼기       b + Enter: 렌즈 가림 켜기 / 끄기       q + Enter: 끝 (끝나면 로봇은 guard_stale 로 멈춤)
  # 터미널 3 — 주문
  python3 tools/send_order.py ...  (또는 웹에서 주문)

hand_guard_node.py 와 같은 JSON 을 15Hz 로 보냄: present · reason · clear_sec · hand_clear_sec
(present 는 바로 켜고 끔 — 디바운스는 진짜 노드에서. 재개는 로봇 쪽이 clear_sec ≥ HAND_CLEAR_SEC 를 보고 판단)
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config                                                      # noqa: E402


def main():
    import rclpy
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node("fake_hand")
    pub = node.create_publisher(String, config.HAND_TOPIC, 10)
    st = {"hand": False, "blocked": False, "last_hit": time.monotonic() - 999, "last_hand": time.monotonic() - 999}

    def tick():
        now = time.monotonic()
        if st["hand"]:
            st["last_hand"] = now
        if st["hand"] or st["blocked"]:
            st["last_hit"] = now
        reason = "hand" if st["hand"] else ("lens_blocked" if st["blocked"] else "")
        msg = {"stamp": time.time(), "present": bool(reason), "raw": bool(reason), "reason": reason,
               "clear_sec": round(now - st["last_hit"], 2), "hand_clear_sec": round(now - st["last_hand"], 2),
               "nearest_mm": 300.0 if st["hand"] else None, "blocked": st["blocked"], "depth_ok": True,
               "fps": 15.0, "hands": [], "fake": True}
        pub.publish(String(data=json.dumps(msg)))

    node.create_timer(1 / 15, tick)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    print(f"{config.HAND_TOPIC} 로 보내는 중 (15Hz) — Enter: 손 넣기/빼기, b: 렌즈 가림, q: 끝")
    try:
        while True:
            cmd = input().strip().lower()
            if cmd == "q":
                break
            if cmd == "b":
                st["blocked"] = not st["blocked"]
            else:
                st["hand"] = not st["hand"]
            print(("✋ 손 있음" if st["hand"] else "   손 없음") + ("  · 렌즈 가림" if st["blocked"] else ""))
    except (KeyboardInterrupt, EOFError):
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
