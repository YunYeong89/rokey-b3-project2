#!/bin/bash
# 시뮬레이션에 주문 보내기: order.sh 'cola=1,tuna_can=1'   (run_photo.sh 와 같은 ROS 도메인 199)
source /opt/ros/jazzy/setup.bash
source "$HOME/cobot2_ws/install/setup.bash"
export ROS_DOMAIN_ID=199 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
python3 - "$1" <<'PY'
import json, sys, time, rclpy
from std_msgs.msg import String
items = {k: int(v) for k, v in (p.split("=") for p in sys.argv[1].split(","))}
rclpy.init(); n = rclpy.create_node("sim_order"); end = []
oid = int(time.time())
def cb(m):
    d = json.loads(m.data)
    if d.get("order_id") == oid:
        print(d.get("state"), d.get("current") or "", f"{d.get('done')}/{d.get('total')}", d.get("message", ""), flush=True)
        if d["state"] == "need_choice":      # 있는 만큼만
            ch.publish(String(data=json.dumps({"order_id": oid, "choice": "partial"})))
        if d["state"] in ("done", "cancelled", "error"): end.append(1)
n.create_subscription(String, "/order_status", cb, 10)
ch = n.create_publisher(String, "/order_choice", 10)
pub = n.create_publisher(String, "/order", 10)
t = time.time()
while pub.get_subscription_count() == 0 and time.time() - t < 20: rclpy.spin_once(n, timeout_sec=0.2)
if pub.get_subscription_count() == 0: sys.exit("로봇 서버가 없습니다 — 먼저 sim/run_photo.sh")
time.sleep(0.5)
pub.publish(String(data=json.dumps({"order_id": oid, "items": items, "source": "web"})))
while not end: rclpy.spin_once(n, timeout_sec=0.5)
PY
