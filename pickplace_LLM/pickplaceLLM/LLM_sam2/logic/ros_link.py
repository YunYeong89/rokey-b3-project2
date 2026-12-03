"""LLM_sam2 ↔ robot_server (pickplace_sam2/robot_server.py) — ROS 2 토픽으로 바로 (웹 없이도).

RosLink  : 노드 하나 — /robot_state 를 받아 두고 (끼어들기 판단용), /robot_actions 를 보냄
RosBridge: PickplaceBridge · WebBridge 와 같은 함수 (add · remove · status · new_bag · clear_returned) — StoreRobot 이 그대로 씀
           주문은 /order (source=voice, 같은 봉투에 이어 담기) → /order_status 가 done 일 때까지 기다림
           봉투 명령은 /bag_command → /bag_status

  link = RosLink(); link.state() → {robot_state, gripper_state, current_item, pending_tasks, ...} 또는 None (2초 넘게 못 받음)
  link.send_actions(plan)
  bridge = RosBridge(link).start(); bridge.add({"cola": 2})
시뮬레이션(sim/run_photo.sh)과 쓰려면 같은 ROS 도메인: export ROS_DOMAIN_ID=199 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
"""
import json
import threading
import time
import uuid


class RosLink:
    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String

        self.rclpy, self.String = rclpy, String
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("llm_voice")
        self._state, self._state_at = None, 0.0
        self.cond = threading.Condition()
        self.status, self.bag = {}, {}                       # order_id → 마지막 /order_status, req_id → /bag_status
        n = self.node
        self.pub_actions = n.create_publisher(String, "/robot_actions", 10)
        self.pub_order = n.create_publisher(String, "/order", 10)
        self.pub_choice = n.create_publisher(String, "/order_choice", 10)
        self.pub_bag = n.create_publisher(String, "/bag_command", 10)
        n.create_subscription(String, "/robot_state", self._on_state, 10)
        n.create_subscription(String, "/order_status", self._on_status, 10)
        n.create_subscription(String, "/bag_status", self._on_bag, 10)
        from rclpy.executors import SingleThreadedExecutor
        self.executor = SingleThreadedExecutor()                # (끝낼 때 멈출 수 있게 — rclpy.spin 을 스레드에 두면 종료 때 abort)
        self.executor.add_node(n)
        self.spinner = threading.Thread(target=self.executor.spin, daemon=True)
        self.spinner.start()

    def _on_state(self, msg):
        self._state, self._state_at = json.loads(msg.data), time.time()

    def _on_status(self, msg):
        d = json.loads(msg.data)
        with self.cond:
            self.status[d.get("order_id")] = d
            self.cond.notify_all()

    def _on_bag(self, msg):
        d = json.loads(msg.data)
        with self.cond:
            self.bag[d.get("req_id")] = d
            self.cond.notify_all()

    def state(self):
        """로봇 실시간 상태 (2초 넘게 못 받았으면 None)"""
        return self._state if time.time() - self._state_at < 2.0 else None

    def send(self, pub, data):
        pub.publish(self.String(data=json.dumps(data, ensure_ascii=False)))

    def send_actions(self, plan):
        self.send(self.pub_actions, plan)

    def server_ready(self, timeout=20.0):
        t = time.time()
        while time.time() - t < timeout:
            if self.pub_order.get_subscription_count() > 0:
                return True
            time.sleep(0.2)
        return False

    def close(self):
        self.executor.shutdown()
        self.spinner.join(timeout=2.0)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class RosBridge:
    """robot_server 에 ROS 로 바로 주문 (웹 없이 — 시뮬레이션 · 실제 로봇 서버 모두)"""

    def __init__(self, link, order_wait=1800.0):
        self.link, self.order_wait = link, order_wait
        self.products = []

    def start(self):
        if not self.link.server_ready():
            raise SystemExit("robot_server 가 없습니다 — 먼저 pickplace_sam2/robot_server.py (가상: sim/run_photo.sh) 를 켜고, "
                             "같은 ROS_DOMAIN_ID 인지 확인하세요")
        print("[ros] robot_server 연결")
        reply = self.new_bag()                               # 음성 주문은 새 봉투에서 시작 (StoreRobot 의 봉투 기록도 빈 상태)
        if not reply.get("ok"):
            print(f"[ros] ⚠️ 새 봉투 준비 실패: {reply.get('error')}")
        return self

    def add(self, items):
        """주문 → 다 담을 때까지 기다림 (멈춰서 보류되면 '계속해' · 빼기로 끝날 때까지). 재고가 모자라면 있는 만큼만"""
        items = {pid: int(n) for pid, n in items.items() if int(n) > 0}
        oid = int(time.time() * 1000) % 1_000_000_000
        self.link.send(self.link.pub_order, {"order_id": oid, "items": items, "source": "voice"})
        print(f"[ros] 음성 주문 #{oid} → 로봇")
        deadline, last, chose = time.time() + self.order_wait, None, False
        with self.link.cond:
            while time.time() < deadline:
                st = self.link.status.get(oid)
                if st is not None:
                    if st.get("message") and st["message"] != last:
                        print(f"[ros] #{oid} {st.get('state')}: {st['message']} ({st.get('done', 0)}/{st.get('total', 0)})")
                        last = st["message"]
                    if st.get("state") == "need_choice" and not chose:       # 음성은 고를 화면이 없음 → 있는 만큼만
                        self.link.send(self.link.pub_choice, {"order_id": oid, "choice": "partial"})
                        chose = True
                    if st.get("state") == "done":
                        return {"ok": True, "order_id": oid, "done": st.get("picked") or {},
                                "skipped": [tuple(s) for s in st.get("skipped") or []], "in_bag": st.get("in_bag") or {}}
                    if st.get("state") in ("cancelled", "error"):
                        return {"ok": False, "order_id": oid, "error": st.get("message") or st.get("state")}
                self.link.cond.wait(timeout=1.0)
        return {"ok": False, "order_id": oid, "error": "로봇이 오래 걸려 기다리기를 멈췄어요"}

    def _bag(self, cmd, timeout=600.0, **kw):
        req = uuid.uuid4().hex[:12]
        self.link.send(self.link.pub_bag, {"req_id": req, "cmd": cmd, **kw})
        deadline = time.time() + timeout
        with self.link.cond:
            while time.time() < deadline:
                if req in self.link.bag:
                    return self.link.bag.pop(req)
                self.link.cond.wait(timeout=1.0)
        return {"ok": False, "error": f"봉투 명령 {cmd} 응답 없음"}

    def remove(self, pid, count):
        return self._bag("remove", pid=pid, count=int(count))

    def status(self):
        return self._bag("status")

    def new_bag(self):
        return self._bag("new_bag")

    def clear_returned(self):
        return self._bag("clear_returned")

    def close(self):
        pass
