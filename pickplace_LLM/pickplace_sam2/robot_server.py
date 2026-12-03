"""로봇 서버 — 웹(pickup_web) 주문을 받아 LLM 이 정한 순서로 담는다. 팔 · 카메라를 혼자 가지며 일을 하나씩 처리.
음성 주문도 웹을 거쳐 여기로 온다 (LLM_sam2/main.py --web).

  source ~/cobot2_ws/install/setup.bash
  python3 robot_server.py --gripper ros                 # 실제 로봇 (먼저 teach.py 로 위치 티칭)
  python3 robot_server.py --sim                         # 로봇 없이: 가상 팔 · 매대 · 봉투 (RViz: /joint_states, /packing_sim/markers)
  python3 robot_server.py --sim --speed 5 --priority weight
  python3 robot_server.py --gripper ros --fixed-shelf   # 실제 팔 + 카메라 없이 직접 잰 매대 좌표 (data/fixed_shelf.json, 인식 준비 전 시험)
  python3 robot_server.py --sim --fixed-shelf           # 그 좌표를 가상 팔 · RViz 로 미리 보기

웹과 주고받는 토픽 (std_msgs/String, JSON) — pickup_web/pickup/robot.py 와 같음
  받기  /order {order_id, items, source, stock}  → 재고 확인 → (부족하면 /order_choice 기다림) → LLM 순서 → 집어 담기
                                            stock: 웹 장부의 진열 재고 — 가상(--sim)에서만 매대를 여기에 맞춤 (실제 로봇은 카메라로 셈)
                                            source: web = 주문마다 새 봉투 / voice = 같은 봉투에 이어 담기 ("새 봉투" 명령 전까지)
        /order_choice {order_id, choice, substitute}     choice: cancel / substitute / 그 밖(있는 만큼)
        /scan_request                       → /vision_count {pid: 매대 개수}
        /pickup {order_id, pickup_code}     (기록만)
        /bag_command {req_id, cmd, pid, count}  cmd: remove(봉투에서 빼기) / new_bag / clear_returned / status  (음성 "빼줘" 등)
  보내기 /order_status {order_id, state, message, done, total, picked, staff_items, current, plan, skipped, in_bag}
        state: checking → (need_choice) → picking → done / cancelled / error
               (음성 '멈춰'로 보류한 주문은 picking 그대로 두고 message 로 알림 — 웹이 그 사이 새 주문을 넣지 않게)
        /bag_status {req_id, ok, cmd, removed, note, in_bag, returned, error}

음성 끼어들기 (LLM_sam2/main.py --ros · --web 이 판단한 순서를 실행)
  받기  /robot_actions {reasoning, interrupt_mode, priority, action_sequence: [{step, action, target, condition}]}
        IMMEDIATE_INTERRUPT: 지금 동작을 멈춤 (가상 팔은 움직이던 도중, 실제 팔은 다음 동작을 시작하기 전) → 순서대로 실행
        AFTER_CURRENT_TASK : 지금 상품을 다 넣은 뒤 멈추고 실행 → 그 뒤 남은 주문을 이어서 담음
        멈춰서 보류한 주문은 RESUME_DEFAULT_TASK ("계속해") 가 오면 같은 봉투에 이어서 담음 (보류 중 들어온 주문은 그 뒤에)
  보내기 /robot_state {robot_state, gripper_state, current_item, pending_tasks, stage, paused}   (0.2초마다)
        robot_state: IDLE | PICKING | MOVING_TO_PLACE | PLACING | CHECKING_INVENTORY | MOVING_HOME,  gripper_state: EMPTY | HOLDING
        /restock_request {items: {pid: 매대 개수}, done}   재고 부족 (실제 로봇은 창고에서 가져오지 못하므로 직원에게 알림)
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

import config
from logic import pick_place as PP

TOPIC_MARKERS = "/packing_sim/markers"
FIXED_SHELF_FILE = os.path.join(config.DATA_DIR, "fixed_shelf.json")


def bag_counts(pp):
    counts = {}
    for p in pp.placed:
        counts[p.pid] = counts.get(p.pid, 0) + 1
    return counts


# ------------------------------------------------------------------ 실제 로봇
class RealBackend:
    name = "robot"

    def __init__(self, gripper, detector):
        from robot.robot_arm import DoosanArm
        from vision.camera import Camera
        from vision.factory import make_detector
        self.products = PP.load_products()
        self.arm = DoosanArm(gripper=gripper)
        self.pp = PP.PickPlace(self.arm, Camera(), make_detector(detector), self.products)
        self.pp.use_box_guard()                               # 첫 동작 전에 상자 벽 검사
        self.arm.home()

    def counts(self, pids):
        seen = {pid: 0 for pid in pids}
        for c in self.pp.survey(list(pids)):
            seen[c.pid] = seen.get(c.pid, 0) + 1
        self.arm.home()
        return seen

    def pack(self, items, progress):
        self.pp.on_progress = lambda pid, n: progress(pid, n)
        done = self.pp.run_order(items)                      # config.PICK_PRIORITY (llm: LLM 순서 → run_nearest)
        return done, list(self.pp.skipped)

    def bag(self, cmd, pid=None, count=1):
        return _bag_command(self.pp, cmd, pid, count)

    def new_bag(self):
        self.pp.new_bag()


# ------------------------------------------------------------------ 가상 (로봇 없이)
class SimBackend:
    name = "sim"
    view_moves = True                                        # 실제처럼 매대 · 봉투 촬영 자세로 감 (카메라는 없음)

    def __init__(self, speed, publish_joints, shelf_file=None):
        from logic import sim_world as W
        from robot.sim_arm import SimArm
        self.W = W
        self.products = PP.load_products()
        self.info = {p["id"]: p for p in self.products}
        self.arm = SimArm(speed=speed, on_state=lambda q, w: publish_joints(q, self.arm.finger_angle() if hasattr(self, "arm") else 0.0))
        self.pp = PP.PickPlace(self.arm, None, None, self.products)
        self.pp.scan_basket = self._scan_basket
        self.shelf = self._make_shelf(shelf_file)
        self.lying = set()
        self.text = ""

    def _make_shelf(self, shelf_file):
        if shelf_file:                                        # --fixed-shelf: 직접 잰 좌표 (가상 팔로 미리 보기)
            from logic.fixed_shelf import FixedShelf
            return FixedShelf(self.products, PP.item_spec, shelf_file)
        return self.W.VirtualShelf(self.products, PP.item_spec)

    def _scan_basket(self):
        """실제처럼 봉투 촬영 자세로 가서 '찍고' (가상 높이 지도 — 넣은 물건 기록)"""
        if self.view_moves:
            self.arm.movej(config.BASKET_VIEW_POSE)
            time.sleep(config.SETTLE_SEC / getattr(self.arm, "speed", 1.0))
        return self.W.virtual_map(self.pp.placed)

    def before_pick(self, slot):
        if self.view_moves:
            self.pp.move_to_view(slot["shelf"])

    def counts(self, pids):
        if self.view_moves:
            for shelf in sorted({self.info[p].get("shelf", "upper") for p in pids if p in self.info}):
                self.pp.move_to_view(shelf)                  # 실제처럼 매대를 보러 감
        self.arm.home()
        counts = self.shelf.counts()
        return {pid: counts.get(pid, 0) for pid in pids}

    def sequence(self, items):
        if config.PICK_PRIORITY == "llm":
            plan = PP.llm_order(items, self.info)
            print("\n".join(PP.describe_plan(plan, self.info)))
            return plan["sequence"], plan
        return PP.order_sequence(items, self.info), None

    def pack(self, items, progress):
        from robot.robot_arm import MotionError, PlaceFailed
        self.pp.ensure_bag()                                  # (카메라가 있을 때만) 집기 전에 봉투 인식
        seq, plan = self.sequence(items)
        self.pp.last_plan = plan
        done, skipped = {}, []
        for pid in seq:
            name = self.info.get(pid, {}).get("name", pid)
            self.text = f"{sum(done.values()) + 1}/{len(seq)} {pid}"
            progress(pid, sum(done.values()), current=True)
            if self.pp.prepare_basket(pid) is None:                  # 실제 코드: 봉투 자리부터
                skipped.append((pid, "봉투 자리 없음"))
                continue
            mode = self.pp.reserved_mode
            slot = self.shelf.take(pid)
            if slot is None:
                self.pp.reserved_spot = None
                skipped.append((pid, "매대에 없음"))
                continue
            item = PP.item_spec(pid, self.info.get(pid))
            g = self.shelf.grasp(slot, item.fragile)
            self.before_pick(slot)
            T = self.W.item_frame_at_grasp(slot, g)
            self.arm.target_item = dict(slot, grip_width=g["grip_width"], T_world=T)
            try:
                self.arm.pick(g["pose"], g["approach_dir"], fragile=item.fragile, approach_dist=g["approach_dist"],
                              lift=g["lift"], joint_approach=True, open_width=g["open_width"])
            except MotionError as e:
                print(f"  🛑 {name}: 집기 동작 실패 — {e}")
                self.arm.target_item = self.arm.held = None
                self.shelf.put_back(slot)
                self.pp.reserved_spot = None
                skipped.append((pid, "집기 동작 실패"))
                self.arm.home()
                continue
            self.pp.held_front = g["front"]
            self.pp.held_grasp_h = g.get("grasp_h")
            self.pp.held_dir = slot.get("approach")                # 고정 매대에 방향을 적은 상품만 (나머지는 예전 그대로)
            self.pp.held_height = None if g["front"] else slot["height"]
            self.pp.held_oriented = not g["front"]
            try:
                self.pp.place_in_basket(pid)                         # 실제 코드: 놓기 (세워서 · 눕혀서 · 위에서)
            except PlaceFailed:                                      # 쥔 채 대기 자세 (또는 그 자리) — 남은 상품은 담지 않음
                self.text = f"놓기 실패: {name} 쥐고 있음"
                raise
            if mode == "lying":
                self.lying.add(id(self.pp.placed[-1]))
            done[pid] = done.get(pid, 0) + 1
            progress(pid, sum(done.values()))
        self.text = ""
        self.arm.home()
        return done, skipped

    def bag(self, cmd, pid=None, count=1):
        if cmd == "new_bag":
            self.lying.clear()
        return _bag_command(self.pp, cmd, pid, count)

    def new_bag(self):
        """새 봉투 (가상: 봉투 안을 비움 — 실제로는 직원 · 다음 공정이 봉투를 바꿈)"""
        self.pp.new_bag()
        self.lying.clear()

    def restock(self, pids):
        """(가상) 창고에서 가져와 매대를 채운 것으로 — 그 상품 자리를 처음 개수만큼 채움 → 바뀐 것 {pid: (전, 후)}"""
        slots = getattr(self.shelf, "slots", {})
        full = {p: len(slots[p]) if p in slots else int(self.info.get(p, {}).get("stock", 3)) for p in pids}
        return self.shelf.sync(full)

    def markers(self):
        held = self.arm.held
        return self.W.world_markers(self.shelf, list(self.pp.placed), self.lying,
                                    held=held if held and "T_tcp_item" in held else None,
                                    tcp=self.arm.tcp_matrix(), status=self.text)


# ------------------------------------------------------------------ 실제 팔 + 고정 매대 (카메라 없이)
class FixedShelfBackend(SimBackend):
    """실제 두산 팔로, 직접 잰 매대 좌표(data/fixed_shelf.json)에서 집어 봉투에 넣는다 — 인식이 준비되기 전 시험용.
    담는 흐름은 가상(SimBackend)과 같음: 매대 개수는 웹 장부, 봉투 빈자리는 넣은 물건 기록 (봉투는 빈 채로 시작, 중간에 손대지 않기)
    촬영 자세로는 가지 않고, 상품마다 대기 자세(home)에서 출발한다"""
    name = "robot-fixed"
    view_moves = False

    def __init__(self, gripper, shelf_file, bag_camera=False):
        from logic import sim_world as W
        from robot.robot_arm import DoosanArm
        self.W = W
        self.products = PP.load_products()
        self.info = {p["id"]: p for p in self.products}
        self.shelf = self._make_shelf(shelf_file)            # 파일 오류는 팔을 켜기 전에
        self.arm = DoosanArm(gripper=gripper)
        camera = None
        if bag_camera:                                       # 매대는 잰 좌표, 봉투만 RealSense 로 인식
            from vision.camera import Camera
            camera = Camera()
        self.pp = PP.PickPlace(self.arm, camera, None, self.products)
        self.pp.scan_basket = self._scan_basket
        self.lying = set()
        self.text = ""
        self.pp.use_box_guard()                               # 첫 동작 전에 상자 벽 검사
        self.arm.home()

    def before_pick(self, slot):
        self.arm.home()                                      # 아는 자세에서 출발 (봉투 → 매대로 바로 가다 칸에 걸리지 않게)


def _bag_command(pp, cmd, pid, count):
    if cmd == "remove":
        n = pp.remove_from_bag(pid, int(count))
        return {"ok": True, "removed": n, "note": pp.remove_note}
    if cmd == "new_bag":
        pp.new_bag()
        return {"ok": True}
    if cmd == "clear_returned":
        pp.clear_returned()
        return {"ok": True}
    if cmd == "status":
        return {"ok": True, "returned": len(pp.returned)}
    return {"ok": False, "error": f"모르는 명령: {cmd}"}


# ------------------------------------------------------------------ ROS 노드
def to_markers(items, frame, Marker, Point, ColorRGBA, stamp):
    types = {"cube": Marker.CUBE, "cylinder": Marker.CYLINDER, "lines": Marker.LINE_LIST, "text": Marker.TEXT_VIEW_FACING}
    out = []
    for m in items:
        msg = Marker()
        msg.header.frame_id, msg.header.stamp = frame, stamp
        msg.ns, msg.id = m["ns"], int(m["id"])
        if m["type"] == "delete":
            msg.action = Marker.DELETE
            out.append(msg)
            continue
        msg.type, msg.action = types[m["type"]], Marker.ADD
        if "pos" in m:
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in m["pos"])
        q = m.get("quat", (0.0, 0.0, 0.0, 1.0))
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = (float(v) for v in q)
        msg.scale.x, msg.scale.y, msg.scale.z = (float(v) for v in m["scale"])
        msg.color = ColorRGBA(r=m["color"][0], g=m["color"][1], b=m["color"][2], a=m["color"][3])
        for x, y, z in m.get("points", []):
            msg.points.append(Point(x=float(x), y=float(y), z=float(z)))
        if "text" in m:
            msg.text = m["text"]
        out.append(msg)
    return out


class RobotServer:
    def __init__(self, args):
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String
        self.rclpy, self.String = rclpy, String
        if not rclpy.ok():
            rclpy.init()
        self.node = Node("pickplace_robot_server")
        n = self.node
        self.pub_status = n.create_publisher(String, "/order_status", 10)
        self.pub_vision = n.create_publisher(String, "/vision_count", 10)
        self.pub_bag = n.create_publisher(String, "/bag_status", 10)
        n.create_subscription(String, "/order", lambda m: self.jobs.put(("order", json.loads(m.data))), 10)
        n.create_subscription(String, "/order_choice", self.on_choice, 10)
        n.create_subscription(String, "/scan_request", lambda m: self.jobs.put(("scan", {})), 10)
        n.create_subscription(String, "/pickup", lambda m: n.get_logger().info(f"픽업 완료: {m.data}"), 10)
        n.create_subscription(String, "/bag_command", lambda m: self.jobs.put(("bag", json.loads(m.data))), 10)
        self.pub_state = n.create_publisher(String, "/robot_state", 10)
        self.pub_restock = n.create_publisher(String, "/restock_request", 10)
        n.create_subscription(String, "/robot_actions", self.on_actions, 10)
        self.jobs = queue.Queue()
        self.holding = None          # 놓기 실패로 상품을 쥐고 있음 (PlaceFailed) — 직원이 받고 서버를 다시 켤 때까지 일을 받지 않음
        self.choice_evt, self.choice = threading.Event(), None
        self.stop_evt = threading.Event()   # 음성 즉시 중단 → 팔이 Interrupted
        self.now_plan = None         # 멈춘 뒤 실행할 순서 (IMMEDIATE_INTERRUPT)
        self.after_plan = None       # 지금 상품을 넣은 뒤 실행할 순서 (AFTER_CURRENT_TASK)
        self.paused = None           # 멈춰서 보류한 주문 {order_id, items(남은 것), picked, staff, skipped, total, source}
        self.deferred = []           # 보류 중에 들어온 주문 (보류가 끝나면 차례로)
        self.phase = None            # 지금 하는 일: order · actions · inventory · bag (None = 쉬는 중)
        self.order_id, self.current, self.remaining = None, None, {}    # 진행 중 주문 · 지금 상품 · 아직 안 넣은 것
        self.last_counts = None      # 마지막 재고 확인 결과
        self.frame = args.frame
        if args.sim:
            from sensor_msgs.msg import JointState
            from visualization_msgs.msg import Marker, MarkerArray
            from geometry_msgs.msg import Point
            from std_msgs.msg import ColorRGBA
            from builtin_interfaces.msg import Time
            from logic import sim_world as W
            self.pub_js = n.create_publisher(JointState, "/joint_states", 10)
            self.pub_mk = n.create_publisher(MarkerArray, TOPIC_MARKERS, 10)
            self.JointState, self.MarkerArray = JointState, MarkerArray
            self.mk_types = (Marker, Point, ColorRGBA, Time())
            self.W = W
            self.js = None
            self.backend = SimBackend(args.speed, self.publish_joints, shelf_file=args.fixed_shelf)
            n.create_timer(0.1, self.publish_markers)
            n.create_timer(0.1, self.republish_joints)
        elif args.fixed_shelf:
            self.backend = FixedShelfBackend(args.gripper, args.fixed_shelf, args.bag_camera)
        else:
            self.backend = RealBackend(args.gripper, args.detector)
        self.robot_ids = {p["id"] for p in self.backend.products}
        self.backend.arm.stop = self.stop_evt
        n.create_timer(0.2, self.publish_state)
        threading.Thread(target=self.worker, daemon=True).start()
        n.get_logger().info(f"로봇 서버 준비 ({self.backend.name}, 담는 순서 {config.PICK_PRIORITY}) — 주문 대기")

    # ---------------------------------------------------------------- 가상: RViz
    def publish_joints(self, q, finger):
        names, vals = self.W.joint_state(q, finger)
        msg = self.JointState()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.name, msg.position = names, vals
        self.js = msg
        self.pub_js.publish(msg)

    def republish_joints(self):                     # 팔이 멈춰 있어도 계속 (robot_state_publisher 가 TF 를 내도록)
        if self.js is not None:
            self.js.header.stamp = self.node.get_clock().now().to_msg()
            self.pub_js.publish(self.js)

    def publish_markers(self):
        try:
            Marker, Point, ColorRGBA, stamp = self.mk_types
            arr = self.MarkerArray()
            arr.markers = to_markers(self.backend.markers(), self.frame, Marker, Point, ColorRGBA, stamp)
            self.pub_mk.publish(arr)
        except Exception as e:                       # 표시 오류로 서버를 멈추지 않음
            self.node.get_logger().warn(f"마커 발행 실패: {e}")

    # ---------------------------------------------------------------- 웹 토픽
    def send(self, pub, data):
        pub.publish(self.String(data=json.dumps(data, ensure_ascii=False)))

    def status(self, **kw):
        self.send(self.pub_status, kw)

    def on_choice(self, msg):
        self.choice = json.loads(msg.data)
        self.choice_evt.set()

    def refuse_while_holding(self, kind, data):
        """놓기 실패 뒤 상품을 쥐고 있는 동안은 팔을 움직이는 일을 하지 않음 (집기 · 대기 자세가 그리퍼를 열어 떨어뜨림)"""
        e = self.holding
        msg = (f"로봇이 아직 {e.name}을(를) 쥐고 있어요 — 직원이 받아서 그리퍼를 연 뒤 robot_server 를 다시 켜 주세요"
               " (README_web_robot.md 문제 해결)")
        self.node.get_logger().error(f"{kind} 거절: {msg}")
        if kind == "order":
            self.status(order_id=data.get("order_id"), state="error", message=msg)
        elif kind == "bag":
            self.send(self.pub_bag, {"req_id": data.get("req_id"), "ok": False, "cmd": data.get("cmd"), "error": msg})

    def place_failed(self, oid, e):
        """놓기 실패: 남은 상품은 담지 않고 주문을 멈춤. 그리퍼는 열지 않고 대기 자세(또는 멈춘 자리)에서 쥔 채로 둔다"""
        self.holding = e
        if e.at_ready:
            msg = f"놓기 실패 — 로봇이 {e.name}을(를) 쥐고 대기 자세에 있어요. 직원이 받아 주세요"
        else:
            msg = f"놓기 실패 — 로봇이 {e.name}을(를) 쥐고 멈춰 있어요 (위로 올리지 못함). 직원이 받아 주세요"
        self.node.get_logger().error(f"{msg} | {e}")
        self.status(order_id=oid, state="error", message=msg, failed=e.pid, at_ready=e.at_ready,
                    in_bag=bag_counts(self.backend.pp))

    def worker(self):
        from robot.robot_arm import Interrupted, PlaceFailed
        while True:
            kind, data = self.jobs.get()
            if self.holding is not None:
                self.refuse_while_holding(kind, data)
                continue
            if kind == "order" and self.paused is not None and not data.get("resume"):
                self.deferred.append(data)                    # 멈춰서 보류한 주문이 끝나야 (같은 봉투) — 그 뒤에 차례로
                self.node.get_logger().info(f"주문 {data.get('order_id')}: 보류한 주문 {self.paused['order_id']} 이 끝난 뒤에 담아요")
                continue
            self.phase = "inventory" if kind == "scan" else kind
            try:
                if kind == "order":
                    if data.get("source", "web") != "voice" and not data.get("resume"):      # 웹 주문은 손님마다 봉투가 따로
                        self.backend.new_bag()
                    if data.get("stock") and hasattr(self.backend, "shelf") and not data.get("resume"):   # 가상 · 고정 매대: 웹 장부 진열 재고에 맞춤
                        changed = self.backend.shelf.sync(data["stock"])
                        if changed:
                            self.node.get_logger().info("매대 개수를 웹 재고에 맞춤: " + ", ".join(f"{p} {a}→{b}" for p, (a, b) in changed.items()))
                    self.run_order(data["order_id"], data["items"], data.get("resume"), data.get("source", "web"))
                elif kind == "scan":
                    self.send(self.pub_vision, self.backend.counts(sorted(self.robot_ids)))
                elif kind == "bag":
                    self.run_bag(data)
                elif kind == "actions":
                    self.run_actions(data)
            except Interrupted:                               # 주문 밖(재고 확인 · 봉투 명령 · 다른 음성 명령)에서 멈춤
                self.after_interrupt(None)
            except PlaceFailed as e:                          # home() 을 부르지 않음 (그리퍼가 열림)
                self.place_failed(data.get("order_id"), e)
            except Exception as e:
                self.node.get_logger().error(f"{kind} 처리 중 오류: {type(e).__name__}: {e}")
                if kind == "order":
                    self.status(order_id=data.get("order_id"), state="error", message=f"로봇 오류: {e}")
                elif kind == "bag":
                    self.send(self.pub_bag, {"req_id": data.get("req_id"), "ok": False, "cmd": data.get("cmd"), "error": str(e)})
                try:
                    self.backend.arm.home()
                except Exception:
                    pass
            finally:
                self.phase, self.current = None, None
                plan, self.now_plan = self.now_plan or self.after_plan, None
                self.after_plan = None
                if plan is not None:                          # 멈출 동작 없이 일이 끝남 (계획 중 · 마지막 상품 뒤) → 지금 바로
                    self.stop_evt.clear()
                    self.jobs.put(("actions", plan))
                if self.paused is None and self.deferred:     # 보류가 끝났으면 미뤄 둔 주문을 다시 줄에
                    for d in self.deferred:
                        self.jobs.put(("order", d))
                    self.deferred = []

    def run_bag(self, data):
        cmd = data.get("cmd")
        reply = self.backend.bag(cmd, data.get("pid"), data.get("count", 1))
        reply.update(req_id=data.get("req_id"), cmd=cmd, pid=data.get("pid"), in_bag=bag_counts(self.backend.pp))
        self.send(self.pub_bag, reply)

    def run_order(self, oid, items, resume=None, source="web"):
        """resume: 멈춰서 보류했던 주문을 이어서 담을 때 그때까지의 기록 {picked, staff, skipped, total}"""
        from robot.robot_arm import Interrupted
        before = resume or {}
        staff = dict(before.get("staff") or {k: v for k, v in items.items() if v > 0 and k not in self.robot_ids})
        items = {k: v for k, v in items.items() if v > 0 and k in self.robot_ids}
        total = before.get("total", sum(items.values()))
        self.order_id, self.remaining = oid, dict(items)
        if resume is not None and not items:                 # 남은 것을 다 뺐음 → 넣은 것까지로 끝
            self.finish_order(oid, {}, [], before, staff, total, None)
            return
        self.status(order_id=oid, state="checking", message="매대에서 재고를 확인하고 있어요", done=0, total=total)
        seen = self.backend.counts(list(items)) if items else {}
        self.send(self.pub_vision, seen)
        for pid, want in list(items.items()):                 # 재고 부족 → 손님 선택 (웹이 대체 상품을 채움)
            have = seen.get(pid, 0)
            if have >= want:
                continue
            self.choice_evt.clear()
            self.status(order_id=oid, state="need_choice", message="재고가 부족해요", shortage={"id": pid, "want": want, "have": have},
                        substitute=None, done=0, total=total)
            if not self.choice_evt.wait(timeout=120) or (self.choice or {}).get("choice") == "cancel":
                self.status(order_id=oid, state="cancelled", message="주문이 취소되었어요")
                return
            items[pid] = have
            sub = (self.choice or {}).get("substitute")
            if self.choice.get("choice") == "substitute" and sub:
                dst = items if sub in self.robot_ids else staff
                dst[sub] = dst.get(sub, 0) + (want - have)
        items = {k: v for k, v in items.items() if v > 0}
        if resume is None:
            total = sum(items.values())
        self.remaining = dict(items)
        picked = dict(before.get("picked") or {})
        state = {"plan": None}

        def progress(pid, n, current=False):
            plan = getattr(self.backend.pp, "last_plan", None)
            if plan and state["plan"] is None:
                state["plan"] = [{"product_id": s["product_id"], "reason": s["reason"]} for s in plan["steps"]]
            if current:
                self.current = pid
            else:
                picked[pid] = picked.get(pid, 0) + 1
                self.remaining[pid] = self.remaining.get(pid, 0) - 1
                self.remaining = {k: v for k, v in self.remaining.items() if v > 0}
                self.current = None
            self.status(order_id=oid, state="picking", current=pid, done=sum(picked.values()), total=total, picked=dict(picked),
                        plan=state["plan"], plan_source=(plan or {}).get("source"),
                        message="상품을 집어서 봉투에 담고 있어요")
            if not current and self.after_plan is not None:   # 음성 '그거 끝나고 ~' → 방금 하나를 다 넣었으니 여기서 멈춤
                raise Interrupted("지금 상품을 넣은 뒤 음성 명령")

        if items and config.BAG_DETECT and self.backend.pp.camera is not None and self.backend.pp.bag_rect is None:
            self.status(order_id=oid, state="checking", message="봉투 위치를 확인하고 있어요", done=0, total=total)
        try:
            if items:
                done, skipped = self.backend.pack(items, progress)
            else:
                done, skipped = {}, []
        except Interrupted:                                  # 음성 명령으로 멈춤 → 남은 것은 보류하고 순서대로 실행
            self.paused = dict(order_id=oid, items=dict(self.remaining), picked=dict(picked), staff=staff,
                               skipped=list(before.get("skipped") or []), total=total, source=source)
            self.remaining = {}                              # (남은 것은 이제 보류한 주문에 — /robot_state 에 두 번 나오지 않게)
            later = self.now_plan is None and self.after_plan is not None
            self.status(order_id=oid, state="picking", current=None, done=sum(picked.values()), total=total, picked=dict(picked),
                        paused=True, message="요청하신 일을 먼저 하고 이어서 담을게요" if later
                        else "음성 명령으로 멈췄어요 — '계속해' 하면 이어서 담아요")
            self.after_interrupt(oid)
            return
        self.finish_order(oid, done, skipped, before, staff, total, state["plan"])

    def finish_order(self, oid, done, skipped, before, staff, total, plan):
        """주문 끝 (/order_status done) — 멈췄다 이어서 담은 주문은 그 전에 넣은 것 · 못 넣은 것도 합침"""
        picked = dict(before.get("picked") or {})
        for p, n in done.items():
            picked[p] = picked.get(p, 0) + n
        skipped = list(before.get("skipped") or []) + [list(s) for s in skipped]
        self.order_id, self.remaining = None, {}
        msg = "담기 완료! 픽업대에서 가져가세요" if not skipped else \
            "일부만 담았어요 — " + ", ".join(f"{p}({why})" for p, why in skipped)
        self.status(order_id=oid, state="done", done=sum(picked.values()), total=total, picked=picked, staff_items=staff,
                    skipped=[list(s) for s in skipped], plan=plan, in_bag=bag_counts(self.backend.pp), message=msg)

    # ---------------------------------------------------------------- 음성 끼어들기 (/robot_actions)
    def robot_state(self):
        """/robot_state — LLM_sam2/main.py 가 끼어들기 판단에 씀"""
        b = self.backend
        held = b.holding() if hasattr(b, "holding") else (self.current if getattr(b.arm, "held", None) else None)
        stage = getattr(b, "stage", "") or ""
        if self.phase is None:
            st = "IDLE"
        elif self.phase == "inventory":
            st = "CHECKING_INVENTORY"
        elif stage == "대기 자세로" and not held:
            st = "MOVING_HOME"
        elif held:
            st = "PLACING" if stage in ("상자에 넣기", "장바구니 왼쪽에 두기") else "MOVING_TO_PLACE"
        elif self.phase == "order":
            st = "PICKING"
        else:
            st = "MOVING_HOME"
        busy = b.busy_item() if hasattr(b, "busy_item") else None
        pending = []
        if self.remaining:
            pending.append({"task": "order", "order_id": self.order_id, "items": dict(self.remaining)})
        if self.paused:
            pending.append({"task": "paused_order", "order_id": self.paused["order_id"], "items": dict(self.paused["items"])})
        for kind, data in list(self.jobs.queue) + [("order", d) for d in self.deferred]:
            pending.append({"task": kind, "order_id": data.get("order_id"), "items": data.get("items")} if kind == "order" else {"task": kind})
        return {"robot_state": st, "gripper_state": "HOLDING" if held else "EMPTY", "current_item": held or busy or self.current,
                "pending_tasks": pending, "stage": stage, "paused": self.paused is not None}

    def publish_state(self):
        try:
            self.send(self.pub_state, self.robot_state())
        except Exception as e:                               # 상태 발행 오류로 서버를 멈추지 않음
            self.node.get_logger().warn(f"/robot_state 발행 실패: {e}")

    def on_actions(self, msg):
        """음성 판단 결과 — 즉시 중단은 지금 동작을 멈추게 하고, 완료 후 실행은 지금 상품을 넣은 뒤로, 쉬는 중이면 바로"""
        plan = json.loads(msg.data)
        log = self.node.get_logger()
        log.info(f"음성 명령 ({plan.get('interrupt_mode')}, 우선순위 {plan.get('priority')}): "
                 + " → ".join(f"{s.get('action')}" + (f"({s['target']})" if s.get("target") else "") for s in plan.get("action_sequence", [])))
        if self.phase is not None and plan.get("interrupt_mode") == "IMMEDIATE_INTERRUPT":
            self.now_plan = plan
            self.stop_evt.set()
        elif self.phase == "order":
            self.after_plan = plan
        else:
            self.jobs.put(("actions", plan))

    def after_interrupt(self, oid):
        """멈춘 뒤: 받아 둔 순서 (즉시 중단 · 완료 후) 실행. 순서가 없으면 (멈춤만) 쥔 것을 되돌리고 대기 자세로"""
        plan = self.now_plan or self.after_plan or {"interrupt_mode": "IMMEDIATE_INTERRUPT", "action_sequence": [
            {"action": "STOP_MOTION"}, {"action": "RETURN_HELD_ITEM"}, {"action": "MOVE_HOME"}]}
        self.now_plan = self.after_plan = None
        self.run_actions(plan)

    def run_actions(self, plan):
        from robot.robot_arm import PlaceFailed
        log, b = self.node.get_logger(), self.backend
        self.stop_evt.clear()
        self.phase = "actions"
        # 완료 후 실행 (재고 확인 등 우선순위 2 · 3) 은 끝나면 남은 주문을 이어서. 우선순위 1 ('끝나고 멈춰') 은 보류한 채 기다림
        resume = plan.get("interrupt_mode") == "AFTER_CURRENT_TASK" and plan.get("priority") != 1
        for st in plan.get("action_sequence", []):
            act, target, cond = st.get("action"), st.get("target"), st.get("condition")
            if act in ("STOP_MOTION", "FINISH_CURRENT_TASK"):             # (이미 멈췄음 · 이미 지금 상품을 다 넣었음)
                continue
            if act == "RETURN_HELD_ITEM":                                 # 쥐었으면 언제나 (조건과 상관없이 — 쥔 채 다니지 않게)
                pid = b.busy_item() if hasattr(b, "busy_item") else (self.current if getattr(b.arm, "held", None) else None)
                if pid is None:
                    continue
                if not hasattr(b, "return_held"):                          # 실제 팔: 되돌리는 동작이 아직 없음 → 쥔 채 직원에게
                    name = (getattr(b, "info", {}).get(pid) or {}).get("name", pid)
                    raise PlaceFailed(pid, name, "멈춘 뒤 되돌리기는 가상(시뮬레이션)에서만 됨", at_ready=False, stop_error="음성 멈춤")
                try:
                    got = b.return_held()
                except Exception as e:                                    # 길을 못 찾음 → 쥔 채 그 자리 (직원)
                    name = (getattr(b, "info", {}).get(pid) or {}).get("name", pid)
                    raise PlaceFailed(pid, name, f"매대에 되돌리지 못함 ({e})", at_ready=False, stop_error="음성 멈춤") from e
                log.info(f"  ↩ {got or pid}: 매대 원래 자리에 되돌림")
            elif act == "EXCLUDE_ITEM":
                pid = self.product_id(target) or self.current
                n = 0
                for d in [self.paused or {}, {"items": self.remaining}]:
                    if pid in (d.get("items") or {}):
                        n = max(n, d["items"].pop(pid))
                if self.paused is not None and n:                         # 주문 결과에 이유로 남김 (웹 · 음성 안내)
                    self.paused["skipped"] += [[pid, "음성 명령으로 뺌"]] * n
                log.info(f"  ✂ {pid}: 이번 주문에서 뺌 ({n}개)")
            elif act == "MOVE_HOME":
                if hasattr(b, "home_safely"):
                    b.home_safely()
                else:
                    b.arm.movej(config.JREADY)                            # (home() 은 그리퍼를 열어 쥔 것을 떨어뜨림)
            elif act == "CHECK_INVENTORY":
                self.phase = "inventory"
                self.last_counts = b.counts(sorted(self.robot_ids))
                self.send(self.pub_vision, self.last_counts)
                self.phase = "actions"
                log.info("  📦 재고: " + ", ".join(f"{p} {n}" for p, n in self.last_counts.items()))
            elif act == "RESTOCK_FROM_WAREHOUSE":
                if self.last_counts is None:
                    self.last_counts = b.counts(sorted(self.robot_ids))
                shown = getattr(getattr(b, "shelf", None), "count", None)       # (가상 · 고정 매대: 진열하는 상품만 — 없는 상품 0개는 부족이 아님)
                low = {p: n for p, n in self.last_counts.items() if n < config.RESTOCK_BELOW and (shown is None or p in shown)}
                if pid := self.product_id(target):
                    low = {pid: self.last_counts.get(pid, 0)} if cond != "IF_INVENTORY_LOW" or pid in low else {}
                elif cond != "IF_INVENTORY_LOW":                          # (조건 없이 '채워줘' → 진열 상품 중 덜 찬 것 전부)
                    low = low or {p: n for p, n in self.last_counts.items() if shown is None or p in shown}
                if not low:
                    log.info(f"  📦 매대에 {config.RESTOCK_BELOW}개보다 적은 상품이 없어 보충하지 않음")
                    continue
                changed = b.restock(list(low)) if hasattr(b, "restock") else {}
                self.send(self.pub_restock, {"items": low, "done": bool(changed)})
                log.info("  🚚 보충: " + (", ".join(f"{p} {a}→{c}" for p, (a, c) in changed.items()) if changed
                                         else ", ".join(low) + " — 직원에게 알림 (/restock_request)"))
                self.last_counts = None
            elif act == "RESUME_DEFAULT_TASK":
                resume = True
            else:
                log.warn(f"  모르는 동작: {act}")
        self.phase = "order" if self.order_id is not None and self.paused is None else None
        if self.paused is not None and (resume or not self.paused["items"]):
            p, self.paused = self.paused, None                            # 같은 봉투에 이어서 (줄 맨 앞에)
            job = ("order", {"order_id": p["order_id"], "items": p["items"], "source": p["source"],
                             "resume": {k: p[k] for k in ("picked", "staff", "skipped", "total")}})
            with self.jobs.mutex:
                self.jobs.queue.appendleft(job)
                self.jobs.unfinished_tasks += 1
                self.jobs.not_empty.notify()

    def product_id(self, target):
        """판단 결과의 target (상품 id · 이름 · item_A 같은 자리표시) → 상품 id (모르면 None)"""
        if not target:
            return None
        t = str(target).strip()
        if t in self.robot_ids:
            return t
        for p in self.backend.products:
            if t == p.get("name") or t in (p.get("aliases") or []):
                return p["id"]
        return None

    def spin(self):
        # 서버 노드(토픽)는 자기 executor 로 돌린다. 전역 executor 는 작업 스레드의 DSR_ROBOT2 · 그리퍼 호출
        # (rclpy.spin_until_future_complete) 이 쓰므로, 여기서 rclpy.spin() 을 쓰면 "Executor is already spinning"
        from rclpy.executors import SingleThreadedExecutor
        executor = SingleThreadedExecutor()
        executor.add_node(self.node)
        try:
            executor.spin()
        except KeyboardInterrupt:
            pass
        finally:
            self.backend.arm.shutdown()
            self.node.destroy_node()
            if self.rclpy.ok():
                self.rclpy.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(description="웹 주문 → 로봇 담기 서버 (LLM 포장 순서)")
    ap.add_argument("--sim", action="store_true", help="로봇 없이 가상 팔 · 매대 · 봉투 (RViz 로 보기)")
    ap.add_argument("--speed", type=float, default=3.0, help="가상 팔 빠르기 배율 (1 = 실제 속도)")
    ap.add_argument("--gripper", choices=["modbus", "ros"], default="ros")
    ap.add_argument("--detector", choices=["sam2_dinov3", "gdino", "external"], default=None)
    ap.add_argument("--priority", choices=config.PRIORITIES, default="llm", help="담는 순서 (기본 llm)")
    ap.add_argument("--frame", default="base_link", help="RViz 마커 좌표계")
    ap.add_argument("--bag", type=float, nargs=2, metavar=("가로", "세로"), help="(가상) 봉투 바닥 크기 mm — 기본 config.BASKET_SIZE")
    ap.add_argument("--yes", action="store_true", help="티칭 안 한 위치가 있어도 진행 (가상은 자동)")
    ap.add_argument("--fixed-shelf", nargs="?", const=FIXED_SHELF_FILE, default=None, metavar="파일",
                    help="카메라 없이 직접 잰 매대 좌표로 집기 (기본 파일 data/fixed_shelf.json) — --sim 과 같이 쓰면 가상 팔로 미리 보기")
    ap.add_argument("--bag-camera", action="store_true",
                    help="(--fixed-shelf) 매대는 잰 좌표로, 봉투만 RealSense 로 인식 (봉투 촬영 자세 티칭 · bringup camera:=true 필요)")
    ap.add_argument("--no-bag-detect", action="store_true", help="봉투 인식을 끔 (기본 — 기록한 자리 data/bag_rect.json, 없으면 티칭한 자리)")
    ap.add_argument("--bag-detect", action="store_true", help="봉투마다 RealSense 로 봉투(비닐)를 인식해서 자리를 잡음 (예전 방식)")
    args = ap.parse_args(argv)
    if args.no_bag_detect:
        config.BAG_DETECT = False
    if args.bag_detect:
        config.BAG_DETECT = True
    config.PICK_PRIORITY = args.priority
    if args.sim and not args.fixed_shelf:             # 가상 매대 시연(로봇 앞 매대 + 비닐봉투)은 예전 그대로 — 상자 벽은 실제 배치(고정 매대 · 카메라)에서
        config.BOX_WALL_HEIGHT, config.BASKET_SIZE = 0.0, (200.0, 200.0)
    if args.bag:
        if not args.sim:
            sys.exit("--bag 은 가상(--sim)에서만 (실제 봉투 크기는 config.BASKET_SIZE)")
        config.BASKET_SIZE = tuple(args.bag)
    if args.fixed_shelf and not os.path.exists(args.fixed_shelf):
        sys.exit(f"고정 매대 파일이 없습니다: {args.fixed_shelf}")
    # 고정 매대는 카메라를 안 쓰므로 촬영 자세는 필요 없음 — 봉투 자리 · 내려놓는 곳만
    need = [n for n in config.UNTAUGHT_POSITIONS if not args.fixed_shelf or n in ("봉투 바닥 중심", "내려놓는 곳")
            or (args.bag_camera and n == "봉투 촬영 자세")]
    if not args.sim and not args.yes and need:
        sys.exit(f"아직 티칭하지 않은 위치: {', '.join(need)} — teach.py 로 티칭하거나 --yes")
    RobotServer(args).spin()


if __name__ == "__main__":
    main()
