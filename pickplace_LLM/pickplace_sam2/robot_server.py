"""로봇 서버 — 웹(pickup_web) 주문을 받아 LLM 이 정한 순서로 담는다. 팔 · 카메라를 혼자 가지며 일을 하나씩 처리.
음성 주문도 웹을 거쳐 여기로 온다 (LLM_sam2/main.py --web).

  source ~/cobot2_ws/install/setup.bash
  python3 robot_server.py --gripper ros                 # 실제 로봇 (먼저 teach.py 로 위치 티칭)
  python3 robot_server.py --sim                         # 로봇 없이: 가상 팔 · 매대 · 봉투 (RViz: /joint_states, /packing_sim/markers)
  python3 robot_server.py --sim --speed 5 --priority weight
  python3 robot_server.py --gripper ros --fixed-shelf   # 실제 팔 + 카메라 없이 직접 잰 매대 좌표 (data/fixed_shelf.json, 인식 준비 전 시험)
  python3 robot_server.py --sim --fixed-shelf           # 그 좌표를 가상 팔 · RViz 로 미리 보기
  python3 robot_server.py ... --hand-guard              # 손목 카메라 앞에 손이 들어오면 멈춤 → 물러남 → 손이 나가면 이어서
                                                        #   (hand_guard_node.py 가 떠 있어야 움직임. 가상: tools/fake_hand.py)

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
               picking 중 손 감지 (--hand-guard): paused {reason, current} → resuming → picking
        /bag_status {req_id, ok, cmd, removed, note, in_bag, returned, error}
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
    on_pause = None                                          # on_pause(state, pid=, reason=) — 손 감지로 멈춤 · 다시 시작 (robot_server)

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
                self._guarded(lambda: self.pp.move_to_view(shelf))   # 실제처럼 매대를 보러 감
        self._guarded(self.arm.home)
        counts = self.shelf.counts()
        return {pid: counts.get(pid, 0) for pid in pids}

    def sequence(self, items):
        if config.PICK_PRIORITY == "llm":
            plan = PP.llm_order(items, self.info)
            print("\n".join(PP.describe_plan(plan, self.info)))
            return plan["sequence"], plan
        return PP.order_sequence(items, self.info), None

    def pack(self, items, progress):
        self.pp.ensure_bag()                                  # (카메라가 있을 때만) 집기 전에 봉투 인식
        seq, plan = self.sequence(items)
        self.pp.last_plan = plan
        done, skipped = {}, []
        for pid in seq:
            self.text = f"{sum(done.values()) + 1}/{len(seq)} {pid}"
            progress(pid, sum(done.values()), current=True)
            mode = self._pack_one(pid, skipped)
            if mode is None:
                continue
            if mode == "lying":
                self.lying.add(id(self.pp.placed[-1]))
            done[pid] = done.get(pid, 0) + 1
            progress(pid, sum(done.values()))
        self.text = ""
        self._guarded(self.arm.home)
        return done, skipped

    def _guarded(self, fn):
        """빈손으로 하는 이동 (대기 자세 · 촬영 자세): 손 감지로 멈추면 물러나 기다렸다가 처음부터 다시"""
        from robot.robot_arm import HumanIntrusion
        while True:
            try:
                return fn()
            except HumanIntrusion as e:
                if e.phase.get("holding"):
                    raise
                self._pause_wait(e)

    def _pause_wait(self, e, pid=None, name=""):
        """멈춤 알림 → 물러나기 → 손이 HAND_CLEAR_SEC 동안 안 보일 때까지 → 다시 시작 알림"""
        from robot.robot_arm import MotionError, PlaceFailed
        ph, gate = e.phase, self.arm.safety
        print(f"  ✋ {name or '이동'}: 손 감지로 정지 ({e.reason}) — {ph['name']} 단계" + (", 상품을 쥔 채" if ph["holding"] else ""))
        self.text = f"손 감지 정지: {name}"
        self._notify("paused", pid=pid, reason=e.reason)
        try:
            self.arm.retreat(ph)
        except MotionError as m:
            print(f"  🛑 {name}: 물러나기 실패 — {m} → 그 자리에 멈춤")
            if self.arm.is_holding(ph["holding"]):
                raise PlaceFailed(pid, name or "상품", f"손 감지로 멈춘 뒤 물러나기 실패: {m}", at_ready=False, stop_error=m) from m
            raise
        print(f"  ⏸ 손이 {config.HAND_CLEAR_SEC:.0f}초 동안 안 보일 때까지 기다립니다")
        shown = [e.reason]

        def show(why):                                          # 기다리는 이유가 바뀔 때만 (같은 알림 두 번 X)
            if why != shown[-1]:
                shown.append(why)
                self._notify("paused", pid=pid, reason=why)
        gate.wait_clear(on_change=show)
        gate.reset()
        print(f"  ▶ {name or '이동'}: 다시 시작")
        self._notify("resuming", pid=pid)
        self.text = f"다시 시작: {name}"

    def _pack_one(self, pid, skipped):
        """상품 하나: 봉투 자리 → 매대에서 꺼냄 → 집기 → 놓기 → 놓는 방법(top / upright / lying / drop), 건너뛰면 None.
        손 감지로 멈추면(HumanIntrusion) 물러나서 손이 없어질 때까지 기다린 뒤, 멈춘 단계부터 다시 (_recover)."""
        from robot.robot_arm import HumanIntrusion, PlaceFailed
        name = self.info.get(pid, {}).get("name", pid)
        stage, slot, g, mode, snap, pauses = "bag", None, None, None, None, 0
        self._rest = None                                       # 쥔 채 멈췄을 때 선반에서 마저 갈 길 (멈춘 단계)
        while True:
            try:
                if stage == "bag":
                    if self.pp.prepare_basket(pid) is None:              # 실제 코드: 봉투 자리부터
                        skipped.append((pid, "봉투 자리 없음"))
                        return None
                    mode = self.pp.reserved_mode
                    stage = "take"
                if stage == "take":
                    slot = self.shelf.take(pid)
                    if slot is None:
                        self.pp.reserved_spot = None
                        skipped.append((pid, "매대에 없음"))
                        return None
                    g = self.shelf.grasp(slot, PP.item_spec(pid, self.info.get(pid)).fragile)
                    stage = "pick"
                if stage == "pick":
                    if not self._pick(pid, name, slot, g, skipped):
                        return None
                    stage = "place"
                if stage == "finish":                                     # 쥔 채 멈췄음 → 선반에서 마저 들고 빼기
                    self.arm.finish_rest(self._rest)
                    self._set_held(g, slot)
                    stage = "place"
                if stage == "place":
                    snap = self.pp.held_snapshot()
                    try:
                        self.pp.place_in_basket(pid)                     # 실제 코드: 놓기 (세워서 · 눕혀서 · 위에서)
                    except PlaceFailed:                                  # 쥔 채 대기 자세 (또는 그 자리) — 남은 상품은 담지 않음
                        self.text = f"놓기 실패: {name} 쥐고 있음"
                        raise
                    return mode
            except HumanIntrusion as e:
                pauses += 1
                stage = self._recover(e, pid, name, stage, slot, g, snap, pauses, skipped)
                if stage == "done":
                    return mode
                if stage is None:
                    return None

    def _pick(self, pid, name, slot, g, skipped):
        """매대에서 집기 → 집었는지 (동작 실패면 매대에 되돌리고 건너뜀). 손 감지(HumanIntrusion)는 그대로 올림"""
        from robot.robot_arm import MotionError
        item = PP.item_spec(pid, self.info.get(pid))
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
            return False
        self._set_held(g, slot)
        return True

    def _set_held(self, g, slot):
        self.pp.held_front = g["front"]
        self.pp.held_grasp_h = g.get("grasp_h")
        self.pp.held_dir = slot.get("approach")                # 고정 매대에 방향을 적은 상품만 (나머지는 예전 그대로)
        self.pp.held_height = None if g["front"] else slot["height"]
        self.pp.held_oriented = not g["front"]

    def _notify(self, state, **kw):
        if self.on_pause:
            self.on_pause(state, **kw)

    def _recover(self, e, pid, name, stage, slot, g, snap, pauses, skipped):
        """손 감지로 멈춤 → 물러나기 → 손이 HAND_CLEAR_SEC 동안 안 보일 때까지 기다림 → 다시 할 단계 (done / None = 건너뜀)
          pick 단계: 쥐었으면 선반에서 마저 빼고 놓기로 / 안 쥐었으면 다시 집기 (같은 자리)
          place 단계: 놓은 뒤면 끝 (기록은 PickPlace._arm_place) / 아직 쥐고 있으면 놓기 직전 상태로 되돌려 다시 놓기
          쥐었다고 알았는데 그리퍼가 비었으면 (사람이 빼 감 · 떨어짐) 건너뛰고 직원 확인"""
        from robot.robot_arm import PlaceFailed
        ph = e.phase
        self._pause_wait(e, pid, name)
        print(f"    → {stage} 단계부터")
        if ph.get("released"):                                  # 이미 봉투 안 — 기록은 남았음
            self.pp.clear_held()
            return "done"
        holding = self.arm.is_holding(ph["holding"])
        if stage == "bag":
            if holding:                                         # 봉투 안 물건을 옮기다 멈춤 — 어디 둘지 다시 정할 수 없음
                raise PlaceFailed(pid, name, "봉투 정리 중 손 감지로 멈춤", at_ready=False)
            return "bag"
        if stage in ("pick", "finish"):
            if holding:
                self._rest = ph                                 # 선반에서 마저 들어 올리고 빼기 (또 멈추면 그 자리부터)
                return "finish"
            if ph["holding"]:
                return self._dropped(pid, name, skipped)
            if pauses > config.MAX_PAUSES_PER_ITEM:
                print(f"  🛍 {name}: 손 감지로 {pauses}번 멈춰 건너뜁니다")
                self.arm.target_item = None
                self.shelf.put_back(slot)
                self.pp.reserved_spot = None
                skipped.append((pid, "손 감지로 반복 중단"))
                self._guarded(self.arm.home)
                return None
            return "pick"
        if stage == "place":
            if not holding:
                return self._dropped(pid, name, skipped)
            self.pp.restore_held(snap)
            return "place"
        return stage

    def _dropped(self, pid, name, skipped):
        print(f"  ⚠️ {name}: 멈춘 사이 그리퍼가 비었습니다 (사람이 가져갔거나 떨어짐) — 건너뜀, 직원 확인 필요")
        self.arm.target_item = self.arm.held = None
        self.pp.clear_held()
        skipped.append((pid, "손 감지로 멈춘 사이 상품이 그리퍼에서 빠짐"))
        self._guarded(self.arm.home)
        return None

    def bag(self, cmd, pid=None, count=1):
        if cmd == "new_bag":
            self.lying.clear()
        return _bag_command(self.pp, cmd, pid, count)

    def new_bag(self):
        """새 봉투 (가상: 봉투 안을 비움 — 실제로는 직원 · 다음 공정이 봉투를 바꿈)"""
        self.pp.new_bag()
        self.lying.clear()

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
        self.jobs = queue.Queue()
        self.holding = None          # 놓기 실패로 상품을 쥐고 있음 (PlaceFailed) — 직원이 받고 서버를 다시 켤 때까지 일을 받지 않음
        self.choice_evt, self.choice = threading.Event(), None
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
        self.gate = None
        if args.hand_guard:                          # 팔이 대기 자세로 간 뒤 (backend 생성) 에 붙임
            from logic.safety import SafetyGate
            log = n.get_logger()
            self.gate = SafetyGate(stopper=None if args.sim else self._make_stopper(),
                                   log=lambda m: log.warn(m.strip()))
            n.create_subscription(String, config.HAND_TOPIC, lambda m: self.gate.feed(json.loads(m.data)), 10)
            n.create_timer(0.1, self.gate.check)    # 이동 중에 손 감지 노드가 끊겨도 바로 멈추게
            self.backend.arm.safety = self.gate
            log.info(f"손 감지 켜짐 — {config.HAND_TOPIC} 를 기다림 (hand_guard_node.py)"
                     + ("" if args.sim else f", 정지 서비스 {config.MOVE_STOP_SERVICE}"))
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

    # ---------------------------------------------------------------- 손 감지
    def _make_stopper(self):
        """컨트롤러 move_stop 서비스 (DSR_ROBOT2 에 함수가 없음) — 부르면 기다리지 않고 보냄 (작업 스레드가 movel 에 막혀 있어도)"""
        from dsr_msgs2.srv import MoveStop
        cli = self.node.create_client(MoveStop, config.MOVE_STOP_SERVICE)

        def stop():
            if not cli.service_is_ready():
                self.node.get_logger().error(f"{config.MOVE_STOP_SERVICE} 서비스가 없습니다 — 이번 이동이 끝난 뒤에 멈춥니다")
                return
            cli.call_async(MoveStop.Request(stop_mode=int(config.STOP_MODE)))
        return stop

    PAUSE_MESSAGES = {"hand": "작업 공간에 손이 들어와 잠시 멈췄어요",
                      "lens_blocked": "카메라가 가려져 잠시 멈췄어요",
                      "camera_stale": "손 감지 카메라가 멈춰 기다리고 있어요",
                      "guard_stale": "손 감지가 연결되지 않아 기다리고 있어요",
                      "clear_time": f"손이 나갔어요 — {config.HAND_CLEAR_SEC:.0f}초 뒤 다시 움직여요"}

    def pause_message(self, reason):
        return self.PAUSE_MESSAGES.get(reason, "잠시 멈췄어요")

    def wait_guard(self, kind, data):
        """일을 시작하기 전: 쉬는 동안 손이 들어왔거나 손 감지가 없으면 풀릴 때까지 (팔은 대기 자세라 물러나지 않음)"""
        if self.gate is None or not self.gate.tripped():
            return
        if self.gate.is_clear():                    # 쉬는 동안 켜졌지만 이미 풀림 (손이 나갔거나 노드가 막 연결됨)
            self.gate.reset()
            return
        self.node.get_logger().warn(f"{kind}: 손 감지 ({self.gate.reason}) — 풀릴 때까지 기다린 뒤 시작")

        def show(why):
            if kind == "order":
                self.status(order_id=data.get("order_id"), state="paused", reason=why, message=self.pause_message(why))
        show(self.gate.reason)
        self.gate.wait_clear(on_change=show)
        self.gate.reset()

    def intrusion_abort(self, kind, data, e):
        """이어서 하기를 아직 안 붙인 동작 (카메라 경로 · 봉투에서 빼기 · 매대 세기) 에서 멈춤:
        물러나서 손이 없어지길 기다린 뒤 그 일은 멈춤. 쥐고 있으면 놓기 실패처럼 (그리퍼를 열지 않고 직원을 기다림)"""
        from robot.robot_arm import PlaceFailed
        arm, log = self.backend.arm, self.node.get_logger()
        log.warn(f"{kind}: 손 감지로 정지 — {e}")
        if kind == "order":
            self.status(order_id=data.get("order_id"), state="paused", reason=e.reason, message=self.pause_message(e.reason))
        try:
            arm.retreat(e.phase)
        except Exception as m:
            log.error(f"물러나기 실패: {m}")
        self.gate.wait_clear()
        self.gate.reset()
        if arm.is_holding(e.phase.get("holding")):
            self.place_failed(data.get("order_id"), PlaceFailed(None, "상품", "손 감지로 멈춤", at_ready=False))
            return
        msg = "작업 공간에 손이 들어와 이번 작업을 멈췄어요 — 다시 요청해 주세요"
        if kind == "order":
            self.status(order_id=data.get("order_id"), state="error", message=msg, in_bag=bag_counts(self.backend.pp))
        elif kind == "bag":
            self.send(self.pub_bag, {"req_id": data.get("req_id"), "ok": False, "cmd": data.get("cmd"), "error": msg})
        arm.home()

    def worker(self):
        from robot.robot_arm import HumanIntrusion, PlaceFailed
        while True:
            kind, data = self.jobs.get()
            if self.holding is not None:
                self.refuse_while_holding(kind, data)
                continue
            try:
                self.wait_guard(kind, data)
                if kind == "order":
                    if data.get("source", "web") != "voice":      # 웹 주문은 손님마다 봉투가 따로
                        self.backend.new_bag()
                    if data.get("stock") and hasattr(self.backend, "shelf"):   # 가상 · 고정 매대: 웹 장부 진열 재고에 맞춤
                        changed = self.backend.shelf.sync(data["stock"])
                        if changed:
                            self.node.get_logger().info("매대 개수를 웹 재고에 맞춤: " + ", ".join(f"{p} {a}→{b}" for p, (a, b) in changed.items()))
                    self.run_order(data["order_id"], data["items"])
                elif kind == "scan":
                    self.send(self.pub_vision, self.backend.counts(sorted(self.robot_ids)))
                elif kind == "bag":
                    self.run_bag(data)
            except PlaceFailed as e:                          # home() 을 부르지 않음 (그리퍼가 열림)
                self.place_failed(data.get("order_id"), e)
            except HumanIntrusion as e:
                try:
                    self.intrusion_abort(kind, data, e)
                except Exception as m:
                    self.node.get_logger().error(f"손 감지 처리 중 오류: {m}")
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

    def run_bag(self, data):
        cmd = data.get("cmd")
        reply = self.backend.bag(cmd, data.get("pid"), data.get("count", 1))
        reply.update(req_id=data.get("req_id"), cmd=cmd, pid=data.get("pid"), in_bag=bag_counts(self.backend.pp))
        self.send(self.pub_bag, reply)

    def run_order(self, oid, items):
        staff = {k: v for k, v in items.items() if v > 0 and k not in self.robot_ids}
        items = {k: v for k, v in items.items() if v > 0 and k in self.robot_ids}
        total = sum(items.values())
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
        total = sum(items.values())
        picked = {}
        state = {"plan": None, "done": 0}

        def progress(pid, n, current=False):
            plan = getattr(self.backend.pp, "last_plan", None)
            if plan and state["plan"] is None:
                state["plan"] = [{"product_id": s["product_id"], "reason": s["reason"]} for s in plan["steps"]]
            state["done"] = n
            if not current:
                picked[pid] = picked.get(pid, 0) + 1
            self.status(order_id=oid, state="picking", current=pid, done=n, total=total, picked=dict(picked),
                        plan=state["plan"], plan_source=(plan or {}).get("source"),
                        message="상품을 집어서 봉투에 담고 있어요")

        if items and config.BAG_DETECT and self.backend.pp.camera is not None and self.backend.pp.bag_rect is None:
            self.status(order_id=oid, state="checking", message="봉투 위치를 확인하고 있어요", done=0, total=total)
        def on_pause(st, pid=None, reason=None):          # 손 감지: paused (reason) → resuming
            msg = self.pause_message(reason) if st == "paused" else "다시 담기 시작해요"
            self.status(order_id=oid, state=st, reason=reason, current=pid, done=state["done"], total=total,
                        picked=dict(picked), plan=state["plan"], message=msg)

        if items:
            self.backend.on_pause = on_pause
            try:
                done, skipped = self.backend.pack(items, progress)
            finally:
                self.backend.on_pause = None
        else:
            done, skipped = {}, []
        msg = "담기 완료! 픽업대에서 가져가세요" if not skipped else \
            "일부만 담았어요 — " + ", ".join(f"{p}({why})" for p, why in skipped)
        self.status(order_id=oid, state="done", done=sum(done.values()), total=total, picked=done, staff_items=staff,
                    skipped=[list(s) for s in skipped], plan=state["plan"], in_bag=bag_counts(self.backend.pp), message=msg)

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
    ap.add_argument("--no-bag-detect", action="store_true", help="봉투 인식을 끄고 티칭한 봉투 자리를 그대로 씀")
    ap.add_argument("--hand-guard", action="store_true",
                    help=f"손 감지 ({config.HAND_TOPIC}) 로 멈춤 → 물러남 → 이어서 하기. hand_guard_node.py 가 없으면 움직이지 않음")
    args = ap.parse_args(argv)
    if args.no_bag_detect:
        config.BAG_DETECT = False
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
