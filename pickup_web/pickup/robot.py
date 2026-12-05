"""웹 <-> 로봇 연결: RobotLink(ROS2 토픽) / MockRobot(로봇 없이 흉내)

둘 다 같은 메서드를 가짐: send_order, send_choice, request_scan, send_pickup
로봇이 보내는 상태는 svc.handle_status / svc.handle_vision 으로 넘김
봉투 사진: /order_photo (sensor_msgs/CompressedImage, header.frame_id = 주문 번호) → svc.handle_photo
  (MockRobot 은 done 직전에 샘플 사진. PICKUP_MOCK_PHOTO=0 이면 사진 없이 — 사진 없는 화면 확인용)
손 감지 일시정지: /emergency/status (std_msgs/String JSON, PICKUP_EMERGENCY_TOPIC) → svc.handle_emergency
  (MockRobot 은 PICKUP_MOCK_HAND_PAUSE 일 때 첫 상품을 집는 도중 몇 초 멈춤을 흉내)
"""
import json
import os
import random
import threading
import time

from .catalog import IS_ROBOT, split_items
from . import config
from .config import MOCK_SKIP
from .planner import describe_ko

# 로봇 명령 서비스 (vision_project bridge 노드, rokey_interfaces/srv/RobotCommand). "off" 면 예전 토픽 (/order · /scan_request · /bag_command)
ROBOT_SERVICE = os.environ.get("PICKUP_ROBOT_SERVICE", "/robot_command")
# 봉투 사진 토픽 (vision_project place 노드가 마지막 상품을 넣은 뒤 찍어서 냄)
PHOTO_TOPIC = os.environ.get("PICKUP_PHOTO_TOPIC", "/order_photo")


def mock_photo_enabled():
    return os.environ.get("PICKUP_MOCK_PHOTO", "1") != "0"


class RobotLink:
    """ROS2 토픽으로 로봇과 통신"""
    mode = "robot"
    bridge = None   # 로봇 명령 서비스 클라이언트 (__init__ 이 채움). 기본값: rclpy 없이 만든 객체(테스트)는 예전 토픽으로

    def __init__(self, svc):
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String
        self.svc = svc
        self.String = String
        rclpy.init()
        self.node = Node("pickup_web_bridge")
        self.pub_order = self.node.create_publisher(String, "/order", 10)
        self.pub_choice = self.node.create_publisher(String, "/order_choice", 10)
        self.pub_scan = self.node.create_publisher(String, "/scan_request", 10)
        self.pub_pickup = self.node.create_publisher(String, "/pickup", 10)
        self.pub_bag = self.node.create_publisher(String, "/bag_command", 10)       # 음성 '빼줘' · '새 봉투' (robot_server)
        self.node.create_subscription(String, "/bag_status", lambda m: svc.handle_bag_status(json.loads(m.data)), 10)
        self.node.create_subscription(String, "/order_status", lambda m: svc.handle_status(json.loads(m.data)), 10)
        self.node.create_subscription(String, "/vision_count", lambda m: svc.handle_vision(json.loads(m.data)), 10)
        try:                                                                # 봉투 사진 (없어도 주문 · QR 은 그대로)
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import CompressedImage
            self.node.create_subscription(CompressedImage, PHOTO_TOPIC, self._on_photo,
                                          QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
        except ImportError as e:
            print(f"[web] ⚠️ sensor_msgs 가 없어 봉투 사진({PHOTO_TOPIC})을 받지 않아요 ({e})")
        self._subscribe_emergency()
        from .keywords_service import COMPLETE_BY_SERVICE, KeywordsCaller    # 팀원 잡기 코드에 키워드 (ROS2 서비스)
        self.keywords = KeywordsCaller(self.node, svc.handle_keywords_result)
        self.bridge = None
        if ROBOT_SERVICE != "off" and not COMPLETE_BY_SERVICE:              # 완료 모드는 예전 키워드 방식 그대로
            try:
                from rokey_interfaces.srv import RobotCommand
                self.RobotCommand = RobotCommand
                self.bridge = self.node.create_client(RobotCommand, ROBOT_SERVICE)
                print(f"[web] 로봇 명령 서비스: {ROBOT_SERVICE} (주문 · 재고 확인 · 봉투 명령)")
            except ImportError as e:
                print(f"[web] ⚠️ RobotCommand 를 불러오지 못해 예전 토픽으로 보냅니다 ({e}) — ros_pkgs 빌드 · source 확인")
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()
        print("[web] ROS2 로봇 모드")

    def _subscribe_emergency(self):
        """손 감지 일시정지 상태 구독 (PICKUP_EMERGENCY_TOPIC=off 면 안 함). 보내는 쪽은 RELIABLE · TRANSIENT_LOCAL ·
        depth 1 — 받는 쪽은 RELIABLE · VOLATILE (호환됨, 웹을 켤 때 지난 값을 받지 않음)"""
        topic = config.EMERGENCY_TOPIC
        if topic == "off":
            print("[web] 손 감지 일시정지 토픽 구독 안 함 (PICKUP_EMERGENCY_TOPIC=off)")
            return None
        try:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        except ImportError:
            qos = 1
        return self.node.create_subscription(self.String, topic, self._on_emergency, qos)

    def _on_emergency(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        self.svc.handle_emergency(data)

    def _pub(self, pub, data):
        pub.publish(self.String(data=json.dumps(data, ensure_ascii=False)))

    def _on_photo(self, msg):
        """/order_photo: header.frame_id 가 주문 번호"""
        try:
            oid = int(msg.header.frame_id)
        except ValueError:
            print(f"[web] 봉투 사진 버림: frame_id 가 주문 번호가 아님 ({msg.header.frame_id!r})")
            return
        self.svc.handle_photo(oid, bytes(msg.data))

    def _command(self, command, order_id, payload, failed):
        """bridge 서비스로 명령 (비동기). 연결 안 됨 · 거절이면 failed(이유) — 진행 · 결과는 기존 토픽으로 옴"""
        if not self.bridge.service_is_ready():
            failed(f"로봇 명령 서비스 연결 안 됨 ({ROBOT_SERVICE})")
            return
        req = self.RobotCommand.Request(command=command, order_id=int(order_id or 0),
                                        payload=json.dumps(payload, ensure_ascii=False))

        def done(future):
            res = future.result()
            if res is None or not res.accepted:
                failed(getattr(res, "message", "응답 없음"))
        self.bridge.call_async(req).add_done_callback(done)

    def send_order(self, oid, items, source="web", stock=None, plan=None):
        """source: web(주문마다 새 봉투) / voice(같은 봉투에 이어 담기). stock: 장부 진열 재고 (가상 로봇이 매대를 맞춤)
        plan: 웹이 정한 담는 순서 · 키워드 (pickup/planner.py) — 있으면 로봇은 그 순서대로 (없으면 로봇이 정함)"""
        if self.bridge is not None:
            self._command("order", oid, {"items": items, "source": source, "plan": plan},
                          lambda why: self.svc.handle_status({"order_id": oid, "state": "error", "message": f"로봇 명령 실패: {why}"}))
            return
        msg = {"order_id": oid, "items": items, "source": source, "stock": stock or {}}
        if plan is not None:
            msg["plan"] = plan
        self._pub(self.pub_order, msg)
        keywords = getattr(self, "keywords", None)
        if plan is not None and keywords is not None and keywords.enabled:   # /order 다음에 잡기 키워드 서비스 (비동기)
            keywords.send(oid, plan.get("keywords") or [])
    def send_choice(self, data):      self._pub(self.pub_choice, data)
    def request_scan(self):
        if self.bridge is not None:
            self._command("inventory", 0, {}, lambda why: print(f"[web] 재고 확인 요청 실패: {why}"))
        else:
            self._pub(self.pub_scan, {"reason": "manual"})
    def send_pickup(self, oid, code): self._pub(self.pub_pickup, {"order_id": oid, "pickup_code": code})
    def send_bag(self, data):
        if self.bridge is not None:
            self._command(data.get("cmd"), 0, data, lambda why: self.svc.handle_bag_status(
                {"req_id": data.get("req_id"), "ok": False, "cmd": data.get("cmd"), "error": why}))
        else:
            self._pub(self.pub_bag, data)


# 데모 로봇이 건너뛸 때 쓰는 이유 — 실제 로봇(vision_project worker · place · detection)이 보내는 문장에서 골라 돌아가며
MOCK_SKIP_REASONS = [
    "No room in the bag for {pid}",
    "Requested object was not segmented at this observation pose (5 frames)",
    "No feasible grasp pose: {{'evaluated': 0}}",
    "No feasible place path for {pid}: arm collision",
]


def parse_mock_skip(text):
    """PICKUP_MOCK_SKIP → (건너뛸 상품 id 집합, 확률). 'spam_can,cola' → ({...}, 0) · 'random:0.3' → (set(), 0.3)"""
    ids, rate = set(), 0.0
    for part in (text or "").split(","):
        part = part.strip()
        if part.startswith("random:"):
            try:
                rate = min(max(float(part[7:]), 0.0), 1.0)
            except ValueError:
                print(f"[mock] PICKUP_MOCK_SKIP 확률을 읽을 수 없음: {part}")
        elif part:
            ids.add(part)
    return ids, rate


MOCK_PAUSE_KINDS = {"1": "hand", "hand": "hand", "safety": "safety", "fault": "fault"}
MOCK_PAUSE_SEC = 4.0


class MockRobot:
    """로봇 없이 동작을 흉내 내는 시뮬레이터 (발표 리허설, 웹 개발용)
    PICKUP_MOCK_SKIP 으로 실제 로봇처럼 일부 상품을 건너뛰고 done 에 skipped = [[id, 이유]] 를 보냄"""
    mode = "mock"

    def __init__(self, svc):
        self.svc = svc
        self.choice_evt = threading.Event()
        self.choice = None
        self.skip_ids, self.skip_rate = parse_mock_skip(MOCK_SKIP)
        self._reason_i = 0
        unknown = sorted(p for p in self.skip_ids if not IS_ROBOT.get(p))
        if unknown:
            print(f"[mock] PICKUP_MOCK_SKIP: 로봇 상품 목록에 없는 id {unknown} (로봇 상품만 건너뛸 수 있어요)")
        if self.skip_ids or self.skip_rate:
            print(f"[mock] 건너뛸 상품: {sorted(self.skip_ids) or '-'}"
                  + (f", 상품마다 {self.skip_rate:.0%}" if self.skip_rate else ""))
        print("[web] 데모 모드 (로봇 없음)")

    def _skip_reason(self, pid):
        """이 상품을 건너뛸지 → 이유 문장 (안 건너뛰면 None)"""
        if pid not in self.skip_ids and not (self.skip_rate and random.random() < self.skip_rate):
            return None
        why = MOCK_SKIP_REASONS[self._reason_i % len(MOCK_SKIP_REASONS)].format(pid=pid)
        self._reason_i += 1
        return why

    def send_order(self, oid, items, source="web", stock=None, plan=None):
        threading.Thread(target=self._run, args=(oid, dict(items), plan), daemon=True).start()

    def send_choice(self, data):
        self.choice = data
        self.choice_evt.set()

    def request_scan(self):
        store = self.svc.store

        def scan():
            time.sleep(1.5)
            with store.lock:
                counts = {p["id"]: p["stock"] for p in store.products if p.get("robot")}  # 카메라는 실물 매대만
            if random.random() < 0.3:  # 가끔 불일치 상황을 만들어 시연
                pid = random.choice(list(counts))
                counts[pid] = max(0, counts[pid] - 1)
            self.svc.handle_vision(counts)
        threading.Thread(target=scan, daemon=True).start()

    def send_pickup(self, oid, code):
        print("[mock] /pickup " + json.dumps({"order_id": oid, "pickup_code": code}, ensure_ascii=False))

    def send_bag(self, data):
        """봉투 명령 흉내: 빼기는 요청한 개수만큼 꺼냈다고 답함"""
        def run():
            time.sleep(1.0)
            reply = {"req_id": data.get("req_id"), "cmd": data.get("cmd"), "ok": True, "pid": data.get("pid"), "in_bag": {}}
            if data.get("cmd") == "remove":
                reply.update(removed=int(data.get("count", 1)), note="")
            self.svc.handle_bag_status(reply)
        threading.Thread(target=run, daemon=True).start()

    def _st(self, **kw):
        self.svc.handle_status(kw)

    def _run(self, oid, items, plan=None):
        store = self.svc.store
        # robot: true 상품만 로봇이 담고, 가상 상품은 직원 준비 (staff_items)
        items, staff = split_items(items)
        total = sum(items.values())
        self._st(order_id=oid, state="checking", message="매대에서 재고를 확인하고 있어요", done=0, total=total)
        time.sleep(1.5)
        # 재고 확인 (데모: 마지막 점검에서 카메라로 센 값, 없으면 장부 재고를 '보이는 개수'로 사용)
        with store.lock:
            seen = {pid: store.vision.get(pid, store.get(pid)["stock"]) for pid in items}
            store.on_vision(seen)
        for pid, want in list(items.items()):
            have = seen[pid]
            if have < want:
                self.choice_evt.clear()
                self._st(order_id=oid, state="need_choice", done=0, total=total,
                         message="재고가 부족해요", shortage={"id": pid, "want": want, "have": have},
                         substitute=None)  # handle_status 에서 추천기로 채움
                self.choice_evt.wait(timeout=120)
                c = (self.choice or {}).get("choice", "cancel")
                if c == "cancel":
                    self._st(order_id=oid, state="cancelled", message="주문이 취소되었어요")
                    return
                items[pid] = have
                if c == "substitute" and self.choice.get("substitute"):
                    sub = self.choice["substitute"]
                    dst = items if IS_ROBOT.get(sub) else staff  # 대체 상품이 가상이면 직원 준비
                    dst[sub] = dst.get(sub, 0) + (want - have)
                items = {k: v for k, v in items.items() if v > 0}
                total = sum(items.values())
        picked, done, skipped = {}, 0, []
        hand_pause = MOCK_PAUSE_KINDS.get(config.MOCK_HAND_PAUSE)   # 첫 상품을 집는 도중 한 번 멈춤 흉내
        seq, left = [], dict(items)                      # 웹 계획 순서대로 (남는 것은 뒤에) — 로봇 서버와 같은 규칙
        for pid in (plan or {}).get("pack_ids") or []:
            if left.get(pid, 0) > 0:
                seq.append(pid)
                left[pid] -= 1
        seq += [pid for pid, n in left.items() for _ in range(n)]
        for pid in seq:
            for _ in range(1):
                self._st(order_id=oid, state="picking", current=pid, done=done, total=total,
                         message="상품을 집어서 바구니에 담고 있어요" + (f" — {describe_ko(plan)}" if plan else ""), picked=picked)
                time.sleep(2.0)
                if hand_pause:
                    kind, hand_pause = hand_pause, None
                    if not self._mock_pause(oid, kind):          # fault: 주문이 오류로 끝남 (실제로는 직원이 확인)
                        self._st(order_id=oid, state="error", message="로봇이 멈췄어요 (데모: 안전 정지)")
                        return
                why = self._skip_reason(pid)
                if why is not None:            # 실제 로봇 worker.skip 처럼: 담지 않고 다음 상품으로
                    skipped.append([pid, why])
                    print(f"[mock] 건너뜀 {pid}: {why}")
                    continue
                picked[pid] = picked.get(pid, 0) + 1
                done += 1
        if picked and mock_photo_enabled():   # 실제 로봇처럼 done 보다 먼저 사진 (웹은 기다렸다가 붙임)
            self._photo(oid, picked)
        # 메시지는 실제 bridge 와 같은 모양 (웹이 손님용 한국어로 바꿈)
        message = "담기 완료! 픽업대에서 가져가세요" if not skipped else "일부만 담았어요 — " + ", ".join(
            f"{pid}({why})" for pid, why in skipped)
        self._st(order_id=oid, state="done", done=done, total=total, picked=picked, staff_items=staff,
                 skipped=skipped,
                 slot=1 if oid % 2 else 2,      # 실제 로봇처럼 바구니를 둔 가져가는 구역 (데모: 홀수 1번 · 짝수 2번)
                 message=message)

    def _emergency(self, oid, **kw):
        msg = {"protocol": 1, "state": "running", "order_id": oid, "pause_id": None, "pause_cause": "",
               "would_pause": False, "block_motion": False, "reason": "Clear"}
        msg.update(kw)
        self.svc.handle_emergency(msg)

    def _mock_pause(self, oid, kind, seconds=MOCK_PAUSE_SEC, hz=5):
        """/emergency/status 흉내: seconds 동안 멈춤 (초당 hz 번, 실제는 20번) → 풀림 1초. fault 면 풀리지 않고 False"""
        cause = {"hand": "Hand within stop distance", "safety": "Perception unavailable: Hand depth is unreliable",
                 "fault": "Hand within stop distance"}[kind]
        pause_id = f"mock-{oid}-{int(time.time())}"
        print(f"[mock] 일시정지 흉내 ({kind}) 주문 {oid}: {seconds:.0f}초")
        for i in range(int(seconds * hz)):
            state = "fault" if kind == "fault" and i >= hz else "paused_safety"
            self._emergency(oid, state=state, pause_id=pause_id, pause_cause=cause, would_pause=kind == "hand",
                            block_motion=True, distance_mm=120.0 if kind != "safety" else None,
                            reason=("Robot did not stop after pause acknowledgement" if state == "fault" else cause))
            time.sleep(1 / hz)
        if kind == "fault":
            return False
        for _ in range(hz):                                  # 풀림: 손이 빠짐 → 재개
            self._emergency(oid, reason="Motion clearance restored", distance_mm=None)
            time.sleep(1 / hz)
        return True

    def _photo(self, oid, picked):
        try:
            from .catalog import NAMES
            from .photos import sample_bag_photo
            self.svc.handle_photo(oid, sample_bag_photo(picked, NAMES))
        except Exception as e:   # 샘플 사진 실패도 주문에는 영향 없음
            print(f"[mock] 샘플 봉투 사진 실패: {e}")


def connect_robot(svc, mock=False):
    """--mock 이면 MockRobot, 아니면 ROS2 연결 (rclpy 가 없거나 실패하면 MockRobot 으로)"""
    if not mock:
        try:
            return RobotLink(svc)
        except Exception as e:  # rclpy가 없거나 초기화 실패
            print(f"[web] ROS2 연결 실패 ({e}) -> 데모 모드로 전환")
    return MockRobot(svc)
