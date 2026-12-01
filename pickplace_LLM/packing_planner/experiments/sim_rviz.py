"""배치 시뮬레이션을 RViz 마커로 보기 — 로봇 PC (ROS 2) 에서 실행. 팔은 움직이지 않음

  source ~/cobot2_ws/install/setup.bash
  ros2 launch m0609_rg2_bringup bringup.launch.py mode:=virtual     # (선택) 로봇 모델도 같이 보려면
  cd ~/corecode/pickplace_LLM
  python3 -m packing_planner.experiments.sim_rviz --seq "cola,cola,snack_bag,egg_pack"
  python3 -m packing_planner.experiments.sim_rviz --basket s_conflict_04 --strategy 무게순
  python3 -m packing_planner.experiments.sim_rviz --basket s_conflict_04 --strategy C --run <실험 결과 폴더>   # LLM 순서
  python3 -m packing_planner.experiments.sim_rviz --seq "..." --bag 320 260 --fragile-top-max 0           # 조건 바꾸기

맥북 (cobot2_ws 없이, rokey-b3-project1 의 cobot-native conda 환경 — rviz2 · rclpy):
  packing_planner/experiments/rviz/run_mac.sh --basket s_conflict_04 --strategy 무게순
  = ① 배치 계산 → JSON (--export, 이 파이썬)  ② rviz2 (설정 rviz/packing_sim.rviz)  ③ 발행 (--play, cobot-native 파이썬)

RViz: Fixed Frame = base_link (--frame 으로 바꿀 수 있음) → Add → By topic → /packing_sim/markers (MarkerArray)
  상품이 넣는 순서대로 --interval 초마다 하나씩 나타나고, 다 넣으면 --hold 초 뒤 처음부터 다시 (--once 면 마지막 모습 유지)
  색: 청록 = 바닥 / 진한 청록 = 다른 상품 위 / 빨강 = 배치 문제 (simulate.py 채점 기준) / 봉투 옆 빨간 글자 = 못 넣은 상품
  봉투 선: 회색 = 바닥 · 최대 높이, 주황 = 평소 채우는 높이

배치 계산은 simulate.py 와 같음 (실제 로봇 코드 prepare_basket · place_in_basket · basket.py, 가상 봉투)
"""
import argparse
import json
import math
import sys

from . import baskets as B
from . import simulate as S

TOPIC = "/packing_sim/markers"
COLORS = {"floor": (0.18, 0.62, 0.56, 0.85), "stacked": (0.05, 0.40, 0.36, 0.90), "bad": (0.85, 0.15, 0.12, 0.90),
          "bag": (0.55, 0.55, 0.55, 1.0), "fill": (0.95, 0.55, 0.10, 1.0), "text": (1.0, 1.0, 1.0, 1.0),
          "skip": (0.95, 0.25, 0.20, 1.0), "plate": (0.75, 0.75, 0.75, 0.25)}


# 둥근 상품 → 원통으로 그림 (나머지는 상자). 컵라면 · 바나나우유는 원통으로 근사
ROUND = {"tuna_can", "cola", "cider", "cup_ramen", "beer_can", "water_500ml", "water_2l", "soju_bottle",
         "glass_bottle", "banana_milk", "cup_coffee"}


# ------------------------------------------------------------------ 마커 계산 (ROS 없이 — 테스트 가능)
def _quat_yaw(deg):
    a = math.radians(deg) / 2
    return (0.0, 0.0, math.sin(a), math.cos(a))


def _quat_lying(deg):
    """원통 축(마커의 z)을 수평 방향 deg 로 눕힘 = z 축으로 deg 돌린 뒤 y 축으로 90°"""
    a = math.radians(deg) / 2
    k = math.sqrt(0.5)
    return (-math.sin(a) * k, math.cos(a) * k, math.sin(a) * k, math.cos(a) * k)


def bag_markers(R):
    """봉투: 바닥 판 + 바닥 · 평소 높이 · 최대 높이 테두리 + 세로 모서리 (단위 m)"""
    cfg = R.config
    cx, cy, fz = (v / 1000 for v in cfg.BASKET_CENTER[:3])
    L, W = (v / 1000 for v in cfg.BASKET_SIZE)
    yaw = math.radians(cfg.BASKET_YAW)
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(cx + u * c - v * s, cy + u * s + v * c) for u, v in ((-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2))]

    def ring(z):
        return [p for k in range(4) for p in ((*corners[k], z), (*corners[(k + 1) % 4], z))]

    top, fill = fz + cfg.CONTAINER_MAX / 1000, fz + cfg.CONTAINER_DEPTH / 1000
    out = [
        {"ns": "bag", "id": 0, "type": "cube", "pos": (cx, cy, fz - 0.001), "quat": _quat_yaw(cfg.BASKET_YAW),
         "scale": (L, W, 0.002), "color": COLORS["plate"]},
        {"ns": "bag", "id": 1, "type": "lines", "points": ring(fz) + ring(top) + [p for xy in corners for p in ((*xy, fz), (*xy, top))],
         "scale": (0.002, 0, 0), "color": COLORS["bag"]},
        {"ns": "bag", "id": 2, "type": "lines", "points": ring(fill), "scale": (0.002, 0, 0), "color": COLORS["fill"]},
    ]
    return out


def item_markers(R, sim, sc, upto=None, labels=True):
    """넣은 상품 상자 + 이름표 (넣는 순서 upto 번째까지) + 못 넣은 상품 글자 (단위 m)"""
    cfg = R.config
    fz = cfg.BASKET_CENTER[2] / 1000
    bad = {x for pr in sc["problems"] for x in pr[1:] if x}
    out, skipped = [], []
    index = {id(p): i for i, p in enumerate(sim["placed"])}
    for s in sim["steps"]:
        if upto is not None and s["k"] > upto:
            break
        p = s["placed"]
        if p is None:
            skipped.append(f"{s['k']}.{s['pid']}")
            continue
        i = index[id(p)]
        du = max(p.du - 2 * cfg.SPOT_SAFETY, 5.0) / 1000     # 자리(안전 여유 포함) → 상품 크기
        dv = max(p.dv - 2 * cfg.SPOT_SAFETY, 5.0) / 1000
        h = max(p.top - p.base, 1.0) / 1000
        z = fz + p.base / 1000 + h / 2
        kind = "bad" if p.pid in bad else "stacked" if sc["supports"][i] else "floor"
        it = R.pp.item_spec(p.pid) if p.pid in ROUND else None     # 원통은 상품 표의 실제 크기 (자리는 여유가 붙어 더 큼)
        if it is not None and s["mode"] == "lying":               # 눕힌 캔: 축 = 자리의 긴 변 방향
            axis = cfg.BASKET_YAW + (0.0 if du >= dv else 90.0)
            d = it.width / 1000
            shape = {"type": "cylinder", "quat": _quat_lying(axis), "scale": (d, d, max(it.length, it.height) / 1000)}
        elif it is not None:                                       # 세운 원통
            d = it.width / 1000
            shape = {"type": "cylinder", "quat": (0.0, 0.0, 0.0, 1.0), "scale": (d, d, h)}
        else:
            shape = {"type": "cube", "quat": _quat_yaw(cfg.BASKET_YAW), "scale": (du, dv, h)}
        out.append({"ns": "items", "id": s["k"], "pos": (p.x / 1000, p.y / 1000, z), "color": COLORS[kind], **shape})
        if labels:
            # 띄어쓰기 없이: RViz2 글자 마커는 (맥 등에서) 띄어쓰기를 아주 넓게 그려 '1' 과 'bread' 가 멀리 떨어져 보임
            mode = {"lying": "[lying]", "upright": "[side_grip]", "drop": "[drop]"}.get(s["mode"], "")
            out.append({"ns": "labels", "id": s["k"], "type": "text", "pos": (p.x / 1000, p.y / 1000, fz + p.top / 1000 + 0.02),
                        "scale": (0, 0, 0.018), "color": COLORS["text"], "text": f"{s['k']}.{p.pid}{mode}"})
    if skipped:
        cx, cy = (v / 1000 for v in cfg.BASKET_CENTER[:2])
        out.append({"ns": "skipped", "id": 0, "type": "text",
                    "pos": (cx, cy - cfg.BASKET_SIZE[1] / 2000 - 0.06, fz + 0.03), "scale": (0, 0, 0.02),
                    "color": COLORS["skip"], "text": "NOT_PLACED:" + ",".join(skipped)})
    return out


def rviz_config(data, fixed_frame="world", robot=False):
    """RViz 설정 (Grid · TF · MarkerArray [+ RobotModel], 봉투를 비스듬히 내려다보는 시점) — YAML 텍스트"""
    bag = next(m for m in data["static"] if m["ns"] == "bag" and m["type"] == "cube")
    x, y, z = bag["pos"]
    if robot:                          # 로봇과 봉투가 함께 보이게: 둘 사이를 보고 조금 멀리서
        x, y, z, dist, model = x / 2, y / 2, 0.25, 1.7, """
    - Class: rviz_default_plugins/RobotModel
      Name: RobotModel
      Enabled: true
      Value: true
      Alpha: 1
      Description Source: Topic
      Description Topic:
        Value: /robot_description
        Depth: 5
        History Policy: Keep Last
        Reliability Policy: Reliable
        Durability Policy: Transient Local
      Visual Enabled: true
      Collision Enabled: false"""
    else:
        dist, model = 0.75, ""
        z += 0.06
    return f"""Panels:
  - Class: rviz_common/Displays
    Name: Displays
  - Class: rviz_common/Views
    Name: Views
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz_default_plugins/Grid
      Name: Grid
      Enabled: true
      Value: true
      Cell Size: 0.1
      Plane Cell Count: 20
      Color: 160; 160; 164
      Alpha: 0.4
      Reference Frame: <Fixed Frame>
    - Class: rviz_default_plugins/TF
      Name: TF
      Enabled: {"false" if robot else "true"}
      Value: {"false" if robot else "true"}
      Marker Scale: 0.3
      Show Names: true{model}
    - Class: rviz_default_plugins/MarkerArray
      Name: Packing sim
      Enabled: true
      Value: true
      Topic:
        Value: {TOPIC}
        Depth: 5
        History Policy: Keep Last
        Reliability Policy: Reliable
        Durability Policy: Volatile
  Enabled: true
  Global Options:
    Background Color: 48; 48; 48
    Fixed Frame: {fixed_frame}
    Frame Rate: 30
  Name: root
  Tools:
    - Class: rviz_default_plugins/Interact
    - Class: rviz_default_plugins/MoveCamera
  Value: true
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Distance: {dist}
      Focal Point:
        X: {x:.4f}
        Y: {y:.4f}
        Z: {z:.4f}
      Name: Current View
      Near Clip Distance: 0.01
      Pitch: 0.75
      Target Frame: <Fixed Frame>
      Value: Orbit (rviz)
      Yaw: 4.3
    Saved: ~
Window Geometry:
  Height: 900
  Width: 1400
"""


# ------------------------------------------------------------------ 순서 고르기
def pick_sequence(args, R, info):
    """→ (순서, 설명)"""
    if args.seq:
        seq = [p.strip() for p in args.seq.replace("，", ",").split(",") if p.strip()]
        unknown = [p for p in seq if p not in info]
        if unknown:
            sys.exit(f"모르는 상품 id: {', '.join(unknown)}\n  상품: {', '.join(sorted(info))}")
        return seq, "직접 준 순서"
    if not args.basket:
        sys.exit("--seq 또는 --basket 을 주세요")
    if args.run:
        meta, baskets, seqs = S.llm_sequences(args.run)
    else:
        seqs = {}
        baskets = [b for f in (B.BASKETS_FILE, B.HERE + "/test_baskets_more.jsonl") for b in B.load(f)[1]]
    b = next((x for x in baskets if x["id"] == args.basket), None)
    if b is None:
        sys.exit(f"시험지에 없는 바구니: {args.basket}")
    options = S.strategies_for(R, b, info, seqs)
    if args.strategy not in options:
        need = " (LLM 순서는 --run <실험 결과 폴더> 필요)" if args.strategy in S.COND_OF or args.strategy.startswith("C+") else ""
        sys.exit(f"순서 방식 {args.strategy} 없음{need}. 고를 수 있는 것: {', '.join(options)}")
    return options[args.strategy], f"{args.basket} · {args.strategy}"


# ------------------------------------------------------------------ ROS
def to_msgs(markers, frame, stamp):
    from geometry_msgs.msg import Point
    from std_msgs.msg import ColorRGBA
    from visualization_msgs.msg import Marker
    types = {"cube": Marker.CUBE, "cylinder": Marker.CYLINDER, "lines": Marker.LINE_LIST, "text": Marker.TEXT_VIEW_FACING}
    out = []
    for m in markers:
        msg = Marker()
        msg.header.frame_id, msg.header.stamp = frame, stamp
        msg.ns, msg.id, msg.type, msg.action = m["ns"], int(m["id"]), types[m["type"]], Marker.ADD
        if "pos" in m:
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = m["pos"]
        q = m.get("quat", (0.0, 0.0, 0.0, 1.0))
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        msg.scale.x, msg.scale.y, msg.scale.z = (float(v) for v in m["scale"])
        msg.color = ColorRGBA(r=m["color"][0], g=m["color"][1], b=m["color"][2], a=m["color"][3])
        for x, y, z in m.get("points", []):
            msg.points.append(Point(x=float(x), y=float(y), z=float(z)))
        if "text" in m:
            msg.text = m["text"]
        out.append(msg)
    return out


def compute(args):
    """배치 계산 → 발행할 내용 (JSON 으로 저장할 수 있는 dict). 로봇 코드(pickplace_sam2)가 필요"""
    R = S.robot()
    info, extra = S.world(R)
    with S._patched(R, extra, args.bag, args.fragile_top_max):
        seq, title = pick_sequence(args, R, info)
        sim = S.simulate(R, seq, info)
        sc = S.score(R, sim, info, never=S.never_fit(R, set(seq), info))
        lines = [f"[sim_rviz] {title}: {' → '.join(seq)}",
                 f"           봉투 {R.config.BASKET_SIZE[0]:.0f}×{R.config.BASKET_SIZE[1]:.0f}mm, 중심 {R.config.BASKET_CENTER[:3]} (mm, {args.frame}), "
                 f"깨지는 상품 위 {R.config.FRAGILE_TOP_MAX_G:.0f}g 이하"]
        for s in sim["steps"]:
            p = s["placed"]
            lines.append(f"   {s['k']}. {s['pid']:<16} " + ("못 넣음" if p is None else
                         f"{'바닥' if p.base <= R.config.OCCUPIED_HEIGHT else f'{p.base:.0f}mm 위'} ({p.x:.0f}, {p.y:.0f}) 윗면 {p.top:.0f}mm"
                         + (f" [{s['mode']}]" if s["mode"] not in (None, "top") else "")))
        if sc["problems"]:
            lines.append("   배치 문제: " + "; ".join(f"{S.PROBLEMS[k]} {a}" + (f" 위 {c}" if c else "") for k, a, c in sc["problems"]))
        return {"title": title, "sequence": seq, "summary": lines, "frame": args.frame,
                "arm_poses": {"ready": list(R.config.JREADY), "basket": list(R.config.BASKET_VIEW_POSE)},
                "static": bag_markers(R),
                "frames": [item_markers(R, sim, sc, upto=k, labels=not args.no_labels) for k in range(0, len(sim["steps"]) + 1)]}


def joint_values(joints, arm_deg, finger=0.0):
    """URDF 의 움직이는 관절 → {이름: rad}. 팔 joint_1~6 = arm_deg, 그리퍼 = finger, mimic 관절은 따라감"""
    vals = {f"joint_{i + 1}": math.radians(v) for i, v in enumerate(arm_deg)}
    for j in joints:
        if j["mimic"] is None and j["name"] not in vals:
            vals[j["name"]] = finger
    for j in joints:
        if j["mimic"] is not None:
            m = j["mimic"]
            vals[j["name"]] = m["multiplier"] * vals.get(m["joint"], 0.0) + m["offset"]
    return {j["name"]: vals.get(j["name"], 0.0) for j in joints}


def play(data, interval, hold, once, world_tf=False, robot_joints=None, arm_pose="ready"):
    """발행만 (rclpy · visualization_msgs 만 필요 — 로봇 코드 없이 cobot-native 환경에서도 돎)"""
    try:
        import rclpy
        from rclpy.node import Node
        from visualization_msgs.msg import Marker, MarkerArray
    except ImportError:
        sys.exit("ROS 2 (rclpy, visualization_msgs) 가 필요합니다 — 로봇 PC: source ~/cobot2_ws/install/setup.bash / "
                 "맥북: conda activate cobot-native (rviz/run_mac.sh)")
    from builtin_interfaces.msg import Time
    frame, static, frames = data["frame"], data["static"], data["frames"]
    stamp = Time()                   # 0 = RViz 가 가장 최근 TF 를 씀 (로봇 모델 없이 마커만 띄워도 경고 없음)
    rclpy.init()
    node = Node("packing_sim_rviz")
    pub = node.create_publisher(MarkerArray, TOPIC, 10)
    if world_tf:                     # 로봇 모델(bringup) 없이 띄울 때: world → base_link 를 그대로(같은 자리) 발행
        from geometry_msgs.msg import TransformStamped
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from tf2_msgs.msg import TFMessage
        tf_pub = node.create_publisher(TFMessage, "/tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "world", frame
        t.transform.rotation.w = 1.0
        tf_pub.publish(TFMessage(transforms=[t]))
    state = {"k": 0, "wait": 0.0}
    js_pub = None
    if robot_joints:                 # 로봇 모델(robot_state_publisher)에 줄 관절 값 — 팔은 고정 자세
        from sensor_msgs.msg import JointState
        with open(robot_joints, encoding="utf-8") as f:
            joints = json.load(f)["joints"]
        values = joint_values(joints, data["arm_poses"][arm_pose])
        js_pub = node.create_publisher(JointState, "/joint_states", 10)

        def publish_joints():
            msg = JointState()
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.name, msg.position = list(values), [float(v) for v in values.values()]
            js_pub.publish(msg)
        node.create_timer(0.1, publish_joints)
        publish_joints()

    def publish():
        arr = MarkerArray()
        if state["k"] == 0:              # 처음부터 다시 시작할 때만 지움 (매번 지우면 깜빡임)
            clear = Marker()
            clear.header.frame_id, clear.action = frame, Marker.DELETEALL
            arr.markers.append(clear)
        arr.markers += to_msgs(static + frames[state["k"]], frame, stamp)
        pub.publish(arr)

    def tick():
        publish()
        last = len(frames) - 1
        if state["k"] < last:
            state["k"] += 1
        elif not once:
            state["wait"] += interval
            if state["wait"] >= hold:
                state["k"], state["wait"] = 0, 0.0

    node.create_timer(interval, tick)
    print(f"[sim_rviz] {TOPIC} 에 발행 중 (Fixed Frame: {frame}{' 또는 world' if world_tf else ''}) — Ctrl+C 로 끝", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m packing_planner.experiments.sim_rviz")
    ap.add_argument("--seq", help='담는 순서 상품 id, 예: "cola,cola,snack_bag,egg_pack"')
    ap.add_argument("--basket", help="시험지 바구니 id (test_baskets · test_baskets_more)")
    ap.add_argument("--strategy", default="무게순", help=f"순서 방식: {' / '.join(S.STRATEGIES)} (A · B · C · C+ 는 --run 필요)")
    ap.add_argument("--run", help="LLM 실험 결과 폴더 (A · B · C 순서를 쓸 때)")
    ap.add_argument("--bag", type=float, nargs=2, metavar=("가로", "세로"), help="봉투 바닥 크기 mm (기본: config.BASKET_SIZE)")
    ap.add_argument("--fragile-top-max", type=float, default=None, help="깨지는 상품 위에 올려도 되는 무게 g (기본: config)")
    ap.add_argument("--frame", default="base_link", help="마커 좌표계 (로봇 base 프레임 이름)")
    ap.add_argument("--interval", type=float, default=1.5, help="상품 하나씩 나타나는 간격(초)")
    ap.add_argument("--hold", type=float, default=4.0, help="다 넣은 뒤 멈춰 있는 시간(초), 그다음 처음부터 다시")
    ap.add_argument("--once", action="store_true", help="다시 반복하지 않고 마지막 모습 유지")
    ap.add_argument("--no-labels", action="store_true", help="이름표 끄기")
    ap.add_argument("--export", metavar="JSON", help="계산만 해서 파일로 저장 (ROS 없이) — 다른 파이썬에서 --play 로 발행")
    ap.add_argument("--play", metavar="JSON", help="--export 한 파일을 발행만 (로봇 코드 없이, rclpy 만)")
    ap.add_argument("--world-tf", action="store_true", help="world → base_link 고정 변환도 발행 (로봇 모델 없이 띄울 때)")
    ap.add_argument("--rviz-config", metavar="RVIZ", help="--export 와 함께: 봉투를 보는 RViz 설정 파일도 만듦")
    ap.add_argument("--robot", action="store_true", help="--rviz-config 에 로봇 모델 표시 추가 (/robot_description)")
    ap.add_argument("--robot-joints", metavar="JSON", help="--play 와 함께: 이 관절들의 /joint_states 발행 (make_robot_urdf.py 결과)")
    ap.add_argument("--arm-pose", choices=["ready", "basket"], default="ready", help="로봇 팔 자세: 대기 자세(JREADY) / 봉투 촬영 자세")
    args = ap.parse_args(argv)

    if args.play:
        with open(args.play, encoding="utf-8") as f:
            data = json.load(f)
        print("\n".join(data["summary"]), flush=True)
        return play(data, args.interval, args.hold, args.once, args.world_tf, args.robot_joints, args.arm_pose)
    data = compute(args)
    print("\n".join(data["summary"]), flush=True)
    if args.export:
        with open(args.export, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"[sim_rviz] → {args.export}")
        if args.rviz_config:
            with open(args.rviz_config, "w", encoding="utf-8") as f:
                f.write(rviz_config(data, robot=args.robot))
            print(f"[sim_rviz] → {args.rviz_config}")
        return data
    return play(data, args.interval, args.hold, args.once, args.world_tf, args.robot_joints, args.arm_pose)


if __name__ == "__main__":
    main()
