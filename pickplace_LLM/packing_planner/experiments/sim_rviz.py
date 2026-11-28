"""배치 시뮬레이션을 RViz 마커로 보기 — 로봇 PC (ROS 2) 에서 실행. 팔은 움직이지 않음

  source ~/cobot2_ws/install/setup.bash
  ros2 launch m0609_rg2_bringup bringup.launch.py mode:=virtual     # (선택) 로봇 모델도 같이 보려면
  cd ~/corecode/pickplace_LLM
  python3 -m packing_planner.experiments.sim_rviz --seq "cola,cola,snack_bag,egg_pack"
  python3 -m packing_planner.experiments.sim_rviz --basket s_conflict_04 --strategy 무게순
  python3 -m packing_planner.experiments.sim_rviz --basket s_conflict_04 --strategy C --run <실험 결과 폴더>   # LLM 순서
  python3 -m packing_planner.experiments.sim_rviz --seq "..." --bag 320 260 --fragile-top-max 0           # 조건 바꾸기

RViz: Fixed Frame = base_link (--frame 으로 바꿀 수 있음) → Add → By topic → /packing_sim/markers (MarkerArray)
  상품이 넣는 순서대로 --interval 초마다 하나씩 나타나고, 다 넣으면 --hold 초 뒤 처음부터 다시 (--once 면 마지막 모습 유지)
  색: 청록 = 바닥 / 진한 청록 = 다른 상품 위 / 빨강 = 배치 문제 (simulate.py 채점 기준) / 봉투 옆 빨간 글자 = 못 넣은 상품
  봉투 선: 회색 = 바닥 · 최대 높이, 주황 = 평소 채우는 높이

배치 계산은 simulate.py 와 같음 (실제 로봇 코드 prepare_basket · place_in_basket · basket.py, 가상 봉투)
"""
import argparse
import math
import sys

from . import baskets as B
from . import simulate as S

TOPIC = "/packing_sim/markers"
COLORS = {"floor": (0.18, 0.62, 0.56, 0.85), "stacked": (0.05, 0.40, 0.36, 0.90), "bad": (0.85, 0.15, 0.12, 0.90),
          "bag": (0.55, 0.55, 0.55, 1.0), "fill": (0.95, 0.55, 0.10, 1.0), "text": (1.0, 1.0, 1.0, 1.0),
          "skip": (0.95, 0.25, 0.20, 1.0), "plate": (0.75, 0.75, 0.75, 0.25)}


# ------------------------------------------------------------------ 마커 계산 (ROS 없이 — 테스트 가능)
def _quat_yaw(deg):
    a = math.radians(deg) / 2
    return (0.0, 0.0, math.sin(a), math.cos(a))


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
            skipped.append(f"{s['k']} {s['pid']}")
            continue
        i = index[id(p)]
        du = max(p.du - 2 * cfg.SPOT_SAFETY, 5.0) / 1000     # 자리(안전 여유 포함) → 상품 크기
        dv = max(p.dv - 2 * cfg.SPOT_SAFETY, 5.0) / 1000
        h = max(p.top - p.base, 1.0) / 1000
        z = fz + p.base / 1000 + h / 2
        kind = "bad" if p.pid in bad else "stacked" if sc["supports"][i] else "floor"
        out.append({"ns": "items", "id": s["k"], "type": "cube", "pos": (p.x / 1000, p.y / 1000, z),
                    "quat": _quat_yaw(cfg.BASKET_YAW), "scale": (du, dv, h), "color": COLORS[kind]})
        if labels:
            mode = {"lying": " (lying)", "upright": " (side grip)", "drop": " (drop)"}.get(s["mode"], "")
            out.append({"ns": "labels", "id": s["k"], "type": "text", "pos": (p.x / 1000, p.y / 1000, fz + p.top / 1000 + 0.02),
                        "scale": (0, 0, 0.018), "color": COLORS["text"], "text": f"{s['k']} {p.pid}{mode}"})
    if skipped:
        cx, cy = (v / 1000 for v in cfg.BASKET_CENTER[:2])
        out.append({"ns": "skipped", "id": 0, "type": "text",
                    "pos": (cx, cy - cfg.BASKET_SIZE[1] / 2000 - 0.06, fz + 0.03), "scale": (0, 0, 0.02),
                    "color": COLORS["skip"], "text": "NOT PLACED: " + ", ".join(skipped)})
    return out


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
    types = {"cube": Marker.CUBE, "lines": Marker.LINE_LIST, "text": Marker.TEXT_VIEW_FACING}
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
    args = ap.parse_args(argv)

    R = S.robot()
    info, extra = S.world(R)
    with S._patched(R, extra, args.bag, args.fragile_top_max):
        seq, title = pick_sequence(args, R, info)
        sim = S.simulate(R, seq, info)
        sc = S.score(R, sim, info, never=S.never_fit(R, set(seq), info))
        print(f"[sim_rviz] {title}: {' → '.join(seq)}")
        print(f"           봉투 {R.config.BASKET_SIZE[0]:.0f}×{R.config.BASKET_SIZE[1]:.0f}mm, 중심 {R.config.BASKET_CENTER[:3]} (mm, {args.frame})")
        for s in sim["steps"]:
            p = s["placed"]
            print(f"   {s['k']}. {s['pid']:<16} " + ("못 넣음" if p is None else
                  f"{'바닥' if p.base <= R.config.OCCUPIED_HEIGHT else f'{p.base:.0f}mm 위'} ({p.x:.0f}, {p.y:.0f}) 윗면 {p.top:.0f}mm"
                  + (f" [{s['mode']}]" if s["mode"] not in (None, "top") else "")))
        if sc["problems"]:
            print("   배치 문제: " + "; ".join(f"{S.PROBLEMS[k]} {a}" + (f" 위 {c}" if c else "") for k, a, c in sc["problems"]))
        static = bag_markers(R)
        frames = [item_markers(R, sim, sc, upto=k, labels=not args.no_labels) for k in range(0, len(sim["steps"]) + 1)]

    try:
        import rclpy
        from rclpy.node import Node
        from visualization_msgs.msg import Marker, MarkerArray
    except ImportError:
        sys.exit("ROS 2 (rclpy, visualization_msgs) 가 필요합니다 — 로봇 PC 에서 source ~/cobot2_ws/install/setup.bash 후 실행")

    rclpy.init()
    node = Node("packing_sim_rviz")
    pub = node.create_publisher(MarkerArray, TOPIC, 10)
    state = {"k": 0, "wait": 0.0}

    from builtin_interfaces.msg import Time
    stamp = Time()                   # 0 = RViz 가 가장 최근 TF 를 씀 (로봇 모델 없이 마커만 띄워도 경고 없음)

    def publish():
        arr = MarkerArray()
        if state["k"] == 0:              # 처음부터 다시 시작할 때만 지움 (매번 지우면 깜빡임)
            clear = Marker()
            clear.header.frame_id, clear.action = args.frame, Marker.DELETEALL
            arr.markers.append(clear)
        arr.markers += to_msgs(static + frames[state["k"]], args.frame, stamp)
        pub.publish(arr)

    def tick():
        publish()
        last = len(frames) - 1
        if state["k"] < last:
            state["k"] += 1
        elif not args.once:
            state["wait"] += args.interval
            if state["wait"] >= args.hold:
                state["k"], state["wait"] = 0, 0.0

    node.create_timer(args.interval, tick)
    print(f"[sim_rviz] {TOPIC} 에 발행 중 (Fixed Frame: {args.frame}) — Ctrl+C 로 끝")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
