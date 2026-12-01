"""사진 배치에서 담기 동작 전체(집기 → 이동 → 놓기 → 대기)의 충돌을 촘촘한 점으로 다시 검사한다 (ROS · RViz 없이).
  python3 sim/check_motion.py                         # 상품 하나씩 + 여러 개 주문
  python3 sim/check_motion.py cola=2,tuna_can=1 ...    # 주문을 골라서
접촉 = 0mm 미만. 계획(motion_plan)과 따로, 실제로 움직인 관절값 전부를 본다."""
import contextlib, io, json, os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photo_sim                                                    # noqa: E402
import numpy as np                                                  # noqa: E402
import collision as COL                                             # noqa: E402
import motion_plan as MP                                            # noqa: E402
from planned_backend import PlannedBackend                          # noqa: E402

FILE = os.path.join(photo_sim.PP_DIR, "data", "fixed_shelf_photo.json")
DEFAULT = ["cola=1", "cider=1", "cup_ramen=1", "tuna_can=1", "spam_can=1", "pepero=1", "snack_bag=1",
           "cup_ramen=2", "tuna_can=2", "cola=2,cider=1", "spam_can=1,tuna_can=1,pepero=1", "cola=1,cup_ramen=1,tuna_can=1,spam_can=1", "cola=4,cider=1"]


class Rec(PlannedBackend):
    def __init__(self):
        self.log = []
        super().__init__(60.0, lambda *a: None, shelf_file=FILE)
        self.arm._sleep = lambda dt: None
        self.arm.on_state = self._on

    def _on(self, q, width):
        a = self.arm
        T = a.held.get("T_tcp_item") if a.held else None
        self.log.append((list(q), width, a.held if T is not None else None, None if T is None else a.tcp_matrix() @ T,
                         [s for p in self.shelf.slots for s in self._left(p)], [x["box"] for x in self.bag_items + self.side_items]))


def check(order, ck):
    b = Rec()
    b.log.clear()
    items = {k: int(v) for k, v in (p.split("=") for p in order.split(","))}
    buf, err = io.StringIO(), ""
    with contextlib.redirect_stdout(buf):
        try:
            done, skipped = b.pack(items, lambda *a, **k: None)
        except Exception as e:
            done, skipped, err = {}, [], f" 오류 {type(e).__name__}: {e}"
    worst, prev = {}, None
    for q, w, held, Tw, left, bag in b.log:
        k = (id(held), round(w / 4))
        if prev is not None and prev[0] == k and np.abs(np.array(q) - prev[1]).max() < 1.0:
            continue
        prev = (k, np.array(q))
        hp = None
        if held is not None:
            hp = MP.item_points(held, shave=4.0, step=9.0)
            hp = hp @ Tw[:3, :3].T + Tw[:3, 3]
        for (n, o), v in ck.clearance(q, MP.finger_of(w), hp, [MP.obstacle(s) for s in left] + bag).items():
            if v < worst.get((n, o), 1e9):
                worst[(n, o)] = v
    hit = sorted((v, k) for k, v in worst.items() if v < 0)   # 쥔 상품도 벽에 닿으면 안 됨
    n = sum(items.values())
    sh = min(v for (a, o), v in worst.items() if o.startswith(("선반", "기둥", "벽"))) if worst else 0
    ta = min(v for (a, o), v in worst.items() if o == "탁자" and a != "쥔상품") if worst else 0
    wl = min((v for (a, o), v in worst.items() if o == "봉투벽" and a != "쥔상품"), default=0)
    wi = min((v for (a, o), v in worst.items() if o == "봉투벽" and a == "쥔상품"), default=0)
    it = min((v for (a, o), v in worst.items() if o.startswith("상품")), default=0)
    aside = [p for p, why in skipped if "왼쪽에 둠" in why]
    lost = [v for v in skipped if v[0] not in aside]
    over, wall, top = layout(b.bag_items)
    print(f"{'❌' if hit or err or over > 1.0 or top > 200.5 else ('⏭' if lost else '✅')} {order}: {sum(done.values())}/{n} 담음{' + 왼쪽에 ' + ', '.join(aside) if aside else ''}{' ' + str(lost) if lost else ''}{err}"
          f"  | 최소 거리 선반 {sh:.0f} · 탁자 {ta:.0f} · 이웃 {it:.0f} · 봉투옆면 팔·그리퍼 {wl:.0f} (상품 {wi:.0f})mm  접촉 {len(hit)}"
          f"  | 상자 안: 겹침 {max(over, 0):.1f} · 벽 간격 {wall:.1f} · 최고 {top:.0f}mm", flush=True)
    for v, k in hit[:5]:
        print(f"     {v:6.1f}mm {k[0]} ↔ {k[1]}")
    return buf.getvalue()


def layout(bag):
    """다 담은 뒤 상자 안: 상품끼리 겹침 · 벽과 간격(콜라 줄 제외) · 가장 높은 곳"""
    def pts(x):
        d = np.array(x["d"], float) / 2
        if x["pid"] in MP.W.ROUND:
            a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 48, endpoint=False), np.linspace(-d[2], d[2], 25))
            P = np.stack([d[0] * np.cos(a), d[0] * np.sin(a), z], -1).reshape(-1, 3)
            P = np.concatenate([P] + [P[np.abs(np.abs(P[:, 2]) - d[2]) < 1e-6] * [k, k, 1] for k in (0.0, 0.3, 0.6, 0.85)])
        else:
            P = COL.box_points(-d, d, 4.0)
        return P @ np.array(x["R"]).T + x["c"]

    def inside(x, P):
        L, d = (P - x["c"]) @ np.array(x["R"]), np.array(x["d"], float) / 2
        if x["pid"] in MP.W.ROUND:
            return float(np.minimum(d[0] - np.hypot(L[:, 0], L[:, 1]), d[2] - np.abs(L[:, 2])).max())
        return float((d - np.abs(L)).min(1).max())
    import config
    Q = [pts(x) for x in bag]
    B = MP.Rotation.from_euler("z", np.radians(config.BASKET_YAW)).as_matrix()
    hi = np.array(config.BASKET_SIZE, float) / 2
    over = max((inside(y, Q[i]) for i in range(len(bag)) for j, y in enumerate(bag) if i != j), default=0.0)
    wall = min((float((hi - np.abs((P - [*config.BASKET_CENTER[:2], 0]) @ B)[:, :2]).min()) for x, P in zip(bag, Q) if not x.get("row")), default=0.0)
    top = max((float(P[:, 2].max()) for P in Q), default=0.0) - config.BASKET_CENTER[2]
    return over, wall, top


if __name__ == "__main__":
    ck = COL.Checker(json.load(open(FILE, encoding="utf-8")))
    for o in sys.argv[1:] or DEFAULT:
        out = check(o, ck)
        if os.environ.get("VERBOSE"):
            print(out)
