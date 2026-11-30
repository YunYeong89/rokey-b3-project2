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
                         [s for p in self.shelf.slots for s in self._left(p)], [x["box"] for x in self.bag_items]))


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
    worst, prev, best = {}, None, 1e9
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
    print(f"{'❌' if hit or err else ('⏭' if skipped else '✅')} {order}: {sum(done.values())}/{n} 담음{' ' + str(skipped) if skipped else ''}{err}"
          f"  | 최소 거리 선반 {sh:.0f} · 탁자 {ta:.0f} · 이웃 {it:.0f} · 봉투옆면 팔·그리퍼 {wl:.0f} (상품 {wi:.0f})mm  접촉 {len(hit)}", flush=True)
    for v, k in hit[:5]:
        print(f"     {v:6.1f}mm {k[0]} ↔ {k[1]}")
    return buf.getvalue()


if __name__ == "__main__":
    ck = COL.Checker(json.load(open(FILE, encoding="utf-8")))
    for o in sys.argv[1:] or DEFAULT:
        out = check(o, ck)
        if os.environ.get("VERBOSE"):
            print(out)
