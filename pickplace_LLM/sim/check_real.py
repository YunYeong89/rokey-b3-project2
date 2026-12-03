"""실제 로봇 코드(pick_place · basket · front_grasp · robot_arm)의 '놓기' 를 가상 팔로 돌려 상자 벽과의 거리를 메시로 잰다.
  python3 sim/check_real.py [상품=개수,...] ...     (계획기 motion_plan 은 쓰지 않음 — 실제 팔이 도는 코드 그대로)
정면 집기 상품(콜라 · 사이다 · 컵라면)은 매대에서 집고, 위에서 집는 상품은 대기 자세에서 쥔 것으로 시작한다."""
import contextlib, io, json, os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PP_DIR = os.path.join(HERE, "..", "pickplace_sam2")
sys.path[:0] = [HERE, PP_DIR]
import numpy as np                                                  # noqa: E402
import config                                                       # noqa: E402

config.BASKET_CENTER = [505.71, -1.05, 9.12, 0.0, 180.0, 89.27]   # 실제 상자 안 바닥 중심 (펜던트 2026-12-02, 손 방향은 수직으로 맞춤 — pickplace_sam2/positions.json 과 같음)
config.BASKET_SIZE, config.BASKET_YAW = (200.0, 150.0), 90.0
config.PICK_PRIORITY = "weight"
config.SIM_BAG_WALL, config.SIM_WALL_THICK = 200.0, 10.0             # 검사용 진짜 상자 (안 바닥에서 200, 벽 10mm)
if os.environ.get("BOX"):                                              # BOX="x,y[,yaw]" 로 상자 자리를 바꿔서
    v = [float(x) for x in os.environ["BOX"].split(",")]
    config.BASKET_CENTER[:2] = v[:2]
    config.BASKET_YAW = v[2] if len(v) > 2 else 90.0
if os.environ.get("BAG_WALL") is not None:
    config.BAG_WALL_HEIGHT = float(os.environ["BAG_WALL"])
import collision as COL                                             # noqa: E402
import motion_plan as MP                                            # noqa: E402
import robot_server as RS                                           # noqa: E402
from robot import sim_arm as SA                                     # noqa: E402
from robot.robot_arm import MotionError, PlaceFailed                # noqa: E402

FILE = os.path.join(PP_DIR, "data", {"rows": "fixed_shelf_rows.json", "photo": "fixed_shelf_photo.json"}.get(os.environ.get("PHOTO_SHELF", "rows"),
                                                                    os.environ.get("PHOTO_SHELF", "")))    # sim/photo_sim.py 와 같은 매대
DEFAULT = ["cola=1", "cider=1", "cup_ramen=1", "cola=2", "cola=2,cider=1", "tuna_can=1", "spam_can=1", "snack_bag=1", "milk_pack=1", "soap_box=1", "mini_tissue=1",
           "choco_box=1", "pepero=1", "spam_can=1,soap_box=1,mini_tissue=1", "cola=1,soap_box=1,mini_tissue=1"]


class Real(RS.SimBackend):
    view_moves = False

    def __init__(self):
        self.log = []
        super().__init__(60.0, lambda *a: None, shelf_file=FILE)
        self.arm._sleep = lambda dt: None
        self.arm.on_state = lambda q, w: self.log.append((list(q), w, self.arm.held))
        if hasattr(self.pp, "use_box_guard"):
            self.pp.use_box_guard()

    def before_pick(self, slot):
        self.arm.home()

    def top(self, pid):
        """위에서 쥔 상품을 대기 자세에서 든 채로 → 실제 놓기 코드"""
        if self.pp.prepare_basket(pid) is None:
            return "자리 없음"
        it = self.pp.item(pid)
        self.arm.home()
        self.arm.gripper.open_to(min(it.width + 16, 110))
        T = self.arm.tcp_matrix()
        h = it.height
        I = np.eye(4)
        I[:3, :3] = T[:3, :3] @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])       # 긴 변이 손가락과 수직
        I[:3, 3] = T[:3, 3] + [0, 0, -(h / 2 - config.PICK_DEPTH)]
        self.arm.target_item = dict(pid=pid, length=it.length, width=it.width, height=h, grip_width=min(it.width, 110), T_world=I)
        self.arm.gripper.grip()
        self.pp.held_front, self.pp.held_height, self.pp.held_oriented = False, h, True
        self.pp.place_in_basket(pid)
        return "OK"


def check(order, ck):
    try:
        b = Real()
    except RuntimeError as e:
        print(f"⛔ {order}: 시작을 거부 — {e}", flush=True)
        return
    items = {k: int(v) for k, v in (p.split("=") for p in order.split(","))}
    res, n, buf = [], 0, io.StringIO()
    with contextlib.redirect_stdout(buf):
        for pid, k in items.items():
            for _ in range(k):
                try:
                    if pid in config.FRONT_GRASP:
                        d, s = b.pack({pid: 1}, lambda *a, **kw: None)
                        r = "OK" if d else (s[0][1] if s else "?")
                    else:
                        r = b.top(pid)
                        b.arm.home()
                except PlaceFailed as e:
                    res.append(f"{pid}:쥔 채 멈춤({str(e.cause)[:60]})")
                    break
                except MotionError as e:
                    r = f"동작 실패({str(e)[:60]})"
                n += r == "OK"
                res.append(f"{pid}:{r}")
    walls = [x for x in ck.static if x.name == "봉투벽"]
    worst, prev = {}, None
    for q, w, held in b.log:
        if prev is not None and np.abs(np.array(q) - prev[0]).max() < 1.0 and abs(w - prev[1]) < 4:
            continue
        prev = (np.array(q), w)
        for name, pts in ck.robot.points(q, MP.finger_of(w)).items():
            if name in COL.SKIP_STATIC:
                continue
            v = min(float(x.dist(pts).min()) for x in walls)
            worst[name] = min(worst.get(name, 1e9), v)
    m = min(worst.values())
    bad = sorted((round(v, 1), k) for k, v in worst.items() if v < 0)
    print(f"{'❌' if m < 0 else ('✅' if n == sum(items.values()) else '⏭')} {order}: {n}/{sum(items.values())} {res}  벽까지 팔·그리퍼 최소 {m:.0f}mm", bad[:3], flush=True)
    if os.environ.get("VERBOSE"):
        print(buf.getvalue())


if __name__ == "__main__":
    ck = COL.Checker(json.load(open(FILE, encoding="utf-8")))
    for o in sys.argv[1:] or DEFAULT:
        check(o, ck)
