"""로봇 없이 시험하는 가상 세계 — 가상 매대 + 가상 봉투 + RViz 표시 (robot_server.py --sim)

  가상 매대 : 로봇 앞(x ≈ 0.5~0.7m)에 위 칸(SHELF_Z["upper"]) · 아래 칸(탁자). products.json 의 shelf · stock 대로 상품을 진열.
             캔 · 컵라면(FRONT_GRASP)은 정면에서 수평으로, 나머지는 위에서 집는 자세를 만든다 (실제 집기 동작은 DoosanArm.pick 그대로)
  가상 봉투 : 넣은 상품 기록(PickPlace.placed)으로 높이 점을 만들어 진짜 BasketMap 에 넣음 (카메라 대신)
  표시      : 매대 · 봉투 · 쥔 상품 · 넣은 상품 MarkerArray, 팔 · 그리퍼 JointState

매대 위치 · 높이는 가정값 (실제 매대를 재서 SHELF_* 를 바꾸기). 카메라 인식 · 집기 실패 · 상품 밀림은 흉내 내지 않음.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

import config
from logic import front_grasp
from logic.basket import BasketMap

SHELF_FRONT_X = {"upper": 420.0, "lower": 180.0}       # 칸 앞 끝 (base x, mm) — 아래 칸(탁자)은 위 칸 판 밑에 들지 않게 로봇 쪽에
SHELF_DEPTH = {"upper": 240.0, "lower": 230.0}         #   (더 멀면 팔을 거의 다 펴야 해서 실제 로봇도 특이점 근처)
SHELF_Z = {"upper": 200.0, "lower": 0.0}               # 칸 바닥 높이 (base z, mm) — 아래 칸은 탁자
COLUMN_GAP = 20.0                                      # 상품 줄 사이 (mm)
FRONT_GRASP_BACK = 140.0                               # 정면에서 수평으로 집는 상품(캔 · 컵라면)은 이만큼 안쪽에 — 다가가는 자세가
                                                       #   로봇 몸통에 너무 붙지 않게 (가운데엔 위에서 집는 상품, 양 끝엔 정면 상품)
ROW_GAP = 15.0                                         # 같은 상품 앞뒤 사이 (mm)
ROUND = {"tuna_can", "cola", "pepsi", "cider", "pineapple", "cup_ramen", "beer_can", "water_500ml", "water_2l", "soju_bottle",
         "glass_bottle", "banana_milk", "cup_coffee"}
# 그리퍼 손가락 관절 (m0609_rg2 URDF): rg2_finger_joint 를 따라 움직이는 관절과 배율
FINGER_MIMIC = {"rg2_left_inner_knuckle_joint": -1.0, "rg2_left_inner_finger_joint": 1.0,
                "rg2_right_outer_knuckle_joint": -1.0, "rg2_right_inner_knuckle_joint": -1.0,
                "rg2_right_inner_finger_joint": 1.0}


def virtual_map(placed):
    """넣은 상품 기록 → 그 높이대로 점을 만든 진짜 BasketMap (카메라 대신)"""
    empty = BasketMap(np.zeros((0, 3)))
    H = np.zeros((empty.nu, empty.nv))
    for p in placed:
        H = np.where(empty._footprint_mask(p.x, p.y, p.du, p.dv), np.maximum(H, p.top), H)
    ii, jj = np.meshgrid(np.arange(empty.nu), np.arange(empty.nv), indexing="ij")
    x, y = empty._cell_center_xy(ii.ravel(), jj.ravel())
    return BasketMap(np.stack([x, y, empty.floor + H.ravel()], axis=1), placed=placed)


class VirtualShelf:
    """products 의 shelf · stock 대로 진열. 상품마다 한 줄(y), 같은 상품은 앞에서 뒤로(x). 긴 변은 앞뒤(x) 방향.
    편의점 음료 냉장고처럼 '앞으로 밀려 나오는' 매대: 깊이에 다 안 들어가는 재고는 뒤에 숨어 있다가 앞의 것을 꺼내면 앞으로 나옴
    (그래서 개수는 웹 재고와 같고, 화면에는 깊이에 들어가는 만큼만 보임)"""

    def __init__(self, products, item_spec, stock=None):
        self.item_spec = item_spec
        self.cols = {}                                   # pid → 줄 정보 (칸 · y · 첫 상품 x · 크기 · 보이는 개수)
        self.count = {}                                  # pid → 매대 개수 (숨은 재고 포함)
        shown = [p for p in products if (p.get("shelf") or "upper") in SHELF_Z and p.get("registered", True)]   # 시험 상품은 빼고
        front = [p for p in shown if front_grasp.is_front(p["id"])]       # 정면 상품은 줄의 양 끝으로
        rest = [p for p in shown if not front_grasp.is_front(p["id"])]
        shown = front[:len(front) // 2] + rest + front[len(front) // 2:]
        y = {}
        for name in SHELF_Z:                             # 칸마다 상품 줄을 로봇 정면(y = 0) 기준 가운데 정렬 (양 끝은 팔이 닿기 어려움)
            row = [item_spec(p["id"], p).width for p in shown if (p.get("shelf") or "upper") == name]
            y[name] = -(sum(row) + COLUMN_GAP * max(len(row) - 1, 0)) / 2 if row else 0.0
        for p in shown:
            shelf = p.get("shelf") or "upper"
            it = item_spec(p["id"], p)
            cy = y[shelf] + it.width / 2
            y[shelf] += it.width + COLUMN_GAP
            x0 = SHELF_FRONT_X[shelf] + 20.0 + (FRONT_GRASP_BACK if front_grasp.is_front(p["id"]) else 0.0)
            room = SHELF_DEPTH[shelf] - 20.0
            visible = max(1, int((room + ROW_GAP) // (it.length + ROW_GAP)))
            self.cols[p["id"]] = {"shelf": shelf, "y": cy, "x0": x0, "length": it.length, "width": it.width,
                                  "height": it.height, "visible": visible}
            self.count[p["id"]] = int((stock or {}).get(p["id"], p.get("stock", 0)))

    def slot(self, pid, k=0):
        """앞에서 k 번째 상품 자리"""
        c = self.cols[pid]
        return {"pid": pid, "shelf": c["shelf"], "x": c["x0"] + k * (c["length"] + ROW_GAP) + c["length"] / 2, "y": c["y"],
                "z": SHELF_Z[c["shelf"]], "length": c["length"], "width": c["width"], "height": c["height"]}

    def visible_slots(self):
        """화면에 보이는 상품 (깊이에 들어가는 만큼)"""
        return [self.slot(pid, k) for pid, n in self.count.items() for k in range(min(n, self.cols[pid]["visible"]))]

    def counts(self, pids=None):
        return {pid: n for pid, n in self.count.items() if pids is None or pid in pids}

    def take(self, pid):
        """맨 앞 상품 하나를 꺼냄 → 슬롯 또는 None (뒤의 것이 앞으로 밀려 나옴)"""
        if self.count.get(pid, 0) <= 0:
            return None
        self.count[pid] -= 1
        return self.slot(pid, 0)

    def put_back(self, slot):
        self.count[slot["pid"]] = self.count.get(slot["pid"], 0) + 1

    def sync(self, stock):
        """웹 재고(장부)에 맞춤 → 바뀐 것 {pid: (전, 후)} (가상에서만 — 직원이 웹에서 진열을 채운 것을 반영)"""
        changed = {}
        for pid, n in stock.items():
            if pid in self.count and int(n) != self.count[pid]:
                changed[pid] = (self.count[pid], max(int(n), 0))
                self.count[pid] = max(int(n), 0)
        return changed

    def grasp(self, slot, fragile=False):
        """슬롯 상품을 집는 pick 인자 — 캔 · 컵라면은 정면에서 수평, 나머지는 위에서"""
        if front_grasp.is_front(slot["pid"]):
            gh = slot.get("grasp_h")                                  # 고정 매대 grasp_z: 쥐는 높이 (상품 바닥에서)
            xyz = [slot["x"], slot["y"], slot["z"] + (slot["height"] / 2 if gh is None else gh)]
            a = slot.get("approach") or (1.0, 0.0, 0.0)              # 고정 매대는 상품마다 다가가는 방향을 줄 수 있음
            return {"pose": front_grasp.level_pose(xyz, a), "approach_dir": a,
                    "approach_dist": config.SHELF_CLEARANCE + slot["length"] / 2, "lift": config.PICK_LIFT,
                    "open_width": slot.get("open_width") or min(slot["width"] + 2 * config.TARGET_OPEN_MARGIN,
                                                                config.GRIPPER_OPEN),
                    "front": True, "grip_width": slot["width"], "grasp_h": gh}
        top = slot["z"] + slot["height"]
        z = max(top - config.PICK_DEPTH, slot["z"] + config.MIN_PICK_Z)
        return {"pose": [slot["x"], slot["y"], z, 0.0, 180.0, 0.0], "approach_dir": (0.0, 0.0, -1.0),
                "approach_dist": config.APPROACH_DIST, "lift": 0.0, "open_width": None, "front": False,
                "grip_width": min(slot["width"], config.GRIPPER_OPEN)}


# ------------------------------------------------------------------ 표시
def _quat(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return (float(x), float(y), float(z), float(w))


def _shape(pid, length, width, height):
    """상품 모양: 둥근 상품은 원통(지름 = 짧은 변), 나머지는 상자 (m)"""
    if pid in ROUND:
        return "cylinder", (width / 1000, width / 1000, height / 1000)
    return "cube", (length / 1000, width / 1000, height / 1000)


COLORS = {"shelf_item": (0.55, 0.62, 0.75, 0.9), "held": (0.95, 0.75, 0.15, 0.95), "floor": (0.18, 0.62, 0.56, 0.85),
          "stacked": (0.05, 0.40, 0.36, 0.9), "plank": (0.45, 0.33, 0.22, 0.6), "bag": (0.55, 0.55, 0.55, 1.0),
          "fill": (0.95, 0.55, 0.10, 1.0), "text": (1.0, 1.0, 1.0, 1.0)}


def world_markers(shelf, placed, lying_ids, held=None, tcp=None, status=""):
    """매대 판 · 매대 상품 · 봉투 테두리 · 넣은 상품 · 쥔 상품 · 상태 글자 → 마커 dict 목록 (단위 m, base_link)"""
    out = []
    for p in getattr(shelf, "planks", []):                            # 고정 매대: 파일에 적힌 판 (네 모서리 x, y 와 윗면 z, mm)
        c = [(x / 1000, y / 1000, p["z"] / 1000) for x, y in p["corners"]]
        out.append({"ns": "plank", "id": len(out), "type": "lines", "scale": (0.006, 0, 0), "color": COLORS["plank"][:3] + (1.0,),
                    "points": [q for i in range(4) for q in (c[i], c[(i + 1) % 4])]})
    for name, z in (SHELF_Z.items() if hasattr(shelf, "cols") else ()):   # 가상 매대 판 (상품이 다 팔려도 판은 그대로)
        cols = [(pid, c) for pid, c in shelf.cols.items() if c["shelf"] == name]
        ys = [c["y"] for _, c in cols] or [0.0]
        y0, y1 = min(ys) - 80, max(ys) + 80
        deep = SHELF_DEPTH[name] + (FRONT_GRASP_BACK if any(front_grasp.is_front(pid) for pid, _ in cols) else 0.0)
        out.append({"ns": "plank", "id": len(out), "type": "cube",
                    "pos": ((SHELF_FRONT_X[name] + deep / 2) / 1000, (y0 + y1) / 2000, (z - 10) / 1000),
                    "quat": (0, 0, 0, 1), "scale": (deep / 1000, (y1 - y0) / 1000, 0.02), "color": COLORS["plank"]})
    for k, s in enumerate(shelf.visible_slots()):                     # 매대 상품 (보이는 것만)
        t, sc = _shape(s["pid"], s["length"], s["width"], s["height"])
        out.append({"ns": "shelf", "id": k, "type": t, "pos": (s["x"] / 1000, s["y"] / 1000, (s["z"] + s["height"] / 2) / 1000),
                    "quat": (0, 0, 0, 1), "scale": sc, "color": COLORS["shelf_item"]})
    for k in range(len(shelf.visible_slots()), 80):                   # 줄어든 매대 상품 마커는 지움
        out.append({"ns": "shelf", "id": k, "type": "delete"})
    # 봉투
    cx, cy, fz = (v / 1000 for v in config.BASKET_CENTER[:3])
    L, W = (v / 1000 for v in config.BASKET_SIZE)
    yaw = math.radians(config.BASKET_YAW)
    c, s_ = math.cos(yaw), math.sin(yaw)
    corners = [(cx + u * c - v * s_, cy + u * s_ + v * c) for u, v in ((-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2))]
    ring = lambda z: [p for i in range(4) for p in ((*corners[i], z), (*corners[(i + 1) % 4], z))]
    top, fill = fz + config.CONTAINER_MAX / 1000, fz + config.CONTAINER_DEPTH / 1000
    out.append({"ns": "bag", "id": 0, "type": "lines", "scale": (0.002, 0, 0), "color": COLORS["bag"],
                "points": ring(fz) + ring(top) + [p for xy in corners for p in ((*xy, fz), (*xy, top))]})
    out.append({"ns": "bag", "id": 1, "type": "lines", "scale": (0.002, 0, 0), "color": COLORS["fill"], "points": ring(fill)})
    for i, p in enumerate(placed):                                    # 넣은 상품
        h = max(p.top - p.base, 1.0)
        du, dv = max(p.du - 2 * config.SPOT_SAFETY, 5.0), max(p.dv - 2 * config.SPOT_SAFETY, 5.0)
        stacked = p.base > config.OCCUPIED_HEIGHT
        color = COLORS["stacked"] if stacked else COLORS["floor"]
        pos = (p.x / 1000, p.y / 1000, fz + (p.base + h / 2) / 1000)
        if p.pid in ROUND and id(p) in lying_ids:                     # 눕힌 캔 = 옆으로 누운 원통
            a = yaw + (0.0 if du >= dv else math.pi / 2)
            R = Rotation.from_euler("zy", [a, math.pi / 2]).as_matrix()
            out.append({"ns": "bag_items", "id": i, "type": "cylinder", "pos": pos, "quat": _quat(R),
                        "scale": (h / 1000, h / 1000, max(du, dv) / 1000), "color": color})
        elif p.pid in ROUND:
            d = min(du, dv)
            out.append({"ns": "bag_items", "id": i, "type": "cylinder", "pos": pos, "quat": (0, 0, 0, 1),
                        "scale": (d / 1000, d / 1000, h / 1000), "color": color})
        else:
            out.append({"ns": "bag_items", "id": i, "type": "cube", "pos": pos, "quat": _quat(Rotation.from_euler("z", yaw).as_matrix()),
                        "scale": (du / 1000, dv / 1000, h / 1000), "color": color})
        out.append({"ns": "bag_labels", "id": i, "type": "text", "pos": (pos[0], pos[1], fz + p.top / 1000 + 0.02),
                    "scale": (0, 0, 0.018), "color": COLORS["text"], "text": f"{i + 1}.{p.pid}"})
    if held is not None and tcp is not None:                          # 쥔 상품 (그리퍼를 따라 움직임)
        M = tcp @ held["T_tcp_item"]
        t, sc = _shape(held["pid"], held["length"], held["width"], held["height"])
        out.append({"ns": "held", "id": 0, "type": t, "pos": tuple(float(v) / 1000 for v in M[:3, 3]),
                    "quat": _quat(M[:3, :3]), "scale": sc, "color": COLORS["held"]})
    else:
        out.append({"ns": "held", "id": 0, "type": "delete"})
    if status:                                                        # 상태 글자 (띄어쓰기 없이 — RViz2 가 넓게 그림)
        out.append({"ns": "status", "id": 0, "type": "text", "pos": (cx, cy + W / 2 + 0.08, fz + 0.3),
                    "scale": (0, 0, 0.03), "color": COLORS["text"], "text": status.replace(" ", "_")})
    return out


def joint_state(q_deg, finger_rad):
    """팔 6 + 그리퍼 (mimic 포함) → (이름 목록, rad 목록)"""
    names = [f"joint_{i + 1}" for i in range(6)] + ["rg2_finger_joint"] + list(FINGER_MIMIC)
    vals = [math.radians(v) for v in q_deg] + [finger_rad] + [m * finger_rad for m in FINGER_MIMIC.values()]
    return names, vals


def item_frame_at_grasp(slot, grasp):
    """집는 순간 상품 중심 · 자세 (4x4, mm) — 쥔 뒤 TCP 기준 상대 위치를 구하는 데 씀"""
    M = np.eye(4)
    M[:3, 3] = [slot["x"], slot["y"], slot["z"] + slot["height"] / 2]
    return M
