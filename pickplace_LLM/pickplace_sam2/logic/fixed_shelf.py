"""고정 매대 — 카메라 없이, 직접 잰 좌표(data/fixed_shelf.json)에 상품이 있다고 보고 집는다 (robot_server.py --fixed-shelf)

인식(카메라 · SAM2/DINOv3)이 준비되기 전에 실제 팔로 웹 주문 → 담기 흐름을 시험하려고 쓴다.
VirtualShelf(가상 매대)와 같은 함수라 robot_server 의 담기 흐름 · RViz 표시를 그대로 쓴다.

파일 모양 (좌표는 로봇 base 기준 mm):
  {"products": {
     "cola":      {"shelf": "upper", "z": 200, "slots": [[560, 240], [640, 240]]},
     "snack_bag": {"shelf": "upper", "z": 200, "slots": [[520, -60, 205]]}
  }}
  shelf : upper / lower (없으면 상품 목록의 shelf)
  z     : 상품 바닥이 닿는 칸 높이 — 자리마다 다르면 slots 에 [x, y, z]
  slots : 상품 가운데 (x, y). 집는 순서대로 (정면에서 집는 캔 · 컵라면은 앞 → 뒤)
          상품 긴 변은 x(앞뒤) 방향으로 놓는다 (가상 매대와 같음). 크기는 상품 표(config 7번 · products.json) 값
  approach   : (정면 집기 상품만) 그리퍼가 다가가는 수평 방향 [dx, dy] — 없으면 [1, 0] (로봇 앞 +x 쪽 매대)
               예: 로봇 오른쪽(-y) 매대 → [0, -1]
  grasp_z    : (정면 집기 상품만, 선택) 쥐는 높이 z (base 기준 mm) — 없으면 상품 높이의 가운데 (z + 높이/2)
               예: 위에 잎이 달린 모형 파인애플은 아래 원통을 쥠
  open_width : (선택) 다가갈 때 벌리는 폭 mm — 없으면 상품 폭 + 양쪽 TARGET_OPEN_MARGIN. 다 벌리려면 GRIPPER_OPEN(110)
  파일에 없는 상품은 매대에 없는 것으로 본다

개수: 처음엔 slots 개수만큼 있다고 보고(첫 주문 때 웹 장부와 비교해 적은 쪽), 하나 집을 때마다 앞 자리부터 비운다.
      웹 장부(진열 재고)가 늘면(직원이 채움) 상품이 slots 앞에서부터 그 개수만큼 다시 놓였다고 본다 (slots 개수까지).
      장부가 slots 보다 많아도 slots 밖의 상품은 없는 것으로 봄 → 다 집으면 '재고 부족'으로 손님에게 물음.
"""
import json
import math

from logic.sim_world import VirtualShelf


class FixedShelf(VirtualShelf):
    def __init__(self, products, item_spec, path):
        self.item_spec = item_spec
        self.path = path
        info = {p["id"]: p for p in products}
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.planks = data.get("planks") or []             # (선택) RViz 에 그릴 매대 판 [{"z", "corners": [[x, y] x4]}]
        self.slots, self.first, self.count = {}, {}, {}
        self.ledger = {}                                  # pid → 지난번에 본 웹 장부 진열 재고
        for pid, d in (data.get("products") or {}).items():
            if pid not in info:
                raise ValueError(f"{path}: 상품 목록에 없는 상품 id '{pid}'")
            it = item_spec(pid, info[pid])
            shelf = d.get("shelf") or info[pid].get("shelf") or "upper"
            pts = d.get("slots") or []
            if not pts:
                continue
            extra = {}
            if d.get("approach"):
                a = [float(v) for v in d["approach"]][:2]
                n = math.hypot(*a)
                if len(a) != 2 or n < 1e-6:
                    raise ValueError(f"{path}: {pid} 의 approach {d['approach']} — 수평 방향 [dx, dy] 여야 함")
                extra["approach"] = (a[0] / n, a[1] / n, 0.0)
            if d.get("open_width"):
                extra["open_width"] = float(d["open_width"])
            extra.update({k: float(d[k]) for k in ("dx", "dy") if d.get(k)})   # (선택) 매대에 놓인 방향의 x · y 크기 (sim/motion_plan.py)
            for s in pts:
                if len(s) not in (2, 3) or (len(s) == 2 and "z" not in d):
                    raise ValueError(f"{path}: {pid} 의 자리 {s} — [x, y] (+ 상품의 z) 또는 [x, y, z] 여야 함")
            self.slots[pid] = [{"pid": pid, "shelf": shelf, "x": float(s[0]), "y": float(s[1]),
                                "z": float(s[2] if len(s) == 3 else d["z"]),
                                "length": it.length, "width": it.width, "height": it.height, **extra} for s in pts]
            if d.get("grasp_z") is not None:
                for sl in self.slots[pid]:
                    sl["grasp_h"] = float(d["grasp_z"]) - sl["z"]
                    if not 0.0 < sl["grasp_h"] < it.height:
                        raise ValueError(f"{path}: {pid} 의 grasp_z {d['grasp_z']} — 상품 바닥 z {sl['z']} 위 "
                                         f"0 ~ {it.height:.0f}mm (상품 높이) 안이어야 함")
            self.first[pid] = 0
            self.count[pid] = len(pts)

    def slot(self, pid, k=0):
        return dict(self.slots[pid][self.first[pid] + k])

    def visible_slots(self):
        return [self.slot(pid, k) for pid, n in self.count.items() for k in range(n)]

    def take(self, pid):
        """남은 것 중 맨 앞 자리 상품 → 슬롯 또는 None"""
        if self.count.get(pid, 0) <= 0:
            return None
        s = self.slot(pid, 0)
        self.first[pid] += 1
        self.count[pid] -= 1
        return s

    def put_back(self, slot):
        """집기 실패 → 그 자리에 그대로 있다고 봄"""
        pid = slot["pid"]
        if pid in self.first and self.first[pid] > 0:
            self.first[pid] -= 1
            self.count[pid] += 1

    def sync(self, stock):
        """웹 장부에 맞춤 → 바뀐 것 {pid: (전, 후)}
        장부가 지난번보다 늘었으면(직원이 채움) slots 앞에서부터 그 개수만큼 다시 놓였다고 봄.
        줄었으면 더 적은 쪽을 믿음 (로봇이 집어서 준 것은 이미 셈 — 장부가 slots 보다 많아도 빈 자리로 집으러 가지 않게)"""
        changed = {}
        for pid, n in stock.items():
            if pid not in self.count:
                continue
            n = max(0, int(n))
            last = self.ledger.get(pid)
            self.ledger[pid] = n
            before = self.count[pid]
            if last is None or n > last:
                self.count[pid], self.first[pid] = min(n, len(self.slots[pid])), 0
            else:
                self.count[pid] = min(before, n)
            if self.count[pid] != before:
                changed[pid] = (before, self.count[pid])
        return changed
