"""고정 매대 — 카메라 없이, 직접 잰 좌표(data/fixed_shelf.json)에 상품이 있다고 보고 집는다 (robot_server.py --fixed-shelf)

인식(카메라 · SAM3/DINOv3)이 준비되기 전에 실제 팔로 웹 주문 → 담기 흐름을 시험하려고 쓴다.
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
  파일에 없는 상품은 매대에 없는 것으로 본다

개수: 처음엔 slots 개수만큼 있다고 보고(첫 주문 때 웹 장부와 비교해 적은 쪽), 하나 집을 때마다 앞 자리부터 비운다.
      웹 장부(진열 재고)가 늘면(직원이 채움) 상품이 slots 앞에서부터 그 개수만큼 다시 놓였다고 본다 (slots 개수까지).
      장부가 slots 보다 많아도 slots 밖의 상품은 없는 것으로 봄 → 다 집으면 '재고 부족'으로 손님에게 물음.
"""
import json

from logic.sim_world import VirtualShelf


class FixedShelf(VirtualShelf):
    def __init__(self, products, item_spec, path):
        self.item_spec = item_spec
        self.path = path
        info = {p["id"]: p for p in products}
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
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
            for s in pts:
                if len(s) not in (2, 3) or (len(s) == 2 and "z" not in d):
                    raise ValueError(f"{path}: {pid} 의 자리 {s} — [x, y] (+ 상품의 z) 또는 [x, y, z] 여야 함")
            self.slots[pid] = [{"pid": pid, "shelf": shelf, "x": float(s[0]), "y": float(s[1]),
                                "z": float(s[2] if len(s) == 3 else d["z"]),
                                "length": it.length, "width": it.width, "height": it.height} for s in pts]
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
