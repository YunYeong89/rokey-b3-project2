"""분석 대시보드 시연용 무작위 더미 데이터 (python3 web_server.py --demo, source='mock')

실제 장바구니에 가까운 시뮬레이션은 Instacart 손님 재생(replay.py, source='replay')을 쓰세요.
이 더미는 Instacart CSV 없이 화면만 빨리 채워 볼 때용으로 'mock' 으로만 남겨 둠

data/demo_runtime/ 에만 씀 -> 실제 기록(data/runtime)과 섞이지 않음. 이미 주문 기록이 있으면 다시 만들지 않음
(새로 만들려면 data/demo_runtime 폴더를 지우고 다시 실행)

최근 30일 (오늘은 지금 시각까지) 편의점 운영을 흉내 냄. 값은 모두 가짜이고 source='mock' 으로 기록
  주문      하루 12~20건, 점심(12~13시) · 저녁(18~21시) 피크, 주말 1.3배, 회원 40명(단골일수록 자주) + 비회원 35%
            같이 사는 상품 쌍(콜라 + 과자, 우유 + 식빵 ...), 단골은 즐겨 사는 상품을 다시 삼
  결과      완료 92% · 부분 완료 2% · 손님 취소 2% · 로봇 오류 4%, 수령 88% · 만료 6% (오늘 주문은 수령 대기)
  추천      첫 화면(R 또는 인기) · 장바구니(S → C) 노출, 클릭(= 장바구니 추가)하면 주문에 들어가고 완료되면 구매
  로봇      상품 1개 집어 담기 18~35초, 오류 유형 집기 실패 · 이동 실패 · 놓기 실패
  재고      하루 판매만큼 진열 재고가 줄고, 2개 이하면 창고에서 보충, 사흘마다 창고 입고. 하루 마지막 재고를 기록
"""
import json
import random
import time
from pathlib import Path

from ..catalog import PRODUCTS
from .common import day_start as _day_start, kst_date
from .db import AnalyticsDB

DAYS = 30
POP = {  # 상품별 인기 (상대 가중치)
    "cola": 9, "water": 9, "cup_ramen": 8, "snack_bag": 7, "can_coffee": 7, "milk_pack": 6, "bread": 6,
    "lunchbox": 6, "pepero": 5, "cider": 5, "yogurt": 5, "ice_cream": 5, "choco_box": 4, "juice": 4,
    "tuna_can": 4, "sausage": 4, "cookie": 3, "cracker": 3, "nuts": 3, "tortilla_chips": 3, "orange_soda": 3,
    "strawberry_yogurt": 3, "dark_chocolate": 2, "cereal": 2, "spam_can": 2, "mini_tissue": 2, "egg_pack": 2,
    "toothpaste": 1, "soap_box": 1, "pineapple": 1}
PAIRS = {  # 같이 사는 상품 (한쪽을 담으면 35% 확률로 함께)
    "cola": "snack_bag", "snack_bag": "cola", "cup_ramen": "water", "milk_pack": "bread", "bread": "milk_pack",
    "pepero": "choco_box", "cider": "tortilla_chips", "lunchbox": "can_coffee", "yogurt": "cereal",
    "tuna_can": "cup_ramen", "ice_cream": "cookie"}
HOURS = [.05, .03, .02, .02, .02, .05, .2, .6, .8, .5, .4, .7, 1.6, 1.4, .6, .6, .7, .9, 1.4, 1.5, 1.3, 1.0, .7, .3]
CTR = {"R": .30, "S": .18, "C": .10, "popular": .12}
ERRORS = [("grasp_fail", "{name} 집기 실패 - 직원 확인 필요"),
          ("move_fail", "로봇 오류: 목표 위치에 도달하지 못함 (movel)"),
          ("place_fail", "놓기 실패 — 로봇이 {name}을(를) 쥐고 대기 자세에 있어요. 직원이 받아 주세요")]


def seed_if_empty(runtime_dir, seed=42):
    """runtime_dir 에 더미 데이터를 만듦. 이미 주문이 있으면 그대로 두고 False"""
    from ..history import CustomerHistory     # rec_events · purchases 테이블을 만들어 둠
    rt = Path(runtime_dir)
    rt.mkdir(parents=True, exist_ok=True)
    path = rt / "customer_history.db"
    hist = CustomerHistory(path)
    db = AnalyticsDB(path)
    if db.query("SELECT COUNT(*) AS n FROM orders")[0]["n"]:
        return False
    _Seeder(db, hist, rt, random.Random(seed)).run()
    db.db.close()
    hist.db.close()
    return True


class _Seeder:
    """기본값 = --demo (data/demo_runtime). seed_history.py 는 실제 기록 폴더용 값으로 바꿔 씀
    uid_prefix  주문 uid · 추천 rec_id 앞글자,  order_sign  주문 번호 부호 (-1 = 음수, 실제 주문 번호와 안 겹치게)
    cust_prefix 더미 회원 이름 앞글자,  end_days_ago  마지막 날 (0 = 오늘까지, 1 = 어제까지)
    inv_source  inventory_history.source 값 (None = 예전처럼 덮어씀, 값이 있으면 빈 칸만 채움)
    save_inv    inventory.json(현재 재고) 저장 여부"""
    def __init__(self, db, hist, rt, rnd, uid_prefix="demo-", order_sign=1, cust_prefix="cust", end_days_ago=0,
                 inv_source=None, save_inv=True):
        self.db, self.hist, self.rt, self.r = db, hist, rt, rnd
        self.uid_prefix, self.order_sign, self.end_days_ago = uid_prefix, order_sign, end_days_ago
        self.inv_source, self.save_inv = inv_source, save_inv
        self.rid_prefix = "" if uid_prefix == "demo-" else uid_prefix      # --demo 의 rec_id 는 예전 그대로
        self.p = {p["id"]: p for p in PRODUCTS if p["id"] != "new_item"}
        self.ids = list(self.p)
        self.w = [POP.get(pid, 1) for pid in self.ids]
        # 진열 · 창고 재고 (로봇 실물 상품은 매대가 작음)
        self.stock = {pid: [6, 10] if p.get("robot") else [10, 15] for pid, p in self.p.items()}
        self.members = [f"{cust_prefix}{i:02d}" for i in range(1, 41)]
        self.mw = [1 / (i + 1) ** .8 for i in range(40)]            # 앞쪽 회원일수록 단골
        self.fav = {c: self.r.sample(self.ids, 3) for c in self.members}
        self.bought = {}                                            # 회원 -> 산 적 있는 상품
        self.oid = 0

    def pick(self, k=1):
        return self.r.choices(self.ids, self.w, k=k)

    def basket(self, cust):
        n = self.r.choices([1, 2, 3, 4], [.35, .35, .2, .1])[0]
        items = {}
        while len(items) < n:
            pid = self.r.choice(self.fav[cust]) if cust and self.r.random() < .5 else self.pick()[0]
            items[pid] = 1 if self.r.random() < .8 else 2
            if pid in PAIRS and self.r.random() < .35 and len(items) < 5:
                items[PAIRS[pid]] = 1
        return items

    def run(self):
        today = kst_date(time.time())
        now = time.time()
        if self.end_days_ago:   # 어제까지: now = 오늘 0시 -> 오늘 기록은 만들지 않음
            now = _day_start(today) - (self.end_days_ago - 1) * 86400
            days = [kst_date(now - 1 - (DAYS - 1 - i) * 86400) for i in range(DAYS)]
        else:
            days = [kst_date(now - (DAYS - 1 - i) * 86400) for i in range(DAYS)]
        for di, d in enumerate(days):
            base = _day_start(d)
            wd = time.gmtime(base + 9 * 3600).tm_wday
            n = int(self.r.uniform(12, 20) * (1.3 if wd >= 5 else 1) * (0.85 + 0.3 * di / DAYS))
            hours = sorted(self.r.choices(range(24), HOURS, k=n))
            for h in hours:
                ts = base + h * 3600 + self.r.uniform(0, 3500)
                if ts > now - 120:
                    continue
                self.order(ts, d == today)
            for _ in range(self.r.randint(3, 8)):                  # 주문 없이 둘러본 손님 (추천 노출만)
                ts = base + self.r.choice(range(9, 22)) * 3600
                if ts < now:
                    self.rec("home", "popular", self.pick()[0], ts, None, f"{self.rid_prefix}v{d}{_}")
            self.end_of_day(d, base + 23.9 * 3600 if d != today else now)
        if self.save_inv:
            self.save_inventory()

    # ------------------------------------------------------------ 주문 하나
    def order(self, ts, is_today):
        r = self.r
        self.oid += 1
        uid = f"{self.uid_prefix}{self.oid:05d}"
        ono = self.order_sign * self.oid                            # 기록에 남는 주문 번호
        cust = r.choices(self.members, self.mw)[0] if r.random() < .65 else None
        items = self.basket(cust)
        attrib = {}
        rid = f"{self.rid_prefix}r{self.oid}"
        # 첫 화면 추천 3개 (구매 이력 있는 회원은 R, 아니면 인기)
        home_algo = "R" if cust and self.bought.get(cust) else "popular"
        pool = list(self.bought.get(cust, [])) if home_algo == "R" else self.pick(6)
        for rank, pid in enumerate(r.sample(pool, min(3, len(pool))), 1):
            if self.rec("home", home_algo, pid, ts - 60, cust, rid, rank):
                items.setdefault(pid, 1)
                attrib[pid] = {"slot": "home", "algo": home_algo, "rec_id": rid, "rank": rank}
        # 장바구니 추천 (S 먼저, 다음 C)
        for rank, algo in enumerate(("S", "S", "C"), 1):
            pid = PAIRS.get(next(iter(items)), self.pick()[0]) if algo == "S" else self.pick()[0]
            if self.rec("cart", algo, pid, ts - 30, cust, rid + "c", rank) and pid not in items:
                items[pid] = 1
                attrib[pid] = {"slot": "cart", "algo": algo, "rec_id": rid + "c", "rank": rank}
        prices = {pid: self.p[pid]["price"] for pid in items}
        self.db.order_created({"uid": uid, "order_id": ono, "customer_id": cust, "items": items,
                               "rec_attrib": attrib}, prices, "mock", created_at=ts)

        robot = {k: v for k, v in items.items() if self.p[k].get("robot")}
        staff = {k: v for k, v in items.items() if not self.p[k].get("robot")}
        x = r.random()
        outcome = "error" if robot and x < .04 else "cancelled" if x < .06 else "partial" if robot and x < .08 else "done"
        t = ts + r.uniform(3, 8)                                    # 재고 확인
        wait = 0.0
        if outcome in ("cancelled", "partial"):
            short = next(iter(robot or items))
            self.db._write("INSERT INTO stockout_events (ts, product_id, kind, unmet_qty, order_uid, source)"
                           " VALUES (?,?,?,?,?,?)", (t, short, "shortage", 1, uid, "mock"))
            wait = r.uniform(15, 60)
            t += wait
        if outcome == "cancelled":
            self.db.order_failed(uid, "cancelled", "주문이 취소되었어요", finished_at=t)
            self.db.log_robot("order", ts=t, order_uid=uid, order_id=ono, state="cancelled",
                              duration_sec=round(t - ts, 1), wait_sec=round(wait, 1), source="mock")
            return
        picked = dict(robot)
        if outcome == "partial":
            k = next(iter(picked))
            picked[k] -= 1
            if not picked[k]:
                del picked[k]
        units = [pid for pid, q in picked.items() for _ in range(q)]
        fail_at = r.randrange(len(units)) if outcome == "error" and units else None
        for i, pid in enumerate(units):
            dur = r.uniform(18, 35) * (1.25 if self.p[pid].get("fragile") else 1)
            t += dur
            if i == fail_at:
                etype, msg = r.choices(ERRORS, [.5, .3, .2])[0]
                msg = msg.format(name=self.p[pid]["name"])
                self.db.log_robot("pick", ts=t, order_uid=uid, order_id=ono, product_id=pid, success=0,
                                  duration_sec=round(dur, 1), error_type=etype, message=msg, source="mock")
                self.db.order_failed(uid, "error", msg, finished_at=t)
                self.db.log_robot("order", ts=t, order_uid=uid, order_id=ono, state="error", success=0,
                                  duration_sec=round(t - ts, 1), wait_sec=round(wait, 1), error_type=etype,
                                  message=msg, source="mock")
                return
            self.db.log_robot("pick", ts=t, order_uid=uid, order_id=ono, product_id=pid, success=1,
                              duration_sec=round(dur, 1), source="mock")
        t += r.uniform(5, 12)
        if robot:
            self.db.log_robot("order", ts=t, order_uid=uid, order_id=ono, state="done", success=1,
                              duration_sec=round(t - ts, 1), wait_sec=round(wait, 1), source="mock")
        self.db.order_done(uid, picked, staff, prices, finished_at=t)
        if not is_today:
            self.db.pickup_status(uid, "expired" if r.random() < .06 else "picked_up")
        sold = {**staff, **picked}
        for pid, q in sold.items():
            self.stock[pid][0] = max(0, self.stock[pid][0] - q)
            if pid in attrib:
                a = attrib[pid]
                self.rec(a["slot"], a["algo"], pid, t, cust, a["rec_id"], a["rank"], event="purchase", order_id=ono)
        if cust:
            self.bought.setdefault(cust, set()).update(sold)
            self.hist.record_order(cust, ono, uid, sold, purchased_at=t)

    def rec(self, slot, algo, pid, ts, cust, rid, rank=1, event="impression", order_id=None):
        """추천 기록. impression 이면 클릭 여부(=장바구니 추가)를 돌려줌"""
        rows = [(ts, cust, rid, slot, algo, pid, rank, event, order_id, "mock")]
        clicked = event == "impression" and self.r.random() < CTR[algo]
        if clicked:
            rows.append((ts + 5, cust, rid, slot, algo, pid, rank, "click", None, "mock"))
        with self.db.lock, self.db.db:
            self.db.db.executemany("INSERT INTO rec_events (ts, customer_id, rec_id, slot, algo, product_id, rank, event,"
                                   " order_id, source) VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        return clicked

    # ------------------------------------------------------------ 재고
    def end_of_day(self, d, ts):
        di = int(_day_start(d) // 86400)
        for pid, s in self.stock.items():
            if s[0] <= 2 and s[1] > 0:                              # 창고에서 진열로 보충
                move = min(s[1], (4 if self.p[pid].get("robot") else 6) - s[0])
                s[0] += move
                s[1] -= move
            if di % 3 == 0 and pid != "pineapple":                 # 사흘마다 입고 (파인애플은 입고 끊김 -> 품절)
                s[1] += self.r.randint(3, 6)
            if self.inv_source is None:
                self.db._write("INSERT OR REPLACE INTO inventory_history (date, product_id, stock, warehouse, updated_at)"
                               " VALUES (?,?,?,?,?)", (d, pid, s[0], s[1], ts))
            else:   # 실제 기록이 있는 (날짜, 상품) 칸은 그대로 두고 빈 칸만
                self.db._write("INSERT OR IGNORE INTO inventory_history (date, product_id, stock, warehouse, updated_at,"
                               " source) VALUES (?,?,?,?,?,?)", (d, pid, s[0], s[1], ts, self.inv_source))

    def save_inventory(self):
        (self.rt / "inventory.json").write_text(json.dumps(
            [{**p, "stock": self.stock[pid][0], "warehouse": self.stock[pid][1]} for pid, p in self.p.items()],
            ensure_ascii=False, indent=2), encoding="utf-8")


def vision_demo(store):
    """카메라로 센 개수 (시연: 2개 상품이 장부와 다름)"""
    counts = {p["id"]: p["stock"] for p in store.products if p.get("robot")}
    for pid, diff in (("cola", -1), ("snack_bag", 1)):
        if pid in counts:
            counts[pid] = max(0, counts[pid] + diff)
    return counts
