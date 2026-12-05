"""Instacart 손님 재생 (분석 탭 시뮬레이션 데이터, source='replay')

무작위 더미(demo.py, source='mock') 대신 실제 장바구니로 웹을 돌려 봄. 실행: pickup_web/analysis/scripts/replay_instacart.py

1) 손님 고르기   Instacart 에서 마지막 주문(eval_set=train)이 있는 손님을 무작위로 고르고, 우리 상품 매핑
                 (analysis/recommender/pattern_analysis_v3/product_mapping.csv)으로 바꾼 상품이 2개 이상인 주문만 씀
                 (마지막 주문이 2개 미만이면 그 손님은 건너뜀)
2) 과거 주문     prior 주문 -> 우리 웹 구매 이력(CustomerHistory.record_order)과 분석 주문 기록(완료 · 수령)
                 추천 재생은 하지 않음 (R 추천의 재료이자 '재구매 고객' 판단 근거)
3) 다음 주문 재생 실제 웹 코드를 그대로 부름 (api/recommend.py · api/shop.py 와 같은 순서)
                 - 첫 화면 추천 PickupService.serve_rec("home", Recommender.home)  -> 노출 기록
                 - 실제 담은 순서(add_to_cart_order)대로 하나씩 담으며 serve_rec("cart", Recommender.for_basket) -> 노출 기록
                 - 추천 상품이 그 손님이 실제로 산 상품이면 클릭(= 장바구니 추가)으로 기록하고 그 자리에서 담음
                 - place_order -> 로봇 상태(checking · picking · done)를 handle_status 로 -> 구매 기록 -> 픽업 수령(claim)
                 로봇 기록은 만들지 않음 (Instacart 에는 로봇이 없음): Analytics.robot_status 가 replay 를 건너뜀
                 -> 로봇 탭에서 replay 를 고르면 '재생 데이터에는 로봇 기록이 없어요'
4) 시각          주문 시각 = Instacart order_dow(0=일요일로 봄) · order_hour_of_day, 날짜는 최근 N일에 펼침
                 과거 주문은 days_since_prior_order 를 거슬러 올라가 시각을 정함 (간격 0일은 반나절로)
                 keep_gaps=True (--keep-gaps): 간격을 정확히 그 날짜 수만큼 (0일 = 같은 날 1시간 전) -> 웹에서 다시 계산한
                 주문 사이 날짜(pickup/rec_lgbm.day_gap)가 Instacart days_since_prior_order 와 같아짐 (LGBM 시간 특징용)
                 재생하는 동안 time.time 을 그 시각으로 바꿔 끼움 (웹 코드는 모두 time.time() 으로 시각을 기록)
수량은 Instacart 에 없으므로 상품마다 1개. 같은 우리 상품으로 바뀐 Instacart 상품이 여러 개면 1개로 합침
"""
import csv
import random
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from ..catalog import PRODUCTS
from ..config import BASE
from .common import KST

MAPPING_FILE = BASE / "analysis" / "recommender" / "pattern_analysis_v3" / "product_mapping.csv"
MIN_ITEMS = 2
RESTOCK_TO = 20          # 재생 중 진열 재고가 모자라면 직원이 채운 것으로 봄 (창고 입고 -> 진열)


class Clock:
    """time.time 대신 쓰는 시계 (재생 중 시각을 정함)"""
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, sec):
        self.t += sec


class ReplayRobot:
    """로봇 명령을 보내지 않음. mode='replay' -> 분석 기록의 source"""
    mode = "replay"

    def send_order(self, *a, **k): pass
    def send_choice(self, *a, **k): pass
    def request_scan(self): pass
    def send_pickup(self, *a, **k): pass
    def send_bag(self, *a, **k): pass


# ------------------------------------------------------------------ Instacart 읽기
def load_mapping(path=MAPPING_FILE):
    ours = {p["id"] for p in PRODUCTS}
    with open(path, encoding="utf-8", newline="") as f:
        return {int(r["product_id"]): r["id"] for r in csv.DictReader(f) if r["id"] in ours}


def _rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def load_customers(instacart_dir, n=300, seed=42, mapping=None, log=print):
    """-> [{"user_id", "history": [order...], "target": order}]  order = {"dow", "hour", "gap", "items": [pid 담은 순서]}"""
    d = Path(instacart_dir)
    for name in ("orders.csv", "order_products__prior.csv", "order_products__train.csv"):
        if not (d / name).is_file():
            raise FileNotFoundError(f"{d / name} 이 없어요 (Kaggle psparks/instacart-market-basket-analysis)")
    mapping = mapping or load_mapping()
    rnd = random.Random(seed)

    # orders.csv 는 340만 줄 -> 처음에는 마지막 주문(train)이 있는 손님만 모으고, 두 번째에 후보 손님 주문만 저장
    log("[replay] orders.csv 에서 손님 고르는 중")
    train_users = [int(r["user_id"]) for r in _rows(d / "orders.csv") if r["eval_set"] == "train"]
    rnd.shuffle(train_users)
    cand = set(train_users[: n * 12])
    orders = {}
    by_user = defaultdict(list)
    for r in _rows(d / "orders.csv"):
        uid = int(r["user_id"])
        if uid not in cand or r["eval_set"] == "test":
            continue
        oid = int(r["order_id"])
        orders[oid] = {"user": uid, "set": r["eval_set"], "num": int(r["order_number"]), "dow": int(r["order_dow"]),
                       "hour": int(r["order_hour_of_day"]), "gap": float(r["days_since_prior_order"] or 0), "items": []}
        by_user[uid].append(oid)

    def add_items(path, keep):
        for r in _rows(path):
            oid = int(r["order_id"])
            if oid in keep:
                pid = mapping.get(int(r["product_id"]))
                if pid:
                    keep[oid].append((int(r["add_to_cart_order"]), pid))

    # 마지막 주문(train)이 우리 상품 2개 이상인 손님을 N명까지 (넉넉히 뽑아 확인, 뽑은 순서 유지)
    order_users = [u for u in train_users if u in cand]
    target_of = {next(o for o in by_user[u] if orders[o]["set"] == "train"): u for u in order_users}
    log(f"[replay] order_products__train.csv 에서 후보 {len(cand)}명 확인")
    got = {oid: [] for oid in target_of}
    add_items(d / "order_products__train.csv", got)
    chosen = [target_of[oid] for oid, its in got.items() if len({p for _, p in its}) >= MIN_ITEMS][:n]
    for oid, its in got.items():
        orders[oid]["items"] = its
    log(f"[replay] 손님 {len(chosen)}명 선택 -> order_products__prior.csv 에서 과거 주문 읽는 중 (조금 걸림)")
    prior = {o: [] for u in chosen for o in by_user[u] if orders[o]["set"] == "prior"}
    add_items(d / "order_products__prior.csv", prior)
    for oid, its in prior.items():
        orders[oid]["items"] = its

    def clean(o):
        seen = []
        for _, pid in sorted(o["items"]):
            if pid not in seen:
                seen.append(pid)
        return {"dow": o["dow"], "hour": o["hour"], "gap": o["gap"], "num": o["num"], "items": seen}

    out = []
    for u in chosen:
        os_ = sorted((orders[o] for o in by_user[u]), key=lambda o: o["num"])
        tgt = clean(next(o for o in os_ if o["set"] == "train"))
        hist = [clean(o) for o in os_ if o["set"] == "prior"]
        out.append({"user_id": u, "target": tgt, "history": hist,
                    "gaps_after": [o["gap"] for o in os_[1:]]})     # i 번째 주문 다음 주문까지 간격 (일)
    return out


# ------------------------------------------------------------------ 시각
def target_time(order, days, rnd, now):
    """최근 days 일 중 요일이 order_dow 인 날 하나 (0=일요일) + order_hour_of_day (0~50분: 담는 몇 분을 더해도 같은 시간)"""
    today = datetime.fromtimestamp(now, KST).replace(hour=0, minute=0, second=0, microsecond=0)
    want = (order["dow"] - 1) % 7          # Instacart 0=일요일 -> Python weekday 6
    cands = [today - timedelta(days=k) for k in range(days) if (today - timedelta(days=k)).weekday() == want]
    rnd.shuffle(cands)
    for day in cands:
        t = (day + timedelta(hours=order["hour"], minutes=rnd.randint(0, 50), seconds=rnd.randint(0, 59))).timestamp()
        if t < now - 600:
            return t
    return (today - timedelta(days=7)).timestamp() + order["hour"] * 3600


# ------------------------------------------------------------------ 재생
def replay(svc, customers, days=30, seed=42, now=None, log=print, keep_gaps=False, basket_log=None):
    """basket_log: 파일 경로면 장바구니 추천마다 {"customer_id", "rec_id", "basket", "items"} 를 JSON 한 줄씩 (비교 확인용)"""
    """customers: load_customers() 결과. svc: PickupService (robot 은 ReplayRobot 으로 바꿈) -> 요약 dict"""
    rnd = random.Random(seed)
    now = now or time.time()
    svc.robot = ReplayRobot()
    an = svc.analytics
    plan = []
    for c in customers:
        t = target_time(c["target"], days, rnd, now)
        plan.append((t, c))
    plan.sort(key=lambda x: x[0])
    stats = defaultdict(int)
    clock = Clock(now)
    blog = open(basket_log, "w", encoding="utf-8") if basket_log else None
    with mock.patch.object(time, "time", clock):
        for i, (t, c) in enumerate(plan, 1):
            cid = f"ic{c['user_id']}"
            _write_history(svc, an, cid, c, t, stats, keep_gaps)
            clock.t = t
            _replay_order(svc, cid, c["target"]["items"], clock, rnd, stats, blog)
            if i % 50 == 0:
                log(f"[replay] {i}/{len(plan)}명 재생")
    if blog:
        blog.close()
    return dict(stats)


def history_times(t, gaps_after, n_hist, keep_gaps=False):
    """과거 주문 n_hist 개의 시각: 재생 주문 시각 t 에서 다음 주문까지의 간격을 거꾸로 빼 나감"""
    ts, times = t, []
    for k in range(n_hist - 1, -1, -1):             # 마지막 과거 주문부터 거꾸로
        g = gaps_after[k]
        ts -= (g * 86400 if g >= 1 else 3600) if keep_gaps else max(g, 0.5) * 86400
        times.append(ts)
    times.reverse()
    return times


def _write_history(svc, an, cid, c, t, stats, keep_gaps=False):
    """과거 주문: 다음 주문까지의 간격을 거슬러 올라가 시각을 정하고 구매 이력 · 분석 주문으로 (수령 완료)"""
    hist = c["history"]
    times = history_times(t, c["gaps_after"], len(hist), keep_gaps)
    for k, (o, ts) in enumerate(zip(hist, times)):
        if len(o["items"]) < MIN_ITEMS:
            continue
        uid = f"replay-{cid}-{o['num']}"
        items = {pid: 1 for pid in o["items"]}
        prices = an.prices(items)
        svc.hist("record_order", cid, -(o["num"]), uid, items, ts, "picked_up")
        an.db.order_created({"uid": uid, "order_id": -(o["num"]), "customer_id": cid, "items": items},
                            prices, "replay", created_at=ts, note="재생 이전 주문 (Instacart prior, 추천 재생 없음)")
        an.db.order_done(uid, {k2: v for k2, v in items.items() if _robot(k2)},
                         {k2: v for k2, v in items.items() if not _robot(k2)}, prices, finished_at=ts + 120)
        an.db.pickup_status(uid, "picked_up")
        stats["history_orders"] += 1


def _robot(pid):
    return next((p.get("robot", False) for p in PRODUCTS if p["id"] == pid), False)


def _top_up(svc, items):
    """재고가 모자라면 직원이 채운 것으로 (창고 입고 + 진열). 재고 탭에는 입고 · 진열 기록으로 남음"""
    with svc.store.lock:
        for pid in items:
            p = svc.store.get(pid)
            if p and p["stock"] < 3:
                if p["warehouse"] < RESTOCK_TO:
                    svc.store.restock(pid, RESTOCK_TO, "receive")
                svc.store.restock(pid, RESTOCK_TO - p["stock"], "move")


def _click(svc, cid, slot, it, rec_id, rank):
    """api/recommend.py rec_event 와 같은 기록"""
    svc.hist("log_events", [{"event": "click", "slot": slot, "product_id": it["id"], "algo": it["algo"],
                             "rec_id": rec_id, "rank": rank, "customer_id": cid, "source": svc.mode}])


def _replay_order(svc, cid, target, clock, rnd, stats, blog=None):
    want = set(target)
    basket, attrib = [], {}
    _top_up(svc, [p["id"] for p in PRODUCTS])   # 추천 후보도 재고가 있어야 나오므로 전체 상품
    # 첫 화면 (api/recommend.py recommend_home 과 같은 순서)
    st = svc.hist("stats", cid) or {"n_orders": 0}
    items, rid = svc.serve_rec("home", cid, lambda: svc.rec.home(history=st, exclude=[], customer_id=cid))
    for rank, it in enumerate(items, 1):
        stats[f"imp_home_{it['algo']}"] += 1
        if it["id"] in want and it["id"] not in basket:
            _click(svc, cid, "home", it, rid, rank)
            basket.append(it["id"])
            attrib[it["id"]] = {"slot": "home", "algo": it["algo"], "rec_id": rid, "rank": rank}
    clock.advance(rnd.uniform(10, 40))
    # 실제 담은 순서대로 담으며 장바구니 추천
    for pid in target:
        if pid in basket:
            continue
        basket.append(pid)
        items, rid = svc.serve_rec("cart", cid, lambda: svc.rec.for_basket(list(basket), customer_id=cid))
        if blog:
            import json
            blog.write(json.dumps({"customer_id": cid, "rec_id": rid, "basket": list(basket),
                                   "items": [[it["id"], it["algo"]] for it in items]}, ensure_ascii=False) + "\n")
        clock.advance(rnd.uniform(5, 20))
        for rank, it in enumerate(items, 1):
            if it["id"] in want and it["id"] not in basket:
                _click(svc, cid, "cart", it, rid, rank)
                basket.append(it["id"])
                attrib[it["id"]] = {"slot": "cart", "algo": it["algo"], "rec_id": rid, "rank": rank}
    # 주문 -> 로봇 상태 -> 완료 -> 수령
    clock.advance(rnd.uniform(10, 30))
    o = svc.place_order({pid: 1 for pid in basket}, customer_id=cid, rec_attrib=attrib)
    oid = o["order_id"]
    robot = [pid for pid in basket if _robot(pid)]
    staff = {pid: 1 for pid in basket if not _robot(pid)}
    total = len(robot)
    svc.handle_status({"order_id": oid, "state": "checking", "done": 0, "total": total})
    clock.advance(rnd.uniform(3, 6))
    got = {}
    for k, pid in enumerate(robot):              # 웹 화면 진행 상태만 (시간 · 성공은 로봇 기록에 남지 않음)
        svc.handle_status({"order_id": oid, "state": "picking", "current": pid, "done": k, "total": total,
                           "picked": dict(got)})
        got[pid] = 1
    svc.handle_status({"order_id": oid, "state": "done", "done": total, "total": total, "picked": got,
                       "staff_items": staff})
    clock.advance(rnd.uniform(120, 1200))           # 손님이 와서 QR 로 수령
    with svc.store.lock:
        svc.orders.claim(svc.orders.get(oid), clock())
    stats["replayed_orders"] += 1
    stats["clicks"] += len(attrib)
