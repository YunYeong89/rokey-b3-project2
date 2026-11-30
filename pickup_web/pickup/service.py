"""서버 상태를 한데 묶는 곳: 재고(Store) + 주문(Orders) + 구매 이력(CustomerHistory) + 추천(Recommender) + 계정(Accounts) + 로봇
+ 분석 기록(Analytics: 주문·재고·로봇 상태를 분석용 테이블에 남김, 관리자 📊 분석 탭)

API(pickup/api)와 로봇 연결(pickup/robot.py)은 이 PickupService 하나만 받아서 사용합니다.
"""
import itertools
import secrets
import threading

from .analytics import Analytics
from .catalog import split_items
from .auth import Accounts
from .config import HISTORY_FILE, ORDERS_FILE, PICKUP_EXPIRE_MIN, RUNTIME
from .history import CustomerHistory
from .inventory import Store
from .orders import Orders, order_uid
from .recommender import Recommender
from .rec_lgbm import user_orders

ACTIVE_STATES = ("checking", "picking", "need_choice")   # 로봇이 주문을 처리 중인 상태


class BusyError(RuntimeError):
    """로봇이 다른 주문을 처리 중"""


class PickupService:
    def __init__(self, expire_min=PICKUP_EXPIRE_MIN):
        RUNTIME.mkdir(parents=True, exist_ok=True)
        self.store = Store()
        self.accounts = Accounts()   # 로그인 계정·세션
        # 고객 구매 이력 (SQLite). DB 문제가 생겨도 주문·추천은 계속 동작하도록 hist() 로만 호출
        try:
            self.history = CustomerHistory(HISTORY_FILE)
        except Exception as e:
            print(f"[web] 구매 이력 DB 열기 실패 ({e}) -> 개인화 추천 없이 동작")
            self.history = None
        self.orders = Orders(ORDERS_FILE, expire_min, on_expired=self._on_expired, on_picked_up=self._on_picked_up)
        # 분석 기록 (같은 SQLite 파일에 테이블 추가). 실패해도 주문·로봇은 그대로 동작하도록 track() 으로만 호출
        try:
            self.analytics = Analytics(HISTORY_FILE, self.store, source_fn=lambda: self.mode)
        except Exception as e:
            print(f"[web] 분석 DB 열기 실패 ({e}) -> 분석 기록 없이 동작")
            self.analytics = None
        self.store.on_change = lambda p, kind, shelf, wh, ref, note: self.track(
            "inventory_change", p, kind, shelf, wh, ref, note)
        self.track("startup", self.store.products, self.orders.orders)
        # 추천: 재고는 store 의 실시간 값 사용 (store.lock 을 잡은 상태에서 호출)
        self.rec = Recommender(stock_fn=self.store.stock,       # orders_fn: REC_HOME_MODEL="lgbm" 일 때만 씀
                               orders_fn=lambda cid: user_orders(self.history, cid))
        self.robot = None   # robot.connect_robot() 이 채움 (RobotLink / MockRobot)
        self.last_status = {}            # 주문별 마지막 로봇 상태 (음성 주문이 결과를 물어볼 때)
        self.bag_pending = {}            # 봉투 명령 req_id → {"event", "reply"}
        self.bag_ids = itertools.count(1)

    @property
    def mode(self):
        return getattr(self.robot, "mode", "robot")

    # ------------------------------------------------------------ 분석 기록
    def track(self, method, *args, **kw):
        """Analytics 기록 호출. 분석 DB 가 없거나 오류가 나도 None (주문·로봇 처리는 계속)"""
        if self.analytics is None:
            return None
        try:
            return getattr(self.analytics, method)(*args, **kw)
        except Exception as e:
            print(f"[web] 분석 기록 {method} 실패: {e}")
            return None

    # ------------------------------------------------------------ 구매 이력
    def hist(self, method, *args, **kw):
        """CustomerHistory 호출. DB 가 없거나 오류가 나면 None"""
        if self.history is None:
            return None
        try:
            return getattr(self.history, method)(*args, **kw)
        except Exception as e:
            print(f"[web] 구매 이력 {method} 실패: {e}")
            return None

    def _on_expired(self, o):
        self.store.alert("warn", f"픽업 {o['pickup_code']} 만료 - 바구니 정리 필요")
        self.hist("set_status", order_uid(o), "expired")  # 안 가져간 주문은 재구매(R) 계산에서 뺌
        self.track("pickup_status", o, "expired")         # 안 가져간 주문은 매출에서도 뺌

    def _on_picked_up(self, o):
        self.hist("set_status", order_uid(o), "picked_up")
        self.track("pickup_status", o, "picked_up")

    def record_purchase(self, o):
        """로봇 담기 완료 -> 고객 구매 이력 저장 + 추천에서 담은 상품이면 '구매' 기록 (store.lock 안에서)"""
        bought = {**o.get("staff_items", {}), **o.get("picked", {})}  # 실제로 준비된 상품 (대체 상품 포함)
        if o.get("customer_id"):
            self.hist("record_order", o["customer_id"], o["order_id"], order_uid(o), bought, o.get("ready_at"))
        attrib = o.get("rec_attrib") or {}
        self.hist("log_events", [{**a, "customer_id": o.get("customer_id"), "product_id": pid, "event": "purchase",
                                  "order_id": o["order_id"], "source": self.mode}
                                 for pid, a in attrib.items() if pid in bought and a.get("slot")])

    # ------------------------------------------------------------ 추천
    def serve_rec(self, slot, customer_id, make):
        """추천 만들기 + 노출 기록. 추천에서 오류가 나도 빈 목록으로 (웹은 계속 동작)"""
        try:
            with self.store.lock:
                items = make()
        except Exception as e:
            print(f"[web] 추천 실패 ({slot}): {e}")
            items = []
        rec_id = secrets.token_hex(4)  # 이 추천 묶음 id (클릭·구매 기록과 연결)
        self.hist("log_events", [{"customer_id": customer_id, "rec_id": rec_id, "slot": slot, "algo": it["algo"],
                                  "product_id": it["id"], "rank": i + 1, "event": "impression", "source": self.mode}
                                 for i, it in enumerate(items)])
        return items, rec_id

    # ------------------------------------------------------------ 주문 (손님 화면 · 음성 공통)
    def place_order(self, items, customer_id=None, rec_attrib=None, source="web"):
        """주문을 만들어 로봇에 보냄 → 주문 dict. 잘못된 주문은 ValueError(메시지), 로봇이 바쁘면 BusyError"""
        items = {k: int(v) for k, v in items.items() if int(v) > 0}
        if not items:
            raise ValueError("담은 상품이 없어요")
        store, orders = self.store, self.orders
        with store.lock:
            if store.status.get("state") in ACTIVE_STATES:
                raise BusyError("로봇이 다른 주문을 처리 중이에요. 잠시 후 다시 시도해 주세요")
            for pid, n in items.items():
                p = store.get(pid)
                if not p:
                    raise ValueError(f"없는 상품: {pid}")
                if not p.get("robot") and n > p["stock"]:  # 가상 상품은 카메라 확인이 없으므로 장부로 확인
                    raise ValueError(f"{p['name']} 재고가 부족해요 (남은 {p['stock']}개)")
            o = orders.new(items, customer_id=customer_id, rec_attrib=rec_attrib or {}, source=source)
            shelf = {pid: store.get(pid)["stock"] for pid in items if store.get(pid).get("robot")}   # 장부 진열 재고 (가상 매대 맞춤용)
            oid = o["order_id"]
            self.track("order_created", o)   # 분석: 주문 시점 가격·수량 기록
            store.status = {"order_id": oid, "state": "checking", "message": "주문을 로봇에게 보냈어요",
                            "done": 0, "total": sum(split_items(items)[0].values())}
        self.robot.send_order(oid, items, source, shelf)
        return o

    # ------------------------------------------------------------ 봉투 명령 (음성 "빼줘" · "새 봉투")
    def bag_command(self, cmd, pid=None, count=1, timeout=300.0):
        """로봇 서버에 봉투 명령을 보내고 답을 기다림 → 답 dict (시간 초과면 ok False)"""
        req_id = next(self.bag_ids)
        wait = {"event": threading.Event(), "reply": None, "pid": pid}
        self.bag_pending[req_id] = wait
        self.robot.send_bag({"req_id": req_id, "cmd": cmd, "pid": pid, "count": int(count)})
        try:
            if not wait["event"].wait(timeout):
                return {"ok": False, "cmd": cmd, "error": "로봇 서버가 답하지 않아요 (시간 초과)"}
            return wait["reply"]
        finally:
            self.bag_pending.pop(req_id, None)

    def handle_bag_status(self, st):
        """로봇의 /bag_status. 봉투에서 꺼낸 상품은 창고 재고로 되돌리고 직원 알림"""
        if st.get("cmd") == "remove" and st.get("removed"):
            pid = st.get("pid") or (self.bag_pending.get(st.get("req_id")) or {}).get("pid")
            with self.store.lock:
                p = self.store.get(pid or "")
                if p is not None:
                    self.store.restock(p["id"], int(st["removed"]), "receive")
                    self.store.alert("warn", f"음성 빼기: {p['name']} {st['removed']}개를 봉투에서 꺼내 내려놓는 곳에 둠 — 직원이 매대에 다시 진열")
        wait = self.bag_pending.get(st.get("req_id"))
        if wait is not None:
            wait["reply"] = st
            wait["event"].set()

    # ------------------------------------------------------------ 로봇 -> 웹
    def handle_status(self, st):
        """로봇의 /order_status (RobotLink, MockRobot 이 호출)"""
        store, orders = self.store, self.orders
        with store.lock:
            prev = store.status
            store.status = st
            state = st.get("state")
            oid = st.get("order_id")
            cur = orders.get(oid) if oid is not None else None
            uid = order_uid(cur) if cur else None
            if oid is not None:
                self.last_status[oid] = st
            auto_choice = False
            if state == "need_choice" and st.get("shortage"):
                # 대체 상품은 추천기(our_recs.json substitute + 현재 재고)로 결정
                subs = self.rec.substitute(st["shortage"]["id"])
                st["substitute"] = subs[0] if subs else None
                auto_choice = (cur or {}).get("source") == "voice"   # 음성 주문은 고를 화면이 없음 → 있는 만큼만
                sh = st["shortage"]
                if prev.get("state") != "need_choice" or prev.get("shortage") != sh:  # 같은 부족 알림이 또 오면 한 번만
                    self.track("shortage", sh["id"], sh.get("want", 0), sh.get("have", 0), uid)
            # 이 주문의 첫 done 인지 (주문 기록 기준). 같은 done 이 다른 상태를 사이에 두고 또 와도 재고·판매는 한 번만
            first = (cur or {}).get("status", "in_progress") == "in_progress"
            if state == "done" and prev.get("state") != "done" and first:
                store.apply_picked({**st.get("picked", {}), **st.get("staff_items", {})}, ref=uid)
            if state == "done" and oid is not None:
                o = orders.mark_ready(oid, st.get("picked", {}), st.get("staff_items", {}))
                st["pickup_code"] = o.get("pickup_code")
                uid = order_uid(o)
                if first:  # 같은 done 이 또 와도 이력은 한 번만 (DB 에서도 order_uid 로 한 번 더 막음)
                    self.record_purchase(o)
                    self.track("order_done", o)   # 판매 기록 (분석 DB 도 order_uid 로 한 번 더 막음)
            if state in ("cancelled", "error") and oid is not None:
                orders.finish(oid, state, st.get("message", ""))
                if cur and cur["status"] == state:
                    self.track("order_failed", cur, state, st.get("message", ""))
            self.track("robot_status", st, uid)
            if state == "error":
                store.alert("error", f"로봇 오류: {st.get('message', '')}")
        if auto_choice:
            self.robot.send_choice({"order_id": oid, "choice": "partial", "substitute": None})

    def handle_vision(self, counts):
        """로봇의 /vision_count"""
        with self.store.lock:
            self.store.on_vision(counts)
