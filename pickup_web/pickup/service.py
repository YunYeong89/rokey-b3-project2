"""서버 상태를 한데 묶는 곳: 재고(Store) + 주문(Orders) + 구매 이력(CustomerHistory) + 추천(Recommender) + 계정(Accounts) + 로봇
+ 분석 기록(Analytics: 주문·재고·로봇 상태를 분석용 테이블에 남김, 관리자 📊 분석 탭)

API(pickup/api)와 로봇 연결(pickup/robot.py)은 이 PickupService 하나만 받아서 사용합니다.
"""
import itertools
import secrets
import os
import threading

from .analytics import Analytics
from .planner import describe_ko, make_plan
from .catalog import split_items
from .auth import Accounts
from . import config
from .config import HISTORY_FILE, ORDERS_FILE, PICKUP_EXPIRE_MIN, REC_CART_MODE, RUNTIME
from .emergency_watch import EmergencyWatch
from .history import CustomerHistory
from .inventory import Store
from .orders import Orders, order_uid
from .photos import BagPhotos, new_token, normalize
from .recommender import Recommender
from .rec_lgbm import user_orders
from .skip_reasons import group as group_skipped

ACTIVE_STATES = ("checking", "picking", "need_choice")   # 로봇이 주문을 처리 중인 상태
PLAN_ASYNC = os.environ.get("PICKUP_PLAN_ASYNC", "1") != "0"   # 주문 응답 뒤에 계획 · /order (0 이면 응답 전에 — 테스트용)
# 완료 모드: 로봇 서버(/order_status) 없이, 잡기 서비스(팀원 코드) 응답으로 웹이 주문을 끝냄 (success → 수령 대기, 그 밖 → 오류)
COMPLETE_BY_SERVICE = os.environ.get("PICKUP_COMPLETE_BY_SERVICE", "0") == "1"


def _add(*dicts):
    """{id: 개수} 여러 개를 더함 (같은 상품이 로봇 · 직원 · 건너뜀에 나뉘어 있어도 합쳐서)"""
    out = {}
    for d in dicts:
        for pid, n in (d or {}).items():
            out[pid] = out.get(pid, 0) + int(n)
    return out


def handed(o):
    """손님이 실제로 받는 상품 {id: 개수} = 로봇이 담은 것 + 직원 준비 + 로봇이 건너뛰어 직원이 주는 것"""
    return _add(o.get("staff_items"), o.get("picked"), o.get("skipped"))


class BusyError(RuntimeError):
    """로봇이 다른 주문을 처리 중"""


class PickupService:
    def __init__(self, expire_min=PICKUP_EXPIRE_MIN):
        RUNTIME.mkdir(parents=True, exist_ok=True)
        self.store = Store()
        self.service_orders = {}     # 완료 모드: 잡기 서비스 응답을 기다리는 주문 {order_id: {items, plan}}
        self.accounts = Accounts()   # 로그인 계정·세션
        # 고객 구매 이력 (SQLite). DB 문제가 생겨도 주문·추천은 계속 동작하도록 hist() 로만 호출
        try:
            self.history = CustomerHistory(HISTORY_FILE)
        except Exception as e:
            print(f"[web] 구매 이력 DB 열기 실패 ({e}) -> 개인화 추천 없이 동작")
            self.history = None
        self.orders = Orders(ORDERS_FILE, expire_min, on_expired=self._on_expired, on_picked_up=self._on_picked_up)
        self.photos = BagPhotos()        # 봉투 '담긴 모습' 사진 (로봇 /order_photo). 실패해도 주문 · QR 은 그대로
        self._purge_photos()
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
        orders_fn = lambda cid: user_orders(self.history, cid)  # noqa: E731
        # REC_CART_MODE="bandit": 기본 추천기(첫 화면 · 비로그인 장바구니)는 A, 로그인 손님 장바구니는 밴딧이 팔을 고름
        self.rec = Recommender(stock_fn=self.store.stock,       # orders_fn: REC_HOME_MODEL="lgbm" 일 때만 씀
                               orders_fn=orders_fn, cart_mode="A" if REC_CART_MODE == "bandit" else None)
        self.bandit = self._make_bandit(orders_fn) if REC_CART_MODE == "bandit" else None
        self.robot = None   # robot.connect_robot() 이 채움 (RobotLink / MockRobot)
        self.last_status = {}            # 주문별 마지막 로봇 상태 (음성 주문이 결과를 물어볼 때)
        self.emergency = EmergencyWatch()  # 손 감지 일시정지 (/emergency/status): 손님 안내 · 직원 fault 배너
        self.bag_pending = {}            # 봉투 명령 req_id → {"event", "reply"}
        self.bag_ids = itertools.count(1)

    def _make_bandit(self, orders_fn):
        """장바구니 밴딧 (pickup/rec_bandit.py). 구매 이력 DB 가 없거나 실패하면 None (→ 장바구니 A)"""
        if self.history is None:
            print("[web] 구매 이력 DB 가 없어 장바구니 밴딧 없이 A 로 동작")
            return None
        try:
            from .rec_bandit import CartBandit, load_warm, make_arms
            recs, missing = make_arms(self.store.stock, orders_fn, lgbm=self.rec.lgbm, newitem=self.rec.newitem)
            return CartBandit(HISTORY_FILE, recs, orders_fn, missing=missing, warm=load_warm(),
                              source_fn=lambda: self.mode)
        except Exception as e:
            print(f"[web] 장바구니 밴딧 켜기 실패 ({type(e).__name__}: {e}) → A 로 동작")
            return None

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
        self._remove_photo(o)
        self.store.alert("warn", f"픽업 {o['pickup_code']} 만료 - 바구니 정리 필요")
        self.hist("set_status", order_uid(o), "expired")  # 안 가져간 주문은 재구매(R) 계산에서 뺌
        self.track("pickup_status", o, "expired")         # 안 가져간 주문은 매출에서도 뺌

    def _on_picked_up(self, o):
        self._remove_photo(o)
        self.hist("set_status", order_uid(o), "picked_up")
        self.track("pickup_status", o, "picked_up")

    def record_purchase(self, o):
        """로봇 담기 완료 -> 고객 구매 이력 저장 + 추천에서 담은 상품이면 '구매' 기록 (store.lock 안에서)"""
        bought = handed(o)  # 실제로 준비된 상품 (대체 상품 · 로봇이 건너뛰어 직원이 주는 상품 포함)
        if o.get("customer_id"):
            self.hist("record_order", o["customer_id"], o["order_id"], order_uid(o), bought, o.get("ready_at"))
        attrib = o.get("rec_attrib") or {}
        self.hist("log_events", [{**a, "customer_id": o.get("customer_id"), "product_id": pid, "event": "purchase",
                                  "order_id": o["order_id"], "source": self.mode}
                                 for pid, a in attrib.items() if pid in bought and a.get("slot")])

    # ------------------------------------------------------------ 추천
    def serve_rec(self, slot, customer_id, make, extra=None):
        """추천 만들기 + 노출 기록. 추천에서 오류가 나도 빈 목록으로 (웹은 계속 동작)
        extra: make() 가 채우는 dict (장바구니 밴딧의 arm · episode_id) → 노출 기록에 같이 남김"""
        try:
            with self.store.lock:
                items = make()
        except Exception as e:
            print(f"[web] 추천 실패 ({slot}): {e}")
            items = []
        rec_id = secrets.token_hex(4)  # 이 추천 묶음 id (클릭·구매 기록과 연결)
        tag = {k: extra[k] for k in ("arm", "episode_id") if k in extra} if extra else {}
        self.hist("log_events", [{"customer_id": customer_id, "rec_id": rec_id, "slot": slot, "algo": it["algo"],
                                  "product_id": it["id"], "rank": i + 1, "event": "impression", "source": self.mode,
                                  **tag}
                                 for i, it in enumerate(items)])
        return items, rec_id

    def serve_cart(self, customer_id, basket):
        """장바구니 추천 → (상품, rec_id, 팔 또는 None). 밴딧은 로그인 손님만 (비회원 · 밴딧 꺼짐 · 오류면 기존 A 그대로)"""
        def plain():
            return self.rec.for_basket(basket, customer_id=customer_id)
        if self.bandit is None or not customer_id:
            items, rec_id = self.serve_rec("cart", customer_id, plain)
            return items, rec_id, None
        tag = {}

        def make():
            try:
                items, info = self.bandit.serve(customer_id, basket)
            except Exception as e:                      # 밴딧 문제로 장바구니 추천이 멈추면 안 됨
                print(f"[web] 장바구니 밴딧 실패 ({type(e).__name__}: {e}) → A")
                return plain()
            tag.update(info)
            return items
        items, rec_id = self.serve_rec("cart", customer_id, make, extra=tag)
        return items, rec_id, tag.get("arm")

    def bandit_click(self, customer_id, rec_id, product_id):
        """장바구니 추천 클릭을 밴딧 세션에 반영 → {"arm", "episode_id"} (클릭 기록에 같이 남김) 또는 {}"""
        if self.bandit is None:
            return {}
        try:
            return self.bandit.click(customer_id, rec_id, product_id) or {}
        except Exception as e:
            print(f"[web] 밴딧 클릭 기록 실패: {e}")
            return {}

    def bandit_close(self, customer_id, reason="order"):
        """주문할 때 장바구니 밴딧 세션 마감 (학습). 실패해도 주문은 그대로"""
        if self.bandit is None or not customer_id:
            return False
        try:
            return self.bandit.close_customer(customer_id, reason)
        except Exception as e:
            print(f"[web] 밴딧 세션 마감 실패: {e}")
            return False

    # ------------------------------------------------------------ 주문 (손님 화면 · 음성 공통)
    plan_async = PLAN_ASYNC
    complete_by_service = COMPLETE_BY_SERVICE

    def place_order(self, items, customer_id=None, rec_attrib=None, source="web"):
        """주문을 만들어 로봇에 보냄 → 주문 dict. 잘못된 주문은 ValueError(메시지), 로봇이 바쁘면 BusyError"""
        items = {k: int(v) for k, v in items.items() if int(v) > 0}
        if not items:
            raise ValueError("담은 상품이 없어요")
        store, orders = self.store, self.orders

        def check():
            if store.status.get("state") in ACTIVE_STATES:
                raise BusyError("로봇이 다른 주문을 처리 중이에요. 잠시 후 다시 시도해 주세요")
            for pid, n in items.items():
                p = store.get(pid)
                if not p:
                    raise ValueError(f"없는 상품: {pid}")
                if not p.get("robot") and n > p["stock"]:  # 가상 상품은 카메라 확인이 없으므로 장부로 확인
                    raise ValueError(f"{p['name']} 재고가 부족해요 (남은 {p['stock']}개)")
        with store.lock:
            check()
            o = orders.new(items, customer_id=customer_id, rec_attrib=rec_attrib or {}, source=source, plan=None)
            shelf = {pid: store.get(pid)["stock"] for pid in items if store.get(pid).get("robot")}   # 장부 진열 재고 (가상 매대 맞춤용)
            oid = o["order_id"]
            self.track("order_created", o)   # 분석: 주문 시점 가격·수량 기록
            # 바로 '재고 확인 중' (손님 화면이 주문 직후 진행 창을 띄움). 이 상태라 계획을 만드는 동안 다른 주문은 BusyError
            store.status = {"order_id": oid, "state": "checking", "message": "담는 순서를 정하고 있어요",
                            "done": 0, "total": sum(split_items(items)[0].values())}
        self.bandit_close(customer_id)   # 장바구니 밴딧: 이 손님의 장바구니 세션 마감 (밴딧이 꺼져 있으면 아무것도 안 함)
        if self.plan_async:              # 담는 순서(LLM 최대 PLAN_TIMEOUT 초) → /order 발행은 뒤에서 — 주문 응답을 기다리게 하지 않음
            threading.Thread(target=self._plan_and_send, args=(oid, items, source, shelf), daemon=True).start()
        else:
            self._plan_and_send(oid, items, source, shelf)
        return o

    def _plan_and_send(self, oid, items, source, shelf):
        """담는 순서 + 팀원 잡기 키워드를 정해 주문 기록에 넣고 로봇에 보냄 (/order, 잡기 서비스)"""
        try:
            plan = make_plan(items)
        except Exception as e:           # 계획을 못 만들어도 주문은 보냄 (로봇 서버가 스스로 정함)
            print(f"[web] 주문 {oid} 담는 순서 계획 실패 ({type(e).__name__}: {e}) → 계획 없이 보냄")
            plan = None
        with self.store.lock:
            o = self.orders.get(oid)
            if o is not None:
                o["plan"] = plan
                self.orders.save()
            st = self.store.status
            if st.get("order_id") == oid and st.get("state") == "checking":
                st["message"] = "주문을 로봇에게 보냈어요"
        self._start_service_completion(oid, items, plan)     # (완료 모드) 응답을 기다릴 주문으로 먼저 등록 — 응답이 아주 빨라도 놓치지 않게
        if plan is not None:
            self.robot.send_order(oid, items, source, shelf, plan=plan)
        else:
            self.robot.send_order(oid, items, source, shelf)

    # ------------------------------------------------------------ 완료 모드 (PICKUP_COMPLETE_BY_SERVICE=1)
    def _service_mode(self):
        """완료 모드를 쓸지 — 잡기 서비스를 부르는 연결(RobotLink)일 때만 (MockRobot · 데모는 그 자체가 상태를 보냄)"""
        return self.complete_by_service and hasattr(self.robot, "keywords")

    def _start_service_completion(self, oid, items, plan):
        if not self._service_mode():
            return
        robot_items, staff = split_items(items)
        keywords = (plan or {}).get("keywords") or []
        caller = self.robot.keywords
        if robot_items and keywords and caller is not None and caller.enabled:
            with self.store.lock:
                self.service_orders[oid] = {"items": items, "plan": plan}
            self.handle_status({"order_id": oid, "state": "picking", "done": 0, "total": len(keywords),
                                "message": "잡기 코드가 상품을 잡고 있어요 — " + describe_ko(plan)})
            return
        if robot_items and keywords:                              # 잡기 서비스를 쓸 수 없음 (패키지 없음 · 꺼 둠)
            self.handle_status({"order_id": oid, "state": "error", "message": "잡기 서비스를 쓸 수 없어요 (rokey_interfaces · PICKUP_KEYWORDS_SERVICE 확인)"})
            return
        self.handle_status({"order_id": oid, "state": "done", "done": 0, "total": 0, "picked": {},   # 보낼 키워드 없음 → 직원 준비
                            "staff_items": {**staff, **robot_items}, "message": "직원이 준비할 상품이에요. 픽업대에서 가져가세요"})

    def _finish_service_order(self, oid, result):
        """잡기 서비스 응답 → 주문 끝 (ok: 키워드로 보낸 상품은 로봇이 잡음, 키워드 없던 상품은 직원 준비)"""
        with self.store.lock:
            job = self.service_orders.pop(oid, None)
        if job is None:
            return
        robot_items, staff = split_items(job["items"])
        if result["status"] != "ok":
            why = {"no_service": "잡기 서비스 연결 안 됨", "timeout": "잡기 코드 응답 없음", "failed": "잡기 실패"}.get(result["status"], "잡기 오류")
            self.handle_status({"order_id": oid, "state": "error", "message": f"{why}: {result['message']}"})
            return
        picked = {}
        for pid in job["plan"].get("sequence_ids") or []:
            picked[pid] = picked.get(pid, 0) + 1
        rest = {pid: n - picked.get(pid, 0) for pid, n in robot_items.items() if n - picked.get(pid, 0) > 0}
        self.handle_status({"order_id": oid, "state": "done", "done": sum(picked.values()), "total": sum(picked.values()),
                            "picked": picked, "staff_items": {**staff, **rest},
                            "message": "담기 완료! 픽업대에서 가져가세요" + (f" — 직원 준비: {', '.join(rest)}" if rest else "")})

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

    # ------------------------------------------------------------ 잡기 키워드 서비스 결과 (RobotLink → KeywordsCaller)
    def handle_keywords_result(self, oid, result):
        """주문 기록 keywords_call 에 남기고, 연결 안 됨 · 응답 없음 · 실패면 직원 화면 알림 (주문은 그대로 진행)"""
        service_mode = self._service_mode()
        with self.store.lock:
            o = self.orders.get(oid)
            if o is not None:
                o["keywords_call"] = result
                self.orders.save()
            if service_mode:
                pass                                              # 완료 모드: 아래 주문 오류가 알림을 남김
            elif result["status"] == "no_service":
                self.store.alert("warn", f"잡기 서비스 연결 안 됨 — 주문 {oid} 키워드를 보내지 못함 ({result['service']})")
            elif result["status"] != "ok":
                self.store.alert("warn", f"잡기 서비스 {result['status']}: 주문 {oid} — {result['message']}")
        if service_mode:
            self._finish_service_order(oid, result)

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
            # 로봇이 건너뛴 상품 [[id, 이유]] → {id: 개수}, {id: 손님 문구}. 원래 영어 이유는 skip_raw (직원 · 분석용)
            skipped, skip_reasons, skip_raw = group_skipped(st.get("skipped"))
            if state == "done" and prev.get("state") != "done" and first:
                # 재고는 done 때. 건너뛴 상품은 직원이 대신 전달하므로 직원 준비 상품과 같게 뺌
                store.apply_picked(_add(st.get("picked"), st.get("staff_items"), skipped), ref=uid)
            if state == "done" and skipped:
                st["robot_message"] = st.get("message", "")      # 로봇 원문 (분석 기록용)
                st["message"] = "일부 상품은 직원이 전달해요"
            if state == "done" and oid is not None:
                o = orders.mark_ready(oid, st.get("picked", {}), st.get("staff_items", {}), st.get("slot"),
                                      skipped, skip_reasons, skip_raw)
                st["pickup_code"] = o.get("pickup_code")
                if first and skipped:
                    names = ", ".join(f"{(store.get(p) or {}).get('name', p)} {n}개" for p, n in skipped.items())
                    store.alert("warn", f"픽업 {o.get('pickup_code')}: 로봇이 담지 못함 — {names} (직원이 전달)")
                self._attach_pending(o)   # 사진이 먼저 와 있었으면 (QR · 번호는 이미 발급됨)
                uid = order_uid(o)
                if first:  # 같은 done 이 또 와도 이력은 한 번만 (DB 에서도 order_uid 로 한 번 더 막음)
                    self.record_purchase(o)
                    self.track("order_done", o)   # 판매 기록 (분석 DB 도 order_uid 로 한 번 더 막음)
            if state in ("done", "cancelled", "error") and oid is not None:
                self.emergency.order_ended(oid)   # 손 감지 안내 · fault 배너 해제
            if state in ("cancelled", "error") and oid is not None:
                orders.finish(oid, state, st.get("message", ""))
                self.photos.drop(oid)
                if cur and cur["status"] == state:
                    self.track("order_failed", cur, state, st.get("message", ""))
            self.track("robot_status", st, uid)
            if state == "error":
                store.alert("error", f"로봇 오류: {st.get('message', '')}")
        if auto_choice:
            self.robot.send_choice({"order_id": oid, "choice": "partial", "substitute": None})

    def handle_emergency(self, msg):
        """원준 emergency 노드의 /emergency/status (RobotLink, MockRobot 이 호출, 초당 20번).
        PICKUP_EMERGENCY_TOPIC=off 면 무시. fault 가 새로 시작되면 직원 알림 목록에도 한 줄 (배너는 fault_banner)"""
        if config.EMERGENCY_TOPIC == "off":
            return
        started = self.emergency.update(msg)
        if started is not None:
            with self.store.lock:
                banner = self.emergency.fault_banner(self.store.status)
                if banner:
                    self.store.alert("error", banner["text"])
                    print(f"[web] {banner['text']} ({(msg or {}).get('reason', '')})")

    # ------------------------------------------------------------ 봉투 사진 (부가 기능: 예외를 밖으로 내지 않음)
    def handle_photo(self, oid, data):
        """로봇의 /order_photo (RobotLink, MockRobot). done 전이면 기다렸다가 붙이고, 수령 대기면 바로 저장. 붙였거나
        기다리면 True"""
        try:
            oid = int(oid)
            jpeg = normalize(data)
        except Exception as e:
            print(f"[web] 봉투 사진 버림 (주문 {oid}): {e}")
            return False
        try:
            with self.store.lock:
                o = self.orders.get(oid)
                if o is None or o["status"] == "in_progress":    # done 이 아직 안 옴 (기록에 없는 주문도 done 때 만들어짐)
                    self.photos.hold(oid, jpeg)
                    return True
                if o["status"] == "ready_for_pickup":
                    return self._save_photo(o, jpeg)
                print(f"[web] 봉투 사진 버림: 주문 {oid} 은 이미 {o['status']}")
                return False
        except Exception as e:
            print(f"[web] 봉투 사진 처리 실패 (주문 {oid}): {e}")
            return False

    def _save_photo(self, o, jpeg):
        """(store.lock 안에서) 파일 저장 + 주문에 photo_token"""
        try:
            token = o.get("photo_token") or new_token()
            self.photos.write(token, jpeg)
            self.orders.set_photo(o, token)
            print(f"[web] 봉투 사진 저장: 주문 {o['order_id']} ({len(jpeg) // 1024} KB)")
            return True
        except Exception as e:
            print(f"[web] 봉투 사진 저장 실패 (주문 {o.get('order_id')}): {e}")
            return False

    def _attach_pending(self, o):
        """(store.lock 안에서) done 때: 먼저 와서 기다리던 사진이 있으면 붙임"""
        try:
            if o.get("status") == "ready_for_pickup":
                jpeg = self.photos.take(o["order_id"])
                if jpeg is not None:
                    self._save_photo(o, jpeg)
        except Exception as e:
            print(f"[web] 봉투 사진 붙이기 실패: {e}")

    def _remove_photo(self, o):
        """(store.lock 안에서) 수령 · 만료: 사진 파일과 token 삭제"""
        try:
            self.photos.drop(o["order_id"])
            token = self.orders.clear_photo(o)
            if token:
                self.photos.delete(token)
        except Exception as e:
            print(f"[web] 봉투 사진 삭제 실패 (주문 {o.get('order_id')}): {e}")

    def _purge_photos(self):
        """서버 시작: 수령 대기 주문의 사진만 남기고 나머지 파일 · token 정리"""
        try:
            keep = set()
            for o in self.orders.orders.values():
                if not o.get("photo_token"):
                    continue
                path = self.photos.path(o["photo_token"])
                if o["status"] == "ready_for_pickup" and path is not None and path.exists():
                    keep.add(o["photo_token"])
                else:
                    self.orders.clear_photo(o)
            n = self.photos.purge(keep)
            if n:
                print(f"[web] 지난 봉투 사진 {n}개 정리")
        except Exception as e:
            print(f"[web] 봉투 사진 정리 실패: {e}")

    def handle_vision(self, counts):
        """로봇의 /vision_count"""
        with self.store.lock:
            self.store.on_vision(counts)
