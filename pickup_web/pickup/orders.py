"""주문·픽업 기록 (data/runtime/orders.json)

status: in_progress(로봇 작업 중) -> ready_for_pickup -> picked_up / expired
        (로봇이 취소·오류를 보내면 cancelled / error)
QR 내용: QR_PREFIX + pickup_token  (order_id 는 넣지 않음)
봉투 사진: photo_token (수령 대기 중에만 있음, 파일은 pickup/photos.py · 수령 · 만료 때 지움)
"""
import hashlib
import json
import re
import secrets
import time

from .config import PICKUP_EXPIRE_MIN, PICKUP_LETTER


def check_code(token):
    """QR 이 안 될 때 쓰는 확인용 4자리 (pickup_token 에서 만듦)"""
    return f"{int(hashlib.sha256(token.encode()).hexdigest(), 16) % 10000:04d}"


def normalize_code(text):
    """'a17', 'A-017', ' A 17 ' -> 'A-017'"""
    m = re.fullmatch(r"\s*([A-Za-z])\s*-?\s*(\d{1,3})\s*", text or "")
    return f"{m.group(1).upper()}-{int(m.group(2)):03d}" if m else (text or "").strip().upper()


def _slot(v):
    """로봇 order_status 의 slot (1, "2" …) -> 1 / 2, 없거나 이상하면 None"""
    try:
        return int(v) if v not in (None, "") and int(v) > 0 else None
    except (TypeError, ValueError):
        return None


def order_uid(o):
    """구매 이력에서 주문 하나를 구분하는 값 (예전 기록에는 uid 가 없어서 만들어 씀)"""
    return o.get("uid") or f"{o['order_id']}-{int(o['created_at'])}"


class Orders:
    """항상 store.lock 을 잡은 상태에서 사용.
    on_expired(o), on_picked_up(o): 만료·수령 때 부르는 콜백 (직원 알림, 구매 이력 상태 반영)"""

    def __init__(self, path, expire_min=PICKUP_EXPIRE_MIN, on_expired=None, on_picked_up=None):
        self.path = path
        self.expire_min = expire_min
        self.on_expired = on_expired or (lambda o: None)
        self.on_picked_up = on_picked_up or (lambda o: None)
        self.next_id = 1
        self.next_code = 1
        self.orders = {}  # order_id(int) -> dict
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.next_id = saved.get("next_id", 1)
                self.next_code = saved.get("next_code", 1)
                self.orders = {int(k): v for k, v in saved.get("orders", {}).items()}
            except Exception as e:
                print(f"[web] {path.name} 읽기 실패 ({e}) -> 빈 기록으로 시작")
        self.next_id = max([self.next_id, *[oid + 1 for oid in self.orders]])
        for o in self.orders.values():  # 서버가 꺼질 때 담는 중이던 주문은 이어서 처리할 수 없음
            if o["status"] == "in_progress":
                o.update(status="error", message="서버가 다시 켜져서 주문이 중단되었어요")
        self.by_token = {o["pickup_token"]: o for o in self.orders.values() if o.get("pickup_token")}
        self.by_photo = {o["photo_token"]: o for o in self.orders.values() if o.get("photo_token")}
        self.save()

    def save(self):
        data = {"next_id": self.next_id, "next_code": self.next_code,
                "orders": {str(k): v for k, v in self.orders.items()}}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)  # 쓰는 도중 꺼져도 파일이 깨지지 않게

    def get(self, oid):
        return self.orders.get(oid)

    def new(self, items, oid=None, customer_id=None, rec_attrib=None, source="web", plan=None):
        if oid is None:
            oid = self.next_id
        self.next_id = max(self.next_id, oid + 1)
        self.orders[oid] = {
            "order_id": oid, "uid": secrets.token_hex(6), "client_secret": secrets.token_urlsafe(16),
            "customer_id": customer_id, "rec_attrib": rec_attrib or {},  # 추천에서 담은 상품 {pid: {slot, algo, rec_id, rank}}
            "source": source,                                              # web(손님 화면) / voice(음성 주문)
            "plan": plan,                                                  # 담는 순서 · 팀원 잡기 키워드 (pickup/planner.py, 없으면 로봇이 정함)
            "pickup_code": None, "pickup_token": None, "items": items, "picked": {}, "staff_items": {},
            "skipped": {}, "skip_reasons": {},
            "status": "in_progress", "message": "", "created_at": time.time(),
            "ready_at": None, "picked_up_at": None, "expires_at": None}
        self.save()
        return self.orders[oid]

    def _new_code(self):
        in_use = {o["pickup_code"] for o in self.orders.values() if o["status"] == "ready_for_pickup"}
        for _ in range(999):
            code = f"{PICKUP_LETTER}-{self.next_code:03d}"
            self.next_code = self.next_code % 999 + 1
            if code not in in_use:
                return code
        raise RuntimeError("남은 픽업 번호가 없어요")

    def mark_ready(self, oid, picked, staff_items, slot=None, skipped=None, skip_reasons=None, skip_raw=None):
        """로봇 done -> 픽업 번호·token 발급, ready_for_pickup. slot: 로봇이 바구니를 둔 가져가는 구역 (1 / 2)
        skipped {id: 개수} · skip_reasons {id: 손님 문구} · skip_raw [[id, 로봇 이유]]: 로봇이 건너뛴 상품
        (pickup/skip_reasons.group, 직원이 대신 전달). 이미 처리한 주문이면 그대로 (같은 done 이 또 와도 한 번만)"""
        o = self.orders.get(oid)
        if o is None:  # 기록에 없는 주문(서버 재시작 전에 로봇이 받은 주문 등)도 픽업은 되게
            o = self.new({**(skipped or {}), **staff_items, **picked}, oid)
        if o["status"] != "in_progress":
            return o
        now = time.time()
        o["pickup_token"] = secrets.token_urlsafe(16)
        o.update(pickup_code=self._new_code(), picked=picked, staff_items=staff_items, slot=_slot(slot),
                 skipped=dict(skipped or {}), skip_reasons=dict(skip_reasons or {}), skip_raw=list(skip_raw or []),
                 status="ready_for_pickup", ready_at=now, expires_at=now + self.expire_min * 60)
        self.by_token[o["pickup_token"]] = o
        self.save()
        return o

    def set_photo(self, o, token):
        """봉투 사진 token 을 붙임 (예전 token 이 있으면 바꿈)"""
        self.by_photo.pop(o.get("photo_token"), None)
        o["photo_token"] = token
        self.by_photo[token] = o
        self.save()

    def clear_photo(self, o):
        """사진 token 을 지우고 그 token 을 돌려줌 (없으면 None) — 파일 삭제는 부르는 쪽에서"""
        token = o.get("photo_token")
        if token:
            self.by_photo.pop(token, None)
            o["photo_token"] = None
            self.save()
        return token

    def finish(self, oid, status, message=""):
        o = self.orders.get(oid)
        if o and o["status"] == "in_progress":
            o.update(status=status, message=message)
            self.save()

    def sweep(self, now):
        """만료 시간이 지난 수령 대기 주문 -> expired"""
        changed = False
        for o in self.orders.values():
            if o["status"] == "ready_for_pickup" and now >= o["expires_at"]:
                o["status"] = "expired"
                self.on_expired(o)
                changed = True
        if changed:
            self.save()

    def find_code(self, code):
        """픽업 번호로 찾기 (번호는 돌려 쓰므로 수령 대기 중인 것 우선, 없으면 가장 최근 것)"""
        cands = [o for o in self.orders.values() if o.get("pickup_code") == code]
        cands.sort(key=lambda o: (o["status"] == "ready_for_pickup", o["ready_at"] or 0))
        return cands[-1] if cands else None

    def claim(self, o, now):
        """수령 처리. 성공하면 None, 실패하면 reason 코드"""
        if o is None or o["status"] in ("cancelled", "error"):
            return "unknown"
        if o["status"] == "picked_up":
            return "already_picked"
        if o["status"] == "expired" or (o["expires_at"] and now >= o["expires_at"]):
            return "expired"
        if o["status"] != "ready_for_pickup":
            return "not_ready"
        o.update(status="picked_up", picked_up_at=now)
        self.save()
        self.on_picked_up(o)
        return None

    def waiting(self, now, expired_show_min):
        """직원 화면용: 수령 대기 + 최근 expired_show_min 분 안에 만료된 주문"""
        rows = [o for o in self.orders.values()
                if o["status"] == "ready_for_pickup"
                or (o["status"] == "expired" and now - o["expires_at"] < expired_show_min * 60)]
        rows.sort(key=lambda o: (o["status"] != "ready_for_pickup", o["ready_at"]))
        return rows

    @staticmethod
    def view(o, now):
        """손님 / 키오스크에 보여 줄 내용 (pickup_token, client_secret 등은 빼고)"""
        out = {k: v for k, v in o.items()
               if k not in ("pickup_token", "client_secret", "uid", "rec_attrib", "photo_token", "skip_raw")}
        out["check"] = check_code(o["pickup_token"]) if o.get("pickup_token") else None
        out["now"] = now
        return out
