"""손님 주문: 상품 목록, 주문, 로봇 진행 상황, 재고 부족 시 선택"""
from fastapi import APIRouter, Depends, HTTPException

from ..catalog import with_image
from ..history import clean_customer_id
from ..service import BusyError
from .auth import current_user
from .schemas import ChoiceReq, OrderReq


def build(svc):
    r = APIRouter()
    store = svc.store

    @r.get("/api/products")
    def products():
        with store.lock:
            products = [with_image(p) for p in store.products]   # image: 사진이 있는 상품만
        return {"products": products, "mode": svc.mode}

    @r.post("/api/order")
    def order(req: OrderReq, user=Depends(current_user)):
        items = {k: v for k, v in req.items.items() if v > 0}
        customer_id = clean_customer_id(user["username"]) if user else None  # 비회원이면 None
        attrib = {pid: {k: a.get(k) for k in ("slot", "algo", "rec_id", "rank")}
                  for pid, a in (req.rec_attrib or {}).items() if pid in items and isinstance(a, dict)}
        try:
            o = svc.place_order(items, customer_id=customer_id, rec_attrib=attrib)
        except BusyError as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        # client_secret: 이 주문의 진행 상황·QR 을 볼 수 있는 열쇠 (손님 브라우저에만 저장)
        return {"order_id": o["order_id"], "client_secret": o["client_secret"]}

    @r.get("/api/status")
    def status():
        with store.lock:
            return store.status

    @r.post("/api/choice")
    def choice(req: ChoiceReq):
        with store.lock:
            oid = store.status.get("order_id")
        svc.robot.send_choice({"order_id": oid, "choice": req.choice, "substitute": req.substitute})
        return {"ok": True}

    return r
