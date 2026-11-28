"""음성 주문 (LLM_sam3/main.py --web) — 음성으로 한 주문도 웹 주문으로 기록되고 같은 로봇 서버로 간다

  POST /api/voice/order {items: {pid: 개수}}      → {order_id}   (로봇이 바쁘면 409)
  GET  /api/voice/order/{order_id}                → {status, state, message, done, total, picked, skipped, in_bag, plan}
  POST /api/voice/bag {cmd, pid, count}           → 로봇 서버 답 (cmd: remove · new_bag · clear_returned · status)
       remove 로 꺼낸 상품은 창고 재고로 되돌리고 직원 알림
음성 주문은 재고가 부족하면 손님 선택 대신 '있는 만큼만' 담는다.
"""
from fastapi import APIRouter, HTTPException

from ..service import BusyError
from .schemas import VoiceBagReq, VoiceOrderReq


def build(svc):
    r = APIRouter()

    @r.post("/api/voice/order")
    def voice_order(req: VoiceOrderReq):
        try:
            o = svc.place_order(req.items, source="voice")
        except BusyError as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"order_id": o["order_id"]}

    @r.get("/api/voice/order/{order_id}")
    def voice_order_status(order_id: int):
        with svc.store.lock:
            o = svc.orders.get(order_id)
            if o is None or o.get("source") != "voice":
                raise HTTPException(404, "음성 주문이 아니에요")
            st = svc.last_status.get(order_id, {})
            return {"order_id": order_id, "status": o["status"], "state": st.get("state"), "message": st.get("message", ""),
                    "done": st.get("done", 0), "total": st.get("total", 0), "picked": st.get("picked", o.get("picked", {})),
                    "skipped": st.get("skipped", []), "in_bag": st.get("in_bag"), "plan": st.get("plan"),
                    "pickup_code": o.get("pickup_code")}

    @r.post("/api/voice/bag")
    def voice_bag(req: VoiceBagReq):
        if req.cmd not in ("remove", "new_bag", "clear_returned", "status"):
            raise HTTPException(400, f"모르는 명령: {req.cmd}")
        if req.cmd == "remove" and not req.pid:
            raise HTTPException(400, "뺄 상품(pid)이 없어요")
        with svc.store.lock:
            if svc.store.status.get("state") in ("checking", "picking", "need_choice"):
                raise HTTPException(409, "로봇이 주문을 처리 중이에요. 잠시 후 다시 시도해 주세요")
        return svc.bag_command(req.cmd, req.pid, req.count)

    return r
