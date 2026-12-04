"""🛒 반출 감시 탭 (관리자만): ../basket_guard 의 상태 · 영상 · 명령 중계 (pickup/guard.py)"""
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from .auth import _token, require_admin
from .schemas import GuardCmdReq

OFFLINE = "반출 감시 프로그램이 꺼져 있어요"


def build(svc):
    guard = svc.guard
    r = APIRouter(prefix="/api/guard")

    def admin_q(request: Request, t: str = ""):
        """<img src> 는 Authorization 헤더를 못 보내서 ?t=<token> 도 받음 (영상 · 스냅샷)"""
        user = svc.accounts.user(_token(request) or t)
        if user is None:
            raise HTTPException(401, "로그인이 필요해요")
        if user["role"] != "admin":
            raise HTTPException(403, "관리자만 볼 수 있어요")
        return user

    @r.get("/status", dependencies=[Depends(require_admin)])
    def status():
        return guard.status()

    @r.post("/command", dependencies=[Depends(require_admin)])
    def command(req: GuardCmdReq):
        kw = {"reset": {}, "test_alarm": {}, "mute": {"value": req.value},
              "authorize": {"code": "WEB-TEST", "source": "웹 관리자"}}.get(req.cmd)
        if kw is None:
            raise HTTPException(400, f"모르는 명령: {req.cmd}")
        try:
            return guard.command(req.cmd, **kw)
        except Exception:
            raise HTTPException(503, OFFLINE)

    @r.post("/start", dependencies=[Depends(require_admin)])
    def start():
        try:
            return {"ok": True, "result": guard.start()}
        except Exception as e:
            raise HTTPException(500, f"감시 프로그램을 켜지 못했어요: {e}")

    @r.post("/stop", dependencies=[Depends(require_admin)])
    def stop():
        return {"ok": True, "result": guard.stop()}

    @r.get("/stream", dependencies=[Depends(admin_q)])
    def stream():
        try:
            up = guard.open_stream()
        except Exception:
            raise HTTPException(503, OFFLINE)

        def chunks():
            try:
                while True:
                    data = up.read1(65536)
                    if not data:
                        break
                    yield data
            finally:
                up.close()
        return StreamingResponse(chunks(), media_type=up.headers.get("Content-Type"),
                                 headers={"Cache-Control": "no-store"})

    @r.get("/alarm.jpg", dependencies=[Depends(admin_q)])
    def alarm_jpg():
        try:
            return Response(guard.image("alarm.jpg"), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        except Exception:
            raise HTTPException(404, "경보 스냅샷이 없어요")

    return r
