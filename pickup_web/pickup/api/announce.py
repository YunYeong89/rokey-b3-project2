"""키오스크 안내 음성 API (pickup/announce.py 의 HUB)

  GET  /api/announce/audio/{key}.mp3?basket=N   만든 mp3 (없으면 404 → 키오스크가 speechSynthesis 로 대신)
  GET  /api/announce/messages                   키별 문구 · 경고 여부 · 칸 필요 여부 · mp3 준비 상태
  GET  /api/announce/stream                     키오스크용 SSE: {id, key, params, at, warning, text}
                                                재연결(Last-Event-ID) 때는 ANNOUNCE_EVENT_TTL 초 안의 것만 다시 보냄
  POST /api/announce/test {key}                 관리자 시험용: 이벤트 하나 보내기 (예: {"key": "warn_no_qr"})

인증: 키오스크 화면(/kiosk)과 수령 API 처럼 로그인 없음 (이벤트에는 키 · 칸 번호 · 문구만). 시험 API 만 관리자.
PICKUP_ANNOUNCE=0 이면 audio 404, stream 204 (EventSource 가 다시 연결하지 않음), test 409.
"""
import asyncio
import json
import re
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from .. import announce as announce_mod
from .auth import require_admin

POLL_SEC = 0.25        # 새 이벤트 확인 간격
PING_SEC = 15          # 연결 유지 (프록시 · 브라우저가 끊지 않게)
KEY_RE = re.compile(r"^[a-z_]{1,32}$")


class AnnounceTestReq(BaseModel):
    key: str
    basket: Optional[int] = None


def build(svc, hub=None):
    r = APIRouter()

    def H():
        return hub or announce_mod.HUB    # 테스트가 HUB 를 바꿔 끼울 수 있게 매번 찾음

    @r.get("/api/announce/messages")
    def messages():
        return H().public_messages()

    @r.get("/api/announce/audio/{key}.mp3")
    def audio(key: str, basket: Optional[int] = None):
        path = H().audio_path(key, basket) if KEY_RE.match(key) else None
        if path is None:
            raise HTTPException(404, "안내 음성 파일이 없어요")
        return FileResponse(path, media_type="audio/mpeg", headers={"Cache-Control": "no-cache"})

    @r.get("/api/announce/stream")
    async def stream(request: Request):
        h = H()
        if not h.enabled:
            return Response(status_code=204)
        try:
            after = int(request.headers.get("last-event-id") or request.query_params.get("after") or -1)
        except ValueError:
            after = -1
        if after < 0:
            after = h.last_id                 # 처음 연결: 지난 안내는 재생하지 않음

        async def gen():
            nonlocal after
            yield "retry: 2000\n\n"
            last_ping = time.monotonic()
            while True:
                if await request.is_disconnected():
                    return
                for ev in h.pending(after):
                    after = ev["id"]
                    yield f"id: {ev['id']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                if time.monotonic() - last_ping >= PING_SEC:
                    last_ping = time.monotonic()
                    yield ": ping\n\n"
                await asyncio.sleep(POLL_SEC)
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @r.post("/api/announce/test")
    def test(req: AnnounceTestReq, user=Depends(require_admin)):
        h = H()
        if not h.enabled:
            raise HTTPException(409, "안내 음성이 꺼져 있어요 (PICKUP_ANNOUNCE=0)")
        msgs = h.info["messages"]
        if req.key not in msgs:
            raise HTTPException(400, f"모르는 안내 키예요: {', '.join(msgs)}")
        params = {}
        if announce_mod.needs_basket(msgs[req.key]):
            if req.basket is None:
                raise HTTPException(400, "이 안내는 칸 번호(basket)가 필요해요")
            params["basket"] = req.basket
        ev = h.announce(req.key, **params)
        if ev is None:
            raise HTTPException(400, "안내를 보내지 못했어요")
        return {"ok": True, "event": ev}

    return r
