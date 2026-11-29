"""LLM_sam3 ↔ 웹(pickup_web) — 음성 주문을 웹 주문으로 보내고, 실제 동작은 웹이 로봇 서버(robot_server.py)에 맡긴다.
PickplaceBridge 와 같은 함수 (add · remove · status · new_bag · clear_returned) 라 StoreRobot 은 그대로 쓴다.

  bridge = WebBridge("http://localhost:8000")
  bridge.start()                       # 웹 연결 확인
  bridge.add({"cola": 2})              → 웹 주문 → 로봇이 담을 때까지 기다림 → {"ok", "done", "skipped", "in_bag", "order_id"}
  bridge.remove("cola", 1)             → {"ok", "removed", "note", "in_bag"}  (꺼낸 상품은 웹이 창고 재고로 되돌림)
추가 라이브러리 없음 (urllib).
"""
import json
import time
import urllib.error
import urllib.request


class WebBridge:
    def __init__(self, url, busy_wait=300.0, order_wait=900.0, poll=1.0):
        self.url = url.rstrip("/")
        self.busy_wait, self.order_wait, self.poll = busy_wait, order_wait, poll
        self.products = []

    # ---------------------------------------------------------------- HTTP
    def _req(self, method, path, body=None, timeout=330.0):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read().decode("utf-8")).get("detail")
            except Exception:
                detail = str(e)
            return e.code, {"detail": detail}

    # ---------------------------------------------------------------- PickplaceBridge 와 같은 함수
    def start(self):
        try:
            code, data = self._req("GET", "/api/products", timeout=10)
        except OSError as e:
            raise SystemExit(f"웹 서버에 연결하지 못했습니다 ({self.url}): {e} — pickup_web/web_server.py 를 먼저 실행하세요")
        if code != 200:
            raise SystemExit(f"웹 서버 응답 오류 ({code}): {data}")
        self.products = sorted(p["id"] for p in data.get("products", []) if p.get("robot"))
        print(f"[web] {self.url} 연결 (로봇 상품 {len(self.products)}종, 모드 {data.get('mode')})")
        reply = self.new_bag()                # 음성 주문은 새 봉투에서 시작 (StoreRobot 의 봉투 기록도 빈 상태라 맞춤)
        if not reply.get("ok"):
            print(f"[web] ⚠️ 새 봉투 준비 실패: {reply.get('error')}")
        return self

    def add(self, items):
        """음성 주문 → 웹 주문. 로봇이 다른 주문 중이면 기다렸다가 다시 보냄"""
        items = {pid: int(n) for pid, n in items.items() if int(n) > 0}
        deadline = time.time() + self.busy_wait
        while True:
            code, data = self._req("POST", "/api/voice/order", {"items": items})
            if code == 200:
                break
            if code == 409 and time.time() < deadline:
                print(f"[web] {data.get('detail')} — 기다렸다가 다시 보냅니다")
                time.sleep(2.0)
                continue
            return {"ok": False, "error": f"웹 주문 실패 ({code}): {data.get('detail')}"}
        oid = data["order_id"]
        print(f"[web] 음성 주문 #{oid} → 로봇")
        deadline, last = time.time() + self.order_wait, None
        while time.time() < deadline:
            code, st = self._req("GET", f"/api/voice/order/{oid}", timeout=10)
            if code != 200:
                return {"ok": False, "error": f"주문 상태 확인 실패 ({code}): {st.get('detail')}", "order_id": oid}
            if st.get("message") and st.get("message") != last:
                print(f"[web] #{oid} {st.get('state')}: {st['message']} ({st.get('done', 0)}/{st.get('total', 0)})")
                last = st["message"]
            if st.get("state") == "done" or st.get("status") == "ready_for_pickup":
                return {"ok": True, "order_id": oid, "done": st.get("picked") or {},
                        "skipped": [tuple(s) for s in st.get("skipped") or []], "in_bag": st.get("in_bag") or {},
                        "plan": st.get("plan"), "pickup_code": st.get("pickup_code")}
            if st.get("state") in ("cancelled", "error") or st.get("status") in ("cancelled", "error"):
                return {"ok": False, "order_id": oid, "error": st.get("message") or st.get("status")}
            time.sleep(self.poll)
        return {"ok": False, "order_id": oid, "error": "로봇이 오래 걸려 기다리기를 멈췄어요"}

    def _bag(self, cmd, **kw):
        deadline = time.time() + self.busy_wait
        while True:
            code, data = self._req("POST", "/api/voice/bag", {"cmd": cmd, **kw})
            if code == 200:
                return data
            if code == 409 and time.time() < deadline:
                time.sleep(2.0)
                continue
            return {"ok": False, "error": f"웹 봉투 명령 실패 ({code}): {data.get('detail')}"}

    def remove(self, pid, count):
        return self._bag("remove", pid=pid, count=int(count))

    def status(self):
        return self._bag("status")

    def new_bag(self):
        return self._bag("new_bag")

    def clear_returned(self):
        return self._bag("clear_returned")

    def close(self):
        pass
