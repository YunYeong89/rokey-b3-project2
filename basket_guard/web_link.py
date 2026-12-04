"""웹(pickup_web) 연동 — 같은 PC 의 웹 서버에 영상·상태를 내보내고, 웹이 보내는 명령을 받는다.

  GET  /status        상태 JSON (상태 · 장바구니 · 인증 · 경보 · 최근 이벤트)
  GET  /stream.mjpg   오버레이 영상 (MJPEG, 최대 STREAM_FPS)
  GET  /frame.jpg     최신 화면 한 장
  GET  /alarm.jpg     마지막 경보 스냅샷 (반출 시작 순간)
  GET  /raw.jpg       오버레이 없는 최신 화면 (구역 맞출 때)
  POST /command       {"cmd": "authorize", "code": "A-017", "source": "키오스크", "slot": 2}  ← 키오스크 QR 수령 완료
                      {"cmd": "reset"} / {"cmd": "test_alarm"} / {"cmd": "mute", "value": true} / {"cmd": "quit"}

127.0.0.1 에만 열어서 같은 PC 의 웹 서버만 접근한다. 관리자 로그인 확인은 웹 서버(pickup/api/guard.py)가 한다.
영상은 보는 사람이 있을 때만 JPEG 로 만든다 (안 볼 때는 CPU 를 쓰지 않음).
"""
import json
import os
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

import config

COMMANDS = {"authorize", "reset", "test_alarm", "mute", "quit"}


def _encode(frame, width=None, quality=80):
    if width and frame.shape[1] > width:
        frame = cv2.resize(frame, (width, int(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


class GuardBridge:
    def __init__(self, post, host=config.WEB_BRIDGE_HOST, port=config.WEB_BRIDGE_PORT):
        self.post = post                     # GuardPipeline.post(cmd, **kw)
        self.host, self.port = host, port
        self.error = None
        self.viewers = 0
        self._cond = threading.Condition()
        self._frame, self._seq = None, 0
        self._jpeg, self._jpeg_seq = None, -1
        self._status = {}
        self._events = deque(maxlen=60)
        self._event_id = 0
        self._alarm, self._alarm_jpeg = None, None
        self._raw = None
        self.boot = f"{os.getpid()}-{int(time.time())}"   # 다시 켜졌는지 (웹이 영상을 다시 연결)
        self._server = None
        self._running = False

    # ---------------------------------------------------------- 시작 · 종료
    def start(self):
        handler = type("Handler", (_Handler,), {"bridge": self})
        try:
            self._server = ThreadingHTTPServer((self.host, self.port), handler)
        except OSError as e:
            self.error = f"웹 연동 포트 {self.port} 를 열 수 없음 ({e.strerror}) — 이미 실행 중인지 확인"
            return False
        self._server.daemon_threads = True
        self._running = True
        threading.Thread(target=self._server.serve_forever, daemon=True, name="web-bridge").start()
        return True

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    # ---------------------------------------------------------- 처리 스레드 → 웹
    def publish(self, frame, status, events, alarm, raw=None):
        with self._cond:
            self._frame, self._seq = frame, self._seq + 1
            if raw is not None:
                self._raw = raw
            self._status = status
            for e in events:
                self._event_id += 1
                self._events.append({**e, "id": self._event_id})
            if alarm:
                self._alarm = {k: v for k, v in alarm.items() if k != "image"}
                self._alarm_jpeg = _encode(alarm["image"], quality=85)
            self._cond.notify_all()

    def status_payload(self):
        with self._cond:
            st = dict(self._status)
            return {"online": True, "starting": not st, "boot": self.boot, "status": st, "events": list(self._events),
                    "alarm": self._alarm if st.get("state") == "ALARM" else None,
                    "last_alarm": self._alarm, "viewers": self.viewers}

    def latest_jpeg(self, after=-1, timeout=2.0):
        """after 보다 새 프레임의 JPEG (보는 사람이 있을 때만 만든다)."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._running and (self._frame is None or self._seq <= after):
                left = deadline - time.monotonic()
                if left <= 0:
                    return None, after
                self._cond.wait(left)
            if self._jpeg_seq != self._seq:
                self._jpeg, self._jpeg_seq = _encode(self._frame, config.STREAM_WIDTH), self._seq
            return self._jpeg, self._seq

    def alarm_jpeg(self):
        with self._cond:
            return self._alarm_jpeg


class _Handler(BaseHTTPRequestHandler):
    bridge = None

    def log_message(self, *args):        # 접속 로그는 찍지 않음
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code=200):
        self._send(code, json.dumps(data, ensure_ascii=False, default=str).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        b = self.bridge
        if path == "/status":
            self._json(b.status_payload())
        elif path == "/frame.jpg":
            jpg, _ = b.latest_jpeg(timeout=1.0)
            self._send(200, jpg, "image/jpeg") if jpg else self._json({"error": "no frame"}, 503)
        elif path == "/raw.jpg":
            with b._cond:
                raw = b._raw
            self._send(200, _encode(raw, quality=92), "image/jpeg") if raw is not None else self._json({"error": "no frame"}, 503)
        elif path == "/alarm.jpg":
            jpg = b.alarm_jpeg()
            self._send(200, jpg, "image/jpeg") if jpg else self._json({"error": "no alarm"}, 404)
        elif path == "/stream.mjpg":
            self._stream()
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/command":
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._json({"ok": False, "error": "JSON 이 아님"}, 400)
        cmd = body.pop("cmd", None)
        if cmd not in COMMANDS:
            return self._json({"ok": False, "error": f"모르는 명령: {cmd}"}, 400)
        kw = {}
        if cmd == "authorize":
            kw = {"code": str(body.get("code") or "WEB")[:32], "source": str(body.get("source") or "웹")[:16],
                  "slot": str(body["slot"])[:4] if body.get("slot") not in (None, "") else None}
        elif cmd == "mute":
            kw = {"value": bool(body.get("value"))}
        self.bridge.post(cmd, **kw)
        self._json({"ok": True, "cmd": cmd})

    def _stream(self):
        b = self.bridge
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        b.viewers += 1
        seq, period = -1, 1.0 / config.STREAM_FPS
        try:
            while b._running:
                t0 = time.monotonic()
                jpg, seq = b.latest_jpeg(seq)
                if jpg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                self.wfile.flush()
                rest = period - (time.monotonic() - t0)
                if rest > 0:
                    time.sleep(rest)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            b.viewers -= 1


class RobotStatusWatcher:
    """pickup_web 의 로봇 상태(/api/status)를 0.5초마다 읽어 '로봇이 바구니에 담는 중'인지 알려 준다.
    웹 서버가 꺼져 있으면 busy=False (모습 비교 PresenceChecker 가 대신 막아 줌)."""

    def __init__(self, url=config.ROBOT_STATUS_URL, period=0.5):
        self.url, self.period = url, period
        self.busy = False
        self.state = None
        self.online = False
        self._running = False

    def start(self):
        if not self.url:
            return
        self._running = True
        threading.Thread(target=self._loop, daemon=True, name="robot-status").start()

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            try:
                with urllib.request.urlopen(self.url, timeout=1.0) as r:
                    st = json.loads(r.read() or b"{}")
                self.state, self.online = st.get("state"), True
                self.busy = self.state in config.ROBOT_BUSY_STATES
            except Exception:
                self.state, self.online, self.busy = None, False, False
            time.sleep(self.period)

    def text(self):
        if not self.url:
            return "안 씀"
        if not self.online:
            return "웹 로봇 상태를 못 읽음 (모습 비교로만 판단)"
        return f"{self.state or '대기'}" + (" — 작업 중, 반출 판단 보류" if self.busy else "")
