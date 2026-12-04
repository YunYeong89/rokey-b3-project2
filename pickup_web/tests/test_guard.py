"""🛒 반출 감시 연동 (pickup/guard.py · pickup/api/guard.py)
- 관리자만 상태 · 명령 · 영상 (비로그인 401, 손님 403, 영상은 ?t=token)
- 키오스크 QR 수령 완료 → basket_guard 에 {"cmd": "authorize", "code": 픽업 번호, "source": "키오스크"}
- 감시 프로그램이 꺼져 있어도 키오스크 수령은 그대로 됨
basket_guard 대신 가짜 HTTP 서버를 띄워서 확인 (카메라 · 모델 불필요)
"""
import isolate_env  # noqa: F401  (맨 먼저 — 실제 data/runtime 을 건드리지 않게)

import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from pickup.api import create_app
from pickup.config import QR_PREFIX, RUNTIME
from pickup.guard import GuardLink
from pickup.service import PickupService


class FakeGuard(BaseHTTPRequestHandler):
    commands = []

    def log_message(self, *a):
        pass

    def _json(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json({"online": True, "status": {"state": "STANDBY"}, "events": []})

    def do_POST(self):
        FakeGuard.commands.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self._json({"ok": True})


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class NullRobot:
    mode = "mock"

    def send_pickup(self, oid, code):
        pass


class GuardApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGuard)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        for f in Path(RUNTIME).glob("*"):
            f.unlink()
        FakeGuard.commands.clear()
        self.svc = PickupService(expire_min=30)
        self.svc.robot = NullRobot()
        self.svc.guard = GuardLink(f"http://127.0.0.1:{self.server.server_port}")
        self.client = TestClient(create_app(self.svc))

    def login(self, user, pw):
        return {"Authorization": "Bearer " + self.client.post("/api/login", json={"username": user, "password": pw}).json()["token"]}

    def ready_order(self, slot=None):
        pid = next(p["id"] for p in self.svc.store.products if p["robot"])
        with self.svc.store.lock:
            o = self.svc.orders.new({pid: 1})
            return self.svc.orders.mark_ready(o["order_id"], {pid: 1}, {}, slot)

    def wait_commands(self, n=1):
        for _ in range(50):
            if len(FakeGuard.commands) >= n:
                break
            time.sleep(0.05)
        return FakeGuard.commands

    def test_admin_only(self):
        self.assertEqual(self.client.get("/api/guard/status").status_code, 401)
        self.assertEqual(self.client.get("/api/guard/status", headers=self.login("user1", "user1234")).status_code, 403)
        admin = self.login("admin", "admin1234")
        self.assertTrue(self.client.get("/api/guard/status", headers=admin).json()["online"])
        self.assertEqual(self.client.post("/api/guard/command", json={"cmd": "reset"}).status_code, 401)
        self.assertEqual(self.client.get("/api/guard/alarm.jpg").status_code, 401)

    def test_commands_whitelisted(self):
        admin = self.login("admin", "admin1234")
        self.assertEqual(self.client.post("/api/guard/command", json={"cmd": "quit"}, headers=admin).status_code, 400)
        self.assertEqual(self.client.post("/api/guard/command", json={"cmd": "reset"}, headers=admin).status_code, 200)
        self.assertEqual(self.wait_commands(), [{"cmd": "reset"}])

    def test_kiosk_pickup_authorizes_guard(self):
        o = self.ready_order()
        r = self.client.post("/api/pickup/verify", json={"token": QR_PREFIX + o["pickup_token"]})
        self.assertTrue(r.json()["ok"])
        self.assertEqual(self.wait_commands(), [{"cmd": "authorize", "code": o["pickup_code"], "source": "키오스크", "slot": None}])

    def test_kiosk_pickup_sends_robot_slot(self):
        """로봇 order_status 의 slot(바구니를 둔 가져가는 구역) → 주문에 저장 → 키오스크 결과 · 반출 감시에 그 구역"""
        o = self.ready_order(slot="2")
        self.assertEqual(o["slot"], 2)
        r = self.client.post("/api/pickup/verify", json={"token": QR_PREFIX + o["pickup_token"]}).json()
        self.assertTrue(r["ok"])
        self.assertEqual(r["order"]["slot"], 2)
        self.assertEqual(self.wait_commands()[-1]["slot"], 2)

    def test_robot_done_status_slot_saved(self):
        pid = next(p["id"] for p in self.svc.store.products if p["robot"])
        with self.svc.store.lock:
            o = self.svc.orders.new({pid: 1})
        self.svc.handle_status({"order_id": o["order_id"], "state": "done", "picked": {pid: 1}, "staff_items": {}, "slot": 1})
        self.assertEqual(self.svc.orders.get(o["order_id"])["slot"], 1)

    def test_failed_pickup_does_not_authorize(self):
        self.ready_order()
        r = self.client.post("/api/pickup/verify", json={"token": QR_PREFIX + "wrong-token"})
        self.assertFalse(r.json()["ok"])
        time.sleep(0.3)
        self.assertEqual(FakeGuard.commands, [])

    def test_start_stop_use_service_when_installed(self):
        """상시 실행 서비스가 있으면 ▶ / ■ 가 systemctl --user start / stop (종료 요청만 하면 systemd 가 다시 켜므로)"""
        calls = []

        class Ok:
            returncode, stderr = 0, ""
        link = GuardLink(f"http://127.0.0.1:{free_port()}")
        link._systemctl = lambda *a, timeout=15: calls.append(a[0]) or Ok()
        self.assertEqual(link.start(), "service_started")
        self.assertEqual(link.stop(), "service_stopped")
        self.assertEqual([c for c in calls if c != "cat"], ["start", "stop"])

    def test_guard_offline_pickup_still_works(self):
        self.svc.guard = GuardLink(f"http://127.0.0.1:{free_port()}")
        client = TestClient(create_app(self.svc))
        o = self.ready_order()
        self.assertTrue(client.post("/api/pickup/verify", json={"token": QR_PREFIX + o["pickup_token"]}).json()["ok"])
        admin = {"Authorization": "Bearer " + client.post("/api/login", json={"username": "admin", "password": "admin1234"}).json()["token"]}
        st = client.get("/api/guard/status", headers=admin).json()
        self.assertFalse(st["online"])
        self.assertEqual(client.post("/api/guard/command", json={"cmd": "reset"}, headers=admin).status_code, 503)


if __name__ == "__main__":
    unittest.main()
