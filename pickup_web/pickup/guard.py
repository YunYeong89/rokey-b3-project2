"""장바구니 반출 감시(../basket_guard) 연동

basket_guard 가 같은 PC 에서 127.0.0.1:8010 으로 영상·상태를 내보내고 명령을 받는다 (basket_guard/web_link.py).
  - 키오스크 수령 완료 → notify_pickup(픽업 번호) → basket_guard 가 그 주문으로 인증 (60초 반출 허용, 경보 안 울림)
  - 관리자 🛒 반출 감시 탭: 상태 · 영상 · 명령을 이 모듈로 중계 (관리자 로그인 확인은 api/guard.py)
  - ▶ 감시 시작 / ■ 감시 끄기: 상시 실행 서비스(systemd --user basket-guard, basket_guard/install_service.sh)가 있으면
    systemctl --user start|stop, 없으면 basket_guard 를 창 없이(--headless) 직접 실행 · 종료 요청
  감시 프로그램이 꺼져 있어도 웹은 그대로 동작
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

from .config import GUARD_DIR, GUARD_URL

SERVICE = "basket-guard.service"


class GuardLink:
    def __init__(self, base=GUARD_URL, guard_dir=GUARD_DIR):
        self.base = base.rstrip("/")
        self.dir = guard_dir
        self.proc = None          # ▶ 감시 시작으로 웹이 띄운 프로세스
        self.log_path = self.dir / "data" / "guard_web.log"
        self._svc_cache = (0.0, False)

    def _req(self, path, body=None, timeout=1.5):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def status(self):
        try:
            out = json.loads(self._req("/status"))
        except Exception as e:
            out = {"online": False, "error": type(e).__name__}
        launched = self.proc is not None and self.proc.poll() is None
        out["starting"] = bool(out.get("starting")) or (not out["online"] and launched)   # 켜졌지만 모델 불러오는 중
        out["can_start"] = (self.dir / "main.py").exists()
        out["service"] = self.service_installed(cache_sec=30)
        return out

    # ---------------------------------------------------------- 상시 실행 서비스 (systemd --user)
    @staticmethod
    def _systemctl(*args, timeout=15):
        try:
            return subprocess.run(["systemctl", "--user", *args, SERVICE], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            return None

    def service_installed(self, cache_sec=0):
        t, ok = self._svc_cache
        if time.monotonic() - t < cache_sec:
            return ok
        r = self._systemctl("cat", timeout=3)
        ok = r is not None and r.returncode == 0
        self._svc_cache = (time.monotonic(), ok)
        return ok

    def command(self, cmd, **kw):
        return json.loads(self._req("/command", {"cmd": cmd, **kw}))

    def notify_pickup(self, pickup_code, slot=None):
        """키오스크 수령 완료 → 그 주문의 구역(slot) 장바구니 반출 허용. 응답을 기다리지 않음 (감시가 꺼져 있으면 무시)."""
        def send():
            try:
                self.command("authorize", code=pickup_code, source="키오스크", slot=slot)
            except Exception:
                pass
        threading.Thread(target=send, daemon=True).start()

    def image(self, name):
        return self._req("/" + name, timeout=3)

    def open_stream(self):
        return urllib.request.urlopen(self.base + "/stream.mjpg", timeout=5)

    def python(self):
        venv = self.dir / ".venv" / "bin" / "python"
        return str(venv) if venv.exists() else sys.executable

    def start(self):
        if self.status()["online"]:
            return "running"
        if self.service_installed():
            r = self._systemctl("start")
            if r is None or r.returncode != 0:
                raise RuntimeError((r.stderr if r else "systemctl 실행 실패").strip()[:120])
            return "service_started"
        if self.proc is not None and self.proc.poll() is None:
            return "starting"
        if not (self.dir / "main.py").exists():
            raise FileNotFoundError(f"{self.dir}/main.py 가 없어요")
        # 웹 서버의 ROS · venv 파이썬 경로가 basket_guard 의 venv 와 섞이지 않게
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "ab")
        self.proc = subprocess.Popen([self.python(), "main.py", "--headless"], cwd=self.dir, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        return "started"

    def stop(self):
        if self.service_installed():       # 상시 실행 서비스: 종료 요청만 하면 systemd 가 다시 켜므로 서비스를 멈춤
            r = self._systemctl("stop")
            return "service_stopped" if r is not None and r.returncode == 0 else "service_stop_failed"
        try:
            self.command("quit")
            return "stopping"
        except Exception:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                return "terminated"
            return "not_running"
