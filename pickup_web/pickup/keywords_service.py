"""주문의 잡기 키워드(plan.keywords)를 ROS2 서비스로 팀원 잡기 코드에 보냄 — RobotLink 가 /order 발행 뒤에 부름

  기본: rokey_interfaces/srv/PickKeywords (저장소 ros_pkgs/rokey_interfaces, colcon build 필요), 서비스 /pick_keywords_srv
        요청 string[] keywords, int32 order_id / 응답 bool success, string message
  바꾸기 (환경 변수 — 팀원 srv 에 맞춤):
    PICKUP_KEYWORDS_SERVICE   서비스 이름 (기본 /pick_keywords_srv, "off" 면 부르지 않음)
    PICKUP_KEYWORDS_SRV_TYPE  타입 "패키지/srv/이름" (기본 rokey_interfaces/srv/PickKeywords)
    PICKUP_KEYWORDS_FIELD     요청의 키워드 필드 (기본 keywords)
    PICKUP_KEYWORDS_ID_FIELD  요청의 주문 번호 필드 (기본 order_id, 비우면 넣지 않음)
    PICKUP_KEYWORDS_TIMEOUT   응답 기다리는 시간(초, 기본 5 · 완료 모드 180 — 팀원이 다 잡은 뒤 응답하면 늘리기)
    PICKUP_COMPLETE_BY_SERVICE=1  완료 모드: 로봇 서버 없이 이 응답으로 웹이 주문을 끝냄 (pickup/service.py)
    PICKUP_KEYWORDS_RETRY_SEC 서비스가 없을 때 다시 볼 때까지(초, 기본 1, 1번만)

웹을 멈추지 않음: call_async + 타이머. 서비스 · 패키지가 없거나 응답이 없어도 주문은 그대로 진행 (기록 · 알림만)
"""
import importlib
import os
import threading
import time

SERVICE = os.environ.get("PICKUP_KEYWORDS_SERVICE", "/pick_keywords_srv")
SRV_TYPE = os.environ.get("PICKUP_KEYWORDS_SRV_TYPE", "rokey_interfaces/srv/PickKeywords")
KEYWORDS_FIELD = os.environ.get("PICKUP_KEYWORDS_FIELD", "keywords")
ID_FIELD = os.environ.get("PICKUP_KEYWORDS_ID_FIELD", "order_id")
COMPLETE_BY_SERVICE = os.environ.get("PICKUP_COMPLETE_BY_SERVICE", "0") == "1"
TIMEOUT = float(os.environ.get("PICKUP_KEYWORDS_TIMEOUT", "180" if COMPLETE_BY_SERVICE else "5"))   # 완료 모드는 다 잡을 때까지 기다림
RETRY_SEC = float(os.environ.get("PICKUP_KEYWORDS_RETRY_SEC", "1"))


def load_srv_type(name=SRV_TYPE):
    """'pkg/srv/Name' → 서비스 클래스 (없으면 ImportError)"""
    pkg, kind, cls = name.split("/")
    return getattr(importlib.import_module(f"{pkg}.{kind}"), cls)


class KeywordsCaller:
    """report(order_id, result dict) 로 결과를 알림 — result: {status, message, keywords, service, seconds}
    status: ok(성공) / failed(서버가 success=False) / no_service(연결 안 됨) / timeout(응답 없음) / error(호출 오류)"""

    def __init__(self, node, report, srv_type=None, service=None, timeout=None, retry_sec=None, log=print):
        self.report, self.log = report, log
        self.service = service or SERVICE
        self.timeout = TIMEOUT if timeout is None else timeout
        self.retry_sec = RETRY_SEC if retry_sec is None else retry_sec
        self.client = None
        if self.service == "off":
            self.log("[web] 잡기 키워드 서비스 끔 (PICKUP_KEYWORDS_SERVICE=off)")
            return
        try:
            self.Srv = srv_type or load_srv_type()
        except Exception as e:                                   # 인터페이스 패키지가 빌드 · source 안 됨 → 웹은 그대로
            self.log(f"[web] ⚠️ 잡기 키워드 서비스 타입 {SRV_TYPE} 를 불러오지 못해 서비스 호출을 끕니다 ({type(e).__name__}: {e})"
                     " — ros_pkgs 를 colcon build 하고 source install/setup.bash")
            return
        self.client = node.create_client(self.Srv, self.service)
        self.log(f"[web] 잡기 키워드 서비스: {self.service} ({SRV_TYPE}, 응답 {self.timeout:g}초까지)")

    @property
    def enabled(self):
        return self.client is not None

    def send(self, order_id, keywords):
        """비동기로 보냄 (바로 돌아옴). 서비스가 없으면 retry_sec 뒤 1번 더 보고, 그래도 없으면 no_service"""
        if not self.enabled:
            return False
        keywords = [str(k) for k in keywords]
        if not keywords:
            self.log(f"[web] 주문 {order_id}: 보낼 잡기 키워드가 없어 서비스를 부르지 않음")
            return False
        self._try(order_id, keywords, retry=True)
        return True

    def _try(self, order_id, keywords, retry):
        if not self.client.service_is_ready():
            if retry:
                threading.Timer(self.retry_sec, self._try, args=(order_id, keywords, False)).start()
                return
            self._done(order_id, keywords, "no_service", f"잡기 서비스 연결 안 됨 ({self.service})", 0.0)
            return
        req = self.Srv.Request()
        setattr(req, KEYWORDS_FIELD, keywords)
        if ID_FIELD:
            setattr(req, ID_FIELD, int(order_id))
        t0, state = time.monotonic(), {"done": False}
        lock = threading.Lock()

        def finish(status, message):
            with lock:
                if state["done"]:
                    return
                state["done"] = True
            self._done(order_id, keywords, status, message, time.monotonic() - t0)

        def on_reply(fut):
            try:
                res = fut.result()
            except Exception as e:
                finish("error", f"{type(e).__name__}: {e}")
                return
            ok = bool(getattr(res, "success", True))
            finish("ok" if ok else "failed", str(getattr(res, "message", "")))
        try:
            future = self.client.call_async(req)
        except Exception as e:
            finish("error", f"{type(e).__name__}: {e}")
            return
        future.add_done_callback(on_reply)
        threading.Timer(self.timeout, finish, args=("timeout", f"응답 없음 ({self.timeout:g}초)")).start()

    def _done(self, order_id, keywords, status, message, seconds):
        result = {"status": status, "message": message, "keywords": keywords, "service": self.service,
                  "seconds": round(seconds, 2), "at": time.time()}
        mark = {"ok": "✅", "failed": "⚠️", "no_service": "⚠️", "timeout": "⚠️", "error": "⚠️"}[status]
        self.log(f"[web] {mark} 주문 {order_id} 잡기 키워드 {keywords} → {status}: {message}")
        try:
            self.report(order_id, result)
        except Exception as e:                                   # 기록 실패로 웹을 멈추지 않음
            self.log(f"[web] 잡기 서비스 결과 기록 실패: {e}")
