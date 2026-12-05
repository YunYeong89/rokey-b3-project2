#!/usr/bin/env python3
"""
편의점 픽업 주문 웹 서버 (FastAPI + ROS2 브릿지) - 실행 진입점

실행:
    pip install fastapi uvicorn "qrcode[pil]"
    python3 web_server.py            # ROS2가 있으면 로봇 모드, 없으면 자동으로 데모 모드
    python3 web_server.py --mock     # 강제로 데모 모드 (로봇 없이 시뮬레이션)
    python3 web_server.py --mock --pickup-expire-min 1   # 픽업 만료 시간을 1분으로 (테스트용)
    python3 web_server.py --replay   # 분석 대시보드: data/replay_runtime 의 Instacart 손님 재생 데이터 (analysis/scripts/replay_instacart.py 로 만듦)
    python3 web_server.py --demo     # 분석 대시보드 시연: data/demo_runtime 에 30일치 더미 데이터 (실제 기록과 분리, 데모 로봇)
    python3 web_server.py --https    # https 로 열기 (같은 폴더 cert.pem · key.pem, 태블릿 키오스크 카메라용)
    python3 web_server.py --https --cert 경로/cert.pem --key 경로/key.pem

접속:
    손님 화면    http://<PC IP>:8000/
    직원 화면    http://<PC IP>:8000/#staff
    픽업 키오스크 http://localhost:8000/kiosk   (카메라 때문에 가게 PC 에서 localhost 로 열기)
    서버를 켜면 위 주소(PC IP 포함)를 터미널에 출력함
    --https 면 모두 https://<PC IP>:8000/... (키오스크도 태블릿에서 https://<PC IP>:8000/kiosk)

코드는 pickup/ 패키지에 있음 (pickup/__init__.py 에 파일별 역할).

픽업 흐름 (주문 기록은 data/runtime/orders.json):
    in_progress(로봇 작업 중) -> 로봇 done -> ready_for_pickup -> picked_up
                                       ready_for_pickup -> expired (준비 후 PICKUP_EXPIRE_MIN 분)
    로봇 cancelled / error -> cancelled / error
    QR 내용: "ROKEY-PICKUP:{pickup_token}"  (order_id 는 넣지 않음)

ROS2 토픽 (모두 std_msgs/String, JSON 문자열):
    웹 -> 로봇
      /order          {"order_id": 3, "items": {"tuna_can": 2, "milk_pack": 1}}
      /order_choice   {"order_id": 3, "choice": "partial" | "substitute" | "cancel", "substitute": "spam_can"}
      /scan_request   {"reason": "manual"}
      /pickup         {"order_id": 3, "pickup_code": "A-017"}   # 손님이 키오스크에서 수령 완료
    로봇 -> 웹
      /order_status   {"order_id": 3, "state": "checking"|"picking"|"need_choice"|"done"|"cancelled"|"error",
                       "message": "...", "current": "tuna_can", "done": 1, "total": 3,
                       "shortage": {"id": "tuna_can", "want": 2, "have": 1}, "picked": {"tuna_can": 1},
                       "staff_items": {"cola": 1}}   # done 일 때: 로봇이 안 담는 가상 상품(직원 준비)
      /vision_count   {"tuna_can": 1, "spam_can": 3, ...}   # 카메라로 센 개수
"""
import argparse
import os
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_RUNTIME = os.path.join(HERE, "data", "demo_runtime")
REPLAY_RUNTIME = os.path.join(HERE, "data", "replay_runtime")
if "--demo" in sys.argv:   # 데이터 폴더는 pickup 패키지를 import 하기 전에 정해야 함 (pickup/config.py)
    os.environ["PICKUP_RUNTIME_DIR"] = DEMO_RUNTIME
elif "--replay" in sys.argv:
    if not os.path.exists(os.path.join(REPLAY_RUNTIME, "customer_history.db")):
        sys.exit("재생 데이터가 없어요. 먼저: python3 analysis/scripts/replay_instacart.py --instacart <Instacart CSV 폴더>")
    os.environ["PICKUP_RUNTIME_DIR"] = REPLAY_RUNTIME

from pickup.config import PICKUP_EXPIRE_MIN  # noqa: E402


def lan_ip():
    """같은 와이파이의 휴대폰이 접속할 이 PC 의 IP (UDP connect 는 패킷을 보내지 않음). 모르면 127.0.0.1"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def print_urls(port, https=False):
    ip = lan_ip()
    if not https:
        print(f"[web] 손님 화면     http://{ip}:{port}/          (같은 와이파이의 휴대폰에서)")
        print(f"[web] 픽업 키오스크 http://localhost:{port}/kiosk   (이 PC 의 브라우저에서 열어야 카메라가 켜짐)")
        print(f"[web] 직원 화면     http://{ip}:{port}/#staff    (관리자 로그인)")
        return
    print(f"[web] 손님 화면     https://{ip}:{port}/          (같은 와이파이의 휴대폰에서)")
    print(f"[web] 픽업 키오스크 https://{ip}:{port}/kiosk (태블릿에서 열기)")
    print(f"[web] 직원 화면     https://{ip}:{port}/#staff    (관리자 로그인)")


def check_cert_files(cert, key):
    """--https 인증서 파일 확인. 없으면 mkcert 로 만드는 명령을 알려 주고 종료"""
    missing = [p for p in (cert, key) if not os.path.isfile(p)]
    if not missing:
        return
    ip = lan_ip()
    sys.exit(
        "[web] --https: 인증서 파일이 없습니다: " + ", ".join(missing) + "\n"
        "      mkcert 로 이 PC IP 용 인증서를 만드세요 (README '키오스크' 참고):\n"
        "        sudo apt install mkcert libnss3-tools    # Ubuntu (맥: brew install mkcert)\n"
        "        mkcert -install\n"
        f"        cd {HERE}\n"
        f"        mkcert -cert-file cert.pem -key-file key.pem {ip} localhost 127.0.0.1\n"
        "      (PC IP 가 바뀌면 다시 만들어야 함. 다른 경로면 --cert · --key)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="로봇 없이 데모 모드로 실행")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--pickup-expire-min", type=float, default=PICKUP_EXPIRE_MIN,
                    help=f"픽업 만료 시간(분), 기본 {PICKUP_EXPIRE_MIN}")
    ap.add_argument("--demo", action="store_true",
                    help="분석 대시보드 시연용 더미 데이터로 실행 (data/demo_runtime, 데모 로봇). 다시 만들려면 그 폴더를 지움")
    ap.add_argument("--replay", action="store_true",
                    help="Instacart 손님 재생 데이터로 실행 (data/replay_runtime, 데모 로봇). analysis/scripts/replay_instacart.py 로 먼저 만듦")
    ap.add_argument("--https", action="store_true", help="https 로 열기 (태블릿 키오스크에서 카메라를 쓰려면 필요)")
    ap.add_argument("--cert", default=os.path.join(HERE, "cert.pem"), help="--https 인증서 (기본: web_server.py 옆 cert.pem)")
    ap.add_argument("--key", default=os.path.join(HERE, "key.pem"), help="--https 개인 키 (기본: web_server.py 옆 key.pem)")
    args = ap.parse_args()
    ssl = {}
    if args.https:
        check_cert_files(args.cert, args.key)              # 로봇 연결 전에 (파일이 없으면 바로 종료)
        ssl = {"ssl_certfile": args.cert, "ssl_keyfile": args.key}

    import uvicorn
    from pickup.api import create_app
    from pickup.robot import connect_robot
    from pickup.service import PickupService

    if args.demo:
        from pickup.analytics.demo import seed_if_empty
        made = seed_if_empty(DEMO_RUNTIME)
        print(f"[web] 시연 모드: {DEMO_RUNTIME} " + ("에 30일치 더미 데이터를 만들었어요" if made else "의 더미 데이터를 그대로 써요"))
    svc = PickupService(expire_min=args.pickup_expire_min)
    svc.robot = connect_robot(svc, mock=args.mock or args.demo or args.replay)
    if args.demo:
        from pickup.analytics.demo import vision_demo
        with svc.store.lock:
            svc.store.on_vision(vision_demo(svc.store))
    from pickup.announce import HUB
    HUB.start_build()                                     # 키오스크 안내 음성 mp3 (백그라운드, 실패해도 서버는 그대로)
    print_urls(args.port, https=args.https)
    uvicorn.run(create_app(svc), host="0.0.0.0", port=args.port, **ssl)


if __name__ == "__main__":
    main()
