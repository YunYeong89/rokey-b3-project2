"""장바구니 무단 반출 경보 — 바꿀 값은 전부 여기 있습니다.

  1. 카메라 (Logitech C270)
  2. 구역 (장바구니 보관 구역 / 사람 감시 구역 ROI)
  3. 인식 (YOLOv8n 사람 · 장바구니 · QR · 움직임)
  4. 상태 전이 · 오탐 방지 시간
  5. 경보 (문구 · 음성 · 스냅샷)
  (맨 아래) 내부에서 쓰는 함수 — 고칠 필요 없음

자주 바꾸는 값
  - C270 이 다른 번호로 잡힘     : CAMERA_INDEX  (python main.py --list-cameras 로 확인)
  - 구역 위치                   : 실행 화면에서 B / R 키 → 드래그 (data/zones.json 에 자동 저장)
  - 장바구니를 못 찾음           : ArUco 마커 붙이기 (python main.py --make-markers) 또는 실행 화면에서 C 키 → 장바구니 클릭
  - 사람이 지나가기만 해도 경보   : MISSING_GRACE_SEC / OUT_CONFIRM_SEC 늘리기
  - 인증 QR 값                  : VALID_QR_CODES
  - 경고 멘트                   : ALARM_VOICE
"""
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")                  # 실행 중 생기는 파일 (git 제외)
MODELS_DIR = os.path.join(BASE_DIR, "models")              # yolov8n.pt / 장바구니 커스텀 가중치
ZONES_PATH = os.path.join(DATA_DIR, "zones.json")          # 화면에서 바꾼 구역 · 색상 등록값
SNAPSHOT_DIR = os.path.join(DATA_DIR, "snapshots")         # 경보 스냅샷
SOUND_CACHE_DIR = os.path.join(DATA_DIR, "sound_cache")    # 만들어 둔 안내 음성
MARKER_DIR = os.path.join(DATA_DIR, "markers")             # --make-markers 로 만드는 ArUco / 테스트 QR 이미지
EVENT_LOG_PATH = os.path.join(DATA_DIR, "events.csv")      # 상태 변화 · 인증 · 경보 기록
ALARM_STATE_PATH = os.path.join(DATA_DIR, "alarm_state.json")   # 울리고 있는 경보 (프로그램이 다시 켜져도 이어서 울림)


# ==================================================================== 1. 카메라 (Logitech C270)
CAMERA_INDEX = "C270"              # 번호(0, 2 …) 또는 이름 일부. 이름이면 연결 순서가 바뀌어도 C270 을 찾아감 (--list-cameras)
CAMERA_WIDTH = 1280                # 720p
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
CAMERA_FOURCC = "MJPG"             # C270 은 YUYV 로 720p 를 받으면 10fps 로 떨어진다 → MJPG 필수

# 깜빡임 · 노출 흔들림 줄이기 (리눅스는 v4l2-ctl, 없으면 OpenCV 속성으로 가능한 만큼)
CAMERA_POWER_LINE_HZ = 60          # 한국 전원 60Hz → 형광등/LED 깜빡임(줄무늬) 제거. 50 / 60 / 0(끔)
CAMERA_KEEP_FPS_IN_LOW_LIGHT = True  # 어두우면 노출을 늘리려고 FPS 를 떨어뜨리는 기능 끄기
CAMERA_EXPOSURE = "auto_lock"      # "auto"      : 계속 자동
                                   # "auto_lock" : 시작 후 자동으로 맞춘 값을 고정 (사람이 지나가도 밝기가 안 출렁임)
                                   # 숫자        : 수동 노출 (100µs 단위, 60Hz 조명이면 83 · 166 · 333 처럼 1/120초 배수)
CAMERA_WHITE_BALANCE = "auto_lock"  # "auto" / "auto_lock" / 숫자(K, 예 4000) — 색상 인식을 쓰면 고정 권장
CAMERA_SETTLE_SEC = 2.5            # auto_lock: 자동 노출·화이트밸런스가 자리 잡을 때까지 기다리는 시간
CAMERA_RESTORE_ON_EXIT = True      # 끝낼 때 카메라 설정을 원래대로 되돌림

QR_SCAN_ON_CAMERA = False          # 손님 QR 은 웹 키오스크(노트북 웹캠)가 읽고, 수령 완료를 웹이 알려 줌 → 이 카메라로는 안 읽음
QR_CAMERA_INDEX = None             # (QR_SCAN_ON_CAMERA=True 일 때) QR 을 다른 카메라로 읽을 때 번호/이름. None → 메인 카메라


# ==================================================================== 2. 구역 (화면 비율 0~1: x1, y1, x2, y2)
# 실행 화면에서 B(보관 구역) / R(감시 구역) 키 → 드래그로 바꾸면 data/zones.json 에 저장되고 이 값보다 우선한다.
# 기본값으로 되돌리려면 화면에서 D 키 (또는 data/zones.json 삭제)
DEFAULT_BASKET_ZONE = (0.0, 0.135, 0.49, 0.778)  # 장바구니 보관 구역 = 탁자 나무 부분 (C270 고정 위치, 2026-12-04). 여기서 나가면 반출
DEFAULT_ALERT_ROI = (0.0, 0.0, 1.0, 1.0)         # 사람이 들어오면 감시를 시작하는 곳 (화면 전체)
DEFAULT_SLOTS = {                                # 장바구니 가져가는 구역 (핑크 마스킹 테이프). 로봇 order_status 의 slot 번호와 같음
    "1": (0.318, 0.168, 0.478, 0.392),
    "2": (0.318, 0.408, 0.478, 0.765),
}


# ==================================================================== 3. 인식
# --- 사람 (YOLOv8n, COCO 사전학습 — 추가 학습 필요 없음)
YOLO_WEIGHTS = os.path.join(MODELS_DIR, "yolov8n.pt")   # 없으면 처음 실행 때 자동 다운로드 (인터넷 필요)
YOLO_IMGSZ = 480                   # i5-1035G4 CPU 기준 640: 61ms / 480: 30ms / 320: 19ms
YOLO_CONF = 0.40
YOLO_DEVICE = None                 # None → 자동 (CUDA 있으면 GPU). "cpu" / "0"
YOLO_THREADS = None                # torch CPU 스레드. None → CPU 스레드 절반(최대 4). 8 로 두면 QR·카메라 스레드와 다퉈 오히려 5~10배 느려짐
PERSON_IN_ROI_OVERLAP = 0.30       # 사람 상자의 이 비율 이상이 ROI 안이면 "감시 구역 안의 사람"

# --- 장바구니 (커스텀 가중치가 없어도 되게 여러 방법 중 되는 것을 쓴다)
BASKET_METHOD = "auto"             # auto  : ArUco → 커스텀 YOLO → 문구(YOLO-World) → 색상 → COCO 대용 순으로, 찾은 것 사용
                                   # aruco / yolo / text / color / coco : 그 방법만
ARUCO_DICT = "DICT_4X4_50"
ARUCO_BASKET_IDS = [7]             # 장바구니에 붙인 마커 번호. [] → 아무 번호나
BASKET_YOLO_WEIGHTS = os.path.join(MODELS_DIR, "basket.pt")   # 장바구니로 학습한 가중치 (있을 때만 사용)
BASKET_YOLO_CLASSES = ["basket", "shopping_basket", "shopping basket", "cart"]   # 그 모델의 장바구니 클래스 이름
BASKET_COCO_CLASSES = []           # 테스트용 대용 물체 (COCO 이름). 예: ["handbag", "suitcase", "backpack"]
BASKET_MAX_AREA = 0.25             # 화면의 이 비율보다 큰 검출은 장바구니가 아님 (선반 전체를 잡는 오검출 거름)

# --- 문구로 찾기 (YOLO-World): 학습 없이 영어 문구로 장바구니를 찾는다. 사람은 YOLOv8n(매 프레임), 장바구니만 YOLO-World 로
#     BASKET_DETECT_SEC 마다 따로 돌린다 (장바구니는 천천히 움직이고, 그 사이는 모습 비교로 이어 감)
#     C270 고정 위치(2026-12-04 14시) 흰 스티로폼 상자 실측 (640px): "white bin" 0.78~0.80 · "white bucket" 0.53 ·
#     "cooler box" 0.45 · "white box" 0.35 · "styrofoam box" · "white basket" · "plastic bag" 0. "white bin" 은 다른 곳 오검출 없음
BASKET_TEXT_PROMPTS = ["white bin", "green basket"]   # 장바구니 종류 (흰 스티로폼 상자, 초록 장바구니)
BASKET_TEXT_CONF = 0.4             # 탁자 전체를 0.3~0.44 로 잡는 건 BASKET_MAX_AREA 로 거름
BASKET_IMGSZ = 640                 # 장바구니 찾기 입력 크기 ("white bin": 416px 0.22 / 512px 0.51 / 640px 0.78)
BASKET_DETECT_SEC = 1.0            # 장바구니 찾는 간격 (별도 스레드, 640px YOLO-World 1회 ≈ 0.1초 · 다른 일과 겹치면 더)
BASKET_GREEN_COLOR = True          # 초록 장바구니는 색으로도 찾음 (YOLO-World 를 놓쳐도)
OPEN_VOCAB_WEIGHTS = os.path.join(MODELS_DIR, "yolov8s-worldv2.pt")   # 없으면 자동 다운로드
OPEN_VOCAB_IMGSZ = 416             # i5 CPU: 480 → 65ms / 416 → 56ms / 384 → 49ms
COLOR_HUE_TOL = 10                 # 색상 등록(C 키) 후 허용 색상 범위 (OpenCV H 0~179)
COLOR_MIN_SAT = 60                 # 이보다 흐린 색(흰/회/검)은 색상 인식 불가 → ArUco 권장
COLOR_MIN_AREA = 1200              # 720p 기준 최소 면적(px). 등록한 장바구니 면적의 0.25~4배만 인정

# --- QR (QR 인증)
QR_ENGINE = "auto"                 # auto: pyzbar 가 되면 pyzbar, 아니면 OpenCV / opencv / pyzbar
VALID_QR_CODES = {"ORDER-0001", "ORDER-0002", "BASKET-PASS-TEST"}   # LLM_sam2 주문 QR 과 같은 값
VALID_QR_PREFIXES = ()             # 예: ("ORDER-",) → ORDER- 로 시작하면 모두 인정 (실서비스에선 서버 확인 권장)
QR_SCAN_HZ = 6                     # QR 은 별도 스레드에서 초당 이만큼만 (YOLO 와 CPU 를 덜 다투게)

# --- 움직임 (대기 모드에서 매 프레임, 가볍게)
MOTION_WIDTH = 320                 # 이 폭으로 줄여서 계산
MOTION_DIFF_THRESHOLD = 25         # 밝기 차이 임계값
MOTION_MIN_RATIO = 0.004           # (보관 구역 ∪ ROI) 중 바뀐 픽셀 비율이 이 이상이면 움직임
MOTION_LIGHT_CHANGE_RATIO = 0.5    # 화면 전체가 이만큼 바뀌면 조명 변화로 보고 무시


# ==================================================================== 4. 상태 전이 · 오탐 방지
MAX_FPS = 30                       # 감시(MONITORING) 중 처리 상한
STANDBY_FRAME_FPS = 10             # 대기 모드: 움직임 감지 · 화면 갱신 FPS
STANDBY_INFER_FPS = 2.5            # 대기 모드: YOLO · 장바구니 인식 FPS (움직임이 보이면 즉시 추론)
IDLE_TO_STANDBY_SEC = 3.0          # ROI 에 사람이 이만큼 안 보이면 대기 모드로
MOTION_HOLD_SEC = 1.5              # 움직임이 멈춘 뒤 이만큼은 감시 유지

ARM_STABLE_SEC = 1.0               # 장바구니가 보관 구역에 이만큼 계속 보여야 감시 시작 (켤 때 · 리셋 후 · 반납 후)
OUT_CONFIRM_SEC = 0.5              # 구역 밖에서 이만큼 계속 보여야 '반출'
MISSING_GRACE_SEC = 0.8            # 안 보여도 이만큼은 기다림 (가리는 사람이 없을 때 기준)
OCCLUSION_OVERLAP = 0.25           # 마지막 장바구니 상자를 사람 상자가 이 비율 이상 덮으면 '가림'으로 보고 계속 기다림
PERSON_RECENT_SEC = 5.0            # 사라지기 전 이 시간 안에 사람(또는 움직임)이 없었다면 → 인식 문제로 보고 경보 안 함
ZONE_MARGIN = 0.02                 # 구역 경계 흔들림 무시 폭 (화면 폭 비율, 720p 에서 ≈25px)
BASKET_MAX_SPEED = 0.8             # 장바구니가 1초에 움직일 수 있는 최대 거리 (화면 폭 비율) — 넘으면 오검출
BASKET_JUMP_MIN = 0.10             # 순간이동 판정 최소 거리 (화면 폭 비율)

PRESENCE_MATCH_MIN = 0.5           # 인식이 끊겼을 때 마지막 자리 모습 비교: 4x4 칸 색 일치율 (그리퍼가 들어간 상자 0.75~0.88 / 빈 선반 0~0.19)
PRESENCE_NCC_MIN = 0.3             #   + 밝기 무늬 상관계수 (그리퍼가 들어간 상자 0.58~0.70 / 빈 선반 0.04~0.17). 둘 다 넘으면 자리에 있음

# --- 카메라 흔들림 · 이동: 화면 전체 모습이 크게 바뀌면 판단 보류, 계속 바뀌어 있으면 경보 대신 '카메라 확인' 표시
SCENE_NCC_MIN = 0.45               # 기억한 화면(160x90 흑백)과 지금 화면의 상관계수가 이보다 낮으면 '화면이 바뀜'
CAMERA_MOVED_SEC = 3.0             # 화면이 이만큼 계속 바뀌어 있으면 카메라가 움직였거나 가려진 것 → '카메라 확인' 알림
CAMERA_RECHECK_SEC = 3.0           #   그 뒤 화면이 안정되면 이 시간 안에 보관 구역에서 장바구니가 보여야 함 (안 보이면 경보 — 가리고 가져가기 대비)
CAMERA_HOLD_AFTER_SEC = 1.0        # 흔들림이 멈춘 뒤 이만큼 더 보류

# --- 로봇팔: 로봇이 바구니에 상품을 담는 동안은 반출 판단 보류 (그리퍼가 들어가면 상자 인식이 끊김)
ROBOT_STATUS_URL = "http://127.0.0.1:8000/api/status"   # pickup_web 로봇 상태 (로그인 불필요). None → 안 씀
ROBOT_BUSY_STATES = ("checking", "picking")              # 이 상태면 로봇이 매대 · 바구니에서 움직이는 중
ROBOT_HOLD_AFTER_SEC = 3.0         # 로봇 작업이 끝난 뒤에도 이만큼은 보류 (팔이 빠져나오는 시간)
ROBOT_HOLD_MAX_SEC = 180.0         # '작업 중'이 이보다 오래 계속되면 멈춘 것으로 보고 감시 다시 시작

AUTH_VALID_SEC = 30.0              # QR 인증(키오스크 수령) 후 반출 허용 시간. 들고 나갔다가 다시 놓으면 시간과 상관없이 바로 끝남
CHECKOUT_CLEAR_SEC = 2.0           # 인증 반출 후 ROI 에서 사람이 이만큼 사라지면 '반출 완료' → 초기화
QR_REJECT_LOG_SEC = 3.0            # 같은 잘못된 QR 은 이 간격으로만 기록


# ==================================================================== 5. 경보
ALARM_TITLE = "미인증 장바구니 반출 감지"
RETURNED_VOICE = "장바구니가 돌아왔습니다. 경보를 해제해주세요."   # 경보 중 장바구니가 제자리로 돌아오면 (경보음 사이 안내)
ALARM_VOICE = "QR 인증이 확인되지 않았습니다. 장바구니를 제자리에 놓아주세요."
AUTH_VOICE = "QR 인증이 확인되었습니다."   # None → 인증 안내 음성 없음
RESET_VOICE = "경보를 해제했습니다."       # 음성 명령으로 해제했을 때
ALARM_REPEAT_SEC = 6.0             # 경보 음성 반복 간격 (리셋 전까지)
ALARM_SIREN = True                 # 음성 앞에 경고음
STOP_VOICE_WHEN_RETURNED = False   # 경보는 관리자가 [경보 해제] 할 때까지 계속 울림 (True → 제자리로 돌아오면 음성만 멈춤)
ALARM_CLEAR_ON_RETURN = False      # True → 장바구니가 보관 구역에 ARM_STABLE_SEC 동안 다시 보이면 경보 자동 해제
                                   # False(기본) → [경보 해제 / 리셋] 으로만. 프로그램이 다시 켜져도 경보는 이어서 울림
AUDIO_OUTPUT_MATCH = "Speaker"     # 경고음 · 음성을 낼 출력 장치 (이름에 이 글자가 든 것, 노트북 내장 "Speaker + Headphones").
                                   # HDMI 모니터 · 블루투스가 기본 출력이 돼도 여기로. None → 시스템 기본 출력

TTS_ENGINE = "auto"                # auto: edge-tts → gTTS → pyttsx3 순 (앞의 둘은 처음 한 번만 인터넷 필요, 캐시)
TTS_EDGE_VOICE = "ko-KR-SunHiNeural"
TTS_LANG = "ko"
TTS_RATE = 165                     # pyttsx3 말하기 속도

SNAPSHOT_JPEG_QUALITY = 90
EVIDENCE_BUFFER_SEC = 3.0          # 경보 직전 영상 보관 시간 (반출 시작 순간 스냅샷용)


# --- 음성으로 경보 해제: 경보가 울리는 동안에만 노트북 내장 마이크로 듣고 "경보 해제해줘" 를 알아들으면 해제
VOICE_RESET_ENABLE = True
VOICE_MIC_MATCH = "Digital Microphone"   # 마이크 (PipeWire 장치 설명에 든 글자). 노트북 내장 = Digital Microphone
VOICE_RESET_WORDS = ("경보", "알람", "사이렌")        # 이 중 하나 +
VOICE_RESET_ACTIONS = ("해제", "꺼", "끄", "멈춰", "멈추", "그만", "중지")   # 이 중 하나가 들리면 해제
VOICE_RMS_MIN = 600                # 이보다 작은 소리는 말이 아님 (16bit RMS)
VOICE_ENV_PATH = os.path.join(BASE_DIR, "..", "pickplace_LLM", "LLM_sam2", ".env")   # OpenAI 키 (Whisper STT)
VOICE_STT_MODEL = "whisper-1"


# ==================================================================== 6. 웹(pickup_web) 연동
# 웹 관리자 화면의 🛒 반출 감시 탭이 이 프로그램의 영상·상태를 보여 주고, 키오스크 QR 수령 완료를 알려 준다.
WEB_BRIDGE_ENABLE = True
WEB_BRIDGE_HOST = "127.0.0.1"      # 같은 PC 의 웹 서버만 접근 (관리자 로그인은 웹 서버가 확인)
WEB_BRIDGE_PORT = 8010             # 웹 서버 쪽 PICKUP_GUARD_URL 과 맞출 것
STREAM_WIDTH = 960                 # 웹으로 보내는 영상 폭 (원본 1280 → 줄여서 CPU · 대역폭 절약)
STREAM_FPS = 10


# ==================================================================== 내부에서 쓰는 함수 (고칠 필요 없음)
def is_valid_qr(text):
    text = (text or "").strip()
    return text in VALID_QR_CODES or any(text.startswith(p) for p in VALID_QR_PREFIXES if p)


def default_runtime():
    return {"basket_zone": list(DEFAULT_BASKET_ZONE), "alert_roi": list(DEFAULT_ALERT_ROI), "color": None,
            "slots": {k: list(v) for k, v in DEFAULT_SLOTS.items()}}


def load_runtime():
    """화면에서 바꾼 구역 · 색상 등록값 (없으면 기본값)."""
    data = default_runtime()
    try:
        with open(ZONES_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        for key in data:
            if key in saved:
                data[key] = saved[key]
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as e:
        print(f"[config] {ZONES_PATH} 를 읽지 못해 기본값 사용 ({e})")
    return data


def save_runtime(data):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = ZONES_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, ZONES_PATH)
