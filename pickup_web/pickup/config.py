"""경로와 설정값 (한곳에서 관리)"""
import os
from pathlib import Path

# ---- 경로
BASE = Path(__file__).resolve().parent.parent   # pickup_web/
STATIC = BASE / "static"
PRODUCT_IMG_DIR = STATIC / "img" / "products"   # 상품 사진: {상품 id}.png 를 넣으면 화면에 바로 나옴 (없으면 이모티콘)
DATA = BASE / "data"

PRODUCTS_FILE = DATA / "products.json"         # 상품 목록 (서버, 로봇 노드, 브라우저 데모가 함께 읽음)

REC_DATA = DATA / "recommend"                  # 추천 입력 (Colab 분석 결과)
RECS_FILE = REC_DATA / "our_recs.json"         # 대체 상품, 예비 인기도
HYBRID_FILE = REC_DATA / "hybrid_scores_optimized.json"
SAME_FILE = REC_DATA / "same_aisle_scores.json"
CROSS_FILE = REC_DATA / "cross_aisle_scores.json"
# 첫 화면 단골 손님 추천: "r" = 재구매율 R (기본) / "lgbm" = LightGBM 랭킹 (data/recommend/lgbm_v1, pickup/rec_lgbm.py)
#   lightgbm 이 없거나 모델 파일이 없으면 경고만 찍고 "r" 로 동작. 환경변수로도 바꿀 수 있음 (재생 비교용)
REC_HOME_MODEL = os.environ.get("PICKUP_REC_HOME_MODEL", "r")
# LGBM 첫 화면은 장바구니가 비어 있음 (학습 때는 1개 이상): "zero" = 장바구니 특징 0 / "fill" = 학습 평균
REC_LGBM_EMPTY_BASKET = os.environ.get("PICKUP_REC_LGBM_EMPTY_BASKET", "zero")
# 장바구니 추천 3칸 (비교 실험용, 기본 "A"):
#   A 지금 (방금 담은 상품 S→C 2 + 장바구니 전체 1)   B 예전에 산 상품(R 순) 먼저, 남는 칸은 A
#   C 1칸 최근에 산 상품 + 1칸 S→C + 1칸 안 사 본 인기 상품   D C 와 같은데 1칸을 LGBM 상위 예전 구매로
#   R+sc_new / R+newpop / R+lgbm  R 1칸 (산 상품 R 1위) + 새 상품 후보 2칸 (S→C / item_new_pop / model_newitem)
#   bandit  로그인 손님마다 LinUCB 가 A · B · C · D · A+newpop · R+newpop 중 하나를 골라 장바구니 세션 동안 고정
#           (pickup/rec_bandit.py, 비로그인 손님은 A). 아래 PICKUP_BANDIT_* 는 bandit 일 때만 씀
REC_CART_MODE = os.environ.get("PICKUP_REC_CART_MODE", "A")
BANDIT_WARM_FILE = REC_DATA / "bandit_v1" / "warm_start.json"   # 사전 학습 값 (analysis/scripts/bandit_export_warm.py 가 만듦)
BANDIT_LEARN = os.environ.get("PICKUP_BANDIT_LEARN", "1") != "0"          # 0: 고르기만 하고 학습 안 함 (시연 고정용)
BANDIT_ALPHA = float(os.environ.get("PICKUP_BANDIT_ALPHA", "0.2"))         # UCB 탐색 폭
BANDIT_LAMBDA = float(os.environ.get("PICKUP_BANDIT_LAMBDA", "3.5"))       # 보상 = (클릭 + λ × 새 상품 클릭) / 노출
BANDIT_EPS = float(os.environ.get("PICKUP_BANDIT_EPS", "0.05"))            # 이 확률로 팔을 무작위로 (선택 확률을 기록, 0 이면 없음)
BANDIT_IDLE_MIN = float(os.environ.get("PICKUP_BANDIT_IDLE_MIN", "30"))    # 장바구니 추천이 이만큼(분) 없으면 세션 마감
# 장바구니 칸3 '새 상품 칸' (REC_CART_MODE="A" 일 때, pickup/rec_newitem.py). 칸1 · 칸2 는 그대로
#   "sc" 장바구니 전체 S→C (지금 그대로, 기본) / "sc_new" 새 상품 후보 중 S→C / "newpop" 새 상품 인기 / "lgbm" model_newitem
NEWITEM_MODE = os.environ.get("PICKUP_NEWITEM_MODE", "sc")

# 서버가 만드는 파일 (git 제외, /data 로 공개하지 않음)
# PICKUP_RUNTIME_DIR 로 바꿀 수 있음 (테스트용 DB 를 따로 쓸 때: 운영 데이터에 테스트 주문이 섞이지 않게)
RUNTIME = Path(os.environ["PICKUP_RUNTIME_DIR"]).resolve() if os.environ.get("PICKUP_RUNTIME_DIR") else DATA / "runtime"
INVENTORY_FILE = RUNTIME / "inventory.json"    # 재고 (진열·창고)
ORDERS_FILE = RUNTIME / "orders.json"          # 주문·픽업 기록 (token 포함)
HISTORY_FILE = RUNTIME / "customer_history.db" # 고객 구매 이력·추천 반응
USERS_FILE = RUNTIME / "users.json"            # 로그인 계정 (비밀번호는 해시)
BAG_PHOTO_DIR = RUNTIME / "bag_photos"         # 봉투 '담긴 모습' 사진 {photo_token}.jpg (수령 · 만료 때 지움)

# ---- 재고
LOW_STOCK = 1                   # 진열 재고가 이 개수 이하이면 보충 필요

# ---- 픽업
PICKUP_EXPIRE_MIN = 30          # 준비 완료 후 이 시간(분)이 지나면 만료 (--pickup-expire-min 으로 바꿀 수 있음)
PICKUP_LETTER = "A"             # 픽업 번호 앞 글자 (A-001 ~ A-999 를 돌아가며 사용)
QR_PREFIX = "ROKEY-PICKUP:"     # QR 내용 = QR_PREFIX + pickup_token
EXPIRED_SHOW_MIN = 180          # 직원 화면 "픽업 대기"에 만료된 주문을 보여 주는 시간(분)
FAIL_MAX = 10                   # verify / manual: FAIL_WINDOW_SEC 초 안에 이만큼 틀리면
FAIL_WINDOW_SEC = 60            #   그 IP 는 잠시 막음 (429). 로그인 실패에도 같은 기준 사용

# ---- 로봇이 건너뛴 상품 (done 의 skipped, pickup/skip_reasons.py): 항상 직원이 대신 전달
#   직원 준비 상품처럼 done 때 재고에서 빼고 판매로 기록, 분석 robot_logs 에 kind='skip' 으로 남음
# 데모 로봇(--mock)이 건너뛸 상품: "spam_can" · "spam_can,cola" · "random:0.3" (상품마다 30%). 비우면 건너뛰지 않음
MOCK_SKIP = os.environ.get("PICKUP_MOCK_SKIP", "").strip()

# ---- 손 감지 일시정지 (원준 vision_project emergency 노드의 /emergency/status, pickup/emergency_watch.py)
#   로봇이 집는 중 손이 다가와 멈추면 손님 진행 화면에 안내, 로봇이 fault 로 멈추면 직원 · 관리자 화면 배너
# 받을 토픽. "off" 면 구독하지 않음 (손님 · 직원 화면 모두 예전과 같음)
EMERGENCY_TOPIC = os.environ.get("PICKUP_EMERGENCY_TOPIC", "/emergency/status").strip() or "off"
EMERGENCY_HOLD_SEC = 1.0        # 멈춤이 풀린 뒤에도 안내를 남겨 두는 시간 (깜빡임 방지)
EMERGENCY_STALE_SEC = 3.0       # 이 시간 동안 토픽이 안 오면 손님 안내 자동 해제 (노드가 죽었을 때 계속 떠 있지 않게)
# 데모 로봇(--mock)이 첫 상품을 집는 도중 멈춤을 흉내: "1"(= hand) · "hand" · "safety" · "fault" (fault 는 주문이 오류로 끝남). 기본 꺼짐
MOCK_HAND_PAUSE = os.environ.get("PICKUP_MOCK_HAND_PAUSE", "").strip().lower()

# ---- 봉투 사진 (로봇 /order_photo, pickup/photos.py). 없거나 실패해도 주문 완료 · QR 은 그대로
PHOTO_MAX_BYTES = 1_000_000     # 로봇이 보낸 이미지가 이보다 크면 버림
PHOTO_MAX_PIXELS = 4096 * 4096  # 압축 폭탄 막기 (픽셀을 풀기 전에 크기 확인)
PHOTO_MAX_SIDE = 1280           # 웹이 다시 인코딩할 때 긴 변 (px)
PHOTO_QUALITY = 80              # JPEG 품질 (PHOTO_TARGET_BYTES 를 넘으면 70 · 60 으로 낮춤)
PHOTO_TARGET_BYTES = 200_000
PHOTO_PENDING_SEC = 300         # done 보다 먼저 온 사진을 기다려 주는 시간 (초)

# ---- 키오스크 안내 음성 (pickup/announce.py). PICKUP_ANNOUNCE=0 이면 전부 끔 (재생 · 이벤트 없음)
ANNOUNCE_ENABLED = os.environ.get("PICKUP_ANNOUNCE", "1") != "0"
# 문구 · 목소리는 세진 음성 코드 config 에서 ast 로 읽음 (import 안 함). 없거나 깨지면 아래 기본값
ANNOUNCE_SOURCE = Path(os.environ.get("PICKUP_ANNOUNCE_SOURCE") or BASE.parent / "pickplace_LLM" / "LLM_sam2" / "config.py")
ANNOUNCE_CACHE = RUNTIME / "announce_cache"     # 만든 mp3 ({키}[_{칸}]-{문구·목소리 해시}.mp3, git 제외)
ANNOUNCE_BASKETS = (1, 2)                       # {basket} 문구를 미리 만들 칸 번호 (지금은 {basket} 문구를 쓰지 않음)
ANNOUNCE_EVENT_TTL = 10                         # 키오스크가 다시 연결될 때 이 초보다 오래된 안내는 다시 보내지 않음
# 세진 문구 중 키오스크가 쓰는 것. 칸 번호가 들어가는 pickup{basket} · warn_wrong{basket} 은 쓰지 않음
#   (CCTV · 칸 번호와 합치지 않음 — 수령 안내는 웹 전용 pickup_any / pickup_staff). 세진 파일은 그대로
ANNOUNCE_KEYS = ("show_qr", "qr_invalid", "warn_no_qr", "goodbye")
ANNOUNCE_DEFAULT_MESSAGES = {                   # 세진 VOICE_MESSAGES 와 같은 문구 (그 파일을 못 읽을 때)
    "show_qr":    "어서 오세요. 화면 속 QR 코드를 보여주세요.",
    "qr_invalid": "확인되지 않는 QR 코드입니다. 화면 속 QR 코드를 다시 보여주세요.",
    "warn_no_qr": "잠시만요! QR 코드를 먼저 확인해야 물품을 가져가실 수 있습니다. 화면 속 QR 코드를 보여주세요.",
    "goodbye":    "감사합니다, 안녕히 가십시오.",
}
ANNOUNCE_DEFAULT_WARNINGS = ("warn_no_qr",)   # 경고: 삐삐 후, 재생 중인 안내를 끊고 먼저
ANNOUNCE_DEFAULT_VOICE = {"voice": "ko-KR-SunHiNeural", "rate": "+0%", "pitch": "+0Hz"}   # 세진 TTS_VOICE · TTS_RATE · TTS_PITCH
ANNOUNCE_WEB_MESSAGES = {                       # 웹 전용 (세진 파일에 없음): 수령 안내 (칸 번호 없이)
    "pickup_any":   "주문이 확인되었습니다. 장바구니에 있는 물품을 가져가 주세요.",
    "pickup_staff": "주문이 확인되었습니다. 직원에게 물품을 받아 가 주세요.",
    "pickup_mixed": "나머지 물품은 직원에게 받아 가 주세요.",                       # 로봇 + 직원 상품: pickup_any 뒤에 이어서
    "qr_already_picked": "이미 수령한 주문입니다.",
    "qr_expired":   "픽업 시간이 지난 주문입니다. 직원에게 문의해 주세요.",
    "qr_not_ready": "아직 물품을 담고 있습니다. 잠시 후 다시 보여주세요.",
    "qr_too_many":  "잠시 후 다시 시도해 주세요.",                                  # 실패가 너무 많아 잠깐 막힘
    "qr_network":   "서버에 연결할 수 없습니다. 직원을 불러 주세요.",
}

# ---- 로그인
SESSION_HOURS = 12              # 로그인 유지 시간

# ---- 분석 (관리자 Analytics Dashboard)
# 분석 테이블은 고객 구매 이력과 같은 SQLite 파일(HISTORY_FILE)에 함께 둠 (DB 파일을 하나 더 만들지 않음)
INVENTORY_POLICY_FILE = DATA / "inventory_policy.json"   # 재고 정책 (입고 소요 기간, 검토 주기, 안전재고, 설정 목표 재고)
# Packing Planning 오프라인 실험 결과 (packing_planning/results/<실행>/comparison.csv). 없으면 "결과 없음"으로 표시
PACKING_RESULTS_DIR = Path(os.environ.get("PACKING_RESULTS_DIR") or BASE.parent / "packing_planning" / "results")
REC_EVAL_FILE = BASE / "analysis" / "recommender" / "evaluation_v3" / "experiment_results.csv"   # 추천 오프라인 평가 (실험 탭)
ANALYTICS_TZ_HOURS = 9          # 표시 기준 시간대 Asia/Seoul (UTC+9, 서머타임 없음)

# ---- 장바구니 반출 감시 (../basket_guard) 연동: 관리자 🛒 반출 감시 탭, 키오스크 수령 완료 → 반출 허용
GUARD_URL = os.environ.get("PICKUP_GUARD_URL", "http://127.0.0.1:8010")   # basket_guard 의 web_link (같은 PC)
GUARD_DIR = Path(os.environ.get("PICKUP_GUARD_DIR") or BASE.parent / "basket_guard")   # ▶ 감시 시작 버튼이 실행할 폴더
