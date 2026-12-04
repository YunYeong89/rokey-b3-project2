"""pickplace 설정 — 바꿀 값은 전부 여기 있습니다.

  1. 상품 (pickup_web 의 products.json) + DINO 가 찾을 영어 이름
  2. 카메라 · Grounding DINO
  2-1. 인식기 고르기 — SAM2 + DINOv3 (기본) / Grounding DINO / 팀원 코드
  3. 로봇 · 그리퍼
  4. 위치 (매대 촬영 자세 / 봉투 촬영 자세 / 봉투 바닥 중심 / 봉투 깊이)  ← 예시값. teach.py 로 티칭하면 positions.json 이 우선 적용
  5. 집기 (깊이 보정, 접근 거리)
  6. 봉투 빈자리 · 쌓기 · 정리 (자리가 없으면 다른 물품을 옮겨서 자리 만들기)
  7. 넣는 순서 — 무거운 물품 → 큰 물품 → 가볍고 작은 물품 (상품별 무게·크기 표)
  8. 집는 우선순위 — ① 가까운 물품 → ② 무거운 물품 (매대를 찍어 보고 정함)
  9. 정면(수평) 집기 — 캔 음료·컵라면은 앞에서 정중앙을 수평으로 집고, 수평 그대로 봉투 바닥 가까이 놓음
  10. 봉투에서 꺼내기 (LLM 음성 "빼기") — 꺼낸 상품을 탁자 위 '내려놓는 곳' 에
  (맨 아래) 내부에서 쓰는 함수 — 고칠 필요 없음
"""
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
POSITIONS_FILE = os.path.join(BASE_DIR, "positions.json")             # teach.py 가 만드는 티칭 좌표
GRIPPER2CAM_FILE = os.path.join(DATA_DIR, "T_gripper2camera.npy")     # 실습 핸드아이 캘리브레이션 결과 (mm)
LAST_DETECTION_IMAGE = os.path.join(DATA_DIR, "last_detection.jpg")   # 마지막으로 찾은 결과 그림
LAST_BAG_IMAGE = os.path.join(DATA_DIR, "last_bag.jpg")               # 마지막 봉투 인식 (파랑 테두리 · 빨강 중앙 점 · 초록 직사각형)
BAG_RECT_FILE = os.path.join(DATA_DIR, "bag_rect.json")               # 인식한 봉투 직사각형 (vision/bag.py)
LAST_BASKET_IMAGE = os.path.join(DATA_DIR, "last_basket.png")         # 마지막 봉투 지도 (빈자리·쌓을 자리·옮길 물건)


# ==================================================================== 1. 상품
# 상품 목록: 이 폴더의 data/products.json (웹 pickup_web 의 products.json 복사본 — 웹 목록이 바뀌면 이 파일을 바꿔 넣기)
#   이 폴더 밖 파일은 읽지 않는다 (pickplace_LLM 폴더 하나만 있으면 돌게)
LOCAL_PRODUCTS_FILE = os.path.join(DATA_DIR, "products.json")
# 웹 목록에서 robot: false 지만 pickplace 로봇이 집을 상품 → products.json 값 위에 덮어쓸 값 (웹 파일은 바꾸지 않음)
#   (콜라 · 컵라면은 이제 웹 목록에서도 robot: true — 비워 둠. 예: {"water": {"shelf": "lower"}})
EXTRA_ROBOT_PRODUCTS = {}
# 웹 목록에 아예 없는 상품 (pickplace 에서만 씀) — 사이다 · 빼빼로는 이제 웹 목록에 있음. 형식은 products.json 항목과 같음
NEW_PRODUCTS = []
# packing = 담는 순서를 정할 때 LLM 에 주는 담기 속성 (PICK_PRIORITY = "llm" 에서만 씀, products.json 상품도 같은 이름의 필드)
#   rigid 단단함 / upright_only 세워야 함 / can_lie 눕혀도 됨 / rolls_when_lying 눕히면 구름 / top_only 맨 위 전용
#   stack_on_top 위에 올려도 되나 ("yes" / "light_only" 가벼운 것만 / "no") / non_food 식품 아님
#   깨짐(fragile)은 packing 에 넣지 않고 로봇이 쓰는 fragile 값(products.json, EXTRA_ROBOT_PRODUCTS 반영 후)을 그대로 씀
#   packing 이 없는 상품은 보수적 기본값 (rigid false, top_only true, stack_on_top "no")
# 키보드·명령에서 쓰는 다른 이름 → 상품 id
PRODUCT_ALIASES = {
    "펩시": "pepsi", "pepsi": "pepsi", "코카콜라": "cola", "코크": "cola", "coke": "cola",
    "사이다": "cider", "cider": "cider",
    "라면": "cup_ramen", "신라면": "cup_ramen", "ramen": "cup_ramen",
    "빼빼로": "pepero", "pepero": "pepero", "쫄병": "snack_bag", "참치": "tuna_can", "스팸": "spam_can",
    "파인애플": "pineapple", "pineapple": "pineapple",
}

# Grounding DINO 는 영어로 찾는다. 상품 id → 찾을 때 쓸 영어 설명 (잘 안 찾아지면 여기를 바꾸기)
DINO_PROMPTS = {
    "tuna_can":    "tuna can",
    "spam_can":    "spam can",
    "milk_pack":   "small milk carton",
    "soap_box":    "soap box",
    "choco_box":   "chocolate box",
    "snack_bag":   "snack bag",
    "mini_tissue": "tissue pack",
    "egg_pack":    "egg carton",
    "new_item":    "object",
    "cola":        ["red coca cola can", "black pepsi can"],   # 목록 = 여러 이름 모두 이 상품 (펩시도 일단 콜라 범주)
    "cider":       "white cider can",    # 시뮬 실측: "cider can" 이면 펩시를 사이다로 부름 → 색을 넣으니 펩시·사이다가 갈림
    "cup_ramen":   "red noodle cup",     # 실측(첫 매대 사진): "ramen cup" 0.38 → "red noodle cup" 0.55, 콜라 2개도 그대로 찾음
    "pepero":      "pepero box",         # (시뮬 확인 안 함)
    "pineapple":   "toy pineapple",      # (확인 안 함)
}
# 상품이 아닌 것. 모든 상품 이름과 함께 한꺼번에 찾게 하면(경쟁) 사람·손을 상품으로 착각하지 않는다.
# (실측: "tuna can" 만 찾게 하면 사람을 tuna 0.37 로 잘못 찾음 → 경쟁시키면 person 0.84 로 분리되어 오인식 0건)
DINO_DISTRACTORS = ["person", "hand"]


def prompts_of(pid):
    """상품 id → DINO 이름 목록 (DINO_PROMPTS 값이 문자열이면 하나)"""
    v = DINO_PROMPTS.get(pid, pid.replace("_", " "))
    return list(v) if isinstance(v, (list, tuple)) else [v]


def all_prompts():
    """모든 상품의 DINO 이름 (중복 없이)"""
    return list(dict.fromkeys(p for pid in DINO_PROMPTS for p in prompts_of(pid)))


# ==================================================================== 2. 카메라 · Grounding DINO
COLOR_TOPIC = "/camera/color/image_raw"
DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw"   # 컬러에 맞춘 깊이 (mm)
CAMERA_INFO_TOPIC = "/camera/color/camera_info"
CAMERA_TIMEOUT = 5.0           # 사진을 기다리는 최대 시간(초)
SETTLE_SEC = 0.5               # 촬영 자세에 도착한 뒤 흔들림이 멎을 때까지 기다리는 시간

DINO_MODEL = "IDEA-Research/grounding-dino-tiny"   # 처음 한 번 내려받음 (~700MB), 이후 캐시
BOX_THRESHOLD = 0.35           # 이 점수 이상인 상자만 인정 (오인식이 많으면 올리기)
TEXT_THRESHOLD = 0.25
LABEL_MARGIN = 0.05            # (우선순위 집기) 상자의 1등 이름 점수가 2등보다 이만큼 높아야 그 상품으로 인정
SIZE_CHECK = (0.75, 1.3)       # (우선순위 집기) 상자 폭 x 깊이로 잰 실제 폭이 표의 폭(짧은 변)의 이 배율 안이어야 인정
                               #   상자마다 '폭이 맞는 주문 상품' 중 이름 점수가 가장 높은 것으로 정함
                               #   (DINO 가 빨간 컵라면을 콜라로 부름 — 시뮬 0.37~0.45 → 폭 98mm 라 컵라면으로 다시 정함)
SIZE_MIN_SCORE = 0.15          # 그때 그 상품 이름 점수가 이 이상이어야 함 (시뮬: 콜라로 불린 앞 컵라면의 컵라면 점수 0.18)
                               #   DINO 1등 이름이 주문 상품일 때만 바로잡음 — 펩시·사이다로 불린 상자는 그대로 제외 (펩시도 콜라 점수 0.16)
SIZE_RELABEL_MIN_SCORE = 0.05     # DINO 가 다른 상품 이름으로 불렀는데 그 상품 폭과 안 맞으면 → 폭 맞는 주문 상품 이름 점수가 이만큼만 돼도 인정
                               #   (3cm 간격 시뮬: 혼자 선 컵라면을 '콜라' 0.53~0.65 로 부르고 컵라면 점수 0.07~0.13. 스팸·과자는 0.01~0.02)
OCCLUDED_RATIO = 0.3           # 더 가까운 다른 상자가 이 비율 넘게 덮으면 '뒤에 가려진 물건' → 이번엔 안 집음 (깊이가 앞 물건 것이라)
NMS_IOU = 0.6                  # (우선순위 집기) 이보다 많이 겹치는 상자는 같은 물건으로 보고 점수 높은 것만 남김
DINO_THREADS = 4               # CPU 스레드 수


# ==================================================================== 2-1. 인식기 고르기 — Grounding DINO / SAM2 + DINOv3 / 팀원 코드
# 로봇 코드는 인식기가 무엇이든 같은 모양의 답(vision/detector.py 의 Box)만 받는다 → 여기 한 줄만 바꾸면 됨
#   "sam2_dinov3" : Grounding DINO 상자 → SAM2 로 물건 나누기(마스크) + DINOv3 로 어느 상품인지 맞히기 (vision/sam2_dinov3.py, 갤러리 사진 필요)
#   "gdino"       : Grounding DINO (원래 pickplace 방식, 위 2번 설정 — 갤러리 없이 바로 됨, 시뮬 검증 끝)
#   "external"    : 팀원이 만든 인식 함수를 그대로 연결 (vision/external.py, 아래 EXTERNAL_DETECTOR)
# 실행할 때 바꾸기: --detector gdino  또는  PICKPLACE_DETECTOR=gdino python3 main.py
DETECTOR = os.environ.get("PICKPLACE_DETECTOR", "sam2_dinov3")
DEVICE = "auto"                # "auto" = GPU 있으면 cuda, 없으면 cpu  ("cuda", "cpu" 로 고정 가능)

# --- SAM2 (물건 나누기) — SAM2 는 글자를 못 알아들어서, Grounding DINO(위 2번)가 일반 단어로 찾은 상자를 SAM2 에 준다 (승인 불필요)
SAM2_MODEL = "facebook/sam2.1-hiera-tiny"   # 약 150MB. 더 정확하게: sam2.1-hiera-small / base-plus / large (봉투 인식도 이 모델)
SAM2_PROMPTS = ["can", "cup", "box", "bottle", "pack", "snack"]   # 일반 단어로 '물건'만 찾음 (상품 구분은 DINOv3 가 함). snack: 과자 · 빼빼로 · 참치가 잘 잡힘 (매대 사진 확인)
SAM2_THRESHOLD = 0.25          # Grounding DINO 점수가 이 이상인 상자만 (매대·봉투까지 잡히면 올리기)
SAM2_MIN_IOU = 0.6             # SAM2 가 스스로 매긴 마스크 점수가 이 이상인 것만
SAM2_MERGE_IOU = 0.6           # 여러 단어가 같은 물건을 잡았을 때: 마스크가 이 비율 넘게 겹치면 하나로
SAM2_MAX_AREA = 0.25           # 사진의 이 비율보다 큰 마스크는 물건이 아님 (매대 판·벽)

# --- DINOv3 (어느 상품인지) — 갤러리(상품별 참조 사진)와 특징 비교
DINOV3_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"   # 팀원이 쓰는 크기로 (vitb16, vitl16 …)
GALLERY_DIR = os.path.join(DATA_DIR, "gallery")             # data/gallery/<상품 id>/*.jpg  (폴더 이름 = config 의 상품 id)
GALLERY_FILE = os.path.join(GALLERY_DIR, "embeddings.npz")  # 인식기가 시작할 때 사진으로 만드는 특징 파일 (git 에 안 올림)
CROP_PAD = 8                   # 물건 조각을 자를 때 상자 둘레 여유(px)
DINOV3_MIN_SIM = 0.35          # 가장 닮은 상품과의 코사인 유사도가 이보다 낮으면 모르는 물건 "?" (realsense_check 로 맞추기)
DINOV3_TEMPERATURE = 0.05      # 유사도 → 0~1 점수 (softmax) 의 날카로움. 작을수록 1등 점수가 1 에 가까움

# --- 팀원 코드 연결 (DETECTOR = "external") — "모듈:함수"  (모듈은 pickplace 폴더 기준 import 경로, 예: "team_vision.infer:detect")
#   함수(bgr 사진) → [{"pid" 또는 "label", "score", "box": [x1, y1, x2, y2], "mask"(선택), "scores"(선택)}, ...]
#   자세한 형식: vision/external.py
EXTERNAL_DETECTOR = os.environ.get("PICKPLACE_EXTERNAL", "")


# ==================================================================== 3. 로봇 · 그리퍼
ROBOT_ID = "dsr01"
ROBOT_MODEL = "m0609"
VELOCITY, ACC = 30, 30             # 처음 실제 팔 시험이라 절반으로 (원래 60, 60)
FRAGILE_VELOCITY, FRAGILE_ACC = 15, 15   # (원래 30, 30) fragile 상품(계란 등)은 천천히

GRIPPER_NAME = "rg2"
TOOLCHARGER_IP = "192.168.1.1"     # --gripper modbus (실제 RG2 직결)
TOOLCHARGER_PORT = "502"
GRIPPER_FORCE = 400
FRAGILE_GRIPPER_FORCE = 150        # fragile 상품은 약하게
GRIPPER_TIMEOUT = 5.0              # 그리퍼 동작 대기 최대 시간(초)
GRIP_WIDTH_DMM = 400               # --gripper ros: 물건을 문 상태의 너비(1/10mm, 400=40mm)

JREADY = [0, 0, 90, 0, 90, 90]     # 대기 자세 (joint, deg) — J6 90° (원래 [0, 0, 90, 0, 90, 0])


# ==================================================================== 4. 위치 (예시값 — teach.py 로 교체)
# 매대 촬영 자세 (joint, deg). products.json 의 "shelf" 값(upper / lower)으로 고른다.
# 예시값 = 실제 배치 사진 3장으로 잡은 배치(매대 앞 끝 x≈650mm, 윗칸 판 높이 330mm, 아래 칸 30mm)에서
#   카메라가 매대를 정면에서 내려다보는 자세 (가상 로봇 역기구학으로 계산 — 실제 로봇은 teach.py 로 티칭)
VIEW_POSES = {
    "upper": [-40.9, -27.6, 75.2, 32.7, 85.8, 61.0],      # 카메라 (180, -15, 760), 35° 아래 → 윗칸 컵라면~사이다가 한 화면에
    "lower": [-18.0, -22.6, 147.8, 113.2, 17.4, -32.6],   # 카메라 (250, -5, 330) → 아래 칸 물건 쪽
}
# 담는 곳 = 비닐봉투 (거치대에 입구를 벌려 세워 둔 봉투). 코드 안 이름은 BASKET_* 그대로 쓴다.
# 봉투 촬영 자세 (joint, deg) — 카메라가 봉투 '바로 위'에서 내려다보는 자세가 좋다
#   (비스듬히 보면 높은 물건 뒤 바닥이 가려져 깊이가 비고, 봉투 일부가 화면 밖으로 나감)
#   예시값: 아래 BASKET_CENTER 기준 카메라가 중심에서 8mm, 바닥 위 555mm (가상 로봇에서 계산)
BASKET_VIEW_POSE = [80.6, 19.6, 66.5, 0.0, 93.9, 80.6]   # 카메라가 봉투 위 약 46cm 에서 내려다봄 (봉투 자리 기준 계산값)
#   팔꿈치(J3)를 굽힌 해로 고름 — J3=0 (팔을 다 편 자세)이면 특이점이라 여기서 봉투 안 물건 위로 직선 이동이 멈춤 (시뮬 확인)
# 봉투 바닥 중심 [x, y, z, rx, ry, rz] — 그리퍼 끝을 바닥 중심에 댄 자세 (그리퍼는 아래를 향함)
#   z = 바닥 높이, 방향(rx, ry, rz) = 봉투 안에서 집고 놓을 때의 그리퍼 방향
BASKET_CENTER = [53.0, 605.0, 0.0, 0.0, 180.0, 0.0]     # RViz 화면에 다시 표시해 준 빨간 네모 자리 (탁자 위, 로봇에서 약 61cm, 예시값)
BASKET_SIZE = (200.0, 150.0)       # 상자(봉투) 안쪽 크기 (가로, 세로) mm — 가로가 BASKET_YAW 방향 (상자 안쪽 200x150x200, 바깥 220x170x210)
BASKET_YAW = 0.0                   # 봉투 가로 방향이 base x축과 이루는 각도(deg) — 빨간 네모가 x 방향으로 긴 모양
# --- 봉투 인식 (vision/bag.py) — 물건을 집기 전에 봉투 촬영 자세에서 RealSense 로 찍어, 불규칙한 봉투를 직사각형으로
#   SAM 테두리 → 중앙 점 → 테두리의 긴 쪽 방향에 BAG_LONG x BAG_SHORT. 찾으면 위의 BASKET_CENTER(x, y) · BASKET_SIZE · BASKET_YAW 를 덮어씀
#   못 찾으면 담기를 시작하지 않음 (BagError). 끄기: PICKPLACE_BAG_DETECT=0 (티칭한 자리를 그대로 씀)
BAG_DETECT = os.environ.get("PICKPLACE_BAG_DETECT", "1") != "0"
BAG_LONG, BAG_SHORT = 200.0, 150.0   # 직사각형 긴 쪽 · 짧은 쪽 (mm) — 상자 안쪽 200 x 150 (바깥 220 x 170 x 210)
BAG_PROMPTS = ["white plastic bag"]  # 봉투를 찾을 말 (Grounding DINO) → 테두리는 SAM2 (SAM2_MODEL)
BAG_MIN_SCORE = 0.5                  # 상자 · 마스크 점수가 이 이상
BAG_SHOTS = 3                        # 찍는 장수 (서로 맞는지 확인)
BAG_MAX_SPREAD, BAG_MAX_TURN = 15.0, 12.0   # 장마다 중심(mm) · 방향(°) 차이가 이보다 크면 안 믿음
BAG_HANDLE = 50.0                    # 이보다 가는 부분(mm)은 손잡이 · 꼬리로 보고 중심 계산에서 뺌
BAG_AREA_CM2 = (300.0, 1800.0)       # 위에서 본 봉투 넓이 범위 (작으면 덜 펼쳐짐, 크면 탁자 등을 잘못 봄)
BAG_MIN_ASPECT = 1.08                # 긴 쪽 / 짧은 쪽이 이보다 작으면 방향을 알 수 없음 → BASKET_YAW
BAG_MIN_COVER = 0.85                 # 직사각형 중 봉투 안에 있어야 하는 비율
BAG_MAX_NUDGE = 40.0                 # 봉투 안에 들어가게 중앙 점을 옮겨 볼 최대 거리 (mm)
BAG_MAX_SHIFT = 200.0                # 티칭한 봉투 자리에서 이보다 멀면(mm) 잘못 본 것으로 봄
BAG_MAX_CUT = 40.0                   # 봉투 몸통이 사진 가장자리에서 이보다 길게(mm) 잘리면 안 믿음
BAG_MIN_DEPTH = 0.4                  # 봉투 픽셀 중 깊이를 읽은 비율이 이 이상 (비닐은 잘 안 읽힘)
BAG_MAX_HEIGHT = 350.0               # 봉투 바닥 위 이보다 높은 깊이는 잘못 잰 것 (mm)
CONTAINER_DEPTH = 150.0            # 평소 채우는 높이(mm) — 쌓은 물건 윗면을 바닥에서 이 높이까지 (넣기 편하게 정한 기준, 비닐은 여유 있게 펼쳐 둠)
CONTAINER_MAX = 200.0              # 넘칠 것 같을 때 최대(mm) — 150mm 안에 자리가 없을 때만 여기까지 채움
BAG_WALL_HEIGHT = 0.0              # 실제 봉투 벽(입구 테두리) 높이(mm) — 수평 그리퍼(정면 집기 상품)가 입구에 안 들어갈 때 이 높이 위에서 놓음
                                   #   0 = 벽을 눌러 펴 둠 (봉투 안 물건이 있으면 그 물건 위로). None = CONTAINER_DEPTH 높이 벽으로 봄


# --- 단단한 상자 (logic/box_walls.py) — 팔 · 그리퍼 · 손목 카메라 · 쥔 상품이 벽에 닿지 않게. 0 이면 벽을 보지 않음 (비닐봉투만 펴 둘 때)
#   켜져 있으면: 위에서 · 눕혀서만 넣음 / 벽 위로 완전히 올라온 높이로 옮겨 수직으로 내려감 / 조금만 벌려 놓음 / 벽에 닿을 이동은 하지 않음
BOX_WALL_HEIGHT = float(os.environ.get("PICKPLACE_BOX_WALL", "200"))   # 안 바닥에서 벽 윗면까지 (mm)
BOX_WALL_THICK = 18.0              # 벽 두께 10 + 겉에 접어 내린 비닐 8
BOX_RIM_EXTRA = 5.0                # 윗면에 접힌 비닐 두께
BOX_RIM_CLEAR = 15.0               # 옮길 때 손 · 상품을 벽 윗면보다 더 띄우는 높이
BOX_HAND_MARGIN = 8.0              # 자리를 고를 때 손과 벽 사이 최소 거리
BOX_ITEM_MARGIN = 2.0              # 쥔 상품과 벽 사이 최소 거리 (상품도 벽에 닿으면 안 됨)
BOX_GUARD_MARGIN = 4.0             # 움직이기 전 검사에서 이보다 가까워지면 움직이지 않음
BOX_MAX_RAISE = 30.0               # 낮은 상품은 손목 카메라가 벽 윗면에 닿으므로, 깨지지 않는 상품을 이만큼까지 더 위에서 놓음 (mm)
BOX_RELEASE_OPEN = 10.0            # 상자 안에서 놓을 때 상품 폭보다 더 벌리는 폭 (다 벌리면 벽에 닿음)


# ==================================================================== 5. 집기
# 카메라가 잰 점은 물건 '겉면'이라, 그리퍼가 감쌀 수 있게 그리퍼 방향(도구 z축)으로 더 들어간다.
# (실습 pick_and_place_voice 의 DEPTH_OFFSET=-35, MIN_DEPTH=2 와 같은 값)
PICK_DEPTH = 35.0                  # 겉면에서 더 들어가는 거리(mm)
MIN_PICK_Z = 2.0                   # 집는 높이 하한(mm) — 바닥·선반에 부딪히지 않게
APPROACH_DIST = 100.0              # 집기 전 그리퍼 방향 반대쪽으로 떨어져서 접근하는 거리(mm)
BASKET_APPROACH = 100.0            # 봉투 위 접근 높이(mm)
DEPTH_WINDOW = 7                   # 깊이를 읽을 때 중심 주변 7x7 픽셀의 중간값 사용


# ==================================================================== 6. 봉투 빈자리 · 쌓기 · 정리
# 봉투 안을 5mm 격자로 나눠 칸마다 높이를 재고, 바닥보다 OCCUPIED_HEIGHT 이상 높은 칸을 '물건 있음'으로 본다.
GRID_CELL = 5.0                    # 격자 한 칸(mm) — 1cm 안으로 붙은 두 물건도 따로 구분되게
OCCUPIED_HEIGHT = 15.0             # 바닥보다 이만큼 높으면 물건 있음(mm)
WALL_MARGIN = 5.0                  # 봉투 벽에서 띄울 거리(mm) — 비닐 벽은 밀리므로 5mm (10mm 면 입구 20x15cm 에 눕힌 캔 2개가 안 들어감)
FINGER_CLEARANCE = 15.0            # 상품 둘레 손가락이 내려올 자리(mm) — 이 둘레는 손가락 끝보다 낮아야 함
FINGER_SAFETY = 5.0                # 손가락 끝과 둘레 물건 사이 여유(mm)
GRIPPER_CLEARANCE = 15.0           # 봉투 안 물건을 옮길 때 물건 둘레에 더 비워 둘 거리(mm, 손가락 자리)
SPOT_SAFETY = 5.0                  # 빈자리를 찾을 때 물건 둘레에 더 두는 안전 여유(mm) — 격자 반올림·깊이 흔들림 대비
MAX_UNKNOWN_RATIO = 0.1            # 빈자리 안에 깊이를 못 읽은 칸이 이 비율까지는 허용
MIN_OBJECT_AREA = 400.0            # 이보다 작은 덩어리(mm², 2x2cm)는 잡음으로 보고 무시
MIN_MOVE_DIST = 30.0               # 물건을 옮길 때 최소 이동 거리(mm) — 제자리 이동 방지
# 옮겨도 되는 물건인지 (아니면 장애물로만 취급) — 여러 물건이 붙어 한 덩어리로 보이면 그 '사이'를 집게 되므로
GRIPPER_MAX_GRASP = 100.0          # 짧은 변이 이보다 크면 못 잡음 (RG2 최대 110mm)
MIN_FILL_RATIO = 0.7               # 덩어리가 자기 직사각형을 채운 비율 — 낮으면 여러 물건이 붙은 것
MAX_HEIGHT_SPREAD = 25.0           # 윗면 높이 차이(mm) — 크면 높이가 다른 물건이 붙은 것

BASKET_PICK_DEPTH = 20.0           # 봉투 안 물건을 집을 때 윗면에서 내려가는 거리(mm)
MIN_GRASP_ABOVE_FLOOR = 10.0       # 집는 높이 하한 (바닥 위 mm)
PLACE_CLEARANCE = 5.0              # 옮긴 물건을 놓을 때 집었던 높이보다 이만큼 위에서 놓기(mm)
DROP_CLEARANCE = 10.0              # 상품 바닥을 받침면에서 이만큼 띄워 놓고 그리퍼를 연다(mm)
GRIPPER_CLOSE_AXIS = "x"           # 그리퍼 손가락이 닫히는 방향 (도구 좌표 'x' 또는 'y') — 실제 RG2 장착 방향에 맞추기
RESCAN_AFTER_MOVE = True           # 물건을 옮긴 뒤 봉투를 다시 찍어서 빈자리 확인

# 쌓기 (다른 물건 위에 놓기) — 바닥을 먼저 채우고(낮은 자리 우선), 바닥이 차면 쌓는다
STACKING = True
SUPPORT_TOL = 10.0                 # 받침면으로 인정하는 높이 차이(mm) — 가장 높은 곳에서 이만큼 안
MIN_SUPPORT_RATIO = 0.7            # 상품 바닥 중 받쳐지는 면적 비율 (낮으면 기우뚱 → 안 쌓음)
NO_STACK_ON_FRAGILE = True         # 깨지기 쉬운(fragile) 물건 위에는 안 쌓음 (우리가 넣은 물건 기록으로 판단)
FRAGILE_TOP_MAX_G = 150.0          #   단, 이 무게(g) 이하로 아주 가벼운 상품은 깨지기 쉬운 물건 위에도 됨 (계란 위 과자 60g · 컵라면 80g)
                                   #   0 이면 예전처럼 아무것도 안 쌓음. '더 가벼운 물건 위 금지'(아래)는 그대로라 김밥 110g 은 계란 100g 위 X
NO_HEAVIER_ON_LIGHTER = True       # 가벼운 물건 위에 더 무거운 물건을 안 올림 (우리가 넣은 물건 기록으로 판단)


# ==================================================================== 7. 넣는 순서 (무게·크기)
# 주문을 ① 무거운 물품 → ② 큰 물품 → ③ 가볍고 작은 물품 순서로 넣는다 (무거운 게 아래로 → 쌓기에도 유리)
HEAVY_WEIGHT_G = 200               # 이 무게(g) 이상 = 무거운 물품
BIG_VOLUME_CM3 = 400               # 부피(cm³)가 이 이상이거나
BIG_LENGTH_MM = 140                # 가장 긴 변이 이 이상 = 큰 물품
# 상품별 무게(g)와 크기 (가로, 세로, 높이 mm) — ⚠️ 예시값입니다. 실제 상품을 재서 바꾸세요.
#   크기는 봉투 안 자리 계산에, 높이는 쌓기·놓는 높이 계산에 쓴다 (높이는 매대에서 RealSense 로 잴 수 있으면 잰 값 사용)
PRODUCT_SPECS = {
    "tuna_can":    dict(weight=180, size=(86, 86, 45)),   # 지름 86mm (실측)
    "spam_can":    dict(weight=340, size=(100, 60, 75)),
    "milk_pack":   dict(weight=215, size=(55, 55, 100)),
    "soap_box":    dict(weight=100, size=(90, 60, 35)),
    "choco_box":   dict(weight=80,  size=(140, 75, 25)),
    "snack_bag":   dict(weight=60,  size=(180, 130, 60)),
    "mini_tissue": dict(weight=20,  size=(110, 55, 30)),
    "egg_pack":    dict(weight=100, size=(160, 100, 65)),
    "new_item":    dict(weight=100, size=(80, 80, 80)),
    "cola":        dict(weight=370, size=(66, 66, 122)),    # 350ml 캔 (펩시도 같은 크기)
    "pepsi":       dict(weight=370, size=(66, 66, 122)),    # 펩시 — 콜라 캔과 같게 임시 (실측 필요)
    "cider":       dict(weight=265, size=(60, 60, 122)),    # 245ml 캔 (사진에서 콜라보 약간 가늚 — 예시값)
    "cup_ramen":   dict(weight=80,  size=(98, 98, 105)),    # 컵라면 (소컵)
    "pepero":      dict(weight=50,  size=(75, 25, 155)),    # 빼빼로 상자 (예시값)
    "pineapple":   dict(weight=50,  size=(60, 60, 140)),    # 모형 파인애플 — 아래 원통 지름 ~60, 잎까지 높이 ~140 (가벼움)
}
DEFAULT_SPEC = dict(weight=100, size=(80, 80, 80))   # 표에 없는 상품


# ==================================================================== 8. 집는 우선순위 (가까운 → 무거운)
# "near_heavy": 매대를 찍어서 주문 상품을 전부 찾은 뒤 ① 로봇에서 가까운 것 → ② 무거운 것 순서로 하나씩 집는다
# "weight":     예전 방식 — 찍기 전에 7번 표(무게·크기)만 보고 순서를 정함
# "llm":        LLM(../packing_planner)이 주문 전체를 보고 담는 순서를 정함 → 매대는 near_heavy 처럼 한 번 찍고,
#               순서표에서 'LLM 순서가 가장 앞선 상품' 부터 집음 (같은 상품끼리는 가까운 것부터). LLM 실패 시 weight 순서
#               (--priority llm 으로도 고를 수 있음, OpenAI 키: ../LLM_sam2/.env 또는 OPENAI_API_KEY)
PICK_PRIORITY = "near_heavy"
PRIORITIES = ("near_heavy", "weight", "llm")
PLANNER_MODEL = "gpt-4o"           # llm 모드: 담는 순서를 정하는 모델
PLANNER_TIMEOUT = 20.0             # llm 모드: 응답을 기다리는 최대 시간(초) — 넘으면 weight 순서로
NEAR_ORIGIN = (0.0, 0.0)           # 거리를 재는 기준점 (base x, y mm) — (0, 0) = 로봇 받침 중심
NEAR_TOL = 50.0                    # 가장 가까운 것과 거리 차이가 이 안(mm)이면 '똑같이 가깝다'고 보고 무거운 것을 먼저
# 매대는 한 번 찍은 순서표대로 집는다 (상품마다 DINO 를 다시 돌리지 않음 — RViz 와 같이 돌리면 한 번에 20~45초)
RELOOK_RADIUS = 120.0              # 다음 상품이 방금 집은 자리에서 이 안(mm)이면 손가락에 밀렸을 수 있으므로 다시 찍어 확인
RESURVEY_EACH_PICK = False         # True: 예전처럼 매번 다시 찍기 (느리지만 사람이 매대를 자주 건드릴 때 안전)


# ==================================================================== 9. 정면(수평) 집기 — 캔 음료·컵라면
# 매대 촬영 자세에서 카메라가 보는 방향(수평 성분)으로 다가가, 상품 앞면 가운데에서 반지름만큼 들어간 '정중앙'을
# 그리퍼를 수평으로 두고 손가락이 좌우(수평)로 닫히게 집는다. 봉투에도 수평 그대로 내려서 놓는다.
# ⚠️ 매대 촬영 자세(VIEW_POSES)는 카메라가 매대를 '정면에서 수평으로' 보도록 티칭해야 한다 (위에서 내려다보면 위에서 집음)
FRONT_GRASP = {"cola", "pepsi", "cider", "cup_ramen", "pineapple"}     # 캔 음료를 더 추가하면 여기에 상품 id 를 넣기
FRONT_RELEASE_CLEARANCE = 5.0      # 상품 바닥을 봉투 바닥(받침면) 위 이만큼에서 놓는다(mm)
# 봉투 입구에 걸리지 않게 — 수평 그리퍼가 입구 아래로 내려가려면 손가락 끝~플랜지~손목이 '전부' 입구 안에 들어가야 한다.
# 안 들어가면 그리퍼 바닥이 입구 테두리 위에 오는 높이에서 놓는다 (그만큼 떨어뜨림 — 로그에 표시)
GRIPPER_LENGTH = 200.0             # TCP(집는 점)에서 플랜지까지(mm) — 실제 RG2(+퀵체인저)를 재서 바꾸기
GRIPPER_HALF_WIDTH = 50.0          # 수평 그리퍼를 위에서 봤을 때 폭의 반(mm) (손가락 바깥쪽)
GRIPPER_BELOW = 45.0               # 수평일 때 그리퍼 축에서 몸통 아래쪽까지(mm)
WRIST_RADIUS = 60.0                # 플랜지 뒤에서 위로 올라가는 로봇 손목의 반지름(mm)
RIM_MARGIN = 10.0                  # 봉투 입구 테두리와 띄울 거리(mm)
IK_MIN_ELBOW = 20.0                # 관절 해를 고를 때 팔꿈치(J3)가 이보다 펴진(0°에 가까운) 해는 마지막에 (특이점)
IK_MIN_WRIST = 10.0                # 손목(J5)이 이보다 0°에 가까운 해도 마지막에
CARRY_CLEARANCE = 40.0             # 매대 → 봉투로 옮길 때 '봉투 입구·안 물건 + 쥔 물건' 위로 더 띄우는 높이(mm), 여기서 수직으로 내려감
# 선반에서 빼기 — 정면으로 쥔 뒤 살짝 들고(선반 위를 끌지 않게), 상품 뒷면이 선반 앞 끝에서 SHELF_CLEARANCE 떨어질 때까지 수평으로 뺀 뒤 봉투로
SHELF_CLEARANCE = 100.0            # 선반 앞 끝에서 띄울 거리(mm) — 다가갈 때도 여기서 시작
PICK_LIFT = 15.0                   # 쥔 뒤 빼기 전에 들어 올리는 높이(mm)
SHELF_EDGE_GAP = 30.0              # 선반 끝을 깊이로 못 잴 때 쓰는 '상품 앞면 ~ 선반 앞 끝' 거리(mm)
SHELF_EDGE_GAP_MAX = 150.0         # 잰 값이 이보다 크면 잘못 잰 것으로 보고 이 값까지만
# 옆 물건 치우기 (logic/neighbors.py) — 벌린 손가락이 옆 물건에 닿으면: 옆 물건을 선반 위 옆자리로 옮김 → 상품을 집어 봉투에 →
#   옮겼던 물건을 제자리로. 치울 물건은 좁게 벌려(그 폭 + 양쪽 NARROW_MARGIN) 집어서 그 물건의 손가락도 안 닿게 함
CLEAR_NEIGHBORS = True
UNCOVER_HIDDEN = True              # 주문 상품이 앞 물건 뒤에 가려져 있으면: 앞 물건을 치움 → 다시 찍어 집음 → 앞 물건 제자리로
GRIPPER_OPEN = 110.0               # 다 벌렸을 때 손가락 안쪽 사이 폭(mm) — RG2 최대
FINGER_PAD = 10.0                  # 손가락 두께의 반(mm)
TARGET_OPEN_MARGIN = 8.0           # 상품을 집을 때도 다 벌리지 않고 '폭 + 양쪽 이만큼'만 벌림 (콜라 66 → 82mm)
                                   #   다 벌리면(110mm) 손가락이 캔 옆으로 42mm 나와 3cm 간격 이웃에 닿음 — 위치 오차는 ±8mm 까지 견딤
NARROW_MARGIN = 7.0                # 치울 물건을 집을 때 물건 양쪽으로 남기는 여유(mm) — 10mm 면 펩시가 콜라와 34mm 틈이라 못 집음 (시뮬)
SHIFT_MAX = 250.0                  # 치울 물건을 옆으로 옮겨 볼 최대 거리(mm)
SHELF_PLACE_CLEARANCE = 3.0        # 선반에 다시 놓을 때 선반 위로 띄워 놓는 높이(mm)
NEIGHBOR_MARGIN = 20.0             # 잠깐 둘 자리에서 다른 물건과 띄울 거리(mm) — 사진으로 잰 위치 오차(시뮬 15mm) 대비
LAY_DOWN = {"cola", "pepsi", "cider", "cup_ramen"}   # 세운 채 수평 그리퍼가 입구에 못 들어가면 '눕혀서' 넣는 상품 (캔 음료, 컵라면)
BRIDGE_ON_LYING = True             # 눕힌 캔 위에는 안 쌓지만, 나란히 누운 두 개 '사이 홈'에 걸쳐서는 얹을 수 있음
                                   #   그리퍼를 아래로 돌리면 정중앙을 쥔 캔이 눕고, 수직 그리퍼는 입구에 들어가 바닥 위 5mm 에 놓을 수 있음
WRIST_REACH = (300.0, 750.0)       # 수평으로 놓을 때 플랜지(손목)가 로봇 받침 축에서 떨어질 거리 범위(mm)
                                   #   봉투가 로봇 가까이 있으면 그리퍼가 바깥을 향할 때 손목이 몸통에 붙어 못 감 (시뮬에서 확인)


# ==================================================================== 10. 봉투에서 꺼내기 (LLM 음성 "빼기")
# 꺼낸 상품은 탁자 위 '내려놓는 곳' 에 차례로 놓는다 (매대에 다시 진열하는 것은 직원 — 매대 빈자리 찾기는 아직 안 함)
# RETURN_SPOT: 첫째 자리 — 그리퍼를 아래로 향하게 하고 끝을 탁자 면에 댄 자세 [x, y, z, rx, ry, rz] (teach.py 내려놓는곳)
RETURN_SPOT = [300.0, 470.0, 0.0, 0.0, 180.0, 0.0]    # 예시값 — 봉투(빨간 네모) 오른쪽 앞 탁자 위
#   ⚠️ 쥔 채 옮기는 높이(손가락 끝 ~240mm)에서 팔이 다 펴지는 곳은 특이점이라 멈춤 (팔꿈치 J3 ≈ 0)
#      시뮬 확인: (380, 560)·(300, 600) 은 멈춤 / (300, 470)·(300, 340)·(300, 210)·(250, 600)·(-200, 550) 은 됨
RETURN_STEP = (0.0, -130.0)        # 다음 자리까지 (x, y) mm — 한 줄로 놓음 (눕힌 캔 122mm 보다 넓게)
RETURN_SLOTS = 3                   # 자리 수 (다 차면 더 꺼내지 않고 알려 줌)


# ==================================================================== 11. 손 감지 (hand_guard — 손목 카메라 앞에 손이 들어오면 멈춤)
# hand_guard_node.py 가 손목 RealSense 를 계속 보며 손 스켈레톤(MediaPipe 21점)을 찾고 /safety/hand 로 알린다.
# ⚠️ 편의 기능이지 안전 기능이 아님 — 카메라 화면 밖(팔꿈치 · 옆)은 못 봄. 실제 보호는 로봇 충돌 감지 몫.
# 값 맞추기: python3 hand_check.py (화면에 스켈레톤 · 거리 · 판정이 나옴)
HAND_MODEL_FILE = os.path.join(DATA_DIR, "hand_landmarker.task")   # MediaPipe 손 모델 (README 15절 받는 법) — 없으면 옛 mp.solutions
HAND_TOPIC = "/safety/hand"        # 판정 결과 (std_msgs/String JSON)
HAND_MAX_HANDS = 2
HAND_MIN_SCORE = 0.5               # 손 검출 확신도 (낮추면 더 잘 잡지만 오탐 ↑)
HAND_NEAR_MM = 500.0               # 손(관절점 깊이 하위 20%)이 카메라에서 이보다 가까우면 '들어옴' — 속도를 올리면 늘리기
HAND_MIN_VALID = 5                 # 깊이가 잡힌 관절점이 이보다 적으면 '깊이 없음' = 카메라 최소 거리보다 가까움 → 들어옴으로 봄
CAMERA_MIN_RANGE_MM = 280.0        # 이 카메라가 깊이를 재는 최소 거리 (D435 ≈ 280 / D405 ≈ 70) — 보고용
# 상품 포장에 인쇄된 손 거르기: 진짜 손은 뒤(둘레) 물체보다 카메라 쪽으로 떠 있거나, 손 자체가 입체적임
HAND_IGNORE_FLAT = True            # False → 평평한(인쇄물 같은) 손도 들어옴으로 봄 (오탐 ↑, 놓침 ↓)
HAND_GAP_MM = 15.0                 # 손 둘레(배경) 깊이 − 손 깊이 가 이 이상이면 떠 있는 진짜 손
HAND_SPREAD_MM = 25.0              # 관절점 깊이 폭(90%−10%) 이 이 이상이면 입체적인 진짜 손
# 무시할 화면 영역 (RG2 손가락이 보이는 곳 등) — 정규화 좌표 다각형 목록 [[(x, y), ...], ...] (0~1, hand_check 화면에 그려짐)
HAND_IGNORE_REGIONS = []
# 렌즈 가림 (손이 렌즈를 덮으면 스켈레톤이 안 잡힘): 가운데 영역의 깊이 없음 비율 + 어둡거나 무늬 없음
HAND_BLOCK_INVALID_FRAC = 0.6      # 가운데 영역에서 깊이 0 인 비율이 이 이상이고
HAND_BLOCK_DARK = 40.0             #   밝기 평균이 이보다 어둡거나
HAND_BLOCK_TEXTURE = 15.0          #   무늬(라플라시안 표준편차)가 이보다 적으면 → 가림
# 디바운스 (프레임 수는 카메라 30fps 기준)
HAND_ENTER_FRAMES = 3              # 연속 이만큼 잡혀야 '있음' (≈ 0.1초)
HAND_EXIT_FRAMES = 5               # 연속 이만큼 안 잡혀야 '없음' (재개는 로봇 쪽에서 clear_sec ≥ HAND_CLEAR_SEC 로 따로)
HAND_CLEAR_SEC = 3.0               # 손이 이만큼 계속 안 보여야 다시 움직임 (로봇 쪽 SafetyGate 가 씀)
HAND_STALE_SEC = 0.3               # 카메라 사진이 이만큼 안 오면 '있음' (카메라 · 노드가 멈춤 = 못 보는 중)
HAND_SYNC_SEC = 0.1                # 컬러와 깊이 사진 시각 차가 이보다 크면 깊이를 안 씀 (→ 손이 잡히면 가까움으로 봄)
# 로봇 쪽 (robot_server --hand-guard): 손이 들어오면 멈추고 → 물러나고 → 손이 HAND_CLEAR_SEC 동안 안 보이면 멈춘 단계부터 다시
RETREAT_DIST = 150.0               # 빈 공간에서 멈췄을 때 도구 −z (카메라 반대쪽) 로 물러나는 거리 mm (물러나기는 FRAGILE 속도)
MAX_PAUSES_PER_ITEM = 3            # 상품 하나에서 이보다 많이 멈추면 (쥐고 있지 않을 때) 그 상품은 건너뜀
STOP_MODE = 1                      # move_stop 방식: 0 DR_QSTOP_STO / 1 DR_QSTOP (정지 후 서보 유지 → 바로 이어서 움직임) / 2 DR_SSTOP
MOVE_STOP_SERVICE = f"/{ROBOT_ID}/dsr_controller2/motion/move_stop"   # 컨트롤러의 정지 서비스 (DSR_ROBOT2 에는 함수가 없음)


# ==================================================================== 내부에서 쓰는 함수 (고칠 필요 없음)
def products_file():
    return LOCAL_PRODUCTS_FILE


def _load_taught_positions():
    """positions.json 이 있으면 예시 좌표를 덮어쓴다. 티칭된 이름 집합을 돌려준다."""
    global BASKET_VIEW_POSE, BASKET_CENTER, BASKET_YAW, RETURN_SPOT
    taught = set()
    if not os.path.exists(POSITIONS_FILE):
        return taught
    with open(POSITIONS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    for shelf, joints in data.get("view_poses", {}).items():
        if shelf in VIEW_POSES and joints:
            VIEW_POSES[shelf] = [float(v) for v in joints]
            taught.add(f"촬영 자세({shelf})")
    if data.get("basket_view"):
        BASKET_VIEW_POSE = [float(v) for v in data["basket_view"]]
        taught.add("봉투 촬영 자세")
    if data.get("basket_center"):
        BASKET_CENTER = [float(v) for v in data["basket_center"]]
        taught.add("봉투 바닥 중심")
    if data.get("basket_yaw") is not None:                 # (선택) 상자 긴 쪽이 base x 축과 이루는 각 — 봉투 인식을 끌 때
        BASKET_YAW = float(data["basket_yaw"])
    if data.get("return_spot"):
        RETURN_SPOT = [float(v) for v in data["return_spot"]]
        taught.add("내려놓는 곳")
    return taught


_TAUGHT = _load_taught_positions()
UNTAUGHT_POSITIONS = [n for n in [f"촬영 자세({s})" for s in VIEW_POSES] + ["봉투 촬영 자세", "봉투 바닥 중심", "내려놓는 곳"]
                      if n not in _TAUGHT]
