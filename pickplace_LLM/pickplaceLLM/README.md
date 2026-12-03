# pickplaceLLM — 실제 로봇으로 돌릴 때 필요한 것만

`pickplace_LLM` 에서 **실제 두산 m0609 + RG2 + RealSense D435i 로 돌리는 데 필요한 파일만** 복사한 폴더입니다 (2026-12-03).
시뮬레이션(`sim/`), 실험(`packing_planner/experiments`), 상품 인식 모델(SAM2 + DINOv3), 봉투(비닐) 인식은 넣지 않았습니다 — 원본은 `pickplace_LLM/` 에 그대로 있습니다.

**우리가 하는 것**: ① 처음에 상자 자리 정하기 ② 상품을 집어 상자에 놓기 (+ 웹 · 음성 주문, 음성 끼어들기)
**다른 조원이 하는 것**: 매대 상품 인식 → `vision/external.py` 한 곳에 연결 (아래 3절)

```
pickplaceLLM/
├── pickplace_sam2/          로봇 서버 (팔 · 그리퍼 · 카메라 · 상자에 넣기)
│   ├── robot_server.py      웹 · 음성 주문을 받아 담기 (실행은 이것)
│   ├── teach.py             위치 티칭 → positions.json
│   ├── box_check.py         상자 벽 점검 (로봇은 안 움직임)
│   ├── config.py            설정 · positions.json  상자 자리 (펜던트로 잰 안 바닥 중심)
│   ├── logic/               pick_place (집기 · 넣기 순서) · basket (상자 안 높이 지도 · 빈자리) · box_walls (손이 벽에 안 닿게)
│   │                        front_grasp (정면 집기 · 눕혀 넣기) · neighbors · fixed_shelf (잰 매대 좌표) · sim_world (--sim · --fixed-shelf 용)
│   ├── robot/               robot_arm (DoosanArm) · onrobot (RG2) · sim_arm (역기구학 · 경로 검사)
│   ├── vision/              camera (RealSense) · geometry (깊이 → 로봇 좌표) · bag (상자 자리 기록) · external (조원 인식 연결) · detector (공통 형식)
│   ├── data/                hand_profile (손 · 카메라 크기) · products · T_gripper2camera · fixed_shelf*.json · bag_rect.json (상자 자리 기록, git 제외)
│   │                        vision_labels.json (상품 id → 조원 잡기 코드 키워드: cola→coke …)
│   ├── tools/               send_order · order_listener · keywords_service_dummy (웹 없이 /order · 키워드 서비스 연결 시험)
│   └── tests/               python3 -m pytest tests -q
├── LLM_sam2/                음성 ("자비스") 주문 · 끼어들기 → robot_server (main.py --ros / --web)
└── packing_planner/         LLM 담는 순서 (planner.py · prompts/system_ko.txt)
```

## ⚠️ 사용 전에: OpenAI 키 넣기
키 파일은 git 에 올라가지 않습니다 (공개 저장소). **조원에게 받은 키를 각자 PC 에서 직접 넣어야** LLM 기능이 됩니다.
```bash
cd pickplaceLLM/LLM_sam2
cp .env.example .env          # 이미 있으면 건너뜀
nano .env                     # OPENAI_API_KEY=sk-... 줄에 받은 키를 넣고 저장
```
- 위치: **`pickplaceLLM/LLM_sam2/.env`** — 음성 해석 · 끼어들기 판단(LLM_sam2)과 담는 순서(packing_planner, `../LLM_sam2/.env` 를 읽음)가 같이 씀
- 원본 폴더로 돌릴 때는 `pickplace_LLM/LLM_sam2/.env` 에 따로 넣어야 함
- 키가 없으면: 담는 순서는 무게 순서로 대신하고 (`--priority weight`), 음성은 `--rule` (규칙 기반)
- `.env` 는 **커밋 · 단톡방 공개 게시 금지** (키는 조원끼리 비공개로)

## 1. 처음 한 번
| 할 일 | 방법 |
|---|---|
| 파이썬 패키지 | `pip install -r pickplace_sam2/requirements.txt -r LLM_sam2/requirements.txt` |
| OpenAI 키 (LLM 담는 순서 · 음성 해석) | 위 "사용 전에" — `pickplaceLLM/LLM_sam2/.env` |
| 상자 자리 | 이미 저장됨: 안 바닥 중심 **(505.71, -1.05, 9.12)**, 긴 쪽(200mm)이 y 방향 — `positions.json` · `data/bag_rect.json`. 상자를 옮겼으면 `python3 teach.py 봉투바닥` |
| 상자 촬영 자세 (카메라 모드) | `python3 teach.py 봉투촬영` — 카메라가 상자 바로 위에서 안쪽 전체를 보는 자세. 지금 `positions.json` 에 없어서 예시값(다른 자리 기준)이라 **꼭 티칭** |
| 내려놓는 곳 (음성 "빼줘") | `python3 teach.py 내려놓는곳` (안 쓰면 실행할 때 `--yes`) |

## 2. 실행 (매번)
```bash
# 터미널 1: bringup (카메라 모드면 camera:=true)
source ~/cobot2_ws/install/setup.bash
ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100 camera:=true

# 터미널 2: 로봇 서버 — ⚠️ 시작하자마자 대기 자세로 움직임. 비상정지에 손
cd pickplaceLLM/pickplace_sam2
PICKPLACE_EXTERNAL=<조원모듈:함수> python3 robot_server.py --gripper ros      # 카메라 모드 (조원 인식 연결 뒤)
python3 robot_server.py --gripper ros --fixed-shelf --yes                     # 인식 없이: 직접 잰 매대 좌표 (data/fixed_shelf.json)

# 터미널 3: 웹 (pickup_web) — python3 web_server.py
# 터미널 4: 음성 — 웹을 거쳐 (--web) 또는 ROS 로 바로 (--ros). 둘 다 담는 중 끼어들기 됨
cd pickplaceLLM/LLM_sam2
python3 main.py --web http://localhost:8000          # 마이크 ("자비스, 콜라 두 개 넣어줘")
python3 main.py --ros --text                         # 키보드로 시험 (OpenAI 없이: --rule)
```
- 먼저 가상 팔로 확인: `python3 robot_server.py --sim --fixed-shelf` (RViz 는 원본 `pickplace_LLM/sim` 참고)
- 상자 벽 점검 (안 움직임): `python3 box_check.py` (bringup 필요) / `python3 box_check.py --sim`
- 끼어들기 말 · 동작 표: 원본 `pickplace_LLM/README.md` 15절. 실제 팔은 지금 동작(movej · movel)이 끝난 뒤 멈추고, 쥔 상품은 되돌리지 않고 쥔 채 직원을 부릅니다.

## 3. 상품 인식 연결 (다른 조원)
`--fixed-shelf` 가 아니면 매대를 찍어 상품을 찾습니다. 조원 코드는 **함수 하나**만 맞추면 됩니다 (`pickplace_sam2/vision/external.py` 맨 위 설명):
```python
def detect(bgr):          # RealSense 컬러 사진 (numpy BGR)
    return [{"pid": "cola", "score": 0.91, "box": [x1, y1, x2, y2], "mask": None}, ...]   # mask (HxW bool) 는 있으면 더 정확
```
연결: `PICKPLACE_EXTERNAL=team_vision.infer:detect` (pickplace_sam2 기준 import 경로 또는 `/절대/경로.py:detect`). 깊이 → 로봇 좌표 · 집기 · 넣기는 이쪽 코드가 합니다.
결과를 다른 모양(ROS 토픽 · 로봇 좌표)으로 주게 되면 `vision/external.py` 를 그 모양에 맞춰 고치면 됩니다.

### 3-1. 잡기 키워드 서비스 (main 에 들어온 조원 작업, 2026-12-02)
웹이 담는 순서를 정해 **키워드 목록**(`['coke','coke','cupnoodle']`)을 ROS2 서비스 `/pick_keywords_srv` 로 조원 잡기 코드에 보내는 방식이 main 에 있습니다. 자세한 건 저장소 맨 위 `README_order_keywords.md`.
- 키워드 표: `pickplace_sam2/data/vision_labels.json` (파인애플 · 스팸처럼 표에 없는 상품은 키워드에서 빠짐)
- 웹이 이 폴더 코드를 쓰게 하려면 웹을 켜기 전에 `export PICKPLACE_DIR=<저장소>/pickplace_LLM/pickplaceLLM/pickplace_sam2` (기본은 원본 `pickplace_LLM/pickplace_sam2`, 둘 다 같은 결과)
- ⚠️ 웹을 `PICKUP_COMPLETE_BY_SERVICE=1`(완료 모드)로 켜면 조원 잡기 코드가 주문을 처리합니다 — 이때 `robot_server.py` 는 켜지 않기 (같은 주문으로 팔이 두 번 움직임)
- 서비스 타입 빌드 (처음 한 번): `cd ros_pkgs && colcon build --packages-select rokey_interfaces` → 터미널마다 `source ros_pkgs/install/setup.bash`

## 4. 상자에 넣는 방식 (실제 코드)
1. **상자 자리**: 인식하지 않고 기록으로 — `data/bag_rect.json` → (없거나 200mm 넘게 다르면) `positions.json`. 새 상자 = 바닥 0 · 높이 200mm 빈 상자
2. **넣을 때마다 상자를 찍음** (카메라 모드): 상자 촬영 자세에서 깊이 10장 가운뎃값 → 5mm 칸 높이 지도.
   벽에서 10mm 띠는 깊이 대신 넣은 기록, 못 읽은 칸은 빈 곳(기록 · 물건 덩어리 안이면 그 높이)
3. **자리 고르기**: 평소 200mm(상자 높이), 자리가 없으면 220mm 까지. 위에서 · 눕혀서만 (벽 때문에 수평 손은 못 들어감)
4. **손이 벽에 안 닿게**: 팔 · RG2 · D435i · 쥔 상품이 벽(두께 10mm)과 8mm 이상. 움직이기 전마다 경로 검사
5. **손이 상자 안에 못 들어가는 자리**: 깨지지 않고 150g 이하 · 납작한 상품(과자 · 초콜릿)만 손을 벽 위에 두고 떨어뜨림 (`BOX_DROP_MAX_G`).
   RG2 손가락 관절(벌리면 ±72~78mm)이 상자 짧은 쪽(150mm)에 걸려서 — 손이 들어가는 자리가 있으면 그쪽이 먼저

알려진 한계 (`sim/check_real.py` 기준): 눕힌 콜라는 바닥에 1개만 (손이 들어가는 범위가 가운데 ±22mm), 콜라가 가운데를 차지하면 다음 상품 자리가 없을 수 있음.
