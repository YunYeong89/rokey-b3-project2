# pickplace_LLM: 음성 · 웹 주문으로 상품을 집어 상자에 담는 로봇 (두산 m0609 + RG2 + RealSense D435i)

**"자비스, 콜라 두 개랑 라면 하나 추가해줘"** 라고 말하거나 웹에서 주문하면, 로봇이 매대에서 상품을 집어
**상자(안쪽 200 x 150 x 200mm)** 빈자리에 담습니다. 담는 순서는 LLM 이 정하고, 담는 중에 "멈춰 · 그거 넣지마 · 계속해" 로 끼어들 수 있습니다.

## 먼저 볼 것

| 하고 싶은 것 | 폴더 · 문서 |
|---|---|
| **실제 로봇으로 돌리기** (상자 자리 · 집기 · 넣기 + 웹 · 음성 주문) | **[pickplaceLLM/](pickplaceLLM/README.md)** — 실제 실행에 필요한 파일만 모은 복사본 |
| 로봇 없이 RViz 로 보기 (실제 배치 시뮬레이션 · 충돌 검사) | [sim/README.md](sim/README.md) — `sim/run_photo.sh` |
| 웹 주문 → 실제 팔 연동 기록 (성공한 실행 순서 · 문제 해결) | [README_web_robot.md](README_web_robot.md) |
| 코드 전체 설명 (인식 · 티칭 · 설정 · 끼어들기 …) | 아래 0 ~ 15절 |

> ⚠️ **사용 전에 OpenAI 키를 넣어야 합니다** (git 에 올라가지 않음 — 조원에게 받은 키를 각자 PC 에서):
> `cp LLM_sam2/.env.example LLM_sam2/.env` 후 `OPENAI_API_KEY=sk-...` 에 키. 실제 로봇 폴더는 **`pickplaceLLM/LLM_sam2/.env`** 에 따로 (같은 방법).
> 음성 해석 · 끼어들기 판단 · LLM 담는 순서(packing_planner 가 `../LLM_sam2/.env` 를 읽음)가 이 파일을 씁니다. `.env` 는 커밋 금지.

- 상품 인식은 다른 조원 코드를 `pickplace_sam2/vision/external.py` 로 연결합니다 (8절). 이 폴더의 SAM2 + DINOv3 인식기는 예전 시험용입니다.
- 비닐봉투는 쓰지 않습니다. 코드 안 이름(`bag`, `봉투`, `BASKET_*`)은 그대로이고 **'봉투' = 상자**입니다.

### 2026-12 작업 요약
| 부분 | 내용 | 자세히 |
|---|---|---|
| 상자 자리 | 인식하지 않고 기록으로: 펜던트로 잰 안 바닥 중심 (505.71, -1.05, 9.12), 긴 쪽 y (`positions.json` · `data/bag_rect.json`) | 13절 |
| 상자 안 공간 | 넣을 때마다 깊이 10장 가운뎃값 → 높이 지도. 벽 쪽 10mm 는 넣은 기록, 못 읽은 칸은 빈 곳. 평소 200mm, 넘치면 220mm 까지 | 13절 · `config.py` 6절 |
| 손이 벽에 안 닿게 | 팔 · RG2 · D435i · 쥔 상품이 벽(10mm)과 8mm 이상. 손이 못 들어가는 자리는 가벼운 상품만 벽 위에서 떨어뜨림 (`BOX_DROP_MAX_G`) | 14절 |
| 끼어들기 | "자비스" 하나로 주문 + 끼어들기 (gpt-4o 판단 → 안전 규칙 → `/robot_actions`) | 15절 |
| 시뮬레이션 | 선반과 팔 · 카메라 30mm, 콜라 줄 · 골 배치, 9개 주문 검증, 계산 시간 한도 150초 | [sim/README.md](sim/README.md) |

- 이 폴더 **안에서만** 돕니다. 폴더 밖에서 쓰는 것은 ROS 2 작업 공간 `~/cobot2_ws`(두산 m0609 · RG2 · RealSense)와 파이썬 패키지, 모델 캐시뿐입니다.
- `LLM_sam2` 와 `pickplace_sam2` 는 같이 다녀야 합니다. LLM_sam2 가 `../pickplace_sam2` 를 씁니다.

---

## 0. 폴더 구조

```
pickplace_LLM/
├── README.md
├── pickplaceLLM/                 ▶ 실제 로봇용 (아래 세 폴더에서 필요한 파일만 복사) — pickplaceLLM/README.md
├── sim/                          RViz 시뮬레이션 · 충돌 검사 — sim/README.md
├── LLM_sam2/                     음성 → 명령 → 판단 → pickplace_sam2 에 '넣어 줘 / 꺼내 줘'
│   ├── main.py                   ▶ 실행: 음성(또는 --text 키보드) 주문 + 일하는 중 끼어들기 "멈춰 · 그거 넣지마" (15절)
│   ├── order_voice_node.py       ▶ 실행: 주문 확인(QR) 음성 안내 ROS2 노드 (7절)
│   ├── config.py                 ⚙ 품목·호출어·녹음·안내 음성·QR 설정
│   ├── .env.example              🔑 복사해서 .env (OPENAI_API_KEY)
│   ├── requirements.txt
│   ├── voice/                    호출어 "자비스" · 녹음 · Whisper · 안내 음성
│   └── logic/
│       ├── command_parser.py     문장 → [품목, 개수, 행동] (gpt-4o, 실패하면 규칙)
│       ├── store_robot.py        판단 (판매 품목? 개수? 봉투에 있나?) → 넣기/꺼내기 요청
│       ├── pickplace_bridge.py   pickplace_sam2 를 따로 띄운 작업 프로세스에서 돌리고 명령을 주고받음
│       ├── interrupt_planner.py  끼어들기 판단 (gpt-4o · 규칙 · 안전 규칙, 15절)
│       ├── ros_link.py           robot_server 와 ROS 로 주고받기 (--ros)
│       └── order_pickup.py       QR 주문 확인 흐름
├── packing_planner/              담는 순서를 LLM 이 정함 (--priority llm, 11절) — 로봇 없이도 돎
│   ├── planner.py                주문 + 상품 속성 → OpenAI → 순서 · 이유 (실패하면 무게 순서)
│   ├── __main__.py               ▶ 실행: python3 -m packing_planner "cola=2,egg_pack=1"
│   ├── prompts/system_ko.txt     지시문 (코드 수정 없이 고칠 수 있음)
│   └── tests/                    pytest (OpenAI 는 가짜)
└── pickplace_sam2/               카메라 인식 + 로봇 동작
    ├── robot_server.py           ▶ 실행: 웹 · 음성 주문을 받아 담는 로봇 서버 (12절)
    ├── main.py                   ▶ 실행: 키보드 주문 (음성 없이)
    ├── teach.py                  ▶ 실행: 위치 티칭 (2절)
    ├── realsense_check.py        ▶ 실행: 카메라 한 장으로 인식 확인 · 갤러리 사진 모으기 (3·4절)
    ├── config.py                 ⚙ 인식기·위치·봉투·집기 설정 (9절)
    ├── requirements.txt
    ├── vision/
    │   ├── sam2_dinov3.py        Grounding DINO(상자) + SAM2(마스크) + DINOv3(갤러리와 비교) 인식기 — 기본
    │   ├── sam2.py               SAM2 (매대 · 봉투 인식이 같이 씀, torchvision 불필요)
    │   ├── detector.py           공통 결과 형식(Box) + Grounding DINO 인식기
    │   ├── external.py           팀원이 만든 인식 함수 연결 (8절)
    │   ├── factory.py            인식기 고르기 (--detector)
    │   ├── camera.py             RealSense ROS2 토픽
    │   └── geometry.py           픽셀·깊이 → 로봇 좌표
    ├── logic/
    │   ├── pick_place.py         매대 찍기 → 우선순위 → 집기 → 봉투 넣기 / 봉투에서 꺼내기
    │   ├── front_grasp.py        캔·컵라면 정면(수평) 집기, 눕혀 넣기
    │   ├── neighbors.py          옆 물건 치우기 · 가려진 물건 · 마스크로 폭 재기
    │   ├── basket.py             봉투 높이 지도 · 빈자리 · 쌓기 · 정리
    │   └── box_walls.py          단단한 상자 벽 피하기 (14절)
    ├── robot/                    두산 m0609 movej/movel + RG2 (ros / modbus)
    └── data/
        ├── T_gripper2camera.npy  핸드아이 캘리브레이션 결과 (mm)
        ├── hand_profile.json     손(RG2 · 카메라) 크기 표 (14절)
        ├── products.json         상품 목록 (웹 pickup_web 것의 복사본 + 로봇용 packing 속성, 11절)
        └── gallery/<상품 id>/    (3절에서 만듦) DINOv3 참조 사진
```
그 밖: `pickplace_sam2/` 의 `bag_check.py`(봉투 인식 확인, 13절) · `box_check.py`(상자 벽 점검, 14절) · `vision/bag.py` · `tests/`, `sim/`(RViz 시뮬레이션 — [sim/README.md](sim/README.md))

---

## 1. 처음 설치 (한 번)

```bash
cd ~/corecode/pickplace_LLM
pip install -r pickplace_sam2/requirements.txt -r LLM_sam2/requirements.txt
cp LLM_sam2/.env.example LLM_sam2/.env       # 열어서 OPENAI_API_KEY=sk-... 넣기 (git 에 안 올라감)
huggingface-cli login                        # 또는 hf auth login
```
- SAM2(`facebook/sam2.1-hiera-tiny`)와 Grounding DINO 는 승인 없이 받아집니다. DINOv3 만 Hugging Face **사용 승인**이 필요합니다: `facebook/dinov3-vits16-pretrain-lvd1689m` 페이지에서 승인 요청 → 로그인.
  처음 실행할 때 내려받아 `~/.cache/huggingface` 에 저장합니다. 다른 체크포인트를 쓰면 `pickplace_sam2/config.py` 의 `SAM2_MODEL` / `DINOV3_MODEL`.
- GPU 가 있으면 자동으로 씁니다 (`DEVICE = "auto"`). CPU 만 있으면 사진 한 장에 수십 초 걸릴 수 있습니다.

로봇 띄우기 (매번, **한 번만** 띄우기):
```bash
cd ~/cobot2_ws && source install/setup.bash
ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100 camera:=true
```
다른 터미널에서는 항상 먼저 `source ~/cobot2_ws/install/setup.bash`. "Configured and activated dsr_controller2" 가 나온 뒤 실행합니다.

---

## 2. 위치 티칭 (`pickplace_sam2/teach.py`, 처음 한 번)

```bash
cd ~/corecode/pickplace_LLM/pickplace_sam2
python3 teach.py                     # upper → lower → 봉투촬영 → 봉투바닥 → 내려놓는곳
python3 teach.py 봉투바닥 내려놓는곳    # 일부만 다시
```
직접교시로 로봇을 옮기고 Enter (s: 건너뛰기, q: 저장 후 끝) → `positions.json` 에 저장되고 실행할 때 자동으로 읽습니다.

| 이름 | 무엇을 | 저장 값 |
|---|---|---|
| `upper` / `lower` | 카메라가 그 매대를 **정면에서 수평으로** 보는 자세 (캔·컵라면은 정면에서 집음) | joint |
| `봉투촬영` | 카메라가 봉투 바로 위에서 안쪽 전체를 내려다보는 자세 | joint |
| `봉투바닥` | 그리퍼를 아래로, 끝을 봉투 바닥 **중심**에 댄 자세 (z = 바닥 높이) | 좌표 |
| `내려놓는곳` | 봉투에서 꺼낸 상품을 놓을 **첫째 자리** — 그리퍼를 아래로, 끝을 탁자 면에 댄 자세 | 좌표 |

- 봉투 크기·깊이는 `config.py` 의 `BASKET_SIZE`(상자 안쪽 20x15cm), `CONTAINER_DEPTH`(200mm = 상자 안쪽 높이, 넘칠 때 `CONTAINER_MAX` 220mm), 기울기 `BASKET_YAW`.
- 내려놓는 곳 다음 자리는 `RETURN_STEP`(첫째 자리에서 y −130mm 씩) 간격으로 `RETURN_SLOTS`(3)자리.
  ⚠️ 쥔 채 옮기는 높이에서 팔이 다 펴지는 곳(로봇에서 약 650mm 넘게)은 특이점이라 멈춥니다. 로봇 가까이로 티칭하세요.
- 티칭하지 않은 위치가 있으면 실행할 때 알려 줍니다 — `pickplace_sam2/main.py` 는 계속할지 묻고, `LLM_sam2/main.py` 는 멈춥니다 (예시 좌표로 해 보려면 `--yes`).
- 처음 확인할 것: `GRIPPER_CLOSE_AXIS` (RG2 손가락이 닫히는 방향이 도구 좌표 x / y), `PRODUCT_SPECS` (상품 무게·크기 — 예시값),
  컨트롤러에 그리퍼 끝 TCP 가 설정돼 있는지 (핸드아이 캘리브레이션 때와 같은 TCP).

---

## 3. 갤러리 만들기 (SAM2 + DINOv3 를 쓸 때, 처음 한 번)

DINOv3 는 물건 조각을 **상품별 참조 사진(갤러리)** 과 비교해 어느 상품인지 정합니다. 매대에서 직접 찍은 사진이 가장 잘 맞습니다.

```bash
cd ~/corecode/pickplace_LLM/pickplace_sam2
python3 realsense_check.py --save-crops cola --loop        # 매대에 콜라(·펩시)만 올려 두고 Enter 마다 한 장 → data/gallery/cola/
python3 realsense_check.py --save-crops 컵라면 --loop      # 상품 id 또는 이름
```
- 상품마다 **10~30장**: 돌려 놓고, 자리·조명을 바꿔 가며. 다른 물건이 섞인 조각은 지우기. `q` 로 끝.
- 폴더 이름 = 상품 id: `cola`(코카콜라 + 펩시) `cider` `cup_ramen` `tuna_can` `spam_can` `snack_bag`(쫄병) `pepero`, 그 밖에 `milk_pack` `soap_box` `choco_box` `mini_tissue` `egg_pack`.
- 사진 특징(`data/gallery/embeddings.npz`)은 인식기가 시작할 때 **알아서** 계산합니다 (사진이 바뀌면 다시). 사진은 git 에 올리고 `embeddings.npz` 는 올리지 않습니다.

---

## 4. 인식 확인 (`realsense_check.py`, 로봇은 안 움직임)

```bash
python3 realsense_check.py                     # 모든 상품 기준
python3 realsense_check.py 콜라 2 컵라면 1      # 주문 기준 (집을 후보로 볼 상자)
python3 realsense_check.py --loop --robot      # Enter 마다 한 장 + 로봇 좌표도 표시
python3 realsense_check.py --detector gdino    # 다른 인식기로 비교
```
결과: 표(상자마다 인식된 상품·점수·잰 폭·깊이·가려짐·좌표) + 그림 `data/realsense_check.jpg`
(초록 = 주문 상품 후보 / 노랑 = 다른 상품 / 빨강 = 앞 물건에 가려짐 / 회색 = 모르는 물건). SAM2 마스크 테두리도 그려집니다.

잘 안 되면 (`pickplace_sam2/config.py` 2-1):

| 증상 | 바꿀 값 |
|---|---|
| 매대 판·봉투·손을 물건으로 잡음 | `SAM2_THRESHOLD` 올리기 (0.35), `SAM2_MAX_AREA` 내리기 (0.25), `SAM2_PROMPTS` |
| 물건을 못 나눔 | `SAM2_THRESHOLD` 내리기, `SAM2_PROMPTS` 에 단어 추가 (지금 `"can", "cup", "box", "bottle", "pack", "snack"`) |
| 아는 상품인데 `?` | 갤러리 사진 추가 / `DINOV3_MIN_SIM` 내리기 (0.35) |
| 다른 상품으로 부름 | 그 상품들 갤러리 사진 추가. 폭이 다르면 로봇이 크기로 바로잡음 (`SIZE_CHECK`) |

---

## 5. 실행

### 음성 주문 (`LLM_sam2/main.py`)
```bash
cd ~/corecode/pickplace_LLM/LLM_sam2
python3 main.py --gripper ros                 # 음성 + bringup 그리퍼 서비스
python3 main.py                               # 음성 + 실제 RG2 직결 (Modbus)
python3 main.py --gripper ros --text          # 마이크 대신 키보드로 문장 입력
python3 main.py --gripper ros --text --rule   # OpenAI 없이 규칙 기반 해석
python3 main.py --gripper ros --detector gdino   # 인식기 바꾸기
python3 main.py --ros                         # robot_server 에 ROS 로 바로 (가상 sim/run_photo.sh 도) — 일하는 중 끼어들기 됨 (15절)
```
1. `🎙 '자비스' 라고 불러주세요` → **"자비스"** → 🔊 "네, 말씀하세요." 가 끝나면 5초 안에 → **"콜라 두 개 추가해줘"**
   (한 번에 "자비스, 콜라 두 개 추가해줘" 도 됨)
2. 처음 명령 전에 로봇·카메라·인식기를 준비합니다 (모델 로드 — 처음엔 오래 걸림).
3. 키보드 모드(`--text`): 문장 입력, `n` = 새 봉투(넣은 기록 지우기), `r` = 내려놓는 곳을 치웠음, `q` = 끝.

| 옵션 | 뜻 |
|---|---|
| `--gripper ros` / `modbus` | bringup 의 `/onrobot/sendCommand` / 실제 RG2 에 Modbus 직결 (기본) |
| `--text` | 마이크 대신 키보드 |
| `--rule` | OpenAI 없이 규칙으로만 해석 (키가 없으면 `--text` 일 때 자동) |
| `--detector sam2_dinov3 / gdino / external` | 물체 인식기 (기본 `sam2_dinov3`) |
| `--yes` | 티칭 안 한 위치가 있어도 예시 좌표로 진행 |
| `--ros` / `--web URL` | 로봇은 robot_server.py 가 움직임 (ROS 로 바로 / 웹을 거쳐). 이때만 일하는 중 끼어들기 (15절) |
| `--dry-run` | 끼어들기는 판단만 출력하고 로봇에는 보내지 않음 |
| `--priority near_heavy / weight / llm` | 담는 순서 (기본 `near_heavy`). `llm` = LLM 이 주문 전체를 보고 정함 (11절). `pickplace_sam2/main.py` 에도 있음 |

말할 수 있는 것: 품목 = 콜라(펩시 포함), 사이다, 쫄병, 빼빼로, 스팸, 참치캔, 라면 / 행동 = 추가(넣어·담아·줘 …), 빼기(빼줘·취소 …) / 개수 = 하나·두 개·3개 …, "다·전부"(빼기만).

| 상황 | 로봇 반응 |
|---|---|
| 목록에 없는 품목 ("새우깡") / 행동이 없음 ("스팸 하나") | 판매하지 않는 품목 / 추가할지 뺄지 다시 물음 |
| 한 번에 5개 초과 | 거절 (`LLM_sam2/config.py` `MAX_COUNT_PER_COMMAND`) |
| 이어서 말한 추가 ("콜라 둘이랑 라면 하나") | 매대를 한 번 찍고 섞어서 가까운 순서로 |
| 매대에 없음 / 봉투 자리 없음 | 넣은 만큼만 하고 이유를 말함 |
| 봉투에 없는 품목 빼기 / 위에 다른 물건이 쌓임 / 내려놓는 곳이 다 참 | 그 이유를 말하고 꺼낸 만큼만 |
| 로봇 동작 오류 | 그 명령은 멈추고 안내, 대기 자세로 돌아가려고 시도 |

### 키보드 주문만 (`pickplace_sam2/main.py`, 음성·OpenAI 없이)
```bash
cd ~/corecode/pickplace_LLM/pickplace_sam2
python3 main.py --gripper ros [--detector gdino]
```
```
> 콜라 2, 컵라면 1      ← 여러 개 (쉼표로) — 매대를 찍어 ① 가까운 → ② 무거운 순서로
> 2                    ← 목록 2번 상품 1개
> c 2                  ← 매대의 2번 상품 개수 세기 (집지 않음)
> b                    ← 봉투 확인 (가장 높은 곳, 넣을 자리 있는지 — 지도 data/last_basket.png)
> n                    ← 새 봉투 (넣은 기록 지우기 — 봉투를 바꾸면 꼭)
> q                    ← 끝
```

---

## 6. 로봇이 하는 일 (요약)

1. **매대 찍기** (`upper` 촬영 자세) → 인식기가 물건마다 상품·점수·마스크를 줌 → 깊이로 로봇 좌표·폭을 잼.
   폭이 그 상품과 안 맞으면 폭이 맞는 다른 주문 상품으로 바로잡음. 앞 물건에 가려진 상품은 앞 물건을 옆으로 치우고 다시 찍어 집음.
2. **순서**: 로봇에서 가까운 것부터, 거리 차이 50mm(`NEAR_TOL`) 안이면 무거운 것부터. 매대는 한 번 찍은 순서표대로 집고, 방금 집은 자리 근처면 다시 찍음.
   (`--priority llm` 이면 LLM 이 정한 순서가 먼저, 같은 상품끼리만 가까운 것부터 — 11절)
3. **봉투 자리 먼저**: 봉투를 찍어 높이 지도 → 바닥 빈자리 → 다른 물건 위(쌓기) → 그래도 없으면 안의 물건을 옮겨 자리 만들기 → 안 되면 그 상품은 건너뜀.
4. **집기**: 캔·컵라면(`FRONT_GRASP`)은 **정면에서 정중앙을 수평으로**, 손가락은 '상품 폭 + 양쪽 8mm' 만 벌림. 옆 물건에 손가락이 닿으면 그 물건을 잠깐 옆으로 옮겼다가 나중에 제자리로.
   쥔 뒤 상품 뒷면이 선반 끝에서 100mm(`SHELF_CLEARANCE`) 떨어질 때까지 수평으로 뺌.
5. **넣기**: 세운 채 수평으로 입구에 안 들어가면 **눕혀서** (`LAY_DOWN`), 받침면 위 5mm 에서 놓음. 평소 200mm(상자 높이)까지, 넘칠 때만 220mm 까지 채움 (벽 위로 나온 물건이 있으면 옮길 때 그 위로).
6. **꺼내기** (음성 "빼기"): 넣을 때 남긴 기록으로 그 상품 자리를 알고, 봉투를 찍어 확인 → 위에서 집어 봉투 입구보다 높이 들고 → 내려놓는 곳에.
   위에 다른 물건이 쌓인 것은 꺼내지 않음. **이번 실행 중에 넣은 것만** 앎 (다시 켜면 기록 없음). 매대 재진열은 직원.

결과 그림: `data/last_detection.jpg` (매대 인식), `data/last_basket.png` (봉투 지도).

---

## 7. 주문 확인 (QR) 음성 안내 (`LLM_sam2/order_voice_node.py`)

```bash
cd ~/corecode/pickplace_LLM/LLM_sam2 && python3 order_voice_node.py
```
카메라·QR 인식 노드가 토픽을 보내면 안내 음성이 나옵니다.

| 사건 | 토픽 | 멘트 |
|---|---|---|
| 손님 감지 | `/order/customer_detected` (Empty) | 어서 오세요. 화면 속 QR 코드를 보여주세요. |
| QR 인식 | `/order/qr` (String, 예 `ORDER-0001`) | 맞음: N번 장바구니 물품을 가져가 주세요 / 틀림: 확인되지 않는 QR… |
| 물품 가져감 | `/order/item_taken` (Int32, 1 또는 2) | QR 전: ⚠️ QR 먼저 / 다른 장바구니: ⚠️ 잘못 가져가셨습니다 / 맞음: 감사합니다 |
| 초기화 | `/order/reset` (Empty) | — |

발행: `/order/voice` (방금 말한 문구), `/order/state` (대기 / QR 대기 / 수령 대기). QR → 장바구니 번호는 `LLM_sam2/config.py` 의 `ORDERS`.

---

## 8. 팀원 인식 코드를 그대로 연결 (`--detector external`)

팀원 함수가 BGR 사진(numpy, cv2.imread 모양) 하나를 받아 아래 목록을 돌려주면 로봇 코드는 고칠 것이 없습니다.
```python
# 예: pickplace_sam2/team_vision/infer.py
def detect(bgr):
    return [
        {"pid": "cola", "score": 0.91, "box": [x1, y1, x2, y2],   # 픽셀 (왼쪽 위, 오른쪽 아래)
         "mask": mask_hw_bool,                                    # (선택) 있으면 가운데·폭·가려짐을 마스크로
         "scores": {"cola": 0.91, "cider": 0.05}},                # (선택) 상품별 점수
        {"label": "사이다", "score": 0.8, "box": [...]},          # pid 대신 이름·별명도 됨
        {"pid": None, "score": 0.5, "box": [...]},                # 모르는 물건
    ]
```
```bash
PICKPLACE_EXTERNAL=team_vision.infer:detect python3 realsense_check.py --detector external     # 먼저 확인
PICKPLACE_EXTERNAL=team_vision.infer:detect python3 main.py --gripper ros --detector external  # LLM_sam2 도 같은 방법
```
`모듈:클래스` 를 주면 한 번 만들어(모델 한 번 로드) `detect()` 를 부릅니다. 파일 경로(`/경로/infer.py:detect`)도 됩니다.
SAM2 + DINOv3 인식기의 분류 방식만 바꾸고 싶으면 `vision/sam2_dinov3.py` 의 `classify()` 하나만 고치면 됩니다.

---

## 9. 설정 바꾸기

**`pickplace_sam2/config.py`**

| 바꾸고 싶은 것 | 설정 |
|---|---|
| 기본 인식기 | `DETECTOR` (`sam2_dinov3` / `gdino` / `external`) 또는 `PICKPLACE_DETECTOR=gdino` |
| SAM2 · DINOv3 모델 / 장치 | `SAM2_MODEL`, `DINOV3_MODEL` / `DEVICE` |
| 인식 기준 | `SAM2_PROMPTS`, `SAM2_THRESHOLD`, `SAM2_MAX_AREA`, `DINOV3_MIN_SIM`, `DINOV3_TEMPERATURE` |
| Grounding DINO 가 찾을 영어 이름 | `DINO_PROMPTS` (상품 id 목록도 여기 — 새 상품은 `NEW_PRODUCTS` + `PRODUCT_SPECS` 에도) |
| 상품 무게·크기 (순서·자리 계산) | `PRODUCT_SPECS` (⚠️ 예시값) |
| 집는 순서 | `PICK_PRIORITY` (`near_heavy` / `weight` / `llm`), `NEAR_TOL` / llm 모드 모델 · 대기 시간 `PLANNER_MODEL`, `PLANNER_TIMEOUT` |
| 정면 집기 / 눕혀 넣기 상품 | `FRONT_GRASP` / `LAY_DOWN` |
| 선반에서 띄우는 거리 | `SHELF_CLEARANCE` (100mm) |
| 옆 물건 치우기 / 가려진 상품 꺼내기 | `CLEAR_NEIGHBORS` / `UNCOVER_HIDDEN` |
| 봉투 크기 · 채우는 높이 | `BASKET_SIZE`, `CONTAINER_DEPTH`, `CONTAINER_MAX` |
| 내려놓는 곳 | `RETURN_SPOT` (teach.py), `RETURN_STEP`, `RETURN_SLOTS` |
| 손가락 닫히는 방향 / 속도 | `GRIPPER_CLOSE_AXIS` / `VELOCITY, ACC` |

**`LLM_sam2/config.py`**

| 바꾸고 싶은 것 | 설정 |
|---|---|
| 품목 / STT 가 틀리게 적는 품목명 | `ITEMS`, `ITEM_ALIASES` |
| 음성 품목 → pickplace_sam2 상품 id | `ITEM_TO_PID` |
| 한 번에 최대 개수 | `MAX_COUNT_PER_COMMAND` (5) |
| 호출어가 잘 안 잡힘 | 터미널 `[wakeword] 들림: "…"` 글자를 `WAKEWORD_EXTRA_WORDS` 에 |
| 말했는데 무음 처리 | `SPEECH_RMS_MIN` 낮추기 (예: 500) |
| 안내 문구 / 목소리 | `VOICE_MESSAGES` / `TTS_VOICE`, `TTS_RATE` |
| 문장 해석 모델 | `OPENAI_MODEL` (gpt-4o) |
| 다른 마이크 | `VOICE_MIC_DEVICE=번호 python3 main.py ...` |

---

## 10. 문제 해결

| 증상 | 해결 |
|---|---|
| `SAM2/DINOv3 모델을 내려받지 못했습니다` | DINOv3 Hugging Face 승인 + `huggingface-cli login` (급하면 `--detector gdino`) |
| `SAM2/DINOv3 를 불러올 수 없습니다` | `pip install -U 'transformers>=5'` (torchvision 은 필요 없음) |
| `갤러리가 비어 있습니다` / 전부 `?` | 3절 갤러리 사진 모으기 |
| `아직 티칭하지 않은 위치: ...` | 2절 `teach.py` (예시 좌표로 해 보려면 `--yes`) |
| `pickplace_sam2 폴더를 찾지 못했습니다` | `pickplace_LLM` 안에 두 폴더가 함께 있는지 |
| `카메라 사진을 받지 못했습니다` | bringup 을 `camera:=true` 로 띄웠는지, `ros2 topic list` 에 `/camera/color/image_raw` |
| `카메라에 봉투가 보이지 않습니다` / 빈 봉투인데 자리 없음 | 봉투촬영 자세 · 봉투바닥 다시 티칭, `data/last_basket.png` 확인 |
| 엉뚱한 곳을 집음 | `data/last_detection.jpg` 확인 → 4절 설정 / 핸드아이 캘리브레이션 |
| `movej 대기 자세 실패` | bringup 이 두 개 떠 있음 → 모두 Ctrl+C, `pkill -f ros2_control_node` 후 한 번만 |
| `목표 [...] 에 도달하지 못함` | 작업 범위 밖 · 특이점 → 촬영 자세 / 내려놓는 곳을 로봇 가까이로 |
| `그리퍼 연결 실패` | bringup 으로 띄웠으면 `--gripper ros` (`modbus` 는 RG2 직결용) |
| `Error code: 403 / 429` | OpenAI 키 권한·크레딧 |
| 메모리 부족으로 꺼짐 | 모델이 수 GB 사용 — 다른 프로그램 닫기, GPU PC 에서 |

### 알아두면 좋은 것
- LLM_sam2 는 pickplace_sam2 를 **따로 띄운 작업 프로세스**에서 돌립니다 (두 폴더가 `config`·`logic`·`robot` 같은 이름을 써서 한 프로그램에서 섞이면 안 됨). 모델은 처음 한 번만 로드합니다.
- 인터넷 필요: 호출어 확인·받아 적기·문장 해석(OpenAI), 모델 처음 내려받기(Hugging Face), 안내 음성 처음 만들기.
- git 에 안 올라가는 것 (`.gitignore`): `LLM_sam2/.env`(키), `sounds/cache/`, `data/last_*`, `data/realsense_check.jpg`, `data/gallery/embeddings.npz`, `__pycache__`.
  `positions.json`(티칭 결과)과 `data/gallery/` 사진은 같은 로봇·매대를 쓰면 올려서 같이 쓰면 됩니다.
- 상자는 기록한 자리(`data/bag_rect.json` · 티칭한 `봉투바닥`)에 놓으세요. 비닐봉투는 쓰지 않습니다.

---

## 11. 담는 순서를 LLM 이 정하기 (`--priority llm`)

주문 전체를 보고 "무거운 캔으로 바닥 → 세워야 하는 상품 → 위에 못 올리는 상품 → 과자 · 컵라면 · 계란은 맨 위" 같은 **담는 순서와 이유**를
OpenAI(gpt-4o)에 물어보고, 그 순서대로 담습니다. **놓을 자리는 지금처럼 `basket.py` 가** 봉투를 찍어 정합니다 (이번 버전은 순서만).

```bash
cd ~/corecode/pickplace_LLM
python3 -m packing_planner --dry "cola=2,egg_pack=1,snack_bag=1"   # API 없이 LLM 에 줄 입력 JSON 만
python3 -m packing_planner "cola=2,egg_pack=1,snack_bag=1"         # 로봇 없이 순서 · 이유 표 (키 필요)
python3 -m pytest packing_planner/tests -q                         # 시험 (OpenAI 는 가짜)

cd LLM_sam2 && python3 main.py --gripper ros --priority llm        # 음성 주문 + LLM 순서
cd pickplace_sam2 && python3 main.py --gripper ros --priority llm  # 키보드 주문 + LLM 순서
```
- 키: `LLM_sam2/.env` 의 `OPENAI_API_KEY` (음성 명령 해석과 같은 파일). 없으면 환경변수 `OPENAI_API_KEY`. 기본값은 `near_heavy` 라 켜지 않으면 동작이 바뀌지 않습니다.
- 실행하면 먼저 `📋 LLM 담는 순서 (llm, 2.2s): 콜라 → 콜라 → 과자 → 계란 ...` 과 상품마다 이유를 출력합니다.
- 매대는 near_heavy 처럼 **한 번 찍고**, 순서표에서 **LLM 순서가 가장 앞선 상품**부터 집습니다 (같은 상품이 여러 개 보이면 가까운 것부터).
  옆 물건 치우기 · 가려진 상품 꺼내기 · 다시 찍기 · 봉투 자리 먼저 확보는 그대로입니다.

**LLM 응답은 두 가지만 확인합니다** (자리 · 쌓기 검사기는 아직 없음):
1. 주문한 상품이 개수만큼 빠짐없이, 더 많지도 않게 들어 있는지
2. 맨 위 전용(`top_only`) 상품이 모두 다른 상품보다 뒤에 있는지

어긋나거나 API 오류 · 시간 초과(`PLANNER_TIMEOUT` 20초) · 키 없음이면 **무게 순서(`weight` 모드와 같은 `order_sequence`)로 대신**하고
`⚠️ LLM 순서를 못 써서 무게 순서로 대체: 이유` 를 출력합니다. 이때도 `top_only` 상품은 뒤로 보냅니다.
호출마다 `packing_planner/data/plan_log.jsonl` 에 한 줄씩 남습니다 (시각, 주문, 입력, 원본 응답, 최종 순서, source, error, 걸린 시간 — git 제외).

### products.json 의 `packing` 속성
로봇 상품마다 `"packing": {...}` 이 있습니다 (웹이 쓰는 기존 필드는 그대로). `cider` · `pepero` 는 `pickplace_sam2/config.py` 의 `NEW_PRODUCTS` 에 있습니다.
무게 · 크기는 `config.PRODUCT_SPECS`, **깨짐(`fragile`)은 로봇이 쓰는 값**(`EXTRA_ROBOT_PRODUCTS` 반영 후 — 컵라면은 `true`)을 그대로 LLM 에 줍니다.

| 속성 | 뜻 | 예 |
|---|---|---|
| `rigid` | 단단함 (바닥 · 받침이 될 수 있음) | 캔, 통조림, 비누 |
| `upright_only` | 세워 둬야 함 | 우유팩, 계란 |
| `can_lie` | 눕혀도 됨 | 캔, 과자, 컵라면 |
| `rolls_when_lying` | 눕히면 구름 (참고용) | 콜라, 사이다 |
| `top_only` | 맨 위 전용 — 반드시 마지막 순서들 | 과자, 컵라면, 계란 |
| `stack_on_top` | 위에 올려도 되나: `"yes"` / `"light_only"`(가벼운 것만) / `"no"` | 통조림 yes, 캔 · 초콜릿 · 계란 light_only (계란 위에 과자 · 컵라면은 됨) |
| `non_food` | 식품 아님 (생활용품끼리 이어서) | 비누, 미니 티슈 |

`packing` 이 없는 상품(`new_item` 등)은 보수적 기본값 (`rigid` false, `top_only` true, `stack_on_top` "no") 으로 보냅니다.
담는 규칙을 바꾸려면 `packing_planner/prompts/system_ko.txt` 만 고치면 됩니다.


---

## 12. 웹 · 음성 주문 → 로봇 서버 (`pickplace_sam2/robot_server.py`)

웹(pickup_web) 주문과 음성 주문이 **같은 로봇 서버 하나**로 들어갑니다. 로봇 서버가 팔 · 카메라를 혼자 가지고 일을 하나씩 처리하며,
기본으로 **LLM 이 정한 순서**(`--priority llm`)로 담습니다. 음성 주문도 웹을 거쳐서(`--web`) 웹 주문으로 기록됩니다.
```
웹 손님 화면 ── /api/order ──┐
음성 "자비스, 콜라 둘" ─ /api/voice ─┤ pickup_web ── /order · /bag_command ──▶ robot_server ── LLM 순서 → 매대 → 봉투
                                     └◀── /order_status (진행 · LLM 순서와 이유 · 완료) · /bag_status ──┘
```
| 실행 | 명령 |
|---|---|
| 로봇 서버 (실제 로봇) | `cd pickplace_sam2 && python3 robot_server.py --gripper ros` (`--priority weight` 등) |
| 웹 | `cd pickup_web && python3 web_server.py` (`--mock` 없이 → ROS 로 로봇 서버와 연결) |
| 음성 | `cd LLM_sam2 && python3 main.py --web http://localhost:8000` (`--text` 키보드, 시작할 때 새 봉투) |

- 웹 주문은 주문마다 새 봉투, 음성 주문은 "새 봉투"라고 할 때까지 같은 봉투에 이어 담습니다.
- 음성 주문은 재고가 부족하면 있는 만큼만 담고, '빼줘'로 꺼낸 상품은 웹이 창고 재고로 되돌리고 직원 알림을 남깁니다.
- 예전처럼 음성 앱이 팔을 직접 움직이는 방식(`--web` 없이)도 그대로 됩니다. 단 **로봇 서버와 동시에 쓰면 안 됩니다** (팔이 하나).

### 로봇 없이 맥북에서 전체 시험 (`sim/run_mac.sh`)
```bash
pickplace_LLM/sim/run_mac.sh --speed 3 --bag 320 260      # 웹 http://localhost:8000 + RViz (로봇 팔 · 매대 · 봉투)
pickplace_LLM/sim/voice_mac.sh                            # 다른 터미널: 음성 주문을 키보드로 ("콜라 두 개 넣어줘", "콜라 하나 빼줘")
```
- rokey-b3-project1 의 `cobot-native` conda 환경(RoboStack ROS 2 Jazzy: rviz2 · rclpy · robot_state_publisher)을 씁니다.
  처음 한 번 `.sim_venv` 를 만들어 scipy · opencv · openai · fastapi 등을 설치합니다 (`cobot-native` 는 그대로).
- **가상 팔** (`robot/sim_arm.py`): 실제 로봇 코드의 집기 · 놓기 동작(DoosanArm.pick · place)을 그대로 쓰고, 관절 이동 · 직선 이동 ·
  역기구학(m0609)만 계산합니다. 실제 속도 × `--speed`. 직선 이동이 특이점 · 작업 범위에 걸리면 실제처럼 실패합니다.
- **가상 매대 · 봉투** (`logic/sim_world.py`): 로봇 앞 위 칸(20cm) · 아래 칸(탁자)에 products.json 재고만큼 진열(위치는 가정값),
  봉투 자리 고르기 · 쌓기 · 눕혀 넣기는 실제 로봇 코드 그대로. 카메라 인식 · 집기 실패 · 상품 밀림은 흉내 내지 않습니다.
- 웹 데이터는 `.sim_runtime` 에 따로 (실제 주문 · 재고와 섞이지 않게, 로그인 계정만 복사). `--bag` 은 가상에서만.

### 카메라 없이 실제 팔로 시험 (`--fixed-shelf`, 인식 준비 전)
> 실제 팔로 웹 주문 → 봉투까지 성공한 실행 순서 · 설정 · 문제 해결: **[README_web_robot.md](README_web_robot.md)**

매대 상품 위치를 카메라로 찾는 대신 **직접 잰 좌표**(`pickplace_sam2/data/fixed_shelf.json`)에서 집습니다.
웹 주문 → LLM 순서 → 집어서 봉투에 넣기까지는 그대로이고, 인식 코드(`vision/`)는 쓰지 않습니다.
```bash
cd pickplace_sam2
python3 robot_server.py --sim --fixed-shelf          # 먼저 가상 팔 · RViz 로 좌표 확인 (sim/run_mac.sh --fixed-shelf 도 됨)
python3 robot_server.py --gripper ros --fixed-shelf  # 실제 팔 (다른 파일: --fixed-shelf my_shelf.json)
```
- **좌표 파일**: 상품마다 칸(`shelf`), 칸 높이 `z`, 상품 가운데 `[x, y]` 목록(집는 순서, 앞 → 뒤) — 로봇 base 기준 mm.
  지금 값은 가상 매대의 **가정값**이라 실제 매대에 상품을 놓고 티칭 펜던트로 재서 바꿔야 합니다. 형식: `logic/fixed_shelf.py`.
  상품 긴 변은 앞뒤(x) 방향으로 놓습니다. 파일에 없는 상품은 매대에 없는 것으로 봅니다.
- **티칭**: 촬영 자세는 필요 없고 `teach.py` 로 **봉투 바닥 중심 · 내려놓는 곳**만 티칭하면 됩니다.
- **개수**: 좌표 개수와 웹 장부 중 적은 쪽. 집을 때마다 앞 자리부터 비우고, 장부가 늘면(직원이 채움) 앞 자리부터 다시 놓였다고 봅니다.
  카메라가 없으니 **장부 불일치 알림은 이 모드에서 나오지 않습니다**.
- **봉투**: 넣은 물건 기록으로 빈자리를 계산하므로 빈 봉투로 시작하고, 중간에 손대지 않습니다. 크기는 `config.BASKET_SIZE`.
- 상품마다 대기 자세(home)에서 출발합니다. 처음엔 티칭 펜던트에서 속도를 낮추고 상품 하나짜리 주문부터 해 보세요.

---

## 13. 봉투 · 상자 인식 (테두리 → 20 x 15cm 직사각형, `pickplace_sam2/vision/bag.py`)

**비닐봉투는 쓰지 않고 상자(안쪽 200 x 150 x 200)만 씁니다.** 상자 자리는 인식하지 않고 기록한 자리를 씁니다 — 비닐 옆면 · 구김을 과하게 봐서 자리가 틀어지는 일이 있었음.
- 상자 벽 두께 `BOX_WALL_THICK` 10mm, 벽 윗면 = 안 바닥 + 200mm (`BOX_RIM_EXTRA` 0 — 예전에는 겉에 접은 비닐 8mm · 5mm 를 더 봄)
- 상자 자리 = `data/bag_rect.json` (아래 인식이나 `bag_check.py --robot` 이 마지막으로 저장한 자리) → 없으면 티칭한 `봉투바닥` · `basket_yaw`
- 기록이 티칭한 자리에서 `BAG_MAX_SHIFT`(200mm) 넘게 떨어졌거나 팔이 닿지 않으면 티칭한 자리
- 상자 안 빈 공간은 넣을 때마다 깊이로 봄. 새 봉투는 늘 '바닥 0, 높이 20cm 가 빈 상자' 로 시작 (빈 상자 깊이를 따로 찍지 않음)
  - 벽 쪽 `BAG_SIDE_BAND` 10mm 띠: 벽 안쪽 면이 상자 자리 · 카메라 보정 오차만큼 번져 물건처럼 보일 수 있어 깊이 대신 넣은 기록으로 (비닐을 쓸 때는 20)
  - 상자를 찍을 때 같은 자세에서 깊이 `BASKET_FRAMES`(10)장을 받아 픽셀마다 가운뎃값 (절반 넘게 읽힌 픽셀만, `BASKET_MIN_VALID`) — 깜빡이는 비닐 · 금속 반사 구멍과 튀는 값이 줄어듦 (약 0.35초 더 걸림)
  - 깊이를 못 읽은 칸(캔 금속 반사 등, `UNKNOWN_AS_EMPTY`): 빈 곳으로. 넣은 기록이 있으면 그 높이, 물건 덩어리 안의 구멍은 그 물건 높이

`--bag-detect` (또는 `PICKPLACE_BAG_DETECT=1`) 이면 예전처럼 **물건을 집기 전에 봉투마다 한 번**, 봉투 촬영 자세에서 RealSense 로 찍어 봉투 자리를 정합니다.
1. 봉투 테두리: Grounding DINO 상자 → SAM2.1 tiny (`sam2_dinov3` 인식기일 때는 매대와 같은 모델을 같이 씀)
2. 깊이로 로봇 좌표로 옮겨 위에서 본 모양 → 손잡이 · 꼬리(폭 5cm 미만)를 뗌 → **넓이 중심 = 중앙 점**
3. 테두리의 긴 쪽 방향으로 **20 x 15cm 직사각형** (`BAG_LONG` · `BAG_SHORT` — 상자 안쪽 크기)
4. `data/bag_rect.json` 에 저장하고 그 자리 · 방향 · 크기로 담기 시작 (바닥 높이는 티칭한 `봉투바닥` 값)

| 이럴 때는 담기를 시작하지 않습니다 (BagError) | 설정 |
|---|---|
| 봉투가 안 보이거나 깊이를 거의 못 읽음 | `BAG_MIN_SCORE`, `BAG_MIN_DEPTH` |
| 봉투 몸통이 사진 밖으로 잘림 | `BAG_MAX_CUT` |
| 너무 작거나 큼 (덜 펼쳐짐 / 탁자를 봉투로 봄) | `BAG_AREA_CM2` |
| 직사각형이 봉투 안에 85% 넘게 안 들어감 | `BAG_MIN_COVER` |
| 티칭한 자리에서 20cm 넘게 떨어짐 · 팔이 안 닿음 | `BAG_MAX_SHIFT` |
| 3장이 서로 다르게 보임 | `BAG_MAX_SPREAD`, `BAG_MAX_TURN` |

```bash
cd pickplace_sam2
python3 bag_check.py --image 사진.jpg          # 사진으로 테두리만
python3 bag_check.py --robot                   # 지금 자세에서 인식만 (로봇은 안 움직임)
python3 robot_server.py --gripper ros          # 카메라 모드: 자동으로 인식한 뒤 담기
python3 robot_server.py --gripper ros --fixed-shelf --bag-camera   # 매대는 잰 좌표, 봉투만 인식
python3 robot_server.py ... --no-bag-detect    # 인식 끄기 (티칭한 자리)
python3 -m pytest tests -q                     # 가상 봉투 시험
```
- 봉투 촬영 자세는 카메라가 봉투 **바로 위, 바닥에서 75cm 쯤**이 되게 다시 티칭하세요 (60cm 면 봉투가 조금만 치우쳐도 잘림).
- 새 봉투 명령(웹은 주문마다)이 오면 다음 담기 전에 다시 인식합니다.

---

## 14. 단단한 상자 벽 피하기 (`pickplace_sam2/logic/box_walls.py`)

상자(바깥 220x170x210, 안쪽 200x150x200mm)에 담을 때 **팔 · RG2 · 손목 카메라 · 쥔 상품이 벽에 닿지 않게** 합니다. `BOX_WALL_HEIGHT` 가 0 이면 꺼집니다.
- **자리 고르기**: 손(벌린 폭별 크기 표 `data/hand_profile.json`)이 벽과 8mm 이상 떨어지는 자리 · 방향만. 없으면 **집기 전에** 건너뜀
- **넣기**: 벽 위로 완전히 올라온 높이로 옮겨 → 수직으로 내려가 → 상품 폭 + 10mm 만 벌리고 → 수직으로 올라옴. 정면으로 쥔 캔 · 컵라면은 눕혀서
- **움직이기 전 검사**: 모든 movej · movel 의 경로를 미리 따라가며 봄. 관절 이동은 돌아가는 길을 찾고, 없으면 **움직이지 않고** MotionError
- 수평으로만 넣을 수 있는 상품(모형 파인애플)은 건너뜀 — 벽 위에서 떨어뜨리지 않음
- 시작을 거부하는 경우: 상자 자리를 티칭하지 않음 / TCP 가 손가락 끝이 아님 / 대기 자세에서 손이 벽과 8mm 안

실제 팔에서 처음 할 때
1. 상자를 놓고(중심이 로봇에서 50cm) `teach.py 봉투바닥` — 그리퍼를 닫고 끝을 **상자 안 바닥 중심**에. 인식을 끄고 쓸 때는 `positions.json` 에 `"basket_yaw": 90` (긴 쪽이 y)
2. `python3 box_check.py` — 움직이지 않고 TCP · 여유 · 상품마다 넣을 수 있는지 확인
3. 펜던트 속도를 낮추고 **상자를 치운 채** 한 번 → 같은 동작으로 상자를 놓고 한 번

| 확인 | 명령 |
|---|---|
| 가상 시험 (벽 · 시작 거부 · 두산 API 흉내) | `python3 -m pytest tests -q` |
| 로봇 메시로 벽까지 거리 재기 | `python3 ../sim/check_real.py` (상자 자리: `BOX=505.7,-1.1,90`) |
| 손 크기 표 다시 만들기 | `python3 ../sim/make_hand_profile.py` |

## 15. 일하는 중에 말로 끼어들기 (`LLM_sam2/main.py --ros` · `--web`)

마이크 하나("자비스")로 주문과 끼어들기를 같이 듣습니다. 주문은 뒤에서 하나씩 처리하고 **그동안에도 계속 들어서**, 로봇이 담는 중에 한 말을 **지금 멈출지 / 지금 상품을 다 넣고 할지** 판단해 `robot_server.py` 가 실행합니다.

```
"자비스" → 문장 → 나누기 (logic/interrupt_planner.classify)
   ├ 끼어들기 → 판단 (gpt-4o, 실패하면 규칙 → 안전 규칙으로 고침) + /robot_state → /robot_actions → robot_server.py
   └ 주문 · 빼기 → 예전 흐름 (뒤에서 하나씩)
```

| 말 (예) | 모드 · 우선순위 | 로봇이 하는 일 |
|---|---|---|
| 멈춰 | 즉시 중단 · 1 | 멈춤 → (쥐었으면) 매대 원래 자리에 되돌림 → 대기 자세. 주문은 **보류** |
| 그거 넣지마 / (담는 중인) 콜라 취소해 | 즉시 중단 · 1 | 멈춤 → 되돌림 → 그 상품을 주문에서 뺌 → 대기 자세 |
| 멈추고 재고 확인해줘 | 즉시 중단 · 1 | 위 복구 → 매대 재고 확인 → 부족하면 보충 |
| 그거 끝나고 재고 확인해줘 | 완료 후 · 2 | 지금 상품을 다 넣은 뒤 재고 확인 → 부족하면 보충 → **남은 주문을 이어서** |
| 계속해 | 완료 후 · 3 | 보류한 주문을 같은 봉투에 이어서 담음 |
| 콜라 두 개 더 넣어줘 · 콜라 빼줘 | (주문) | 지금 일이 끝난 뒤 차례로 (빼기는 봉투에서 꺼냄) |

- 나누는 기준: 멈춤 · 넣지마 · 끝나고 · 재고 · 계속 같은 말이면 끼어들기. "콜라 취소해 / 빼줘" 는 **지금 담는 주문에 콜라가 있으면** 끼어들기(빼기), 아니면 봉투에서 꺼내는 주문.
- 판단 규칙은 `logic/interrupt_planner.py` 의 `_SYSTEM`. LLM 결과는 마지막에 `enforce()` 로 고칩니다 — 쥔 채 즉시 중단이면 STOP_MOTION → RETURN_HELD_ITEM → (EXCLUDE_ITEM) → MOVE_HOME 이 반드시 먼저, 재고 확인 뒤엔 조건부 보충.
- 급할 때는 **"자비스, 멈춰"** 처럼 한 번에 (안내 음성 · 5초 녹음을 건너뜀). 그래도 Whisper · 판단에 몇 초 걸리므로 **비상 정지 대신 쓰면 안 됩니다**.
- 멈추는 시점: **가상 팔은 움직이던 도중 · 배치 계산 중에도**, 실제 팔은 **지금 movej · movel 이 끝난 뒤 다음 동작 전**.
- 쥔 상품 되돌리기는 **가상(sim/planned_backend.py)에서만**: 꺼낼 때의 반대로 매대에 밀어 넣고 놓음 (탁자에서 위로 다시 잡은 것은 탁자에 내려놓고 앞에서 다시 잡아서). 실제 팔은 아직 되돌리는 동작이 없어 **쥔 채 멈추고 직원을 부릅니다** (놓기 실패와 같은 처리).
- 재고 보충: '부족' = 진열 상품 중 매대에 `RESTOCK_BELOW`(2)개보다 적은 것. 가상은 매대를 다시 채우고, 실제는 `/restock_request` 로 직원에게 알립니다.
- 보류 중에는 웹에 `picking` 그대로 (메시지로 멈춤 표시) — 그 사이 들어온 주문은 보류가 끝난 뒤 차례로.
- 직접 모드(`--ros` · `--web` 없이)는 로봇이 이 프로세스 안에서 움직여 끼어들기를 하지 않습니다.

```bash
# 시뮬레이션: 터미널 1
pickplace_LLM/sim/run_photo.sh --speed 3
# 터미널 2: 주문 + 끼어들기 (키보드) — OpenAI 키가 없으면 --rule
source /opt/ros/jazzy/setup.bash; source ~/cobot2_ws/install/setup.bash
export ROS_DOMAIN_ID=199 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
cd pickplace_LLM/LLM_sam2 && python3 main.py --ros --text
```
마이크로 하려면 `--text` 없이. 판단만 보려면 `--dry-run`. 상태 보기: `ros2 topic echo /robot_state std_msgs/msg/String`

| 확인 | 명령 |
|---|---|
| 나누기 · 판단 규칙 · 안전 규칙 (OpenAI 없이) | `cd LLM_sam2 && python3 -m pytest tests -q` |
