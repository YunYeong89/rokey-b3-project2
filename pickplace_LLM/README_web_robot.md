# 웹 주문 → 실제 두산 로봇(m0609 + RG2) 연동 실행 방법

웹(`pickup_web`)에서 주문하면 로봇 서버(`pickplace_sam2/robot_server.py`)가 LLM(gpt-4o)으로 담는 순서를 정하고,
실제 팔이 매대에서 상품을 집어 비닐봉투에 넣습니다. 카메라 인식이 준비되기 전이라 **`--fixed-shelf` 모드**
(매대 상품 위치 = 직접 잰 좌표)로 돌립니다.

> ✅ 확인된 것 (커밋 `aa1cd7b`): 웹 주문 → ROS2 `/order` → robot_server(LLM 순서) → 실제 팔로 **모형 파인애플**을 정면(수평)으로 집기
> → 비닐봉투에 놓기 → `/order_status` → 웹에 완료 표시
>
> ⚠️ 아직 실제 팔로 확인 안 한 것: 위에서 집는 상품(아래 [알려진 문제](#알려진-문제)), 여러 개 주문 · 쌓기, 음성 "빼줘"(내려놓는 곳), 카메라 인식

```
pickup_web/web_server.py  ──/order, /order_choice, /bag_command──▶  pickplace_sam2/robot_server.py  ──DSR_ROBOT2──▶  m0609
      (FastAPI, :8000)    ◀──/order_status, /bag_status─────────        (--fixed-shelf)             ──/onrobot/sendCommand──▶ RG2
                                    ROS_DOMAIN_ID=77, rmw_cyclonedds_cpp
```

---

## 0. 확인한 환경

| 항목 | 값 |
|---|---|
| OS | Ubuntu 24.04 |
| ROS 2 | Jazzy (`/opt/ros/jazzy`, `~/.bashrc` 에서 source) |
| ROS 설정 (`~/.bashrc`) | `ROS_DOMAIN_ID=77`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` |
| 로봇 워크스페이스 | `~/cobot2_ws` (`m0609_rg2_bringup`, `doosan-robot2`, `onrobot-ros2`) |
| 파이썬 | 시스템 `/usr/bin/python3` 3.12 + venv (`--system-site-packages`) |
| 로봇 컨트롤러 | `192.168.1.100` |

---

## 1. 처음 한 번: 설치

### 1-1. 코드 받기
```bash
cd ~ && git clone -b feature/web-robot-link https://github.com/YunYeong89/rokey-b3-project2.git rokey-web-robot
```

### 1-2. 파이썬 환경 (venv)
시스템 pip 는 `externally-managed-environment` 로 막혀 있고, conda 파이썬은 ROS 의 rclpy 와 버전 · 라이브러리가 안 맞습니다.
**시스템 파이썬 위에 venv** 를 만들어 ROS 패키지(rclpy, numpy, scipy, cv2 …)는 시스템 것을 그대로 쓰고, 없는 것만 venv 에 설치합니다.

```bash
cd ~/rokey-web-robot
# python3.12-venv(ensurepip)가 없으면 --without-pip 로 만들고 시스템 pip 를 venv 안에서 씀 (sudo 불필요)
/usr/bin/python3 -m venv --system-site-packages --without-pip .venv
.venv/bin/python -m pip install fastapi uvicorn "qrcode[pil]"
```
`sudo apt install python3.12-venv` 가 되어 있으면 `--without-pip` 없이 만들어도 됩니다.

시스템 파이썬에 이미 있어야 하는 것: `openai`, `python-dotenv`, `scipy`, `numpy<2`, `opencv`(cv2), `PIL`.
없으면 같은 방법(`.venv/bin/python -m pip install ...`)으로 venv 에 설치합니다.

확인:
```bash
source ~/cobot2_ws/install/setup.bash
source ~/rokey-web-robot/.venv/bin/activate
python3 -c "import rclpy, fastapi, openai, scipy, uvicorn, qrcode; print('OK')"
```

### 1-3. git 에 없는 파일
| 파일 | 내용 | 만드는 법 |
|---|---|---|
| `pickplace_LLM/LLM_sam2/.env` | `OPENAI_API_KEY=...` (LLM 담는 순서) | 직접 복사 (키는 커밋 금지) |
| `pickplace_LLM/pickplace_sam2/positions.json` | 봉투 바닥 중심 · 내려놓는 곳 (로봇마다 다름) | 아래 2-1 |

---

## 2. 처음 한 번: 위치 맞추기

좌표는 모두 **로봇 base 기준 mm**, 자세는 두산 `[x, y, z, A, B, C]` (ZYZ). 펜던트의 **TCP 가 RG2 손가락 끝**으로 설정돼 있어야 합니다
(`teach.py` 와 robot_server 모두 컨트롤러의 현재 TCP 기준 — 코드에서 TCP 를 따로 바꾸지 않음).

### 2-1. 봉투 위치 (`positions.json`)
`--fixed-shelf` 에 필요한 건 **봉투 바닥 중심**(`basket_center`) · **내려놓는 곳**(`return_spot`, 음성 "빼줘" 전용) 두 개뿐입니다.

**방법 A: teach.py** (bringup 이 떠 있는 상태에서. 팔은 직접교시로 옮기고 Enter 때의 좌표만 읽음)
```bash
cd ~/rokey-web-robot/pickplace_LLM/pickplace_sam2
python3 teach.py 봉투바닥 내려놓는곳     # ⚠️ 이름 없이 실행하면 촬영 자세(upper)부터 물어봄 — 잘못 찍었으면 Ctrl+C (q 는 저장됨)
```
- 봉투바닥: 빈 그리퍼, 손가락 닫고, 아래로 향하게 → 손가락 끝을 봉투 바닥 **가운데**에 살짝 대고 Enter
- 내려놓는곳: 같은 자세로 탁자 위 빈자리에 대고 Enter

**방법 B: 직접 쓰기** (펜던트에서 읽은 값)
```json
{
  "view_poses": {},
  "basket_view": null,
  "basket_center": [660.0, 0.0, 0.0, 0.0, 180.0, -90.0]
}
```
- B(두 번째 각도) `180` = 그리퍼가 아래. `-180` 도 같은 자세, **`0` 은 그리퍼가 위를 봄 (안 됨)**
- z 는 손가락 끝이 바닥에 **닿을락 말락** 한 높이 (실제보다 낮으면 놓을 때 바닥을 누름)
- `return_spot` 이 없으면 robot_server 를 `--yes` 로 실행 (웹 주문에는 안 쓰임)

### 2-2. 매대 상품 위치 (`pickplace_sam2/data/fixed_shelf.json`)
파일에 있는 상품만 매대에 있다고 봅니다. 지금은 **모형 파인애플 1개**:
```json
{
  "products": {
    "pineapple": {"shelf": "upper", "z": 228.0, "grasp_z": 273.89, "approach": [0, -1], "open_width": 110,
                  "slots": [[97.35, -800.0]]}
  }
}
```
| 키 | 뜻 |
|---|---|
| `slots` | 상품 가운데 `[x, y]` (여러 개면 집는 순서대로). 자리마다 높이가 다르면 `[x, y, z]` |
| `z` | 상품 **바닥이 닿는 선반 면** 높이 (상품 윗면 · 잡는 점이 아님) |
| `shelf` | `upper` / `lower` |
| `approach` | (정면 집기 상품) 그리퍼가 다가가는 수평 방향. 없으면 `[1, 0]` (로봇 앞 +x 매대). 놓을 때도 이 방향을 먼저 씀 |
| `grasp_z` | (정면 집기 상품) 쥐는 높이 z. 없으면 상품 높이 가운데 |
| `open_width` | 다가갈 때 벌리는 폭 mm (RG2 최대 110). 없으면 상품 폭 + 양쪽 8mm |

파인애플 값 잰 방법: 펜던트로 파인애플 아래 원통을 옆에서 쥘 수 있는 자세 `[97.35, -800, 273.89, 90, -90, -90]` 을 잡고
→ x, y, z 를 `slots` · `grasp_z` 에, 다가가는 방향(그리퍼가 향한 방향, 여기선 -y)을 `approach` 에, 선반 면 z 를 `z` 에.

새 상품을 넣으려면 웹 · 로봇 상품 목록(`pickup_web/data/products.json`, `pickplace_sam2/data/products.json`)에 있어야 하고,
크기 · 무게는 `config.py` 의 `PRODUCT_SPECS`, 정면(수평)으로 집는 상품은 `FRONT_GRASP` 에 넣습니다.

### 2-3. `config.py` 에서 실제 세팅에 맞춘 값
| 설정 | 값 | 이유 |
|---|---|---|
| `BASKET_SIZE` | `(200, 200)` | 실제 봉투 입구 약 20×20cm |
| `BAG_WALL_HEIGHT` | `0.0` | 비닐 벽을 눌러 둠 → 수평 그리퍼가 입구에 안 들어가도 바닥 가까이(약 9mm)에서 놓음 |
| `GRIPPER_CLOSE_AXIS` | `"x"` | 파인애플 자세에서 손가락이 도구 x 로 닫힘을 확인 |
| `VELOCITY, ACC` | `30, 30` | 첫 실제 시험이라 절반 (movej °/s · movel mm/s 공통). 펜던트 속도 %도 곱해짐 |
| `JREADY` | `[0, 0, 90, 0, 90, 90]` | 대기 자세 |

`config.py` 는 시작할 때 한 번 읽으므로 **바꾸면 robot_server 를 다시 시작**해야 합니다.

### 2-4. (권장) 가상 팔로 미리 보기
좌표를 바꾸면 실제 팔 전에 가상 팔로 확인합니다. 실제 로봇과 섞이지 않게 **다른 ROS 도메인**에서:
```bash
export ROS_DOMAIN_ID=199
source ~/cobot2_ws/install/setup.bash && source ~/rokey-web-robot/.venv/bin/activate
cd ~/rokey-web-robot/pickplace_LLM/pickplace_sam2
python3 robot_server.py --sim --fixed-shelf
```

---

## 3. 실행 순서 (매번)

모든 터미널은 `~/.bashrc` 가 jazzy · `ROS_DOMAIN_ID=77` · cyclonedds 를 설정합니다 (**새 터미널**을 여세요).

### 터미널 1: 로봇 bringup
```bash
source ~/cobot2_ws/install/setup.bash
ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100
```
- `--fixed-shelf` 같은 robot_server 옵션을 여기에 붙이면 `unrecognized arguments` 오류
- 카메라를 쓸 때만 `camera:=true` (`--fixed-shelf` 는 카메라를 안 씀)

### 터미널 2: 로봇 서버 (bringup 이 다 뜬 뒤)
```bash
source ~/cobot2_ws/install/setup.bash
source ~/rokey-web-robot/.venv/bin/activate
cd ~/rokey-web-robot/pickplace_LLM/pickplace_sam2
python3 robot_server.py --gripper ros --fixed-shelf --yes
```
- ⚠️ 시작하자마자 **대기 자세로 움직입니다**. 주변을 비우고 비상정지에 손을 두세요.
- `--yes`: 내려놓는 곳(`return_spot`)을 티칭하지 않았을 때 (웹 주문에는 안 쓰임)
- `로봇 서버 준비 (robot-fixed, 담는 순서 llm) — 주문 대기` 가 나오면 준비 완료

### 터미널 3: 웹
```bash
source ~/cobot2_ws/install/setup.bash
source ~/rokey-web-robot/.venv/bin/activate
cd ~/rokey-web-robot/pickup_web
python3 web_server.py
```
- 출력되는 **손님 화면** 주소(같은 와이파이의 휴대폰 또는 이 PC 브라우저)로 접속
- ROS2 가 있으면 로봇 모드로 시작합니다 (`데모 모드` 가 보이면 ROS source 를 확인)

### 주문하기
1. 봉투를 **비운 상태**로 놓습니다 (넣은 물건 기록으로 빈자리를 계산 — 시험 중 봉투에 손대지 않기)
2. 파인애플을 `fixed_shelf.json` 의 자리에 놓습니다
3. 펜던트 속도를 낮추고 비상정지 준비
4. 웹에서 **파인애플 1개만** 담고 주문하기 (`fixed_shelf.json` 에 없는 상품은 '매대에 없음' → 재고 부족 안내)

로봇이 하는 일 (터미널 2 로그):
```
📋 LLM 담는 순서 ...                                   ← gpt-4o 가 순서 결정 (.env 의 키)
[basket] 상품 자리: (600, -60) — 바닥 ...              ← 봉투 안 자리 (규칙 기반 logic/basket.py)
[arm] movej 대기 자세 [0, 0, 90, 0, 90, 90]
[arm] 집기 [97.3, -800.0, 273.9, -90.0, 90.0, 90.0]     ← y=-670 에서 수평으로 다가가 쥐고, 15mm 들고, 물러남
[gripper] 110mm 로 벌림 (ros) / grip → 너비 40mm (ros)
[arm] 봉투에 넣기 [600.0, -60.0, 55.0, -90.0, 90.0, 90.0]  ← 집은 방향 그대로 봉투 위 → 내려가서 놓음
[arm] movej 대기 자세 ...
```
웹 화면에 진행 상황과 완료가 표시됩니다.

### 끝내기
터미널 3(웹) → 2(로봇 서버) → 1(bringup) 순서로 `Ctrl+C`.

---

## 4. 문제 해결 (실제로 겪은 것)

| 증상 | 원인 · 해결 |
|---|---|
| `ros2: error: unrecognized arguments: --fixed-shelf` | robot_server 옵션을 `ros2 launch` 에 붙임 → 옵션 없이 bringup, `--fixed-shelf` 는 터미널 2 에 |
| `order 처리 중 오류: RuntimeError: Executor is already spinning` | (수정됨 `aa1cd7b`) 서버 노드의 `rclpy.spin()` 과 DSR_ROBOT2 의 `spin_until_future_complete` 가 같은 전역 executor 를 씀 → 서버 노드는 자체 executor 로 |
| 집은 뒤 선반 앞에서 놓아 버림, 팔이 봉투 쪽으로 안 감 / `놓기 동작 실패 — ... 도달하지 못함 (movejx, ... 오차 609.9mm)` | (수정됨) 봉투 위에서 그리퍼를 바깥쪽으로 향하게 하는 해가 J3 139~142° 라 컨트롤러가 움직이지 않음 → `approach` 를 준 상품은 집은 방향으로 놓음 (J3 57~60°) |
| 웹: `놓기 실패 — 로봇이 {상품}을(를) 쥐고 대기 자세에 있어요. 직원이 받아 주세요` | 봉투에 놓는 동작이 실패함 → 그리퍼는 **열지 않고** 위로 안전 높이까지 올린 뒤 대기 자세(JREADY)에서 쥔 채 멈춤. 그 상품은 봉투 기록에 안 들어가고 남은 상품은 담지 않음. ① 직원이 상품을 손으로 받친 채 그리퍼 열기 (아래 명령) ② robot_server 재시작 (Ctrl+C → 다시 실행 — 재시작 전까지 주문 · 봉투 명령을 거절함) |
| 웹: `... 쥐고 멈춰 있어요 (위로 올리지 못함)` | 놓기 실패 뒤 위로 올리기도 실패 → 그 자리에서 쥔 채 멈춤 (대기 자세로 안 감). 펜던트로 팔 상태 확인 · 복구 → 상품 받고 그리퍼 열기 → robot_server 재시작 |
| 웹: `로봇이 아직 {상품}을(를) 쥐고 있어요 — ...` | 위의 놓기 실패 뒤 robot_server 를 재시작하지 않음 → 그리퍼 연 뒤 재시작 |
| `아직 티칭하지 않은 위치: 봉투 바닥 중심, 내려놓는 곳` | `positions.json` 이 없거나 빠짐 → 2-1, 또는 `--yes` |
| 속도 · 대기 자세를 바꿨는데 그대로 | robot_server 재시작 |
| `/onrobot/sendCommand 서비스가 없습니다` | bringup 이 안 떠 있음 (터미널 1) |
| 웹에서 '로봇이 다른 주문을 처리 중' | 이전 주문 상태가 남음 → robot_server · 웹 재시작 |
| 가상 시험 중 실제 팔이 움직일 위험 | 웹 · 가상 서버가 도메인 77 이면 실제 robot_server 도 주문을 받음 → 실제 robot_server 를 끄거나 `ROS_DOMAIN_ID` 를 바꿈 |

그리퍼만 따로 열기 (bringup 이 떠 있을 때) — 놓기 실패로 쥐고 있을 때는 **직원이 상품을 손으로 받친 뒤** 실행 (열면 바로 떨어짐):
```bash
source ~/cobot2_ws/install/setup.bash
ros2 service call /onrobot/sendCommand onrobot_rg_msgs/srv/SetCommand "{command: 'o'}"      # 다 열기 ('1100' = 110mm)
```

---

## 알려진 문제
- **위에서 집는 상품의 손가락 방향**: `GRIPPER_CLOSE_AXIS="x"` 인데 위에서 집는 자세가 `[x, y, z, 0, 180, 0]` 고정이라
  손가락이 앞뒤(x)로 닫힘 → 긴 변을 x 로 놓은 상품의 **긴 변**을 쥠 (초콜릿 140mm 는 못 집음, 봉투 안 방향도 틀어짐).
  위에서 집는 상품을 실제 팔로 돌리기 전에 수정 필요 (닫는 축에 맞춰 마지막 각도 90°).
- `--sim --fixed-shelf` 의 RViz 마커에서 `'FixedShelf' object has no attribute 'cols'` 경고 (가상 표시만, 실제 팔과 무관).
- 장부 불일치 알림은 `--fixed-shelf` 에서 나오지 않음 (카메라가 없으니).
