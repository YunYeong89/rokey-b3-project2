# 웹 주문 → 담는 순서(LLM) → 잡기 키워드 (ROS2 서비스)

웹에서 **주문하기**를 누르면 웹이 담는 순서를 정하고(LLM, 안 되면 무게 순서),
잡기 키워드 리스트를 ROS2 서비스 `/pick_keywords_srv` 로 팀원 잡기 코드에 보냅니다.
**완료 모드**에서는 잡기 코드의 응답으로 웹이 주문을 끝냅니다 (로봇 서버 없이).

```
웹 주문하기 → "재고 확인 중" → 담는 순서 (LLM / 무게 순서) → "잡는 중"
   └─▶ 서비스 /pick_keywords_srv  {keywords: ['coke','coke','cupnoodle'], order_id}  → 팀원 잡기 코드
         응답 success=True  → 웹: 완료 → 수령 대기
         실패 · 연결 안 됨 · 응답 없음 → 웹: 주문 오류 (다음 주문은 받음)
```

## 1. 처음 한 번 — 서비스 인터페이스 빌드
```bash
cd ~/Desktop/cobot2/rokey-b3-project2
git fetch origin && git checkout -b feature/web-pick-keywords origin/feature/web-pick-keywords
(cd ros_pkgs && source /opt/ros/jazzy/setup.bash && colcon build --packages-select rokey_interfaces)
```

## 2. 실행 (터미널 2개)
터미널마다 먼저:
```bash
cd ~/Desktop/cobot2/rokey-b3-project2
source /opt/ros/jazzy/setup.bash && source ros_pkgs/install/setup.bash
export ROS_DOMAIN_ID=70          # 두 터미널 같은 번호
```

| 터미널 | 명령 |
|---|---|
| 1 잡기 코드 (지금은 가짜 서버) | `python3 pickplace_LLM/pickplace_sam2/tools/keywords_service_dummy.py` |
| 2 웹 (가상환경이면 위 source 뒤에 `source <venv>/bin/activate`) | `export PICKUP_COMPLETE_BY_SERVICE=1 && cd pickup_web && python3 web_server.py --https` |

웹에서 콜라 2 · 컵라면 1 주문 → 터미널 1 에 `[dummy] 주문 N: ['coke', 'coke', 'cupnoodle']` → 웹 화면 "수령 대기"

- 웹 시작 로그에 `[web] 잡기 키워드 서비스: /pick_keywords_srv ... (응답 180초까지)` 와 `[web] ROS2 로봇 모드` 가 나와야 합니다.
- `PICKUP_COMPLETE_BY_SERVICE=1` 이 없으면 웹은 예전처럼 로봇 서버(`robot_server.py`)의 진행 상태를 기다립니다 → 로봇 서버가 없으면 "재고 확인 중"에서 멈춤.
- ⚠️ 이 모드에서는 `robot_server.py` 를 켜지 마세요 (같은 주문을 우리 집기 코드도 받아 팔이 움직이고, 진행 상태가 둘이 됨).

## 3. 잡기 서비스 받기 (팀원 코드)
- 이름 `/pick_keywords_srv`, 타입 `rokey_interfaces/srv/PickKeywords` (`ros_pkgs/rokey_interfaces/srv/PickKeywords.srv`)
```
string[] keywords     # 집을 순서대로, 같은 상품은 개수만큼
int32 order_id
---
bool success          # True → 웹 주문 완료, False → 주문 오류 (message 가 직원 화면에)
string message
```
```python
import rclpy
from rokey_interfaces.srv import PickKeywords

def handle(req, res):
    for kw in req.keywords:          # 여기서 잡기 (예: pick(kw)) — 다 잡은 뒤 응답
        print(req.order_id, kw)
    res.success, res.message = True, f"{len(req.keywords)}개 잡음"
    return res

rclpy.init()
node = rclpy.create_node("pick_keywords_server")
node.create_service(PickKeywords, "/pick_keywords_srv", handle)
rclpy.spin(node)
```
- 웹은 응답을 **180초** 기다립니다 (완료 모드 기본). 더 걸리면 웹을 켜기 전에 `export PICKUP_KEYWORDS_TIMEOUT=300`
- 서비스가 안 켜져 있으면 1초 뒤 한 번 더 보고, 그래도 없으면 주문 오류 + 직원 화면 알림 "잡기 서비스 연결 안 됨"
- 명령줄로 시험: `ros2 service call /pick_keywords_srv rokey_interfaces/srv/PickKeywords "{keywords: ['coke','coke'], order_id: 1}"`
- 이름 · 타입 · 필드가 다르면 웹 환경 변수로: `PICKUP_KEYWORDS_SERVICE` · `PICKUP_KEYWORDS_SRV_TYPE` · `PICKUP_KEYWORDS_FIELD` · `PICKUP_KEYWORDS_ID_FIELD`

키워드 표 (`pickplace_LLM/pickplace_sam2/data/vision_labels.json` — 웹이 읽음)

| 상품 | 콜라 | 사이다 | 펩시 | 컵라면 | 빼빼로 | 과자(쫄병) |
|---|---|---|---|---|---|---|
| 키워드 | coke | sprite | pepsi | cupnoodle | pepero | bag_snack |

표에 없는 상품(스팸 · 파인애플 등)은 키워드에서 빠지고 **직원 준비 상품**으로 넘어갑니다. 넣으려면 이 파일에 한 줄 추가 (예: `"spam_can": "spam"`) 후 웹 다시 켜기.

## 4. LLM
- 키: `pickplace_LLM/LLM_sam2/.env` 에 `OPENAI_API_KEY=...` (git 에 올리지 않기). 없으면 무게 순서
- 무게 순서로 바뀌는 경우: 키 없음 · 10초 넘음 · API 오류 · LLM 답이 개수 · 맨 위 전용(컵라면 · 과자 · 계란) 규칙에 어긋남
- 확인: 웹 로그 `[llm, 웹 계획] (6.5s)` / `[weight, 웹 계획] (0.0s)`, 직원 화면 픽업 표의 "담는 순서" (이유 · 잡기 서비스 결과)
- 지시문: `pickplace_LLM/packing_planner/prompts/system_ko.txt` (이전 규칙 8개 버전: `system_ko_rules8.txt`)
- LLM 끄기: 웹을 켜기 전에 `export PICKUP_PLAN_PRIORITY=weight`

## 5. 막힐 때
| 증상 | 해결 |
|---|---|
| 웹 주문이 "재고 확인 중"에서 멈춤 | 웹을 `PICKUP_COMPLETE_BY_SERVICE=1` 로 켰는지. 이미 멈춘 주문은 웹 재시작 |
| `No module named 'rokey_interfaces'` / 웹 로그 "불러오지 못해 서비스 호출을 끕니다" | 그 터미널에서 `source ros_pkgs/install/setup.bash` (가상환경은 `--system-site-packages` 로 만든 것) |
| 주문 오류 "잡기 서비스 연결 안 됨" | 잡기 서버가 안 켜졌거나 `ROS_DOMAIN_ID` 가 다름 |
| 주문 오류 "잡기 코드 응답 없음" | 잡는 데 180초보다 오래 걸림 → `PICKUP_KEYWORDS_TIMEOUT` 늘리기 |
| 가짜 서버가 "기다리는 중"에서 그대로 | 정상 — 웹에서 주문하면 한 줄 나옴 |
| 웹 로그 "데모 모드" | 웹 터미널에서 ROS source 안 함 (데모 모드는 서비스를 안 부름) |

웹 없이 `/order` 토픽 시험: `pickplace_LLM/pickplace_sam2/tools/send_order.py` · `tools/order_listener.py`
