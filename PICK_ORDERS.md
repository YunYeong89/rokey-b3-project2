# 웹 주문 집기 (`package` 브랜치)

`ros2 run vision_project pick`은 기본으로 `--normal`을 사용합니다. 시작 시 HOME_J → SCAN_J로 이동한 뒤,
**스캔/집기를 실행하지 않고** scan pose에서 `/pick_keywords_srv` 요청을 기다립니다.
서비스가 준비되기 전 요청은 실패로 응답하므로 `detect_obj/detections`의 `state: order_idle`을 확인합니다.

요청의 `keywords`를 원래 순서와 중복을 유지한 채 처리합니다.

```text
scan pose 대기
  → 요청 수신 (order_id, keywords)
  → 상품 1: 새 스캔 → 관측/집기 계획 → 집기/추출 → HOME_J → 그리퍼 열기
  → SCAN_J → 상품 2: 새 스캔 → ... → HOME_J → 그리퍼 열기
  → 마지막 상품까지 내려놓기 → SCAN_J 복귀/안정화 → success=True 응답
  → 다음 요청 대기
```

HOME_J는 `vision_project/robot.py`의 `[0, 0, 90, 0, 90, 90]`입니다. 이 구현은 그 자세에서
그리퍼를 완전히 열어 놓습니다. 내려가는 별도 place pose나 포장 위치 계획은 없습니다.
실제 설치에서 해당 위치에 수거함이 있고, 물체를 든 HOME_J 복귀 경로와 놓는 높이가 적절한지 확인해야 합니다.
기본 normal 방식은 기존 frontal heuristic이며 orbit/completion 및 grasp collision 검사를 생략합니다.
복귀 이동도 controller joint motion을 사용하며 별도의 운반물 충돌 경로 계획을 추가하지 않습니다.

## 빌드 및 실행

`ws_vision_pjt/rokey-b3-project2`의 웹을 사용합니다. 이 패키지 내부의 동명 복사본은 예전 버전입니다.
`rokey_interfaces`는 웹 저장소의 기존 인터페이스를 그대로 사용하며 이 패키지에 복제하지 않습니다.

인터페이스를 먼저 빌드합니다.

```bash
source /opt/ros/jazzy/setup.bash
cd <ws_vision_pjt>/rokey-b3-project2/ros_pkgs
colcon build --packages-select rokey_interfaces
source install/setup.bash

cd <ws_vision_pjt>/ros2_ws
colcon build --packages-select vision_project
source install/setup.bash
export ROS_DOMAIN_ID=70
ros2 run vision_project pick --headless
```

다른 터미널에서 웹을 실행합니다. `<ws_vision_pjt>`는 실제 절대 경로로 바꿉니다.

```bash
source /opt/ros/jazzy/setup.bash
source <ws_vision_pjt>/rokey-b3-project2/ros_pkgs/install/setup.bash
export ROS_DOMAIN_ID=70
export PICKUP_COMPLETE_BY_SERVICE=1
export PICKUP_KEYWORDS_TIMEOUT=660
cd <ws_vision_pjt>/rokey-b3-project2/pickup_web
python3 web_server.py
```

기존 `robot_server.py` 또는 `robot_order_node.py`는 함께 실행하지 않습니다.
서비스 완료 응답은 **모든 상품을 놓고 scan pose로 복귀한 뒤** 반환됩니다. 웹은 그때 수령 대기로 바뀝니다.
세부 진행은 `/detect_obj/detections`의 `state`, `order_id`, `done`, `total`, `current_keyword`로 확인합니다.
중간 `/order_status`는 발행하지 않으며 웹의 기존 서비스 완료 처리를 사용합니다.

웹 없이 요청하려면 인터페이스를 source한 터미널에서 다음을 실행합니다. 실제 로봇 동작을 요청하는 명령입니다.

```bash
ros2 service call /pick_keywords_srv rokey_interfaces/srv/PickKeywords \
  "{keywords: ['coke', 'coke', 'cupnoodle'], order_id: 7}"
```

`--no-normal`로 기존 grasp backend를 선택할 수 있습니다. `--pick-service`로 서비스 이름,
`--order-timeout`으로 전체 주문 제한 시간(기본 600초)을 지정합니다. 웹의 timeout은 전체 처리 시간보다 길게 설정합니다.
수동 단일 집기는 `ros2 run vision_project detection --pick --normal --instruction "coke" --headless`로 실행합니다.

## 요청과 실패 처리

- 동시에 실행하는 주문은 하나입니다. 실행 중 다른 요청은 즉시 실패로 응답하며 대기열에 넣지 않습니다.
- 완료한 최근 128개 order_id는 같은 키워드로 재요청해도 다시 집지 않고 기존 응답을 반환합니다.
  다른 키워드로 같은 ID를 사용하면 거절합니다. 이 기록은 프로세스 메모리에만 유지됩니다.
- 수동 instruction, `/scan_objects`, `/home_pose`, `/get_grasp_positions`로 주문을 변경할 수 없습니다.
- 집기/운반/내려놓기 실패 또는 주문 시간 초과 시 다음 상품을 실행하지 않습니다.
  성공적으로 내려놓은 수량은 서비스 응답의 `placed N/M`에 표시합니다.
- 실패 후에는 물체를 든 상태일 수 있으므로 자동 home 복귀나 그리퍼 열기를 수행하지 않고 요청을 잠급니다.
  현장 상태와 이미 놓은 상품을 확인한 뒤 노드를 재시작합니다.
- 웹의 응답 시간 초과는 로봇 취소 명령이 아닙니다. 서버는 실행 중 계속 새 주문을 거절합니다.
  서버 자체 제한 시간이 지나면 현재 controller 호출이 끝난 후 다음 상태 전이를 중단합니다.
  카메라 프레임이 없어도 서비스는 시간 초과로 응답하며, 로봇 잠금은 유지됩니다.
- 부분 실패 시 기존 웹은 서비스 실패만 기록하며 앞서 놓은 상품의 재고를 자동 정산하지 않습니다.
  응답 수량을 기준으로 직원 확인이 필요합니다.

## 오프라인 검증

ROS 및 프로젝트 의존성이 있는 환경에서 다음을 실행합니다. 로봇/카메라/Modbus는 가짜 객체를 사용합니다.

```bash
python3 Agent_util/validate_orders.py
python3 Agent_util/validate_ros.py
```

NumPy와 ROS만 있는 환경에서는 `python3 Agent_util/validate_orders.py --fake-perception`을 사용할 수 있습니다.
이 모드는 영상 처리·모델·IK 경계를 가짜로 교체하고 실제 주문/집기 상태 전이와 ROS 타입을 검증합니다.
`rokey_interfaces`를 빌드/source하면 실제 ROS 서비스 통신 검사도 실행하며, 없으면 그 검사만 건너뜁니다.
