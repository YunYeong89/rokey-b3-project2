# supervisor 연결: 상품 3D 스캔 액션

픽앤플레이스 `supervisor`(브랜치 `package`, `vision_project/supervisor.py`)가 스캔을 다른 작업처럼
보낼 수 있게 하는 액션 서버다. 스캔 쪽 코드는 이 폴더에 있고, supervisor·bridge·인터페이스 쪽은
**적용할 수정안만** 둔다. 다른 브랜치는 바꾸지 않았다.

```
웹 ─scan─▶ bridge ─┐
음성(voice_command)─┴─/supervisor/command─▶ supervisor ─product_scan 액션─▶ scan_node ─▶ 로봇
                                                         ◀── 결과(at_home 등) ──┘
                                      /robot_state (피드백·결과), /product_scan/status (처리 결과 JSON)
```

로봇을 움직이는 것은 supervisor가 보낸 `scan_node` 작업뿐이다. 음성 스캔([voice-scan.md](voice-scan.md))은
supervisor 명령만 보낸다. 작업은 세 가지이고 모두 HOME_J에서 시작해 HOME_J에서 끝난다.

| `side` | `observation` | 작업 |
|---|---|---|
| `observe` | – | 관찰 자세 → 스캔 영역을 한 장 → 물건 하나 찾기 → HOME_J. 결과: 관찰 id, 중심 X/Y, 높이, 바닥 크기, 모양 또는 영역 문제 |
| `up`/`down` | 관찰 id | 잰 물건 둘레로 궤도 계획(약 13분) → 촬영. `down`은 10 mm 안이면 `up` 계획을 다시 씀 |
| `up`/`down` | '' | 상품의 미리 만든·승인한 계획(상품은 고정 위치). 아래 1~3 |

## 동작

1. supervisor가 로봇을 HOME_J (0, 0, 90, 0, 90, 90)에 두고 `scan` 목표를 보낸다.
2. `scan_node`가 HOME_J인지 확인한다. 그다음 **충돌 검사를 한 길로** 계획의 홈 (0, −20, 90, 0, 110, 0)에
   간다(곧장 갈 수 없으면 HOME_J를 곧게 들어 올린 자세를 거친다, 아래 "HOME_J 들어 올리기"). 궤도를 돌며 시점마다
   촬영하고, 계획의 홈을 거쳐 **다시 검사한 길로** HOME_J에 돌아온다.
3. `down`(뒤집은 촬영)이 끝나면 로봇은 바로 쉬고, 같은 실행의 `up`과 함께 뒤에서 처리한다:
   시점 정합 보정 → 병합(캔·컵은 회전체, 상자·봉지는 카탈로그 모델) → 무게중심 → 그립 포인트(정면, 위).
   진행과 결과는 `/product_scan/status`와 `<output>/<상품>/run-<시각>/processed/summary.json`에 남는다.

상품은 계획이 가정한 자리(기본 BASE X 400, Y 0 mm)에 놓는다. 직원이 `up` → 상품 뒤집기 → `down` 순서로 보낸다.
`down`은 그 상품의 가장 최근 `up` 실행과 짝지어지고, `up` 없이 보내면 거절된다.

### HOME_J 들어 올리기

실제 URDF로 계산하면 supervisor의 HOME_J에서 RG2 손가락이 영역 중심 (430, 14) mm 위 약 17 cm에 있다.
그래서 HOME_J 자체가 그 아래 높은 물건의 충돌 여유(물건 30 mm + 공구 10 mm) 안에 들어가, 검사한 길이
**출발점(0%)에서 막힌다**. 고정 계획도 그렇다: 캔(134 mm)·빼빼로(163 mm) 계획은 HOME_J → 계획의 홈이 0%에서 막히고,
코카콜라 큰 캔(124 mm)·신라면 작은컵(110 mm)만 통과한다(이전 확인은 장난감 팔로만 해서 드러나지 않았다).

그래서 곧장 가는 길이 막히면 **HOME_J에서 카메라를 5 cm씩 15 cm 곧게 들어 올린 자세**(package의 `HOME_LIFT`도 150 mm)를 거친다.

- 들어 올리는 구간은 테이블(과 팔 자신)에 대해서만 검사하고, 곧은지(X, Y 5 mm 이내, 기울기 그대로)를 확인한다.
  **물건에 대해서는 검사하지 않는다.** 근거: 사람이 물건을 놓는 동안 팔은 HOME_J에 서 있었으므로, 닿지 않은 채 놓인
  물건을 곧게 위로 올라가는 공구가 칠 수는 없다(물건이 손가락 위로 튀어나와 있지 않다는 전제).
- 들어 올린 자세부터의 이동은 그대로 검사한다(관찰: 영역 원통, 계획: 계획의 원통). 돌아올 때도 들어 올린 자세까지는
  검사하고, 거기서 곧게 내려온다(내려오는 구간도 테이블에 대해 미리 검사). 막히면 움직이기 전에 멈춘다.
- 실제 URDF로: HOME_J → 들어 올린 자세 → 관찰 자세가 영역 원통(200 mm)에 대해 통과, 관찰 자세 → 들어 올린 자세가
  영역 중심의 134·163·200 mm 물건에 대해 통과, 캔·빼빼로 고정 계획도 통과.
- **실물에서 확인이 필요하다**: HOME_J 아래에 높은 물건이 있을 때 사람이 놓는 동안 손가락과 가깝다.

### 관찰과 잰 위치의 계획 (음성 스캔)

project2 `feature/voice-scan`의 `zone.py`, 관찰 자세, 충돌 원통, 계획 여유를 그대로 옮겼다(설정 `[observe]`).

- 관찰 자세 (−2.2, 7.8, 48.8, 0, 123.5, 87.8): 카메라가 영역 중심 (425, 0) 위 600 mm에서 영역 X 275~575,
  Y −225~225 mm 전체를 본다. 가는 길은 **영역 전체를 감싸는 원통**(지름 541 mm, 높이 `max_height_m` 200 mm)을,
  오는 길은 찾은 물건(지름 + 40 mm, 높이 + 15 mm)을, 못 찾았으면 다시 영역 원통을 장애물로 검사한다.
- 찾기: 테이블 제거 → 바닥 모양으로 묶어 물건이 정확히 하나. 없음·여러 개·가장자리·화면 밖·200 mm 초과·테이블 없음은
  `zone_problem`과 사람에게 말할 `speech`로 돌려주고, 로봇은 HOME_J로 돌아온다(`success` false, `at_home` true).
  카메라가 실패해도(`camera`) 돌아온다.
- 관찰은 `<output>/observations/<id>.json`에 남고, 15분(`max_age_s`)보다 오래되면 스캔을 거절한다.
- 계획: 잰 중심, 원통 지름 = 잰 지름 + 2 × (20 mm 추정 오차 + 10 mm 뒤집기 여유), 높이 = 잰 높이 + 15 mm, 보는 높이 = 잰 높이 / 2.
  다섯 곳보다 적게 닿으면 움직이지 않고 거절. 계획 중에는 취소할 수 없고(피드백 `planning`), 계획 뒤 HOME_J·컨트롤러를 다시 확인한다.
- 촬영 ROI는 찾은 물건 중심으로 옮긴 `scan_up.toml`/`scan_down.toml`(실행 폴더)을 쓰고, 처리도 그 설정으로 병합한다.
  실행 폴더에 `plan_up.json`(필요하면 `plan_down.json`), `measured_up.json`/`measured_down.json`(관찰, 계획 id, 재사용 여부)이 남는다.
- 사전에서 치수를 카메라로 추정한 상품(`estimated = true`)의 상자·봉지는 카탈로그 모델 대신 관측 표면(`surface`)으로 병합한다.
- `to_start` 피드백 뒤 `announce_s`(기본 3초) 기다렸다가 움직인다: 음성이 먼저 말할 시간.

### 실패했을 때

| 상황 | 로봇 | 결과 |
|---|---|---|
| 계획 없음, HOME_J 아님, 컨트롤러 상태 이상, 승인되지 않은 계획 | 움직이지 않음 | `at_home` true, 거절 |
| 촬영 실패(일부 시점) | 끝까지 돌고 HOME_J로 | `success` false, `missed`에 시점 |
| 취소 | 계획의 홈을 거쳐 HOME_J로 (길이 막혀 있으면 멈춤) | `success` false |
| 이동 중 이상(상태 변화, 경로 이탈, 알람 등) | **그 자리에 정지**, 다시 움직이지 않음 | `at_home` **false** |

`at_home`이 false이면 수정한 supervisor는 로봇을 움직이지 않고 `error`가 된다. 원래 supervisor는 작업이
끝나면 충돌 검사 없이 HOME_J로 보내는데, 상품 가까이에서 멈춘 경우 부딪힐 수 있기 때문이다.
사람이 로봇을 보고 티치펜던트로 HOME_J에 옮긴 뒤 `reset`한다(reset은 그리퍼를 연 다음 HOME_J로 움직인다).

### 실물 모드

> **잰 위치의 계획은 실물 모드에서 음성 승인 뒤에만 움직인다**(아래 "실물 승인: 방안 A"). 관찰(`observe`)은 설정 파일에 있는
> 고정 자세로의 검사한 이동이라 승인 없이 된다.

`mode = "real"`이면 설정 파일의 모든 상품에 `approved_id`(계획 id)가 있어야 노드가 시작한다.
목표마다 계획 파일의 id를 다시 계산해 다르면 거절한다. 터미널에서 이동마다 Enter를 누르는 `orbit_cli run`과 달리
**사람의 확인은 이 설정 파일과 supervisor 명령뿐이다.** 그 밖의 검사는 같다: 실물 속도 15°/s 이하, 계획 전체
재검사(URDF 일치, 관절 한계, 손목, 모든 경로), 출발·도착 경로 검사, 이동 중 경로 이탈 감시, 이상 시 즉시 정지,
컨트롤러 알람 표시, 실물 모드에서 가상 컨트롤러 거부.

가상 모드는 움직이기만 하고 촬영하지 않는다(가상 로봇은 카메라를 움직이지 않는다).

### 실물 승인: 방안 A (말로 한 확인, 구현함)

실물 모드에서 관찰 id가 있는 `up`/`down` 목표는 두 번 보낸다.

1. `approved_plan` 없이: 계획만 하고(피드백 `planning`) **움직이지 않는다**. 결과 `needs_approval` true, `plan_id`, `planned`.
   계획은 실행 폴더의 `pending_<side>.json`(관찰 id, 계획 파일, 계획 id, 계획한 시각)으로 남는다.
2. 음성 쪽이 "경로 계산이 끝났습니다. 스캔을 시작할까요?"를 묻고 **"네"**면 같은 목표에 `approved_plan` = 그 `plan_id`를 넣어
   다시 보낸다. 노드는 같은 상품·방향·관찰의 대기 중인 계획이고 id가 같으며 계획한 지 **5분 이내**(`APPROVE_WITHIN_S`)일 때만,
   계획 파일을 다시 검사(`orbit.verify`, HOME_J·컨트롤러)하고 그 계획 그대로 움직인다. 한 번 쓰면 `measured_<side>.json`이 되어
   다시 승인할 수 없다. "아니요"·답 없음이면 아무것도 움직이지 않고 대화가 끝난다.

- 뒤집은 물건이 10 mm 안이라 정자세 계획을 다시 쓰면(이미 승인해서 돈 계획) 다시 묻지 않는다. 더 움직였으면 새 계획이라 다시 묻는다.
- 상품명 확인("○○, 맞나요?"→"네")과 "물건 올렸어"는 무엇을 스캔할지의 확인이고, 움직임 승인은 위 질문이다.
- **사람은 경로를 보지 않는다.** 계획 검사(URDF 일치, 관절 한계, 손목, 모든 경로의 원통·테이블 여유)와 이동 중 감시만 믿는다.
  실물 속도 15°/s 이하, 비상정지 옆에 사람이 있어야 한다.
- 실물 모드에서는 상품이 사전(`catalog`)에 있어야 계획을 시작한다(새 상품은 음성 쪽이 추정 치수로 먼저 등록).

### 검토했던 다른 승인 방안

| 방안 | 내용 | 장점 | 단점 |
|---|---|---|---|
| A. 말로 한 확인을 승인으로 | "○○, 맞나요?"→"네"를 시작 확인으로 보고, 계획 뒤 voice가 "경로를 확인했어요. 시작할까요?"를 물어 "네"면 목표에 `approve`(계획 id) | 독립 음성 스캔과 같은 운영(그때도 이 말이 `REAL` 입력을 대신함). 영역 어디든 됨 | 사람은 경로를 보지 않는다. 계획 검사(URDF·관절 한계·모든 경로·원통 여유)만 믿는다. 목표에 필드 추가 |
| B. 영역 격자 계획을 미리 승인 | 영역을 예: 50 mm 간격 격자로 나눠 칸마다 상품 크기 등급(작음/중간/큼)의 계획을 미리 만들고 `orbit_preview`로 본 뒤 id를 설정에 승인. 잰 위치·크기에 가장 가까운 칸의 승인 계획을 고른다(물건이 그 원통 안에 들어갈 때만) | 지금 규칙(승인한 계획만) 그대로. 실행 때 13분 계획이 없다 | 미리 만들 계획이 많다(7 × 10칸 × 3등급 ≈ 210개, 각 13분 → 병렬로 몇 시간). 칸 사이 위치는 원통 여유가 그만큼 커야 함 |
| C. 물건을 정해진 자리에 다시 놓게 함 | 관찰은 위치 확인에만 쓰고, 승인된 고정 계획 자리(X 400 Y 0)에서 벗어났으면 "가운데로 옮겨 주세요" | 구현이 가장 작다 | 음성 스캔의 "아무 데나 놓기"가 아님. 상품마다 고정 계획이 있어야 함 |
| D. 계획마다 화면 승인 | 계획 뒤 웹/터미널에 미리보기를 띄우고 사람이 누른다 | 사람이 경로를 본다 | 말로만 하는 흐름이 끊긴다 |

A를 골랐다(2026-12-04). 자주 쓰게 되면 B를 더할 수 있다.

## 설치

### 1. 인터페이스 (`rokey_interfaces`)

[`interfaces/ProductScan.action`](../interfaces/ProductScan.action)을 `rokey_interfaces/action/`에 복사하고
`CMakeLists.txt`의 `rosidl_generate_interfaces`에 `"action/ProductScan.action"`을 추가한 뒤 다시 빌드한다.

| 필드 | 뜻 |
|---|---|
| 목표 `product_id`, `side`, `observation` | 상품, `observe`/`up`/`down`, 관찰 id(''면 고정 계획) |
| 목표 `approved_plan` | 실물 모드: 사람이 승인한 계획 id (첫 결과의 `plan_id`) |
| 결과 `needs_approval` | 실물 모드: 계획만 했고 움직이지 않음 |
| 결과 `success`, `at_home` | 모든 시점 촬영, HOME_J에서 끝남 |
| 결과 `session`, `captured`, `planned`, `missed` | 세션 폴더, 찍은 수, 계획한 수, 못 찍은 시점 "고도/방위" |
| 결과 `processing`, `message` | 뒤에서 처리 시작 여부, 설명 |
| 결과 `plan_id`, `plan_reused` | 쓴 계획 id, `down`이 `up` 계획을 다시 씀 |
| 결과 `observation`, `zone_problem`, `speech` | observe: 찾은 물건 id, 문제 코드(`empty`/`several`/`edge`/`cut`/`too_tall`/`no_table`/`camera`), 말할 문장 |
| 결과 `centre_x_m`, `centre_y_m`, `height_m`, `diameter_m`, `width_m`, `depth_m`, `yaw_deg`, `shape` | observe: 잰 값(BASE, m) |
| 피드백 `state`, `done`, `total` | `to_observe` / `observing` / `planning` / `to_start` / `scanning` / `to_home`, 찍은 시점 수 |

### 2. supervisor·bridge 수정안

[`interfaces/supervisor_bridge.patch`](../interfaces/supervisor_bridge.patch) (supervisor 약 45줄, bridge 6줄).
`package` 브랜치(d8baeaa에서 만들고 2026-12-04의 868380f에도 그대로 적용됨)를 체크아웃한 저장소 루트에서:

```bash
git show origin/feature/product-scan-3d:product_scan_3d/interfaces/supervisor_bridge.patch | git apply
```

- supervisor: `scan {"product_id", "side", "observation"}` 명령. 스캔 노드나 `ProductScan` 인터페이스가 없어도
  supervisor는 그대로 시작하고, 그때 `scan`만 거절한다. `at_home` false면 움직이지 않고 `error`.
  `/robot_state`의 `job`에 `side`가 들어간다(음성 쪽이 작업을 구분).
- `approved_plan`도 목표에 넘긴다(실물 승인, 위 "방안 A").
- `cancel`: 진행 중인 **scan** 목표만 취소한다(스캔 노드가 HOME_J로 돌아옴). 주문 작업은 상품을 쥔 채일 수 있어 그대로 둔다.
- 스캔 잠금 `scan_hold`: `observe`가 물건을 찾으면 켜진다. 켜져 있는 동안 `scan` 말고 다른 작업(order, inventory)은
  `scan in progress`로 거절한다(영역에 놓인 물건을 모르는 픽앤플레이스가 움직이지 않게). `scan_end`로 끈다(음성 쪽은
  대화가 끝나면 항상 보낸다). 음성 프로그램이 죽으면 남으므로 `status`·`/robot_state`에 보이고, 손으로
  `ros2 service call /supervisor/command rokey_interfaces/srv/RobotCommand "{command: scan_end}"`로 끈다.
- bridge: 웹의 `scan` 명령을 다른 작업처럼 버퍼에 넣어 supervisor가 쉴 때 넘긴다.
  스캔 결과를 웹으로 보내는 토픽은 아직 없다. 웹은 `/robot_state`의 `result`나 `/product_scan/status`를 읽는다.

### 3. 스캔 노드

```bash
cp config/scan_node.example.toml config/scan_node.toml   # 계획·URDF 경로, mode, approved_id 수정
python -m product_scan.scan_node --config config/scan_node.toml
```

ROS 2와 `dsr_msgs2`, `rokey_interfaces`를 source한 터미널에서 실행한다. 스캔 노드가 supervisor보다 늦게 떠도 된다.

명령 예 (bridge 없이 바로):

```bash
ros2 service call /supervisor/command rokey_interfaces/srv/RobotCommand \
  "{command: scan, order_id: 0, payload: '{\"product_id\": \"pepero\", \"side\": \"up\"}'}"
```

## 함께 맞춰야 할 것

- **카메라 토픽**: `package`는 `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`를 쓰고,
  스캔은 `scan.toml`의 `topic`(기본 `/camera/camera/depth/color/points`)의 PointCloud2를 쓴다.
  RealSense 드라이버 하나로 둘 다 내보내려면 점군을 켜고(`pointcloud.enable:=true`) 네임스페이스를 맞춘 뒤
  `scan.toml`의 `topic`을 실제 이름으로 바꾼다.
- **카메라 TF**: 스캔은 TF 트리의 `base_link` → 카메라 광학 프레임을 쓴다. `package`의 hand-eye 결과
  (`T_gripper2camera.npy`)와 같은 장착을 쓰려면 [hand-eye](hand-eye.md)를 참고한다. 그대로는 실행마다 시점 정합
  보정이 오차를 줄인다.
- **HOME_J**: 설정의 `home_deg`가 supervisor의 HOME_J와 같아야 한다.

## 확인한 것

- 단위 테스트 `tests/test_scan_job.py` 18개: 순서(HOME_J → 계획 → HOME_J), 출발 위치·상품·방향·승인 거절,
  가상 컨트롤러 거부, 못 찍은 시점, 취소 후 복귀, 이동 중 이상 시 정지, 복귀 길이 막힌 경우, up/down 짝짓기,
  설정 파일, 처리 단계의 명령과 상태.
- ROS 2 Jazzy에서 가짜 두산 컨트롤러(서비스만 흉내)와 실행: 정상 스캔, 계획 없는 상품 거절, 1.5초 뒤 취소하면
  HOME_J 복귀, 동시에 보낸 두 번째 목표 거절.
- 수정한 supervisor·bridge를 가짜 객체로 실행: `scan` 목표 생성, 작업 중 거절, `at_home` false면 `error`이고
  움직이지 않음, 스캔 노드가 없으면 `scan`만 거절, `order`는 그대로.
- 처리 단계를 실제 촬영으로 실행: 빼빼로(상자) 119초 `ok`, 나랑드 캔 130초 `review`(두 스캔 높이 차이 4.1 mm).
  그립 포인트는 기록된 결과와 같다(빼빼로 동일, 캔은 잡는 폭 55.0 → 55.9 mm).

**확인하지 않은 것**(위 항목까지): 실제 supervisor·worker와 함께 띄우기, 두산 에뮬레이터, 실물 로봇, 실제 카메라로 촬영.

### 음성 스캔·관찰 작업 (2026-12-04)

- 단위 테스트: `tests/test_scan_observe.py` 29개(관찰 왕복·영역 문제 4종·카메라 실패·가는 길 장애물·막힌 길·거절,
  HOME_J 들어 올리기, 잰 위치 계획·ROI 옮기기·down 재사용/재계획·짝짓기·실물 거절·오래된/모르는 관찰·5곳 미만,
  설정 파일, 측정 실행의 병합 설정, 실물 음성 승인: 계획만→승인한 id만 이동·틀린 id·5분 초과·재사용 down·사전에 없는 상품), `tests/test_voice_command.py` 35개(여섯 단계의 말과 명령 순서, 기존 상품 별칭,
  다시 올려 달라기, 호출어, virtual, 병합 실패, 바쁨, 거절, "멈춰"→cancel, HOME_J 밖 정지, 시간 초과, supervisor 연결 해석,
  사전·이름 해석, 계획 승인 질문과 "아니요"), `tests/test_zone.py` 8개. 기존 `test_scan_job.py` 18개는 바꾸지 않고 통과.
- 실제 URDF로 경로 계산(위 "HOME_J 들어 올리기").
- 두산 에뮬레이터(DRCF 3.0.1 도커, 따로 띄운 ROS 도메인)에서 수정한 supervisor(+ 빈 worker, 공구/TCP 선택만 건너뜀) →
  `scan_node`(virtual, 저장한 캔 시점을 카메라 대신) ← `voice_command --text`:
  "자비스, 물건 스캔해줘" → "물품을 정자세로 놓아주세요." → "자비스, 물건 올렸어" → `scan observe`가 HOME_J를 곧게 들어 올려
  관찰 자세로 가서 캔(X 379, Y −15, 높이 132 mm, round)을 찾고 들어 올린 자세를 거쳐 HOME_J로 돌아옴 →
  "제품 명칭이 뭔가요?" → "나랑드 사이다, 맞나요?" → "네" → `scan up`(관찰 id) → "경로 계산 중입니다." 및 계획 시작까지 확인.
  **계획(약 13분)과 궤도 이동, down, 병합 단계는 에뮬레이터에서 끝까지 돌리지 않았다**(시간 때문에 중단).
  이 실행에서 고친 것: `at_home`이 numpy bool이라 ROS 결과 변환에서 스캔 노드가 죽던 것, 관찰 결과 직후 supervisor가
  아직 busy라 다음 명령이 거절되던 것(음성 쪽이 idle을 기다림), HOME_J 들어 올리기.

**확인하지 않은 것**: 실물 로봇·카메라·마이크·스피커, OpenAI 음성(Whisper/TTS)과 LLM 이름 판단(규칙 경로만),
실물 촬영으로 측정 실행의 병합, 실물 모드의 음성 승인 흐름(단위 테스트만), LLM_sam2와 마이크 나눠 쓰기.

