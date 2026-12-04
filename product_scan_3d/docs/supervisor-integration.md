# supervisor 연결: 상품 3D 스캔 액션

픽앤플레이스 `supervisor`(브랜치 `package`, `vision_project/supervisor.py`)가 스캔을 다른 작업처럼
보낼 수 있게 하는 액션 서버다. 스캔 쪽 코드는 이 폴더에 있고, supervisor·bridge·인터페이스 쪽은
**적용할 수정안만** 둔다. 다른 브랜치는 바꾸지 않았다.

```
웹 ─scan─▶ bridge ─/supervisor/command─▶ supervisor ─product_scan 액션─▶ scan_node
                                                     ◀── 결과(at_home 등) ──┘
                                     /product_scan/status (진행·처리 결과 JSON)
```

## 동작

1. supervisor가 로봇을 HOME_J (0, 0, 90, 0, 90, 90)에 두고 `scan` 목표를 보낸다.
2. `scan_node`가 HOME_J인지 확인한다. 그다음 **충돌 검사를 한 길로** 계획의 홈 (0, −20, 90, 0, 110, 0)에
   간다. 궤도를 돌며 시점마다 촬영하고, 계획의 홈을 거쳐 **다시 검사한 길로** HOME_J에 돌아온다.
3. `down`(뒤집은 촬영)이 끝나면 로봇은 바로 쉬고, 같은 실행의 `up`과 함께 뒤에서 처리한다:
   시점 정합 보정 → 병합(캔·컵은 회전체, 상자·봉지는 카탈로그 모델) → 무게중심 → 그립 포인트(정면, 위).
   진행과 결과는 `/product_scan/status`와 `<output>/<상품>/run-<시각>/processed/summary.json`에 남는다.

상품은 계획이 가정한 자리(기본 BASE X 400, Y 0 mm)에 놓는다. 직원이 `up` → 상품 뒤집기 → `down` 순서로 보낸다.
`down`은 그 상품의 가장 최근 `up` 실행과 짝지어지고, `up` 없이 보내면 거절된다.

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

`mode = "real"`이면 설정 파일의 모든 상품에 `approved_id`(계획 id)가 있어야 노드가 시작한다.
목표마다 계획 파일의 id를 다시 계산해 다르면 거절한다. 터미널에서 이동마다 Enter를 누르는 `orbit_cli run`과 달리
**사람의 확인은 이 설정 파일과 supervisor 명령뿐이다.** 그 밖의 검사는 같다: 실물 속도 15°/s 이하, 계획 전체
재검사(URDF 일치, 관절 한계, 손목, 모든 경로), 출발·도착 경로 검사, 이동 중 경로 이탈 감시, 이상 시 즉시 정지,
컨트롤러 알람 표시, 실물 모드에서 가상 컨트롤러 거부.

가상 모드는 움직이기만 하고 촬영하지 않는다(가상 로봇은 카메라를 움직이지 않는다).

## 설치

### 1. 인터페이스 (`rokey_interfaces`)

[`interfaces/ProductScan.action`](../interfaces/ProductScan.action)을 `rokey_interfaces/action/`에 복사하고
`CMakeLists.txt`의 `rosidl_generate_interfaces`에 `"action/ProductScan.action"`을 추가한 뒤 다시 빌드한다.

| 필드 | 뜻 |
|---|---|
| 목표 `product_id`, `side` | 설정에 계획이 있는 상품, `up` 또는 `down` |
| 결과 `success`, `at_home` | 모든 시점 촬영, HOME_J에서 끝남 |
| 결과 `session`, `captured`, `planned`, `missed` | 세션 폴더, 찍은 수, 계획한 수, 못 찍은 시점 "고도/방위" |
| 결과 `processing`, `message` | 뒤에서 처리 시작 여부, 설명 |
| 피드백 `state`, `done`, `total` | `to_start` / `scanning` / `to_home`, 찍은 시점 수 |

### 2. supervisor·bridge 수정안

[`interfaces/supervisor_bridge.patch`](../interfaces/supervisor_bridge.patch) (supervisor 20줄, bridge 5줄).
`package` 브랜치(d8baeaa)를 체크아웃한 저장소 루트에서:

```bash
git show origin/feature/product-scan-3d:product_scan_3d/interfaces/supervisor_bridge.patch | git apply
```

- supervisor: `scan {"product_id", "side"}` 명령. 스캔 노드나 `ProductScan` 인터페이스가 없어도
  supervisor는 그대로 시작하고, 그때 `scan`만 거절한다. `at_home` false면 움직이지 않고 `error`.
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

**확인하지 않은 것**: 실제 supervisor·worker와 함께 띄우기, 두산 에뮬레이터, 실물 로봇, 실제 카메라로 촬영.
