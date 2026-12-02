# 자동 궤도 스캔

물체 둘레의 시점을 계획하고(plan), 그림으로 확인하고(preview), 로봇을 움직이며 촬영한다(run).
`run`은 `--execute`가 없으면 로봇에 연결하지 않는다. 뒤집기는 사람이 하고 두 번째 세션으로 다시 실행한다.

## 1. URDF 준비 (한 번)

```bash
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
xacro ~/cobot2_ws/src/m0609_rg2_bringup/urdf/m0609_with_rg2_camera.urdf.xacro -o config/robot.urdf
```

## 2. 계획 (로봇 불필요, 36곳에 약 13분)

```bash
.venv/bin/python -m product_scan.orbit_cli plan --urdf config/robot.urdf --output config/my_plan.json --diameter-mm 53 --height-mm 134
```

크기는 셋 중 하나로 준다. 계획기는 상품을 감싸는 세운 원통으로 충돌을 피한다.

| 옵션 | 원통 지름 |
|---|---|
| `--product pepero` | `config/products.toml`의 실측값: can 지름, cup 큰 쪽 지름, box·bag 가로·깊이의 대각선(bag은 slack만큼 큰 값). 높이도 카탈로그 값 |
| `--width-mm 88 --depth-mm 24 --height-mm 163` | 가로·깊이의 대각선 |
| `--diameter-mm 53 --height-mm 134` | 그대로 |

```bash
.venv/bin/python -m product_scan.orbit_cli plan --urdf config/robot.urdf --output config/pepero_plan.json --product pepero
```

계산된 지름은 시작할 때 출력된다. `--views`(고도마다 시점 수), `--elevations 60,50,40`, `--centre-mm 400,0`,
`--distances-mm`을 바꿀 수 있다. 만들지 못한 시점은 이유와 함께 표시된다.

손목은 뒤집지 않고(J5 부호 고정) J1 ±95도, J2 ±93도, J3 ±133도, J4 ±90도, J5 ±133도, J6 ±180도 안에서만 움직인다.
티치펜던트의 관절 범위(J1 ±360, J2 ±95, J3 ±135, J4 ±360, J5 ±135, J6 ±360도)보다 2도 이상 안쪽이다.
**컨트롤러의 관절 범위를 바꾸면 `orbit.py`의 값도 맞추고 계획을 다시 만든다.** 넘으면 그 자세에서 알람이 나며 로봇이 움직이지 않는다. 시점마다 여러 자세를 두고
전체 이동량이 작은 순서를 고르므로, 마지막 시점이 나온 뒤에도 몇 분 동안 출력이 없을 수 있다.

## 3. 미리보기

```bash
.venv/bin/python -m product_scan.orbit_cli preview --plan config/my_plan.json --urdf config/robot.urdf --output config/my_plan.png
```

## 4. 가상 컨트롤러

```bash
.venv/bin/python -m product_scan.orbit_cli run --plan config/my_plan.json --urdf config/robot.urdf --execute --no-step --velocity 30
```

## 5. 실물

처음에는 **물체 없이, 촬영 없이(`--session` 없이), 낮은 속도로** 실행한다.

```bash
.venv/bin/python -m product_scan.orbit_cli run --plan config/my_plan.json --urdf config/robot.urdf --execute --mode real --velocity 5 --acceleration 5
```

촬영까지 할 때는 `--config config/scan.toml --session data/새이름`을 추가한다. `--product ID`도 쓸 수 있다.

- 확인 문구를 입력해야 하고, 이동마다 Enter를 눌러야 한다. 속도·가속도 상한은 15이다.
- 컨트롤러가 실물·자동 모드·STANDBY가 아니거나 컨트롤러가 둘이면 거부한다.
- 현재 자세에서 홈까지의 경로도 검사하며, 막혀 있으면 티치펜던트로 홈 근처에 옮겨야 한다.
- 이상이 있거나 Ctrl+C를 누르면 정지 명령을 보내고 끝낸다. 재시도와 자동 홈 복귀는 하지 않는다.
  움직이지 않으면 컨트롤러의 새 알람을 오류와 함께 보여 준다(예: `JNT(5) POS LIMIT ERROR`).
- 계획의 홈은 (0, −20, 90, 0, 110, 0)도이다. (0, 0, 90, 0, 90, 0)은 그리퍼가 물체 바로 위라 여유 안쪽으로 판정된다.

## 검사하지 않는 것

케이블, 주변 설비, 사람, 테이블 밖의 물건, 실제 물체의 위치, 카메라 TF 오차.
정지 명령은 통신에 의존하므로 **비상정지 버튼을 대신하지 않는다.**
base와 link 1은 테이블과의 충돌을 검사하지 않는다. 손가락은 모든 벌림을 감싼 형상으로 검사한다.
