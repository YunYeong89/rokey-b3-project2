# Hand-eye 캘리브레이션 결과를 스캔에 쓰기

`pickplace_LLM`과 같은 hand-eye 결과(`T_gripper2camera.npy`)로 촬영한 점군의 카메라 자세를 바로잡는다.
촬영 파일은 바꾸지 않고, `preview`·`merge`가 이미 받는 `--camera-correction…` 파일을 만든다.
로봇을 움직이지 않는다. hand-eye 값을 **새로 계산하는 코드는 아니다**(값은 실습 도구로 이미 구한 것을 쓴다).

## 무엇을 바로잡나

촬영은 ROS TF로 카메라 자세를 저장한다. 그 TF는 URDF에 적힌 카메라 브래킷 치수에서 나오며 실제 장착과
약 20 mm·1도 다르다. 그래서 지금까지는 촬영마다 테이블·표면으로 임시 보정을 추정했다.
hand-eye 결과가 있으면 같은 오차를 측정값으로 바로잡는다.

```
저장된 카메라 = base_from_link6 @ link6_from_depth(URDF)
hand-eye 카메라 = base_from_link6 @ link6_from_tcp @ tcp_from_color(T_gripper2camera) @ color_from_depth(URDF)
보정 행렬 = 둘의 차이 (모든 촬영에 같음)
```

## 필요한 값 (hand-eye를 한 컴퓨터에 있음)

| 값 | 설명 |
|---|---|
| `T_gripper2camera.npy` | 4×4, **mm**. 카메라 컬러 광학 좌표 → TCP 좌표. `base 점 = posx @ T @ 카메라 점` |
| TCP | hand-eye를 할 때 컨트롤러에 **활성화돼 있던** TCP `[x y z (mm) A B C (deg, ZYZ)]`. TCP 없이 했으면 `0 0 0 0 0 0` |
| URDF | 촬영할 때 bringup이 쓴 URDF(카메라 장착 포함). `xacro …urdf.xacro -o config/robot.urdf` |

플랜지는 URDF의 `link_6`으로 본다(TCP를 끈 posx와 같은 좌표). 처음 한 번 로봇 컴퓨터에서 확인한다.
TCP를 끄고 `ros2 run tf2_ros tf2_echo base_link link_6`의 위치(m)가 티치펜던트 posx(mm)와 같아야 한다.
다르면 `--flange-frame`으로 맞는 프레임을 준다.

## 사용법

`product_scan_3d` 폴더에서 실행한다.

```bash
.venv/bin/python -m product_scan.hand_eye make --matrix /경로/T_gripper2camera.npy \
  --tcp-mm-deg 0 0 255 0 0 0 --urdf config/robot.urdf --output config/hand_eye.json
```

출력: hand-eye 카메라와 URDF 카메라의 차이(mm, 도), 그리고 URDF 장착이 맞는다면 필요했을 TCP.
그 TCP가 입력한 값과 수 cm 이상 다르면 TCP·단위·프레임을 다시 확인한다.
차이가 50 mm 또는 5도를 넘으면 거부한다(`--max-shift-mm`, `--max-rotation-deg`로 바꿀 수 있다).

저장된 촬영으로 확인한다. 시점별 테이블 높이 범위와 시점 사이 표면 차이가 줄어야 한다.

```bash
.venv/bin/python -m product_scan.hand_eye check --correction config/hand_eye.json \
  --session results/can_20261202/raw/can_up --session results/pepero_20261202/raw/pepero_up
```

병합·미리보기에 쓴다. 임시 보정과 달리 **이 URDF로 찍은 모든 촬영**에 적용된다.

```bash
.venv/bin/product-scan merge --method round --config config/scan.toml \
  --up results/can_20261202/raw/can_up --down results/can_20261202/raw/can_down --output data/can_hand_eye \
  --camera-correction-up config/hand_eye.json --camera-correction-down config/hand_eye.json
```

옵션: `--unit m`(행렬이 m일 때. 단위가 의심되면 거부한다), `--flange-frame`(기본 `link_6`),
`--hand-eye-frame`(행렬의 카메라 프레임, 기본 `camera_color_optical_frame`),
`--capture-frame`(점군 프레임, 기본 `camera_depth_optical_frame`).

## 시험해 본 결과

저장소 `pickplace_LLM/pickplace_sam2/data/T_gripper2camera.npy`와 **추정한** TCP `0 0 255 0 0 0`으로 시험했다.
이 행렬이 지금 카메라 장착의 값인지, TCP가 맞는지는 확인하지 않았다.

| 세션 | 시점별 테이블 높이 범위 | 시점 사이 표면 차이 (중앙값 / 90%) |
|---|---|---|
| 캔 정방향 | 30.1 → 6.2 mm | 0.62 / 1.99 → 0.33 / 0.95 mm |
| 빼빼로 정방향 | 31.7 → 4.4 mm | 0.64 / 2.04 → 0.32 / 0.89 mm |
| 코카콜라 정방향 | 36.4 → 4.6 mm | 0.47 / 1.61 → 0.36 / 1.20 mm |

보정량은 (−10.6, −13.3, −2.1) mm, 1.3도로, 세션마다 테이블로 추정한 임시 보정(약 −12, −14.5, 0 mm, 0.9도)과 비슷하다.
URDF 장착이 맞는다면 필요했을 TCP는 (−10.3, −18.8, 255.3) mm였다. 좌표 규약(플랜지 `link_6`, ZYZ, 컬러 광학 프레임, mm)이
맞다는 근거로 본다.

다만 이 값으로 병합한 모양은 촬영마다 추정한 임시 보정보다 나빴다. 캔 회전체 병합 최대 지름 57.8 mm(임시 보정 55.6, 실측 53),
빼빼로 실측 모델과의 거리 90% 5.6 mm(임시 보정 4.5). 테이블 높이 범위도 임시 보정(2.7~2.9 mm)이 더 작다.
TCP를 추정했고 행렬이 지금 장착의 값인지 모르므로, **실제 값으로 다시 `check`와 병합을 해서 판단한다.**

## 주의

- hand-eye를 한 TCP와 같은 값을 넣는다. TCP 길이가 틀리면 카메라가 그만큼 앞뒤로 옮겨진다.
- 카메라 브래킷을 다시 달거나 URDF를 바꾸면 이 파일을 다시 만든다(파일에 URDF 해시가 남는다).
- 임시 보정 파일과 함께 쓰지 않는다. 둘 다 같은 오차를 고치므로 두 번 고치게 된다.
- 로봇 이동에 쓰지 않는다.
