# Project 2 — 상품 3D 스캔 및 파지 데이터 등록

M0609의 수동 교시와 RealSense를 이용해 상품을 여러 방향에서 촬영하고,
상품 좌표계의 Point Cloud, 3D 메시, 기하학적 부피 중심 및 파지 후보를 SQLite에 등록한다.
등록기는 ROS 2 점군과 TF를 읽으며, 로봇이나 그리퍼에 이동 명령을 전송하지 않는다.

## 지원 범위

- 물체 하나를 세워서 고정하고, 로봇에 장착된 카메라를 움직인다.
- 카메라 드라이버가 publish한 PointCloud2를 사용한다. 대상은 BASE 기준 3D ROI로 분리한다.
  테이블, 다른 물체, 로봇 링크가 ROI 안에 들어오지 않도록 한다.
- 상품 모드의 `preview`·`register`·`merge`는 아래의 실측 기준 모델을 사용한다.
  상품을 선택하지 않은 기존 `preview`와 `register`는 캔, 병 몸통, 상자 등 볼록한 외형을 대상으로 한다. 볼록 껍질(Convex Hull)과
  관측한 하단 모서리 및 알려진 평평한 지지면으로 닫힌 외형 메시를 만든다. 움푹 파인 물체,
  손잡이, 변형되는 봉투 등에는 부피 및 접촉점 오차가 생길 수 있다.
  상품 없는 `merge`의 기본 `surface` 방식은 별도로 두 세션의 관측 표면을 정합해 복원하며, 볼록성이나 회전 대칭을 가정하지 않는다.
- 중심은 외형 내부가 균일 밀도라고 가정한 부피 중심이다. 실제 내용물의 질량 분포는 별도 실측 대상이다.
- 기하학적 파지 후보는 등록 당시 그리퍼 치수에 따른 추정값이다. DB의 후보는 `validated=false`로
  기록된다. 실제 선반의 충돌, 로봇 도달 가능성 및 상품 이송 검증은 후속 실행 단계에서 검사한다.

## RGB-D 이미지 활용

`capture --rgbd-config config/rgbd.example.toml`로 RGB·native Depth·센서별 보정·TF를 함께 저장한다.
상품 모드의 `preview/merge/register --use-images`는 RGB 상품 분리, 이미지 윤곽과 Depth의 공동 모델 맞춤,
신뢰도가 있는 라벨 회전 정합을 추가한다. 색상 PLY와 사진 텍스처 OBJ/MTL을 내보내며,
관측되지 않은 면은 회색으로 남긴다. 기존 XYZ 촬영과 처리 방식도 계속 지원한다.

설치·촬영·병합 명령과 출력 설명은 [RGB-D 사용법](rgbd-scan.md)을 참조한다.
이전 XYZ 전용 촬영에 RGB를 소급해 추가하지 않으며, 자동 상품 분류나 미관측 세부 형상 생성을 수행하지 않는다.

## 상품 사전과 실측 기반 모델 — 새 권장 흐름

촬영 환경은 `config/scan.toml`, 상품별 실측값은 `config/products.toml`로 분리한다.
상품 ID를 선택하면 종류에 맞는 모델을 불러온다. 이미지나 점군으로 상품명을 자동 인식하는 기능은 아니다.
기존 명령에서 상품을 선택하지 않은 세션은 종전 동작을 유지한다.

| family | 모델 | `--dimensions-mm` 입력 순서 | 치수 정책 |
|---|---|---|---|
| `can` | 원통 | 지름 높이 | 실측값 고정 |
| `box` | 직육면체 | 가로 깊이 높이 | 실측값 고정 |
| `cup` | 원뿔대 | 윗지름 밑지름 높이 | 실측값 고정 |
| `bag` | 베개형 봉지(위아래 봉합) | 봉합선 폭 두께 높이 | `--slack-mm` 범위 안에서 추정 |

나랑드 사이다는 제공받은 지름 **53 mm**, 높이 **134 mm**로 등록돼 있다. 다른 실제 상품의 치수는
추측해서 넣지 않았다. 과자 봉지 모델은 변형 가능한 외형 근사이며 주름·접힘·재질을 복원하지 않는다.

봉지(`product_scan/pillow.py`)는 필름 관을 위아래에서 납작하게 봉합한 모양이다. 위아래 봉합 날개는 두께 2 mm,
폭은 입력한 가로(봉합선 폭)와 같다. 가운데는 입력한 두께까지 부풀고, 단면은 타원이다. 필름 둘레(가로 × 2)는
모든 높이에서 같다고 보므로 두껍게 부푼 가운데는 봉합선보다 좁아진다(예: 가로 120, 두께 50이면 가운데 폭 약 99 mm).
`--seal-mm`(기본 10 mm)은 위아래 봉합 날개의 길이다. 두께 + 변동 범위는 (가로 − 변동 범위) × 0.6 이하여야 한다
(둥근 관이 되는 한계가 0.64). 기울어진 봉지, 한쪽으로 쏠린 내용물, 주름은 표현하지 않는다.
캔의 오목함·따개, 컵라면 뚜껑 돌출 같은 세부 형상도 이 모드에서는 생략한다.

### 1. 설치·장비 기동

기존 venv/ROS 및 `sodreal`, `sodcam`, `sodhand` 기동 방법은 동일하다.
이미 Open3D를 설치했다면 추가 패키지가 필요 없다. 새 환경은 venv에서 다음을 실행한다.

```bash
python -m pip install -e ".[mesh]"
```

### 2. 상품 등록·조회 (입력은 mm)

```bash
product-scan products list
product-scan products show narangd_cider
```

다음 상자·컵·봉지 수치는 **명령 사용법을 위한 예시**다. 실제 등록 전에 실측값으로 바꾼다.

```bash
product-scan products add my_box --name "실측한 상자" --family box --dimensions-mm 80 55 120
product-scan products add my_cup --name "실측한 컵라면" --family cup --dimensions-mm 100 70 110
product-scan products add my_bag --name "실측한 과자 봉지" --family bag \
  --dimensions-mm 120 50 180 --slack-mm 15 10 20 --seal-mm 10
```

봉지 예시의 허용 범위는 가로 120±15, 두께 50±10, 높이 180±20 mm다. 봉지는 세 변동 범위를 모두 입력해야 한다.
봉지의 가로는 가장 넓은 봉합선 폭, 두께는 가운데 가장 부푼 곳, 높이는 봉합선 끝에서 끝까지를 잰다.
동일 ID의 중복 등록은 거부한다. 치수 갱신은 TOML의 해당 항목을 편집한다.
`--catalog 다른경로/products.toml`로 별도 사전을 사용할 수 있다.

```toml
[products.narangd_cider]
name = "나랑드 사이다"
family = "can"
fit_tolerance_mm = 6.0
[products.narangd_cider.dimensions_mm]
diameter = 53.0
height = 134.0
```

`fit_tolerance_mm`는 **관측점과 모델의 일치 여부를 판단할 거리 기준**이다. 센서 정확도나 실측 오차의 보증값이 아니다.
기본 6 mm이며, 더 엄격하게 검사하려면 줄인다. 관측점의 90% 이상이 이 거리 안에 있고, 90백분위 거리도 기준 이내이며
자세를 추정할 관측 근거가 있을 때 `reference_consistent`, 그 외에는 `review_required`로 기록한다.
두 상태 모두 검토용 모델을 내보내지만, 검토가 필요한 모델은 파지 DB에 등록하지 않는다.

### 3. 상품을 지정해 촬영

```bash
product-scan capture --config config/scan.toml --product narangd_cider \
  --session data/narangd_up

# 물체를 뒤집은 뒤 별도 세션
product-scan capture --config config/scan.toml --product narangd_cider \
  --session data/narangd_down
```

`s`+Enter 저장, `q`+Enter 종료는 동일하다. 로봇 제거도 쓸 경우 기존 URDF 준비 절차를 따른 뒤
촬영 명령에 `--robot-urdf config/scan_robot.urdf`를 추가한다. 이 파일은 로봇의 실제 모델로 준비해야 한다.
촬영마다 **카메라·로봇 TF와 원래 점군을 저장하는 기존 방식은 유지**한다.
새 세션의 `session.json`에는 상품 ID·종류·실측값·허용 범위도 함께 저장한다.
같은 세션을 이어 찍을 때 `--product`를 생략하면 저장된 상품 정보를 사용한다.
촬영 중 사전 치수를 수정한 뒤 같은 세션에 다른 기준으로 추가하는 것은 거부한다. 새 기준 촬영은 새 세션을 쓴다.
ROI는 기존과 같이 실제 작업 위치를 포함하도록 지정해야 한다. 상품 크기가 로봇의 도달 범위나 ROI를 자동 변경하지는 않는다.

상품 모드에서는 `expected_size_m`을 상품 사전에서 가져온다. `scan.toml`에 예전 예시값이 남아 있어도
상품 모드에서는 사용하지 않으며, 상품 모드만 쓰면 이 항목을 생략할 수 있다. 기존 방식과 병행하면 기존 항목은 유지한다.

### 4. 확인·병합

```bash
product-scan preview --config config/scan.toml --session data/narangd_up \
  --output data/narangd_preview

product-scan merge --config config/scan.toml \
  --up data/narangd_up --down data/narangd_down \
  --output data/narangd_model
```

저장된 상품 정보를 자동으로 읽으므로 상품 ID를 다시 입력할 필요가 없다. 실제 치수로 만든 공통 모델에
각 스캔을 맞추므로, 상품 모드에서는 `--yaw-free`·`--down-yaw-deg`를 사용하지 않는다.
테이블 제거는 자동이며, 로봇 제거는 위 확인·병합 명령에 `--remove-robot`을 추가한다.
URDF·로봇 TF 정보가 함께 저장된 촬영에만 로봇 제거를 사용할 수 있다.
기존 `--camera-correction`, `--camera-correction-up/down`, `--config-down`도 그대로 사용할 수 있다.
보정 생성 및 점군 뷰어는 기존 명령대로 실행하며 상품 사전 자체가 센서/Hand-eye 보정을 대신하지 않는다.

**이미 찍은 미등록 세션도 원본 변경 없이 처리할 수 있다.** 현재 나랑드 데이터 예시:

```bash
product-scan merge --config config/scan.toml --product narangd_cider \
  --up data/test4_scan --down data/test4_1_scan \
  --camera-correction-up config/camera_correction_test4.json \
  --camera-correction-down config/camera_correction_test4.json \
  --output data/test4_narangd_model
```

이 경로는 반지름 프로파일이나 Poisson으로 형태를 임의로 바꾸는 대신, 상품 모델의 위치·자세를 강건하게 추정한다.
캔·컵은 정방향에서 세워 놓고, 역방향에서는 뒤집어 놓는 촬영 조건이다. 상자·봉지는 PCA 초기 자세도 탐색한다.
봉지가 두 촬영 사이에 크게 변형됐거나 치수 허용 한계에 닿으면 검토 대상으로 남긴다.

| 출력 | 의미 |
|---|---|
| `observed_cloud.ply`, `cloud.ply` | 필터·정합한 실제 관측점. 실측 치수로 늘이거나 줄이지 않음 |
| `model_cloud.ply` | 관측점을 모델 표면에 투영한 파생 점군. 원래 측정값이 아님 |
| `model_mesh.ply`, `mesh.ply` | 실측 기준의 닫힌 기하 모델. 미관측 면과 생략한 세부 형상 포함 |
| `product.json` | 사용한 상품 사전 항목 |
| `quality.json`, `summary.json` | 관측↔모델 오차, 상태, 실측 기준, 모델 치수, 원래 세션의 상품 기준 |
| `cleaning.json` | 촬영별 정리 내역 |

모델 부피는 이상적인 외형 부피이며 음료 용량·실제 재질 부피가 아니다.
실측 치수에 맞춘 모델이 생성됐다는 사실은 카메라가 그 치수를 정확하게 측정했다는 뜻이 아니다.
두 값은 보고서에 따로 기록한다. 나랑드는 원통 모델이므로 지름 53 mm·높이 134 mm지만 관측 잔차는 그대로 남는다.
출력 폴더는 기존과 같이 덮어쓰지 않는다. 재실행 시 새 폴더 이름을 사용한다.

### 5. 기존 동작과 DB

- 상품 없는 기존 세션: 촬영·볼록 preview·표면 merge·DB 등록의 기존 명령이 유지된다.
- 상품 선택/저장 세션: preview와 merge가 기본 `model` 방식이다. `--method model`로 명시해도 같다.
- 원래 관측 표면을 보고 싶으면 `merge --method surface`, 이전 회전체는 `merge --method round`를 명시한다.
  상품 preview의 기존 볼록 경로는 `--method convex`다. 이 명시적 관측 모드에서는 치수를 모델에 고정하지 않는다.
- 사전을 나중에 수정해도 기존 세션의 기준은 유지된다. 오프라인에서 같은 ID를 `--product`로 명시하면 새 실측 기준으로
  재처리할 수 있으며, 보고서에는 촬영 당시 기준과 현재 기준이 함께 남는다. 서로 다른 상품 ID의 세션 병합은 거부한다.
- DB 등록 명령은 동일하다. 상품 정보가 있으면 모델 기준을 metadata에 저장하고, 관측이 기준에 맞는 세워진 강체 상품만
  기하학적 파지 후보를 생성해 등록한다. 후보의 `validated=false`는 유지된다. 봉지 외피는 파지 DB에 자동 등록하지 않는다.
  DB 내보내기에도 `product.json`, `quality.json`을 추가한다. 로봇 이동 명령은 추가하지 않았다.

## 1. 준비 (상품 사전 없이 사용하는 기존 방식)

Ubuntu 24.04 / ROS 2 Jazzy, Python 3.12 환경을 기준으로 한다. 로봇 드라이버, RealSense ROS 2
드라이버, Hand-Eye Calibration을 준비한다. Python 계산과 DB 부분은 ROS 없이도 실행할 수 있다.

```bash
source /opt/ros/jazzy/setup.bash
# 로봇 및 카메라 드라이버가 별도 ROS workspace에 있다면 그것도 source
python3 -m pip install -e .  # 가상환경이 있다면 먼저 활성화(ROS 라이브러리 접근 가능해야 함)
```

Ubuntu 시스템 Python에서 pip 설치가 제한되면 `python3 -m venv --system-site-packages .venv`,
`source .venv/bin/activate` 후 설치한다. NumPy/SciPy만 설치되어 있고 저장소 루트에 있다면
`product-scan` 대신 `python3 -m product_scan.cli`로 동일한 명령을 실행할 수도 있다.

카메라 드라이버 실행 예시(실제 카메라의 namespace에 맞춰 수정한다).

```bash
ros2 launch realsense2_camera rs_launch.py pointcloud.enable:=true
ros2 topic list
ros2 topic echo /camera/camera/depth/color/points --once --field header
```

로봇의 BASE 프레임에서 위 메시지의 `header.frame_id`까지의 TF가 필요하다.
Hand-Eye 결과를 장착 기준 프레임→카메라 광학 프레임의 TF로 게시하고, 로봇의 현재 관절/자세 TF와 연결한다.
캘리브레이션 기준이 flange인 경우 flange TF, TCP인 경우 같은 TCP TF에 연결한다. 카메라 좌표계는
점군의 실제 광학 프레임과 일치해야 한다. TF는 촬영 타임스탬프로 조회한다.

```bash
ros2 run tf2_ros tf2_echo base_link camera_depth_optical_frame
```

위 프레임 이름은 예시다. 캘리브레이션된 별도 프레임이 점군과 동일한 광학 원점·축을 표현할 때만
`camera_frame`을 그 프레임 이름으로 지정한다. 로봇을 움직여도 고정된 물체의 BASE 위치가 일정한지 RViz에서 확인한다.

## 2. 상품과 그리퍼 설정

```bash
cp config/scan.example.toml config/my_product.toml
```

`my_product.toml`의 예시값을 실측값으로 바꾼다. 단위는 m, N, deg이다.

| 설정 | 의미 |
| --- | --- |
| `base_frame`, `topic` | 실제 BASE TF 이름과 점군 토픽 |
| `roi_min_m`, `roi_max_m` | BASE에서 상품만 포함하는 3D 박스의 최소/최대 좌표 |
| `support_z_m` | 고정 지지면의 BASE Z 좌표; BASE +Z가 수직 위를 향하는 조건 |
| `front_yaw_deg` | 상품 정면을 향하는 +X축과 BASE +X축 사이 회전각 |
| `expected_size_m` | 실측한 상품 깊이(X), 너비(Y), 높이(Z) |
| `size_tolerance_m` | 점군에서 확인한 외형 치수의 허용 오차 |
| `max_open_m`, `min_open_m` | 실제 패드 장착 상태의 열림/닫힘 한계 |
| `finger_reach_m` | 손가락 끝부터 손바닥까지 사용 가능한 접근 길이 |
| `pad_length_m`, `pad_width_m` | 접근축 방향과 그에 직교하는 패드의 길이/폭 |
| `contact_gap_m` | 가능한 접촉면 굴곡 및 패드 형상 편차 |
| `grip_force_n` | 시연 상품의 이송 검증으로 정할 파지력 설정 |

ROI 아래 경계는 테이블 표면보다 조금 위에 둔다. 물체 하단이 많이 잘리면 재스캔이 필요하다.

## 3. 수동 교시 촬영

```bash
product-scan capture --config config/my_product.toml --session data/box01_scan
```

티치 펜던트에서 카메라를 이동한 뒤 로봇이 정지한 상태에서 `s`와 Enter를 누른다. 프로그램은
새 점군 두 장의 TF를 비교하고 정지 조건을 만족하면 마지막 점군을 촬영 파일로 저장한다.
정면, 뒷면, 양 측면 및 윗면을 포함하여 촬영한다. 모서리 방향의 추가 샘플은 중첩과 형태 보존에 도움이 된다.
최소 5개 자세가 필요하다. `q`와 Enter를 누르면 촬영을 종료한다. 같은 설정으로 같은 세션을 다시 열어 추가 촬영할 수 있다.
상품을 옮겼거나 설정이 바뀌면 새 세션을 사용한다.

`data/box01_scan/session.json`에는 설정이 기록되고 각 `view-*.npz`에는 원래 카메라 좌표의 XYZ 점군,
촬영 시각, 카메라 프레임 및 4×4 BASE←camera 변환이 보관된다. 색상은 현재 파지 계산에 사용하지 않는다.

## 4. 메시와 파지 후보 미리보기

```bash
product-scan preview --config config/my_product.toml --session data/box01_scan --output data/box01_preview
```

점군들을 BASE 좌표계에서 병합한 다음 voxel 평균화 및 이상점 제거를 수행한다. 정면 방향과 지지면을 기준으로
상품 좌표계를 정의하고, 촬영 방향과 실측 치수를 검사한다. 닫힌 볼록 메시를 사면체로 분해해 부피 가중 중심을 계산한다.
`cloud.ply` 및 `mesh.ply`는 MeshLab, CloudCompare 등의 PLY 뷰어로 열 수 있다.
`summary.json`과 `grasps.json`에는 부피 중심과 후보 자세가 표시된다. 후보가 0개이면 설정과 스캔을 확인한다.

파지 후보는 수평 닫힘 축을 갖는 여러 측면 접근과 윗면 접근 방향을 비교하며, 패드 중심을 부피 중심 가까이 둔다.
사용 가능 폭, 삽입 길이, 마주 보는 접촉면의 방향, 패드 접촉면의 형상 편차 및 지지면 여유를 검사한다.
중력 모멘트 팔, 중심과의 거리 및 접촉면 편차를 기준으로 후보 순위를 부여한다.

## 5. DB 등록 및 조회

미리보기 결과를 확인한 후 등록한다. 실제 상품을 구분하는 SKU와 모델 버전을 지정한다.

```bash
product-scan register --config config/my_product.toml --session data/box01_scan --db data/products.sqlite3 --sku BOX01 --version 1
product-scan export --db data/products.sqlite3 --sku BOX01 --version 1 --output data/box01_export
```

동일 SKU/버전의 재등록은 거부한다. 모델이 변경되면 새 버전으로 등록한다. 완성 모델과 후보는 단일 DB 트랜잭션으로 저장한다.
SQLite DB 파일 자체에 PLY 데이터가 포함되므로 다른 프로그램 또는 컴퓨터로 전달할 수 있다.

| 테이블 | 내용 |
| --- | --- |
| `product_models` | SKU, 버전, 외형 치수, 부피 중심, 상품 좌표계, 메시 및 점군(Ply BLOB), 메시 해시 |
| `grasp_candidates` | SKU, 버전, 순위, 패드 중심, 회전행렬, 접촉점, 폭, 열림 폭, 삽입량, 설정 힘, 검증 상태 |

상품 좌표계 원점은 외형 경계 박스의 바닥 중앙이고 +X는 상품 정면 방향, +Z는 위쪽이다. 모든 위치는 m.
파지 좌표계 원점은 패드 중앙, +X는 닫힘 방향, +Z는 접근 방향이다. 회전행렬의 열은 상품 좌표계에서의 파지축이다.
실행 단계가 추가되면 현재 상품 자세와 DB에 저장된 파지 자세를 합성하고, 실제 TCP 오프셋과 선반 경로를 검증한다.

## 코드 및 테스트

```text
product_scan/
  capture.py          ROS 수동 촬영
  session.py          세션 및 좌표 변환
  reconstruction.py   점군 병합, 메시, 부피 중심
  grasp.py            파지 후보 생성
  database.py         SQLite 등록/내보내기
  settings.py         TOML 설정 검증
  cli.py              전체 명령 진입점
```

```bash
python3 -m pytest -q
```

합성된 물체와 카메라 자세로 모델 변환, 부피 중심, 후보 생성, DB 등록·재등록 거부·내보내기 및 불완전 스캔을 검증한다.
실물 장비 연결 테스트는 별도 진행한다.

## 스캔 품질 확인과 크기 측정

설치하면 세 명령이 생긴다. 화면 표시에는 Open3D가 필요하다: `python3 -m pip install -e ".[view]"`

| 명령 | 용도 |
|---|---|
| `product-scan` | 촬영(capture), 확인(preview), 병합(merge), 등록(register), 내보내기(export) |
| `product-scan-view` | 저장된 촬영을 표시하고 PLY로 저장 (`./view_scan.py`와 같음) |
| `product-scan-correct` | 저장된 촬영의 테이블로 카메라 TF 임시 보정을 추정 |
| `python -m product_scan.view_registration` | 시점끼리 겹치는 표면으로 카메라 장착 보정을 추정 ([시점 정합](view-registration.md)) |
| `python -m product_scan.hand_eye` | hand-eye 결과(`T_gripper2camera.npy`)로 모든 촬영에 쓰는 카메라 보정을 만듦 ([hand-eye](hand-eye.md)) |

치수를 재기 전에 모양과 크기를 확인한다. 테이블을 제거하고 표면을 정리한 뒤 크기를 계산한다.

```bash
product-scan preview --config config/my_product.toml --session data/my_scan \
  --output data/my_preview --remove-table --skip-size-check
```

카메라 TF가 틀어진 기존 촬영은 임시 보정을 만들어 확인할 수 있다. 추정에 쓰지 않은 세션으로 검증한다.

```bash
product-scan-correct --session data/scan_a --validate data/scan_b --output config/correction.json
```

만든 파일은 `--camera-correction`으로 지정하며, 검증한 촬영에만 적용된다.

상품 표면까지 쓰는 [시점 정합](view-registration.md)은 같은 형식의 파일을 만들고, test04에서 시점 간 표면 차이를 더 줄였다.

### 한계

- 크기와 부피는 실측과 대조하지 않았다. 사용 전에 치수를 아는 물체로 확인한다.
- 임시 보정은 hand-eye 캘리브레이션을 대신하지 않으며, 로봇 이동에 사용하지 않는다.
- 볼록 껍질을 쓰므로 립 아래와 같은 오목한 부분이 채워져 부피가 크게 나온다.
- 테이블 제거, 표면 정리, 임시 보정은 preview에만 있고 register에는 적용되지 않는다.
- 임시 보정과 `product-scan-view --register`를 함께 쓰지 않는다.

## 정방향·역방향 스캔 병합 (기본: 관측 표면 복원)

`merge`는 기본으로 상자·비대칭 형상·오목한 부분을 가진 물체의 관측 표면을 복원한다.
물체를 임의의 원형/상자 모형에 끼워 맞추지 않으며, 반지름을 회전시키거나 볼록 껍질로 채우지 않는다.
Open3D가 필요하다. 이미 `.[view]`를 설치했다면 추가 설치 없이 사용할 수 있다.

```bash
python -m pip install -e ".[mesh]"

product-scan merge --config config/scan.toml \
  --up data/test06_up_scan --down data/test06_down_scan \
  --camera-correction-up config/test06_correction.json \
  --camera-correction-down config/test06_correction.json \
  --remove-robot --output data/test06_surface
```

`--method surface`를 생략해도 같은 동작이다. 보정 파일이 없으면 두 `--camera-correction-*` 옵션을
생략한다. `--remove-robot`은 촬영할 때 로봇 형상·링크 TF를 저장한 세션에만 사용한다.
역방향 촬영의 설정이 다르면 해당 설정 파일을 `--config-down`으로 함께 지정한다.

처리 순서:

1. 촬영별 카메라 보정(지정 시), 로봇 제거(지정 시), 테이블 제거·정렬, ROI 적용.
2. voxel 대표점 생성, 고립점 제거, 다른 촬영에서 확인되지 않는 점 제거.
   물체를 거의 보지 못한 촬영과 테이블을 찾지 못한 촬영은 제외하고 이유를 기록한다.
   남은 촬영 수가 부족하면 중단한다. 잘못된 TF·설정·보정 파일·로봇 메타데이터 오류는 숨기지 않는다.
3. 평평한 면 근처의 돌출 이상점과 작은 분리 덩어리를 제거한다. 모서리는 평면으로 강제 투영하지 않는다.
4. 뒤집은 자세와 여러 yaw 초기값에서 강건한 강체 정합을 수행한다. 공통으로 보이는 바깥 측면을
   정합에 사용하며, 한쪽에서만 보이는 안쪽·끝면은 최종 표면 복원에 보존한다. 배율은 바꾸지 않는다.
5. 학습·후보 선택·최종 검증에 서로 다른 대표점을 사용한다. 겹침·거리·높이 조건에 실패하면 중단한다.
6. 카메라 관측 방향으로 법선을 정하고 Poisson 표면을 복원한다. 입력 점에서 멀리 떨어진
   추정 면을 잘라내며, 관측된 작은 형상이 메시에 누락되지 않았는지도 검사한다.
   촬영 방향의 법선과 병합 점군에서 재추정한 법선으로 각각 복원해 검증한다. 부호는 촬영 방향으로 유지하고,
   관측점↔메시의 양방향 거리가 더 작은 결과를 선택한다. 점 위치를 바꾸지 않으며,
   98%가 `2*voxel_m` 안에 들어와야 하는 검증은 유지한다.
   작은 메시 조각은 크기만으로 삭제하지 않고 실제 관측점의 지지가 부족한 것만 제거한다.

| 결과 | 내용 |
|---|---|
| `mesh.ply` | 복원한 표면 메시 |
| `cloud.ply` | 정리·정합한 최종 점군 |
| `cloud_up.ply`, `cloud_down_aligned.ply` | 두 세션의 정합 상태를 비교할 점군 |
| `rejected.ply` | 제외한 대표점 관측들; 원본 파일은 변경하지 않음 |
| `cleaning.json` | 촬영별 유지·제외 이유와 대표점 개수 |
| `alignment.json` | 테이블 정렬 후 down→up 강체 변환과 정합 지표 |
| `summary.json` | 치수, 처리 방식, 메시 닫힘 여부 및 품질 지표 |

두 촬영 모두 정지한 같은 물체를 사용하고, 정방향·역방향에서 지지면과 물체 상하 방향이
대체로 대응해야 한다. 양쪽에서 겹쳐 보이는 측면이 필요하다. 촬영마다 움직이거나 변형된 물체는 대상이 아니다.
정합이 모호한 비대칭 끝면/손잡이는 임의의 회전각으로 합치지 않는다. 마커나 기준 방향으로 각도를 알 때만
`--down-yaw-deg 0`처럼 힌트를 지정한다. 이 값은 BASE +X축 주위 180° 뒤집기 뒤 BASE +Z축 주위에
적용하는 회전각(deg)이며, 입력 후에도 정합 검사는 유지된다. 관측 형상이 완전히 대칭이면 대칭 위치는 구별하지 못한다.

캔의 동심원 형태 윗면·밑면처럼 **수직축 둘레의 상대 방향이 필요 없는 복원**에는 `--yaw-free`를 사용한다.
`--up`/`--down`은 상하 구분이며 yaw는 수직축 주위의 방향이다. 상하 오목함의 차이는 보존하면서,
yaw가 구분되지 않는다는 이유만으로 중단하지 않고 유효한 후보 중 점수가 가장 좋은 강체 정합을 사용한다.
점군을 회전 복제하거나 회전체로 근사하지 않는다. 높이·겹침·정합 거리·메시 검사는 그대로 수행한다.
각도가 모호하면 `registration.yaw_status=undetermined_accepted`와 경고를 기록한다.
캔 따개·찌그러짐·손잡이 등 비대칭 형상의 **위아래 상대 방향까지** 재현해야 한다면 이 옵션 대신
공통 특징이나 기준 방향을 사용한다. `--down-yaw-deg`와 동시에 지정할 수 없다.

```bash
product-scan merge --config config/scan.toml \
  --up data/test4_scan --down data/test4_1_scan \
  --camera-correction-up config/camera_correction_test4.json \
  --camera-correction-down config/camera_correction_test4.json \
  --yaw-free --output data/test4
```

`--allow-mismatch`로 범용 표면 정합 검사를 건너뛸 수 없다. 이 옵션은 명시적인 `--method round` 전용이다.
정합 지표는 두 촬영의 상대적인 일치도이며 절대 치수 정확도가 아니다. 공통 깊이 배율/TF 오차는
실측 기준 물체와 별도 캘리브레이션으로 확인한다. `voxel_m`보다 작은 세부 형상은 보장하지 않는다.
Poisson은 주변 표면으로 빈 곳을 추정할 수 있어 큰 미관측 영역은 잘라낸다. 결과에 구멍이 있으면
`watertight=false`, `volume_m3=null`로 기록하며 임의로 구멍을 채워 부피를 확정하지 않는다.
관측으로 지지되는 작은 조각이 분리돼 남으면 `connected=false`, `components_retained`를 기록하며
이 경우에도 부피는 계산하지 않는다. `normal_method`와 `reconstruction_attempts`로 법선 재추정 여부와
시도별 관측점 일치도를 확인할 수 있다. 이 일치도는 실측 정확도가 아니다.
`mesh.ply`는 일반 뷰어에서 확인하고, 기존 `register`의 볼록 메시/파지 계산과 구분해서 사용한다.

구현에 사용한 방법: [Open3D 표면 복원](https://www.open3d.org/docs/latest/tutorial/geometry/surface_reconstruction.html),
[강건한 점-평면 정합](https://www.open3d.org/docs/latest/tutorial/pipelines/robust_kernels.html).

## 회전체 전용 병합 (명시적으로 선택)

같은 물체를 바로 세운 세션과 뒤집은 세션을 따로 촬영한 뒤 닫힌 메시를 만든다.

```bash
product-scan merge --method round --config config/my_product.toml \
  --up data/cup_up --down data/cup_down --output data/cup_merged
```

- 높이별 바깥 반지름을 구해 뒤집어 비교하고 평균한다. 컵은 회전각을 알 수 없어 점끼리 맞추지 않는다.
- 결과: `mesh.ply`(닫힌 외형), `cloud.ply`, `profile.csv`(높이별 반지름), `summary.json`(치수와 일치도).
- 두 스캔의 반지름·높이가 다르거나, 뒤집지 않았거나, 둥글지 않거나, 측면이 부족하면 거부한다.
- 두 세션의 설정이 다르면 `--config-down`을 쓴다. `--allow-mismatch`는 원인 확인용이며 문제를 기록한다.
- `--assume-flipped`: 실제로 뒤집어 찍었는데 "뒤집지 않은 것 같다"로 거부될 때만 쓴다. 두 스캔 모두 테이블 가까운
  쪽 벽이 같은 방향으로 틀어지면(예: 주변 반사) 이렇게 보인다. 각 스캔은 자기 테이블에서 먼 쪽을 더 믿고 평균하므로
  이런 공통 오차는 대부분 상쇄된다. 확인 사실은 `summary.json`의 `problems`에 남는다. 반지름 검사는 그대로다.

한계: 외형 부피이며 용량이 아니다. 카메라 TF·깊이 배율처럼 **두 스캔에 공통인 오차는 찾지 못한다.**
치수를 아는 둥근 물체로 먼저 확인한다. 로봇 이동과 등록(register)에는 사용하지 않는다.

끝면의 오목함: 정방향에서는 윗면, 역방향에서는 바닥의 반지름별 깊이를 재서 메시에 반영한다.
2.5 mm보다 얕거나, 방위별 산포가 크거나, 보이지 않는 면은 평면으로 두고 `summary.json`의
`top_face`/`bottom_face`에 이유(`flat`, `noisy`, `not observed`)를 남긴다. 한쪽에만 있는 모양(캔 따개 등)은
표현하지 못하고, 높이의 25%보다 깊은 안쪽은 다루지 않는다.

## 로봇과 테이블을 함께 제거하기

촬영 때 `--robot-urdf`를 지정하면 URDF의 각 collision 형상과 **점군 촬영 시각의
BASE←link TF**를 NPZ에 함께 저장한다. 로봇에 이동 명령을 보내지 않는다.
링크 TF 하나라도 조회하지 못하면 그 촬영은 저장하지 않는다. 원본 카메라 점군은 보존한다.

현재 M0609+RG2+카메라 구성에서는 로봇을 실행한 뒤 작업 터미널에서 다음과 같이 준비한다.
`xacro`는 모델 파일만 변환하며 로봇을 실행하거나 움직이지 않는다.

```bash
source /opt/ros/jazzy/setup.bash
source ~/cobot2_ws/install/setup.bash
source .venv/bin/activate

xacro ~/cobot2_ws/src/m0609_rg2_bringup/urdf/m0609_with_rg2_camera.urdf.xacro \
  mode:=real host:=<ROBOT_IP> port:=12345 model:=m0609 \
  > config/scan_robot.urdf

product-scan capture --config config/scan.toml --session data/test06_up_scan \
  --robot-urdf config/scan_robot.urdf --robot-padding-mm 5
```

반대 방향은 물체를 뒤집고 `data/test06_down_scan`이라는 별도 세션에 같은 옵션으로 촬영한다.
실제로 실행 중인 로봇과 동일한 모델/그리퍼 구성이어야 한다. TF 이름에 prefix가 있으면
`--robot-tf-prefix dsr01/`처럼 실제 TF prefix를 지정한다. ROS 노드 namespace와 TF prefix는 다를 수 있다.

저장된 촬영을 처리할 때는 `--remove-robot`을 명시한다. 처리 순서는
카메라 TF 보정(지정한 경우) → BASE 점군의 로봇 제거 → 테이블 추정·제거·정렬 → ROI이다.
촬영별 로봇 포즈를 사용하므로 팔이 움직여도 같은 고정 박스를 반복해서 지우지 않는다.

```bash
# 먼저 제거 결과 확인: 제거된 점은 회색으로 표시
product-scan-view --session data/test06_up_scan --all \
  --remove-robot --remove-table --align-table --compare

# 테이블 기반 임시 보정에도 로봇 제거 적용
product-scan-correct --session data/test06_up_scan --validate data/test06_down_scan \
  --remove-robot --output config/test06_correction.json

product-scan preview --config config/scan.toml --session data/test06_up_scan \
  --camera-correction config/test06_correction.json --remove-robot \
  --remove-table --skip-size-check --output data/test06_up_preview

product-scan merge --config config/scan.toml \
  --up data/test06_up_scan --down data/test06_down_scan \
  --camera-correction-up config/test06_correction.json \
  --camera-correction-down config/test06_correction.json \
  --remove-robot --output data/test06_merged
```

`--robot-padding-mm`는 로봇 표면 주변 제거 여유이며 기본 5 mm, 허용 범위 0~50 mm다.
오프라인 명령에 지정하지 않으면 촬영 때 저장한 값을 사용한다. 로봇 잔여점이 있으면
`--robot-padding-mm 10`처럼 조정하며 `--compare`로 물체까지 지워지는지 확인한다.
모델과 카메라 TF 오차가 크면 먼저 캘리브레이션을 확인한다. 큰 여유값은 그 보정을 대신하지 않는다.

지원 형상은 box/sphere/cylinder 및 STL·정적 COLLADA(DAE) collision mesh다.
메시는 **각 collision 조각별 볼록 껍질**로 근사하므로 오목한 빈 공간도 제거될 수 있다.
현재 설치된 M0609 collision DAE와 RG2 STL, 브라켓·카메라 박스에서 로딩을 확인했다.
DAE는 meter=1의 정적 scene 및 matrix/translate/rotate/scale을 지원하며, 단위 변환은 URDF scale을 사용한다.
지원하지 않는 형상이나 변환은 건너뛰지 않고 오류로 알린다.

기존 `test05_*` 파일에는 로봇 링크 TF가 없어 이 필터를 소급 적용할 수 없다.
`--remove-robot`을 지정하면 재촬영 안내를 표시하며, 지정하지 않으면 기존 동작을 유지한다.
새 세션의 모든 촬영에 `--robot-urdf`를 사용해야 한다. 기존 촬영에 현재 로봇 포즈를 끼워 넣지 않는다.
이 기능은 로봇으로 가려져 관측되지 않은 물체 면을 복원하지 않으며, 촬영 방향·치수 검사는 유지한다.
DB 등록(`register`)에는 로봇 제거 옵션이 연결돼 있지 않다. 먼저 preview/merge 결과를 확인한다.
