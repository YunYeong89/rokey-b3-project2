# RGB-D와 상품 실측값을 함께 사용하는 스캔

원본은 `backup/pre-rgbd-20261201`, 개선 코드는 `feature/rgbd-product-scan` 브랜치에 보존한다.
기존 촬영 NPZ, 카메라 보정 파일, 상품 치수는 덮어쓰지 않는다.

## 무엇이 달라지는가

`capture --rgbd-config`는 native Depth와 RGB 이미지를 동기화하고 센서별 CameraInfo와 TF를 함께 저장한다.
native Depth에서 XYZ를 생성하므로 기존 점군 읽기·테이블 제거·로봇 제거를 계속 사용할 수 있다.
`preview/merge/register --use-images`를 지정하면 상품 사전 모델에 다음 처리를 추가한다.

1. 테이블/로봇 제거와 ROI로 얻은 점을 RGB로 투영한다. Depth 가림 검사를 통과한 점으로 GrabCut을 초기화한다.
2. 이미지의 상품 마스크에 들어가는 실제 점만 남긴다. 누락된 Depth를 이미지 추측값으로 채우지 않는다.
3. 모델의 이미지상 윤곽과 상품 마스크의 윤곽 차이를 Depth 잔차와 함께 최소화한다.
4. 두 세션에서는 겹치는 라벨 색상 프로파일로 기하학적으로 동등한 회전 후보를 비교한다.
5. 가림 검사와 마스크를 통과한 사진으로 색상 점군과 텍스처 메시를 만든다.

캔/컵은 5도 간격의 축 회전, 상자는 180도 후보(가로=깊이일 때 90도 후보도)를 비교한다.
무늬가 부족하거나 겹침/구분도가 부족하면 회전각을 확정하지 않는다. 이때 외형은 병합하지만
색상이 잘못 겹치지 않도록 정방향 세션의 이미지만 외관에 사용한다. 봉지는 변형 때문에 두 세션의 라벨 정합을 수행하지 않는다.
이미지로 상품명이나 종류를 자동 분류하지 않으며, 상품 ID는 기존처럼 사용자가 선택한다.

강체의 치수는 사전 실측값으로 고정하고, 봉지는 등록한 변동 범위 안에서 맞춘다.
사진으로 캔 따개·오목함·봉지 주름 등 사전 모델에 없는 구조를 새로 생성하지 않는다.
이미지 사용은 촬영 정합 및 외형 제약을 보조하며 Hand-eye/Depth 보정을 대신하지 않는다.

## 준비

저장소 루트에서 기존 가상환경을 활성화한다.

```bash
cd product_scan_3d
source .venv/bin/activate
python -m pip install -e ".[rgbd]"
```

ROS, 로봇 기동, 수동 교시 방법은 기존과 같다. 카메라에는 RGB와 Depth 스트림을 켠다.
카메라를 새로 기동하는 예시이며, 이미 실행 중인 드라이버와 중복 실행하지 않는다.
기존 `sodcam`을 사용하면 그 launch 설정에 해당 옵션을 적용한다.

```bash
ros2 launch realsense2_camera rs_launch.py \
  enable_color:=true enable_depth:=true enable_sync:=true pointcloud.enable:=true
```

`config/rgbd.example.toml`의 토픽을 실제 namespace에 맞춘다. 기본값은 다음과 같다.

| 용도 | 토픽 |
|---|---|
| RGB | `/camera/camera/color/image_raw` |
| 원래 Depth | `/camera/camera/depth/image_rect_raw` |
| RGB 내부 보정 | `/camera/camera/color/camera_info` |
| Depth 내부 보정 | `/camera/camera/depth/camera_info` |

`aligned_depth_to_color`는 이 입력에 사용하지 않는다. 두 원래 센서의 내부 보정과
Depth→RGB TF로 투영하며 해상도가 서로 달라도 처리한다. RGB는 원래 이미지에 맞는 K/D,
rectified Depth는 P의 내부 행렬을 사용한다. 잘못된 프레임/해상도/보정 정보는 거부한다.

`max_skew_ms` 기본값은 20ms다. 새 RGB와 Depth가 모두 도착하고 시각 차이가 이 범위에 있어야 저장한다.
uint16 Depth는 `depth_scale_m`(기본 0.001)로 m로 변환하고, float32 Depth는 이미 m로 해석한다.
카메라가 두 노출 사이 또는 연속 확인 프레임 사이에 움직이면 저장을 거부한다.

## 촬영

```bash
product-scan capture --config config/scan.toml --product narangd_cider \
  --rgbd-config config/rgbd.example.toml --session data/narangd_rgbd_up

# 상품을 뒤집은 뒤 새 세션
product-scan capture --config config/scan.toml --product narangd_cider \
  --rgbd-config config/rgbd.example.toml --session data/narangd_rgbd_down
```

`s`+Enter 저장, `q`+Enter 종료다. 기존처럼 `--robot-urdf`, `--robot-padding-mm`,
`--robot-tf-prefix`를 추가할 수 있다. 이어 찍을 때도 같은 `--rgbd-config`를 지정한다.
XYZ 전용 세션과 RGB-D 세션을 한 촬영 폴더에 섞거나 RGB-D 설정을 바꿔 추가하는 것은 거부한다.

새 NPZ에 `rgb_image`, `depth_image`, `rgbd_json`을 추가하며 기존 XYZ·로봇 스냅샷도 저장한다.
RGB-D 캡처 정보는 `session.json`의 `rgbd_capture`에도 남는다. 원래 이미지는 수정하지 않는다.

## 확인과 병합

```bash
product-scan preview --config config/scan.toml \
  --session data/narangd_rgbd_up --use-images --output data/narangd_rgbd_preview

product-scan merge --config config/scan.toml \
  --up data/narangd_rgbd_up --down data/narangd_rgbd_down \
  --use-images --output data/narangd_rgbd_model
```

저장된 상품 정보를 자동 사용한다. `--use-images`는 상품 사전의 `model` 경로에서 사용한다.
기존 카메라 보정, `--config-down`, 로봇 정보가 있는 촬영의 `--remove-robot` 옵션도 적용할 수 있다.
RGB-D에서도 정지 후 새 Depth 시각의 실제 TF를 사용한다.

| 출력 | 내용 |
|---|---|
| `observed_cloud.ply`, `cloud.ply` | 이미지 마스크·기존 필터를 통과한 실제 관측점과 RGB |
| `model_cloud.ply` | 관측점을 실측 모델에 투영한 파생 점군과 RGB |
| `model_mesh.ply`, `mesh.ply` | 실측 기준 외형과 정점 색상. 큰 삼각형의 무늬 표현은 제한적 |
| `model_textured.obj`, `model_textured.mtl`, `images/*.png` | 원래 해상도의 RGB 이미지를 이용한 UV 텍스처 메시 |
| `images/*_mask.png` | 사용된 이미지의 상품 분리 결과 |
| `image_views.json` | 이미지와 촬영 파일의 대응, 내부 보정, 원래 TF, 처리 후 TF |
| `quality.json`, `cleaning.json` | 윤곽 오차(px), Depth 오차(mm), 제외점, 회전 판단, 색상/텍스처 관측 범위 |

무늬까지 보려면 OBJ를 열고 MTL과 `images` 폴더를 함께 보관한다. 관측되지 않거나 가려진 면은 회색이다.
색을 입혔다고 관측되지 않은 형상이 측정된 것으로 처리하지 않는다.
마스크가 잘못됐는지 PNG로 확인한다. 반사·무늬 부족·같은 색 배경에서는 RGB 분리/정합도 어려울 수 있다.

실측 기준과 이미지 윤곽이 맞지 않거나 자세 근거가 부족하면 `review_required`다.
윤곽 검사의 기본 기준은 90백분위 6px이며 `silhouette_tolerance_px`로 조정한다.
이는 센서 정확도의 보증값이 아니다. 기존 Depth 일치 검사도 계속 수행한다.

## 자동 궤적 촬영과 DB

기존 `python -m product_scan.orbit_cli run`의 계획·기동·실행 절차에
`--rgbd-config config/rgbd.example.toml`을 추가하면 각 촬영점에 동일한 RGB-D 저장기를 사용한다.
이 옵션으로 이동 제약이나 실제 로봇 실행 확인 절차가 바뀌지는 않는다.

`product-scan register ... --use-images`도 지원한다. 기존 검증 조건을 통과한 강체 모델만 등록하며,
DB에는 색상 PLY와 이미지 활용 품질 지표를 저장한다. DB export는 색상 PLY를 내보내고,
원본 사진과 OBJ/MTL은 위 preview/merge 결과 폴더에 보관한다.

## 기존 데이터

기존 XYZ 전용 데이터는 예전 명령으로 그대로 처리한다. RGB-D 데이터도 `--use-images`를 생략하면
기존 Depth 경로로 처리할 수 있다. RGB가 없는 데이터에 `--use-images`를 주면 명확한 오류를 반환한다.
이전 XYZ 세션에서 촬영 당시 RGB를 복구할 수는 없으므로 이미지 활용을 위해 새로 촬영해야 한다.

참고: [RealSense 투영과 가림](https://dev.realsenseai.com/docs/projection-texture-mapping-and-occlusion-with-intel-realsense-depth-cameras/),
[OpenCV GrabCut](https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html),
[OpenCV 카메라 투영](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html).
