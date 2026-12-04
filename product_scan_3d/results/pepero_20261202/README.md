# 빼빼로 자동 교시 스캔 (2026-12-02)

자동 교시(`orbit_cli run`)로 **실물 로봇과 실제 RealSense D435i**에서 촬영했다.
세션: `pepero_up`(정방향 28장, 15:48~15:54), `pepero_down`(뒤집음 28장, 15:57~16:03). 원본은 `raw/`(40 MB).
두 세션은 `config/scan.toml`(front yaw 0도)로 촬영했다. `config/scan_pepero.toml`(front yaw 90도)은 쓰지 않았다.

## 실측값

카탈로그 `pepero`(box): 가로 **88**, 깊이(두께) **24**, 높이 **163 mm**.
**가로와 두께는 다시 재서 확인할 예정이다.** 아래처럼 스캔은 일관되게 더 크게 잰다.

## 촬영 계획 (`orbit_plan/`)

`orbit_cli plan --product pepero`로 만든 계획 `175a6be8`. 원통 지름 91.2 mm(가로·깊이의 대각선), 28/36곳.
로봇 반대편 8곳은 충돌·도달 불가로 빠졌다. 가장 큰 관절 이동은 226도다. 기록용이며 다른 URDF에서는 거부된다.

## 병합 (`merge/`)

`merge --product pepero`의 기본값(실측 기준 모델, `--method model`)으로 만들었다. **메시는 카탈로그 치수로 만든 직육면체**이고,
스캔은 위치·방향을 정하고 카탈로그와 맞는지 확인하는 데만 쓰인다.
파일: `mesh.ply`(카탈로그 치수 직육면체), `cloud.ply`(실제 관측점), `model_cloud.ply`(관측점을 모델 면에 투영한 파생 점군),
`summary.json`, `cleaning.json`, `product.json`. 메시와 점군은 촬영 당시 BASE 좌표다.

| 항목 | 정방향 | 뒤집음 | 합침 |
|---|---|---|---|
| 상태 | 일치 | 일치 | `reference_consistent` |
| 관측점과 모델 거리 (중앙값 / 90%) | 1.9 / 4.3 mm | 2.0 / 4.6 mm | 90% 4.5 mm |
| 허용(6 mm) 안의 점 | 96.6% | 96.6% | 96.6% |

## 스캔이 잰 치수

같은 관측점에 바닥을 테이블에 고정한 직육면체를 치수까지 자유롭게 맞추면(별도 분석, 코드는 미포함):

| | 가로 | 두께 | 높이 |
|---|---|---|---|
| 정방향 | 90.5 | 28.3 | 163.6 |
| 뒤집음 | 90.7 | 28.2 | 163.0 |
| 카탈로그 | 88 | 24 | 163 |

- 시점 하나의 면 두께는 약 2 mm로 얇다. 같은 면의 위치는 시점마다 표준편차 1.1~1.2 mm 다르다
  (보정 없이는 3.5~9.7 mm). 면을 거의 옆에서 본 시점은 6~10 mm로 퍼진다.
- 면 가운데가 불룩하지는 않다(가운데와 가장자리 차이 0.5 mm 이내). 위아래로 ±1 mm 기울기가 있다.
- 같은 방법으로 캔 지름은 평균 +0.25 mm로 맞는다. 그래서 스캐너 치우침보다는 **카탈로그 가로·두께 값**을
  먼저 의심하고 있다. 확인 전까지 이 치수를 기준 물체로 쓰지 않는다.

## 무게중심 (`mass_center/`)

`merge/mesh.ply`(카탈로그 직육면체)를 균일 밀도로 보면 바닥에서 **81.5 mm**(높이의 50%), 상자 정중앙이다.
카탈로그 치수로 만든 모양이므로 측정값이 아니다. `pepero.json`의 좌표는 촬영 당시 BASE 기준이다.

## 그립 포인트 (`grip_point/`)

상품 좌표: 바닥 중심, **x = 넓은 면(88 mm 면)의 바깥 방향**, y = 가로, z 위. mm. 메시가 BASE에 비스듬히 놓여 있어
`--front`(모델 y축)와 `--up`(모델 z축)을 `merge/summary.json`의 `base_from_model`에서 주었다.

| 파일 | 방식 | 그립 포인트 | CM 대비 | 잡는 폭 | 벌림 | 손가락 들어가는 깊이 |
|---|---|---|---|---|---|---|
| `front.json` | 정면 수평 (넓은 면 쪽에서 접근, 가로 88 mm를 닫음) | (0, 0, **86.5**) | +5.0 | 88.0 | 98.0 | 26.9 |
| `top.json` | 위에서 수직 (두께 24 mm를 닫음) | (0, 0, **145.1**) | +63.6 | 24.0 | 34.0 | 32.8 |

- 둘 다 가능하다. RG2 최대 벌림이 110 mm라 가로 88 mm도 정면에서 잡힌다(남는 벌림 12 mm). 기본 탐색은 정면 수평을 고른다.
- 정면 수평은 두께 24 mm가 패드 길이(29.8 mm)보다 짧아 패드 가운데를 상자 두께의 가운데에 둔다(x = 0).
- **카탈로그 가로·두께가 실제(스캔 90.6 × 28.3)와 다를 수 있다.** 그렇다면 정면 벌림은 약 100.6 mm, 위에서 잡는 폭은
  약 28 mm가 된다. 둘 다 한계 안이라 가능 여부는 바뀌지 않는다.

## 카메라 보정

`config/camera_correction_pepero.json`: 테이블 평면으로 추정한 카메라 TF 임시 보정(`product-scan-correct`).
정방향으로 추정, 뒤집은 세션으로 검증. 시점별 테이블 높이 범위 31.7 → 2.8~2.9 mm.

## 다시 실행

`product_scan_3d` 폴더에서 실행한다.

```bash
.venv/bin/product-scan merge --product pepero --config config/scan.toml \
  --up results/pepero_20261202/raw/pepero_up --down results/pepero_20261202/raw/pepero_down --output data/pepero_model \
  --camera-correction-up config/camera_correction_pepero.json --camera-correction-down config/camera_correction_pepero.json

UP="0.025800 0.005791 0.999650"; FRONT="0.998642 -0.045432 -0.025511"  # merge/summary.json의 모델 z, y축
.venv/bin/python -m product_scan.mass_center --mesh results/pepero_20261202/merge/mesh.ply --up $UP --output data/pepero_cm.json
.venv/bin/python -m product_scan.grip_point --mesh results/pepero_20261202/merge/mesh.ply --id pepero --front $FRONT --up $UP --front-only --output data/pepero_front.json
.venv/bin/python -m product_scan.grip_point --mesh results/pepero_20261202/merge/mesh.ply --id pepero --front $FRONT --up $UP --top-only --output data/pepero_top.json
```

**파지·로봇 이동에 사용하지 않는다.**
