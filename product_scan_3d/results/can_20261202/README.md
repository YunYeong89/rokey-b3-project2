# 캔 자동 교시 스캔 (나랑드 사이다, 2026-12-02)

자동 교시(`orbit_cli run`)로 **실물 로봇과 실제 RealSense D435i**에서 촬영한 첫 결과다.
세션: `can_up`(정방향 32장, 14:53~14:58), `can_down`(뒤집음 32장, 15:00~15:05). 원본은 `raw/`(46 MB).
각 파일에는 카메라 좌표 점군, BASE 변환, 시각, 프레임 이름만 있고 이미지는 없다.

## 실측값

지름 **53 mm**, 높이 **134 mm** (사람이 잰 값, `config/products.toml`의 `narangd_cider`)

## 촬영 계획 (`orbit_plan/`)

계획 `6cc122ad`, 고도 60/50/40도에서 32/36곳. 로봇 반대편(방위 0도 근처) 4곳은 충돌·도달 불가로 빠졌다.
계획은 만들 때의 URDF에 묶여 있어 다른 컴퓨터에서는 거부되므로 **기록용**이다.

## 병합 (`merge/`)

회전체 병합(`--method round`)이다. 두 스캔의 높이가 4.0 mm 달라 병합이 거부되어, `--allow-mismatch`로 만들었다.
파일: `mesh.ply`(닫힌 회전체), `cloud.ply`(두 스캔의 관측점), `profile.csv`(높이별 반지름), `summary.json`.

| 항목 | 결과 | 실측 |
|---|---|---|
| 높이 | 134.6 mm (정방향 132.6 / 뒤집음 136.5) | 134 mm |
| 몸통 지름 (높이 30~70% 중앙값) | 54.8 mm | 53 mm |
| 최대 지름 | 55.6 mm | 53 mm |
| 부피 | 315.8 cm³ | 원통으로 계산 295.6 cm³ |
| 두 스캔 반지름 차이 (중앙값 / 90%) | 0.4 / 2.4 mm | |
| 끝면 | 윗면 평평, 바닥 노이즈로 평평 처리 | 뚜껑 홈, 오목한 바닥 |

- **높이 차이의 원인: 금속 끝면.** 뚜껑은 가장자리 테두리가 뭉개져 낮게(132.6), 반짝이는 바닥은 위로 튀는 점 때문에
  높게(136.5) 잡혔다. 두 값의 평균은 실측과 0.6 mm 차이다.
- 끝면 모양은 찍혀 있다. 반지름별로 보면 뚜껑 홈은 최대 약 3.5 mm(실제보다 얕음), 바닥 돔은 가운데 약 9.5 mm다.
  그러나 방위별 차이가 크거나(바닥 2~5 mm) 기준에 못 미쳐 평평하게 처리했다. 무게중심 차이는 약 0.3 mm다.
- **지름 +1.8 mm는 대부분 회전체 병합의 추정 방식 때문이다.** 이 방식은 반지름을 바깥쪽 점으로 잡는다.
  같은 점에 원통을 맞춰 지름을 자유롭게 구하면(별도 분석, 코드는 미포함) 53.5 / 54.0 mm, test04 두 세션은 51.9 / 53.6 mm로 평균 +0.25 mm다.

## 무게중심 (`mass_center/`)

`merge/mesh.ply` 안을 균일 밀도로 보면 바닥에서 **67.4 mm**(높이 134.6 mm의 50.1%), 축 위다.
부피 315.8 cm³. 끝면을 평평하게 처리한 메시라 실제 캔(뚜껑 홈, 오목한 바닥)과는 약 0.3 mm 다를 수 있다.
`can_marker.ply`는 무게중심의 5 mm 구다.

## 그립 포인트 (`grip_point/`)

RG2 데이터시트(v1.8) 값과 `config/scan.toml`의 `[gripper]`로 계산했다. 상품 좌표(바닥 중심, z 위), mm.
그립 포인트는 패드 중심이다.

| 파일 | 방식 | 그립 포인트 | CM 대비 | 잡는 폭 | 벌림 | 손가락 들어가는 깊이 |
|---|---|---|---|---|---|---|
| `front.json` | 정면 수평 (−x로 접근, y로 닫음) | (0, 0, **72.4**) | +5.0 | 55.0 | 65.1 | 42.4 |
| `top.json` | 위에서 수직 (−z로 접근, x로 닫음) | (0, 0, **116.7**) | +49.3 | 55.0 | 65.0 | 32.8 |

- 둘 다 가능하다. 기본 탐색(정면 우선)은 정면 수평을 고른다.
- 정면 수평의 깊이 42.4 mm는 데이터시트 한계(폭 55 mm에서 약 44.5 mm)에 가깝다.
- 메시 지름이 실측보다 약 2 mm 커서 폭·벌림도 그만큼 크게 나온다. 벌리는 쪽이라 안전한 방향이다.

## 카메라 보정

`config/camera_correction_can.json`: 테이블 평면으로 추정한 카메라 TF 임시 보정(`product-scan-correct`).
정방향으로 추정하고 뒤집은 세션으로 검증했다. 시점별 테이블 높이 범위 30 → 2.7~2.8 mm.
이 파일에 적힌 촬영에만 적용된다.

## 다시 실행

`product_scan_3d` 폴더에서 실행한다. 결과는 새 폴더(`data/`, git 제외)에 저장된다.

```bash
.venv/bin/product-scan merge --method round --allow-mismatch --config config/scan.toml \
  --up results/can_20261202/raw/can_up --down results/can_20261202/raw/can_down --output data/can_round \
  --camera-correction-up config/camera_correction_can.json --camera-correction-down config/camera_correction_can.json

.venv/bin/python -m product_scan.mass_center --mesh results/can_20261202/merge/mesh.ply --output data/can_cm.json
.venv/bin/python -m product_scan.grip_point --mesh results/can_20261202/merge/mesh.ply --id narangd_cider --front-only --output data/can_front.json
.venv/bin/python -m product_scan.grip_point --mesh results/can_20261202/merge/mesh.ply --id narangd_cider --top-only --output data/can_top.json
```

**파지·로봇 이동에 사용하지 않는다.** 카메라 보정은 임시이며 hand-eye 캘리브레이션을 대신하지 않는다.
