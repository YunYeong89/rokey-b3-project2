# 코카콜라 큰 캔 자동 교시 스캔 (2026-12-03)

자동 교시(`orbit_cli run`)로 실물 로봇과 RealSense D435i에서 촬영했다.
세션: `coke_bc_up`(정방향 32장, 11:28~11:34), `coke_bc_down`(뒤집음 32장, 11:37~11:43). 원본은 `raw/`(70 MB).

## 실측값

카탈로그 `coke_bc`(can): 지름 **66**, 높이 **124 mm**. 원통으로 계산한 부피 424.2 cm³.

## 촬영 계획 (`orbit_plan/`)

`orbit_cli plan --product coke_bc`로 만든 계획 `66376d6c`, 32/36곳. 로봇 반대편 4곳(고도 50도 방위 0도, 고도 40도 방위
0·30·330도)은 충돌·도달 불가로 빠졌다. 기록용이며 다른 URDF에서는 거부된다.

## 촬영 문제: 테이블 쪽 벽이 안쪽으로 찍힘

두 스캔 모두 **로봇 왼쪽(+Y)에서 본 시점**이 테이블 가까운 10~50 mm 높이의 벽을 8~10 mm 안쪽에 찍었다
(반지름 24~26 mm, 실제 약 33 mm). 반대쪽(−Y) 시점은 1~2 mm 안쪽, 위쪽 벽은 모든 시점에서 정상이다.
캔을 뒤집어도 같은 +Y 쪽에서 생겨 캔이 아니라 **주변 환경(반사 등)** 때문으로 보인다. 원인은 확인하지 못했다.
전날 찍은 나랑드 캔과 신라면 컵에는 이런 차이가 없었다.

## 병합 (`merge/`)

회전체 병합. 두 스캔이 같은 쪽(각자 테이블 쪽)을 좁게 재서 "뒤집지 않은 것 같다"로 거부되었다.
실제로 뒤집어 찍었으므로 `--assume-flipped --allow-mismatch`로 만들었다. 이 사실은 `summary.json`의 `problems`에 남아 있다.
각 스캔은 자기 테이블에서 먼 쪽을 더 믿고 평균하므로, 이 공통 오차는 대부분 상쇄된다.

| 항목 | 결과 | 실측 |
|---|---|---|
| 높이 | 124.3 mm (정방향 124.2 / 뒤집음 124.4) | 124 mm |
| 몸통 지름 | 64~67.5 mm (높이 60 mm 근처 64.1로 약간 좁음) | 66 mm |
| 최대 지름 | 67.5 mm | |
| 바닥 / 윗면 지름 | 57.3 / 56.1 mm (좁아지는 바닥과 목) | |
| 두 스캔 반지름 차이 (중앙값 / 90%) | 2.0 / 2.8 mm (허용 1.5 mm 초과) | |
| 끝면 | 바닥 오목, 윗면 평평 | |
| 부피 | 406.9 cm³ | 원통 424.2 cm³ |

## 무게중심 (`mass_center/`)

균일 밀도로 보면 바닥에서 **62.5 mm**(높이의 50.3%), 축 위다.

## 그립 포인트 (`grip_point/`)

| 파일 | 방식 | 결과 | 이유 |
|---|---|---|---|
| `front.json` | 정면 수평 | **잡을 곳 없음** | 손가락이 짧다. 지름 66 mm면 패드 중심까지 47.9 mm 들어가야 하는데 RG2 한계는 약 41.8 mm |
| `top.json` | 위에서 수직 | **잡을 곳 없음** | 위쪽(목 부분)이 비스듬해 패드 아래가 고르지 않음 |

카탈로그 원통(`--product coke_bc`)으로 계산해도 정면은 같은 이유로 안 된다. 위에서는 목이 없는 원통이라 높이 106.1 mm에서
가능하다고 나오지만, 실제 캔에는 목이 있어 스캔 메시의 판정이 더 현실적이다.

## 카메라 보정

`config/camera_correction_coke_bc.json`: 테이블 평면으로 추정한 카메라 TF 임시 보정(`product-scan-correct`).
정방향으로 추정, 뒤집은 세션으로 검증. 시점별 테이블 높이 범위 36.4 → 2.9 mm.

## 다시 실행

`product_scan_3d` 폴더에서 실행한다. 결과는 새 폴더(`data/`, git 제외)에 저장된다.

```bash
.venv/bin/product-scan merge --method round --assume-flipped --allow-mismatch --config config/scan.toml \
  --up results/coke_bc_20261203/raw/coke_bc_up --down results/coke_bc_20261203/raw/coke_bc_down --output data/coke_bc_round \
  --camera-correction-up config/camera_correction_coke_bc.json --camera-correction-down config/camera_correction_coke_bc.json

.venv/bin/python -m product_scan.mass_center --mesh results/coke_bc_20261203/merge/mesh.ply --output data/coke_bc_cm.json
.venv/bin/python -m product_scan.grip_point --mesh results/coke_bc_20261203/merge/mesh.ply --id coke_bc --front-only --output data/coke_bc_front.json
.venv/bin/python -m product_scan.grip_point --mesh results/coke_bc_20261203/merge/mesh.ply --id coke_bc --top-only --output data/coke_bc_top.json
```

**파지·로봇 이동에 사용하지 않는다.**
