# 신라면 작은컵 자동 교시 스캔 (2026-12-02)

자동 교시(`orbit_cli run`)로 실물 로봇과 RealSense D435i에서 촬영했다.
세션: `shin_ramen_sc_up`(정방향 32장, 18:18~18:26), `shin_ramen_sc_down`(뒤집음 32장, 18:29~18:35). 원본은 `raw/`(68 MB).

## 실측값

카탈로그 `shin_ramen_sc`(cup): 윗지름 **100**, 밑지름 **70**, 높이 **110 mm**. 원뿔대로 계산한 부피 630.7 cm³.

## 촬영 계획 (`orbit_plan/`)

`orbit_cli plan --product shin_ramen_sc`로 만든 계획 `ffa7dec2`(원통 지름 100 mm), 32/36곳.
고도 40도의 방위 0, 30, 180, 330도는 도달 불가로 빠졌다. 기록용이며 다른 URDF에서는 거부된다.

## 병합 (`merge/`)

회전체 병합(`--method round`). **두 스캔이 일치해 `--allow-mismatch` 없이 통과했다.**

| 항목 | 결과 | 실측 |
|---|---|---|
| 높이 | 108.2 mm (정방향 108.8 / 뒤집음 107.6) | 110 mm |
| 윗지름(최대) | 101.0 mm | 100 mm |
| 밑지름 | 71.1 mm | 70 mm |
| 두 스캔 반지름 차이 (중앙값 / 90%) | 0.3 / 0.8 mm | |
| 진원도 (정방향 / 뒤집음) | 0.5 / 0.5 mm | |
| 끝면 | 윗면 오목 2.6 mm, 바닥 오목 9.5 mm | |
| 부피 | 587.2 cm³ (끝면 오목함 34.4 cm³ 제외) | 원뿔대 630.7 cm³ |

- 지름은 회전체 병합의 바깥 띠 추정 때문에 약 1 mm 크게 나온다(캔과 같은 경향).
- 종이 컵이라 캔과 달리 끝면의 오목함이 잡혔다.

## 무게중심 (`mass_center/`)

`merge/mesh.ply` 안을 균일 밀도로 보면 바닥에서 **60.9 mm**(높이의 56.2%), 축 위다. 위가 넓은 컵이라 중앙보다 높다.
실제 내용물(면, 스프, 빈 공간)의 분포는 반영하지 않았다.

## 그립 포인트 (`grip_point/`)

| 파일 | 방식 | 결과 | 이유 |
|---|---|---|---|
| `front.json` | 정면 수평 | **잡을 곳 없음** | 대부분의 높이에서 접촉점이 손가락보다 깊음(46), 패드가 옆면에 다 닿지 않음(10), 너무 넓음(4), 옆면이 기울어짐(3) |
| `top.json` | 위에서 수직 | **잡을 곳 없음** | 앞뒤로 너무 두꺼움: 윗지름 101 mm + 여유 10 mm가 최대 벌림 110 mm를 넘음 |

RG2(최대 벌림 110 mm, 손가락 깊이 약 50 mm)로는 이 컵을 정면이나 위에서 잡을 수 없다.
가장자리(립)를 잡거나 다른 손가락·그리퍼가 필요하다.

## 카메라 보정

`config/camera_correction_shin_ramen_sc.json`: 테이블 평면으로 추정한 카메라 TF 임시 보정(`product-scan-correct`).
정방향으로 추정, 뒤집은 세션으로 검증. 시점별 테이블 높이 범위 35.4 → 2.1~2.2 mm.

## 다시 실행

`product_scan_3d` 폴더에서 실행한다. 결과는 새 폴더(`data/`, git 제외)에 저장된다.

```bash
.venv/bin/product-scan merge --method round --config config/scan.toml \
  --up results/shin_ramen_sc_20261202/raw/shin_ramen_sc_up --down results/shin_ramen_sc_20261202/raw/shin_ramen_sc_down \
  --output data/shin_ramen_sc_round \
  --camera-correction-up config/camera_correction_shin_ramen_sc.json --camera-correction-down config/camera_correction_shin_ramen_sc.json

.venv/bin/python -m product_scan.mass_center --mesh results/shin_ramen_sc_20261202/merge/mesh.ply --output data/shin_ramen_sc_cm.json
.venv/bin/python -m product_scan.grip_point --mesh results/shin_ramen_sc_20261202/merge/mesh.ply --id shin_ramen_sc --front-only --output data/shin_ramen_sc_front.json
.venv/bin/python -m product_scan.grip_point --mesh results/shin_ramen_sc_20261202/merge/mesh.ply --id shin_ramen_sc --top-only --output data/shin_ramen_sc_top.json
```

**파지·로봇 이동에 사용하지 않는다.**
