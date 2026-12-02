# test04 (나랑드 사이다 캔) 실측값과 결과

세션: `test4_scan`(정방향 21장), `test4_1_scan`(뒤집음 19장). 2026-11-30 촬영.
원본 촬영은 `raw/`에 있다(40장, 33 MB). 각 파일에는 카메라 좌표 점군, BASE 변환, 시각, 프레임 이름만 있고 이미지는 없다.

## 실측값

지름 **53 mm**, 높이 **134 mm** (사람이 잰 값, `config/products.toml`)

## 결과 비교

| 방식 | 지름(폭) | 높이 | 부피 | 상태 |
|---|---|---|---|---|
| 실측 | 53 mm | 134 mm | 원통으로 계산 295.6 cm³ | 기준 |
| `reference_model` | 53 mm | 134 mm | 295.5 cm³ | **실측값을 넣은 원통**. 측정 결과가 아님 |
| `round_merge_unverified` | 최대 55.2 mm | 132.1 mm (130.9 / 133.4) | 307.6 cm³ | 두 스캔 불일치로 **거부**, 강제 생성 |
| `surface_merge` | 78.9 × 64.8 mm | 146.0 mm | 없음(열린 메시) | 잡음 포함, 끊긴 표면 16조각 |

- `reference_model`: 관측점과 모델의 거리 p90 4.9 mm, 허용 6 mm 안의 점 93.6%. 축 회전각은 정하지 못함.
- `round_merge_unverified`: 높이 2.5 mm, 반지름 중앙값 0.9 mm·p90 3.9 mm 차이. 실측보다 지름 +2.2 mm, 높이 -1.9 mm.
  이후 추가한 끝면 오목함 처리 전의 결과다.
- `surface_merge`: 두 스캔의 겹침 0.70 / 0.78, 회전각 미정. 폭과 높이는 튀는 점을 포함한 범위다.

## 무게중심 (`mass_center/`)

실측 기준 모델에 균일 밀도를 가정하면 바닥에서 **67.0 mm**(높이의 50%)이다. 실측 치수로 만든 원통의
정중앙이므로 측정값이 아니며, 실물의 무게중심과 비교하지 않았다. 좌표는 촬영 당시 BASE 기준이고 카메라 TF 오차를
포함하므로 로봇 이동에 쓰지 않는다.

## 그립 포인트 (`grip_point/`)

RG2 데이터시트(v1.8) 값과 손가락 여유 2 mm로 계산했다. 상품 좌표(바닥 중심, x 정면, z 위), mm.

| 입력 | 방식 | 그립 포인트 높이 | CM | 잡는 폭 | 손가락이 들어가는 깊이 / 한계 |
|---|---|---|---|---|---|
| 실측 치수 53 × 134 | 정면 수평 | 72.0 | 67.0 | 53.0 | 41.4 / 45.1 |
| 회전체 병합(미검증) | 정면 수평 | 70.8 | 65.8 | 54.9 | 42.4 / 44.5 |

손가락 한계는 데이터시트 그래프를 눈으로 읽은 값(약 ±1 mm)이라 여유가 작다. 실물로 확인하지 않았다.

## 원인과 주의

- 정방향 세션의 가장 낮은 촬영 각도가 38도라 아래 옆면의 점이 부족했던 것이 주된 원인으로 **추정**된다.
- 뒤집힌 세션의 윗면은 노이즈가 크다(방위별 산포 3.35 mm, 비교한 다른 세 세션 0.24~0.69 mm).
- 두 세션에 같은 카메라 TF 임시 보정(`config/camera_correction_test4.json`)을 사용했다. 공통 오차는 드러나지 않는다.
  이 보정은 기록된 촬영 파일에만 쓸 수 있다.
- **파지·로봇 이동·치수 측정에 사용하지 않는다.**

## orbit_plan

이 캔의 치수로 만든 자동 교시 계획(고도 60/50/40도, 34/36곳). 촬영 결과가 아니다.
계획은 만들 때의 URDF에 묶여 있어 다른 컴퓨터에서는 거부되므로 **기록용**이다. 실행하려면 다시 계획한다.

## 다시 실행

`product_scan_3d` 폴더에서 실행한다. 결과는 새 폴더(`data/`, git 제외)에 저장된다.

```bash
# 실측 기준 모델
.venv/bin/product-scan merge --method model --product narangd_cider --config config/scan.toml \
  --up results/test04/raw/test4_scan --down results/test04/raw/test4_1_scan --output data/test04_model \
  --camera-correction-up config/camera_correction_test4.json --camera-correction-down config/camera_correction_test4.json

# 회전체 병합 (불일치를 무시한 확인용)
.venv/bin/product-scan merge --method round --allow-mismatch --config config/scan.toml \
  --up results/test04/raw/test4_scan --down results/test04/raw/test4_1_scan --output data/test04_round \
  --camera-correction-up config/camera_correction_test4.json --camera-correction-down config/camera_correction_test4.json
```
