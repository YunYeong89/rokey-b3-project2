# 그립 포인트 (잡는 위치)

메시와 무게중심(균일 밀도)으로 **패드 중심을 둘 위치**를 정해 딕셔너리(mm)로 낸다. 로봇을 움직이지 않는다.

## 좌표

상품이 세워져 있다고 보고, **바닥 중심이 원점, z 위, x 정면(손님 쪽), y 좌우**이다.

| `grasp` | 다가가는 방향 | 손가락이 닫히는 방향 |
|---|---|---|
| `front_horizontal` | 정면에서 (−x) | 좌우 (y) |
| `top_vertical` | 위에서 (−z) | 앞뒤 (x) |
| `none` | 잡을 곳 없음 | - |

## 탐색 순서

1. **정면 집기:** CM + `--above-mm`(기본 5 mm)부터 위로 1 mm씩 올라가며 처음 조건을 만족하는 높이
2. 없으면 그 아래로 **CM − `--below-mm`(기본 15 mm)까지만**. 결과에 `side_of_cm: "below"`로 남는다
3. 정면 집기가 안 되면 **위에서 집기:** 윗면에서 3 mm 아래부터 패드 길이만큼을 앞뒤로 잡는다
4. 둘 다 안 되면 `grasp: "none"`과 높이별 거부 이유

## 잡을 수 있는 조건

그리퍼 값은 `config/scan.toml`의 `[gripper]`를 읽는다.
`model = "rg2"`이면 RG2 데이터시트(v1.8)의 **폭별 최대 물체 높이 곡선**을 손가락 길이 제한으로 함께 쓴다
(폭 10 mm에서 64 mm, 100 mm에서 36.5 mm, 그래프에서 읽은 값으로 약 ±1 mm).

- 너비 + 양쪽 `open_margin_m`이 `max_open_m` 이하
- 패드가 닿는 구간 전체가 옆면 위에 있음. 정면 집기에서 패드의 **세로 길이는 `pad_width_m`**,
  위에서 집기에서는 `pad_length_m`이다
- 그 구간의 너비 변화가 `contact_gap_m`의 2배 이하 (경사·립·요철 제외)
- 손가락이 접촉점까지 닿음: 들어가는 깊이 ≤ min(`finger_reach_m`, RG2 곡선) − `palm_margin_m`
- 패드 아래 끝이 바닥에서 `floor_margin_m` 이상

평평한 옆면은 패드 전체가 닿는 **가장 앞쪽**, 둥근 옆면은 **가장 바깥 점(지름선)** 을 잡는다.

## 사용

`product_scan_3d` 폴더에서 실행한다.

```bash
.venv/bin/python -m product_scan.grip_point --product narangd_cider
```

```bash
.venv/bin/python -m product_scan.grip_point --mesh results/test04/round_merge_unverified/mesh.ply --id narangd_cider --output can_grip.json
```

메시의 정면이 +x가 아니면 `--front`, 위가 +z가 아니면 `--up`으로 메시 좌표의 방향을 준다.
`--front-only`는 위에서 집기를 시도하지 않고, `--top-only`는 위에서 집기만 계산한다(둘 다 보고 싶을 때 각각 실행).
결과의 `product_frame_in_mesh`로 메시 좌표로 되돌릴 수 있다.

## 검사하지 않는 것

매대 높이와 앞뒤 공간, 옆 상품, 그리퍼 몸체, 로봇 도달, 손목 자세, 파지력과 미끄러짐.
위에서 집기는 상품 앞뒤에 손가락이 들어갈 공간이 있어야 한다. 이 판단은 집기 쪽 코드가 한다.
