# 메시로 무게중심 계산

메시에는 질량 정보가 없다. **질량이 어떻게 분포하는지 가정한 값**이며 실측이 아니다. 로봇을 움직이지 않는다.

명령은 `product_scan_3d` 폴더에서 실행한다. 두 번째 명령의 채움 비율과 질량은 예시이다.

| `--model` | 가정 | 쓰는 경우 |
|---|---|---|
| `solid` (기본) | 속이 꽉 찬 균일 밀도 | 내용물이 가득 찬 상품 |
| `shell` | 두께가 일정한 얇은 껍데기 | 빈 용기 |
| `container` | 껍데기 + 일정 높이까지 찬 내용물 | 덜 찬 음료, 컵라면 |

```bash
.venv/bin/python -m product_scan.mass_center --mesh results/test04/reference_model/model_mesh.ply --output can_com.json --marker can_com.ply
```

```bash
.venv/bin/python -m product_scan.mass_center --mesh results/test04/reference_model/model_mesh.ply --model container --fill 0.3 --shell-g 10 --content-g 60
```

- `--fill`은 바깥 높이에 대한 내용물 높이 비율(0~1), `--shell-g`/`--content-g`는 저울로 잰 질량이다.
- 결과 `centre_of_mass_m`은 **메시와 같은 좌표계(m)** 이다. 병합 방식마다 좌표계가 다르다.
- `height_above_bottom_m`은 `--up`(기본 +Z) 방향의 바닥부터의 높이다.
- `--marker`는 그 위치에 지름 5 mm 공을 만든다. CloudCompare에서 메시와 함께 연다.

열린 메시, 조각이 여럿인 메시, 면 방향이 뒤섞인 메시는 안쪽을 정할 수 없어 거부한다.
`--allow-hull`은 볼록 껍질로 대신하는 거친 추정이며 결과의 `notes`에 남는다.

## 한계

- 회전체·원통 메시는 중심이 **항상 축 위**에 나온다. 한쪽으로 치우친 무게는 찾을 수 없다.
- 메시의 치수 오차와 튀는 점이 그대로 반영된다. 자기 교차는 검사하지 않는다.
- 벽 두께, 뚜껑, 포장 안의 공기, 기울였을 때 움직이는 액체는 반영하지 않는다.
- 파지에 쓰기 전에 실물의 무게중심(받침점 균형이나 힘 센서)과 비교한다.
