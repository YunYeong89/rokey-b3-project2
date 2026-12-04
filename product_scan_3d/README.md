# 상품 3D 스캔 (자동 교시 · Point Cloud · Mesh)

M0609 + RealSense D435로 상품을 여러 방향에서 촬영해 Point Cloud와 Mesh를 만든다.
**독립 패키지**이며 다른 폴더의 파일을 읽거나 바꾸지 않는다. 픽앤플레이스 `supervisor`(브랜치 `package`)가 쓸 수 있는
스캔 액션 서버와, 그쪽에 적용할 수정안을 준비해 두었다([supervisor 연결](docs/supervisor-integration.md)). 수정안은 아직 적용되지 않았다.

## 구성

| 기능 | 코드 | 설명 |
|---|---|---|
| 자동 교시(궤도 스캔) | `product_scan/orbit*.py` | [docs/orbit-scan.md](docs/orbit-scan.md) |
| supervisor용 스캔 액션 서버, 스캔 뒤 자동 처리 | `scan_node.py`, `scan_job.py`, `scan_process.py`, `interfaces/` | [docs/supervisor-integration.md](docs/supervisor-integration.md) |
| 음성 스캔(supervisor 명령만 보냄): 관찰·상품명 확인·잰 위치 둘레 계획 | `voice_command.py`, `zone.py`, `naming.py`, `voice_io.py`, `wake_match.py` | [docs/voice-scan.md](docs/voice-scan.md) |
| 수동 교시 촬영 | `capture.py`, `session.py` | [docs/scan-and-mesh.md](docs/scan-and-mesh.md) |
| Point Cloud (테이블·로봇 제거, 정합) | `table.py`, `robot_filter.py`, `reconstruction.py`, `planar.py`, `surface.py`, `viewer.py` | 같은 문서 |
| Mesh (병합) | `surface_merge.py`(관측 표면), `merge.py`(회전체), `product_model.py`(실측 기준 모델) | 같은 문서 |
| RGB-D | `rgbd*.py`, `image_fusion.py` | [docs/rgbd-scan.md](docs/rgbd-scan.md) |
| 카메라 TF 임시 보정 | `calibration.py`, `correction.py` | [docs/scan-and-mesh.md](docs/scan-and-mesh.md) |
| 카메라 장착 보정(시점 정합) | `view_registration.py` | [docs/view-registration.md](docs/view-registration.md) |
| Hand-eye 결과로 카메라 보정 | `hand_eye.py` | [docs/hand-eye.md](docs/hand-eye.md) |
| 그립 포인트(잡는 위치) | `grip_point.py` | [docs/grip-point.md](docs/grip-point.md) |
| 무게중심 | `mass_center.py` | [docs/mass-center.md](docs/mass-center.md) |
| 상품 치수·DB·파지 후보 | `catalog.py`, `database.py`, `grasp.py` | [docs/front-view-grasp.md](docs/front-view-grasp.md) |
| test04 실측값과 결과 | `results/test04/` | [results/test04/README.md](results/test04/README.md) |
| 자동 교시 실물 촬영: 캔 | `results/can_20261202/` | [README](results/can_20261202/README.md) |
| 자동 교시 실물 촬영: 빼빼로 | `results/pepero_20261202/` | [README](results/pepero_20261202/README.md) |
| 자동 교시 실물 촬영: 신라면 작은컵 | `results/shin_ramen_sc_20261202/` | [README](results/shin_ramen_sc_20261202/README.md) |
| 자동 교시 실물 촬영: 코카콜라 큰 캔 | `results/coke_bc_20261203/` | [README](results/coke_bc_20261203/README.md) |

## 설치와 테스트

Python 3.11 이상. 아래 명령은 이 폴더에서 실행한다. 테스트는 ROS와 로봇이 필요 없다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[mesh,orbit,rgbd,test]"
.venv/bin/python -m pytest -q
```

촬영과 이동에는 ROS 2 Jazzy와 Doosan·RealSense 드라이버가 추가로 필요하다.

## 검증 상태

- 자동 교시: 두산 가상 컨트롤러에서 캔 계획 34곳을 완주했다. 이후 **실물 로봇과 RealSense D435i**로
  캔(32곳 × 정방향·뒤집음), 빼빼로(28곳 × 2), 신라면 작은컵(32곳 × 2), 코카콜라 큰 캔(32곳 × 2)을
  촬영했다(2026-12-02~03, `results/`).
- `orbit_cli run`은 기본이 dry-run이다. 실물은 확인 문구와 이동마다 Enter가 필요하다.
  케이블·주변 설비·사람은 검사하지 않으며 비상정지를 대신하지 않는다.
- Mesh 치수: 카메라 TF에 약 20 mm·1도 오차가 있어 임시 보정을 사용했다. 로봇 이동에 쓰지 않는다.
- 실측과 비교(치수를 자유롭게 맞춘 별도 분석, 코드는 미포함): 캔 지름 평균 +0.25 mm. 회전체 병합은 추정 방식 때문에 약 +1.8 mm.
  금속 끝면(뚜껑 홈, 오목한 바닥)은 정확히 잡히지 않는다. 빼빼로는 카탈로그보다 가로 +2.6, 두께 +4.3 mm로
  재지는데, 카탈로그 값을 다시 확인하는 중이다.
- RGB-D 기능은 단위 테스트만 했고 실제 카메라로 검증하지 않았다.

## 연동 지점

supervisor 연결은 [docs/supervisor-integration.md](docs/supervisor-integration.md)(액션 `product_scan`, `rokey_interfaces/ProductScan`).

- 입력: `config/products.toml`(상품 치수, **mm**), `config/scan.toml`(촬영 영역, **m**)
- 출력: `cloud.ply`, `mesh.ply`(**m**), `summary.json`. 세션은 `session.json` + `view-*.npz`
- 좌표: 세션의 점은 카메라 좌표이고 `base_from_camera`가 BASE 변환이다. 병합 결과의 좌표는 방식마다 다르다.
- 로봇 이동은 관절 각도(**deg**) MoveJ이며 `pickplace_LLM`의 제어 코드를 사용하지 않는다. 동시에 실행하지 않는다
  (supervisor를 거치면 한 번에 한 작업만 실행된다).
