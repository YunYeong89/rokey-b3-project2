# sim — 로봇 없이 RViz 로 보는 시뮬레이션

| 하고 싶은 것 | 명령 (pickplace_LLM 폴더에서) |
|---|---|
| 실제 배치(선반 · 상자)로 시뮬레이션 (우분투 · ROS 2 Jazzy · `~/cobot2_ws`) | `sim/run_photo.sh --speed 2` |
| 주문 보내기 (다른 터미널) | `sim/order.sh 'cola=3,snack_bag=1'` |
| 충돌 검사 (RViz 없이) | `python3 sim/check_motion.py cola=3` |
| 움직임 양 재기 (거리 · 관절 · 시간) | `python3 sim/measure_motion.py cola=1` |
| **실제 로봇 놓기 코드**의 상자 벽 검사 | `python3 sim/check_real.py cola=1` |
| 맥북 전체 시험 (예전 가상 매대) | `sim/run_mac.sh` (README 12절) |

상자를 다른 자리에: `PHOTO_BAG=646,6 PHOTO_BAG_YAW=89.3 sim/run_photo.sh` (기본: 중심 (500, 6), 긴 쪽이 y)

| 파일 | 내용 |
|---|---|
| `photo_sim.py` | 시작점 — 상자 자리 · 크기, 정면 집기 등 시뮬레이션 설정 (`config.py` 는 바꾸지 않음) |
| `motion_plan.py` | 안 닿고 덜 움직이는 집기 · 옮기기 · 넣기 계획 (대각선 집기, 관절 경로, 콜라 3개 한 줄) |
| `planned_backend.py` | 계획대로 움직이는 가상 로봇 |
| `collision.py` | 로봇 메시 ↔ 선반 · 탁자 · 상자 · 상품 거리 |
| `virtual_realsense.py` | 가상 RealSense 화면 · 확인 결과 (결과 사진은 `out/`, git 제외) |
| `make_hand_profile.py` | 메시 → `pickplace_sam3/data/hand_profile.json` |
| `photo_layout.py` | 사진 3장에서 선반 · 상품 위치를 푼 계산 (상자 사진 3장을 더해 다듬은 값은 `fixed_shelf_photo.json` 에만 있음) |
| `images/` | 상자 위치 · 봉투 인식 그림 |

- 매대 상품 좌표는 사진 추정(오차 1~2cm)이라 **실제 팔에는 쓰지 않습니다**.
- 선반 · 탁자 피하기, 최소 움직임, 콜라 굴리기는 **시뮬레이션에만** 있습니다. 실제 코드에는 상자 벽 피하기(README 14절)와 봉투 인식(13절)이 있습니다.
- 셋째 콜라가 내려앉는 것은 물리 계산이 아니라 손으로 확인한 결과를 그대로 넣은 것입니다.
- 참치는 상자 벽에 안 닿고 넣는 방법을 아직 못 찾아 건너뜁니다 (시뮬레이션 계획 기준).
