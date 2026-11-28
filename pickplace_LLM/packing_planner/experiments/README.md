# 기준 성능 실험: 프롬프트만 쓴 LLM 포장 순서

코드의 확인 · 대체(fallback) 없이, **LLM 이 낸 원본 순서**가 사람이 정한 순서 쌍(must_before)을 얼마나 지키는지 잽니다.
모든 명령은 `pickplace_LLM` 폴더에서 실행합니다.

## 순서
1. **시험지 검수** — `test_baskets.jsonl` (지금은 `"검수 전"` 초안). 표로 보려면 `test_baskets_review.md`.
   고친 뒤 `python3 -m packing_planner.experiments.baskets check` → `... baskets review` (표 다시 만들기), 맨 위 `_meta.status` 를 `"검수 완료"` 로.
2. **두 번째 사람** — `test_baskets_blank.jsonl` 의 `must_before` 를 첫 번째 답을 보지 않고 채움 (평가 때 일치율 계산).
3. **실행** — `python3 -m packing_planner.experiments.run_baseline` (호출 수 · 예상 비용을 보여 주고 확인). 일부만: `--limit 3`
3-1. 일부만 고르기: `--per-difficulty 1` (난이도마다 1개), `--ids medium_04 conflict_01` (직접 고르기), `--limit N` (앞에서 N개)
4. **평가** — `python3 -m packing_planner.experiments.evaluate packing_planner/experiments/results/baseline_<날짜>` → `report.html`, `details.html` (바구니별 결과), `summary.csv`

## 파일
| 파일 | 내용 |
|---|---|
| `test_baskets.jsonl` | 시험지 30개 (쉬움 8 · 보통 10 · 충돌 7 · 많음 3 · 새 상품 2). `must_before [a, b]` = a 전부가 b 전부보다 먼저, `free` = 채점 안 함 |
| `test_baskets_blank.jsonl` | 두 번째 사람용 (must_before · free · note 비움). 다시 만들면 내용이 지워지므로 `baskets blank` 는 `--force` 가 있어야 덮어씀 |
| `products_extra.json` | 실험 전용 새 상품 `water_2l`, `glass_bottle` (products.json 은 그대로) |
| `../prompts/baseline/` | 조건 A 이름만 · B 속성 + 목표 · C 속성 + 규칙 8개 (C 는 `prompts/system_ko.txt` 를 고정 복사) |
| `run_baseline.py` | 호출 → `results/baseline_<날짜>/raw.jsonl` (원본 응답 · 시간 · 토큰), `config.json` (설정 · 지시문 해시) |
| `evaluate.py` | 형식 오류율 · 쌍 위반율 · 통과율(난이도별) · 일관성 · 입력 순서 민감도 · 사람 일치율 · 실패 사례 |

## 배치 시뮬레이터
`python3 -m packing_planner.experiments.simulate <실험 폴더> [<실험 폴더> ...] [--bag 320 260]` → `sim.html` (위에서 본 배치 그림), `sim.csv`.
실제 로봇 코드(prepare_basket · place_in_basket · basket.py)로 가상 봉투에 넣어 보고, 못 넣은 상품 · packing 속성 기준 배치 문제를 셉니다 (API 호출 없음).

### RViz 로 보기 — 맥북 (cobot2_ws 없이)
rokey-b3-project1 의 `cobot-native` conda 환경(RoboStack ROS 2 Jazzy: rviz2 · rclpy)을 씁니다. 없으면 `conda env create -f rokey-b3-project1/ws_cobot_pjt/native/environment.yml`.
```bash
packing_planner/experiments/rviz/run_mac.sh --basket s_conflict_04 --strategy 무게순 --bag 320 260
packing_planner/experiments/rviz/run_mac.sh --seq "cola,cola,snack_bag,egg_pack"
```
로봇 모델(m0609 + RG2, 대기 자세)과 봉투 · 상품 마커가 같이 뜹니다. `--arm-pose basket` = 봉투 촬영 자세, `--no-robot` = 마커만.
순서: ① 로봇 URDF (처음 한 번, `make_robot_urdf.py` — rokey-b3-project1 의 xacro · 메시를 Docker 없이 풂, `pip install xacro` 필요, 소스 위치는 `--src` / `COBOT_RG2_SRC`)
② 배치 계산 (numpy · scipy · cv2 가 있는 `python3`, 다르면 `SIM_PYTHON=...`) ③ robot_state_publisher + RViz ④ 마커 · 관절 발행. Ctrl+C 로 전부 닫힘.
로봇 모델은 project1 의 `my_m0609_rg2.urdf.xacro` (카메라 브래킷 없는 버전). URDF 를 다시 만들려면 `rviz/.cache/rsp.yaml` 을 지우고 실행.

### RViz 로 보기 — 로봇 PC (ROS 2)
```bash
source ~/cobot2_ws/install/setup.bash
ros2 launch m0609_rg2_bringup bringup.launch.py mode:=virtual          # (선택) 로봇 모델도 같이
cd ~/corecode/pickplace_LLM
python3 -m packing_planner.experiments.sim_rviz --seq "cola,cola,snack_bag,egg_pack"
python3 -m packing_planner.experiments.sim_rviz --basket s_conflict_04 --strategy 무게순
python3 -m packing_planner.experiments.sim_rviz --basket s_conflict_04 --strategy C --run <실험 결과 폴더>
```
RViz: Fixed Frame `base_link` (다르면 `--frame`) → Add → By topic → `/packing_sim/markers`.
상품이 넣는 순서대로 하나씩 나타남 (`--interval` 초). 청록 = 바닥, 진한 청록 = 다른 상품 위, 빨강 = 배치 문제, 봉투 옆 빨간 글자 = 못 넣은 상품.
봉투 선: 회색 = 바닥 · 최대 높이, 주황 = 평소 채우는 높이. 팔은 움직이지 않음 (배치만). `--bag 320 260`, `--fragile-top-max 0` 으로 조건 바꾸기.
실험 결과 폴더는 git 에 없으므로 LLM 순서(A · B · C)를 보려면 결과 폴더를 로봇 PC 로 복사해서 `--run` 으로.

## 기본 격자
- 원래 입력 순서: 바구니 × 조건 3 × temperature (0, 0.7) × 반복 5
- 섞은 입력 순서: 바구니 × 조건 3 × 섞기 3가지 × 1회 (temperature 0) — 원래 순서의 첫 반복과 비교
- 전체 30바구니면 1,170 호출. 같은 `--out` 으로 다시 돌리면 끝난 호출은 건너뜀
- 비용은 `run_baseline.PRICES` 의 공개 단가로 계산한 **추정치**
