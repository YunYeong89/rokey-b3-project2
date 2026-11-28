#!/bin/bash
# 맥북에서 RViz 로 배치 시뮬레이션 보기 — cobot2_ws 없이, rokey-b3-project1 의 cobot-native conda 환경(rviz2 · rclpy) 사용
#
#   packing_planner/experiments/rviz/run_mac.sh --basket s_conflict_04 --strategy 무게순
#   packing_planner/experiments/rviz/run_mac.sh --seq "cola,cola,snack_bag,egg_pack" --bag 320 260
#   (옵션은 python3 -m packing_planner.experiments.sim_rviz 와 같음. 로봇 모델은 안 뜸 — 봉투 · 상품 마커만)
#
#   ① 배치 계산 → .cache/frames.json   (SIM_PYTHON: numpy · scipy · cv2 가 있는 파이썬, 기본 python3)
#   ② rviz2 -d .cache/packing_sim.rviz  (cobot-native 환경, Fixed Frame = world)
#   ③ 마커 발행                         (cobot-native 환경의 파이썬, 로봇 코드 없이)
#   Ctrl+C → 발행 멈추고 RViz 도 닫음
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"          # pickplace_LLM
CACHE="$HERE/.cache"
ENV_NAME="${COBOT_NATIVE_ENV:-cobot-native}"
mkdir -p "$CACHE"
cd "$ROOT"

"${SIM_PYTHON:-python3}" -m packing_planner.experiments.sim_rviz "$@" \
    --export "$CACHE/frames.json" --rviz-config "$CACHE/packing_sim.rviz"

set +eu                                         # conda 활성화 스크립트는 nounset · errexit 에 안전하지 않음
eval "$("${CONDA_EXE:-conda}" shell.bash hook)"
conda activate "$ENV_NAME" || { echo "conda 환경 $ENV_NAME 이 없습니다 (rokey-b3-project1/ws_cobot_pjt/native/environment.yml)"; exit 1; }
set -eu
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # 같은 네트워크의 다른 ROS 와 섞이지 않게 (Jazzy)
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}"

rviz2 -d "$CACHE/packing_sim.rviz" >"$CACHE/rviz.log" 2>&1 &
RVIZ=$!
trap 'kill $RVIZ 2>/dev/null || true' EXIT
python -m packing_planner.experiments.sim_rviz --play "$CACHE/frames.json" --world-tf "$@"
