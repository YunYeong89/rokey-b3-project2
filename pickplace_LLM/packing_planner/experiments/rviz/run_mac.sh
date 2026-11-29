#!/bin/bash
# 맥북에서 RViz 로 배치 시뮬레이션 보기 — cobot2_ws 없이, rokey-b3-project1 의 cobot-native conda 환경(rviz2 · rclpy) 사용
#
#   packing_planner/experiments/rviz/run_mac.sh --basket s_conflict_04 --strategy 무게순
#   packing_planner/experiments/rviz/run_mac.sh --seq "cola,cola,snack_bag,egg_pack" --bag 320 260 --arm-pose basket
#   (옵션은 python3 -m packing_planner.experiments.sim_rviz 와 같음 + --no-robot: 로봇 모델 없이 마커만)
#
#   ① 로봇 모델 URDF (make_robot_urdf.py, 처음 한 번 — xacro 필요: pip install xacro)
#   ② 배치 계산 → .cache/frames.json    (SIM_PYTHON: numpy · scipy · cv2 [+ xacro] 가 있는 파이썬, 기본 python3)
#   ③ robot_state_publisher + rviz2      (cobot-native 환경, Fixed Frame = world)
#   ④ 마커 · 관절 발행                   (cobot-native 환경의 파이썬, 로봇 코드 없이)
#   Ctrl+C → 전부 닫음
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"          # pickplace_LLM
CACHE="$HERE/.cache"
ENV_NAME="${COBOT_NATIVE_ENV:-cobot-native}"
PY="${SIM_PYTHON:-python3}"
mkdir -p "$CACHE"
cd "$ROOT"

ROBOT=1
ARGS=()
for a in "$@"; do
    if [[ "$a" == "--no-robot" ]]; then ROBOT=0; else ARGS+=("$a"); fi
done

if ((ROBOT)); then
    if [[ ! -f "$CACHE/rsp.yaml" ]]; then
        "$PY" "$HERE/make_robot_urdf.py" || { echo "⚠️ 로봇 모델을 만들지 못해 마커만 띄웁니다 (pip install xacro / --src)"; ROBOT=0; }
    fi
fi
EXTRA=(--export "$CACHE/frames.json" --rviz-config "$CACHE/packing_sim.rviz")
((ROBOT)) && EXTRA+=(--robot)
"$PY" -m packing_planner.experiments.sim_rviz "${ARGS[@]+${ARGS[@]}}" "${EXTRA[@]}"

set +eu                                         # conda 활성화 스크립트는 nounset · errexit 에 안전하지 않음
eval "$("${CONDA_EXE:-conda}" shell.bash hook)"
conda activate "$ENV_NAME" || { echo "conda 환경 $ENV_NAME 이 없습니다 (rokey-b3-project1/ws_cobot_pjt/native/environment.yml)"; exit 1; }
set -eu
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # 같은 네트워크의 다른 ROS 와 섞이지 않게 (Jazzy)
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}"

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null || true' EXIT
if ((ROBOT)); then
    "$CONDA_PREFIX/lib/robot_state_publisher/robot_state_publisher" --ros-args --params-file "$CACHE/rsp.yaml" \
        >"$CACHE/rsp.log" 2>&1 &
    PIDS+=($!)
fi
rviz2 -d "$CACHE/packing_sim.rviz" >"$CACHE/rviz.log" 2>&1 &
PIDS+=($!)
if ((ROBOT)); then
    python -m packing_planner.experiments.sim_rviz --play "$CACHE/frames.json" --robot-joints "$CACHE/robot_joints.json" \
        "${ARGS[@]+${ARGS[@]}}"
else
    python -m packing_planner.experiments.sim_rviz --play "$CACHE/frames.json" --world-tf "${ARGS[@]+${ARGS[@]}}"
fi
