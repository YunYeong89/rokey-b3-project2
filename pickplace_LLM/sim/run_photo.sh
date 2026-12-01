#!/bin/bash
# 사진 배치 시뮬레이션 (우분투 · ROS 2 Jazzy): 로봇 모델 + RViz + 로봇 서버(가상 팔)
#   pickplace_LLM/sim/run_photo.sh [--speed 5]
#   주문(다른 터미널): pickplace_LLM/sim/order.sh 'cola=1,tuna_can=1'
# 실제 로봇과 섞이지 않게 이 컴퓨터 안에서만, 다른 ROS 도메인(199)을 쓴다.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$HOME/cobot2_ws/install/setup.bash"
export ROS_DOMAIN_ID=199 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
URDF="$(mktemp --suffix=.urdf)"
xacro "$HOME/cobot2_ws/src/m0609_rg2_bringup/urdf/m0609_with_rg2.urdf.xacro" > "$URDF" || exit 1
PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null; rm -f "$URDF"' EXIT INT TERM
/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher "$URDF" >/dev/null 2>&1 & PIDS+=($!)
[[ -n "$NO_RVIZ" ]] || { rviz2 -d "$HERE/photo_sim.rviz" >/dev/null 2>&1 & PIDS+=($!); }
python3 -u "$HERE/photo_sim.py" "$@"
