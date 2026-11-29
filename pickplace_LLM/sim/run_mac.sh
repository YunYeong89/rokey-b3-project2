#!/bin/bash
# 맥북에서 로봇 없이 전체 시험: 웹(pickup_web) + 로봇 서버(가상 팔 · 매대 · 봉투) + RViz (로봇 팔 모델)
#
#   pickplace_LLM/sim/run_mac.sh                 # http://localhost:8000 에서 주문 → LLM 순서 → RViz 에서 팔이 담음
#   pickplace_LLM/sim/run_mac.sh --speed 5 --bag 320 260 --priority weight      (robot_server.py 옵션 그대로)
#   음성(키보드): 다른 터미널에서 pickplace_LLM/sim/voice_mac.sh
#
# 처음 한 번: .sim_venv 만들기 (cobot-native 파이썬 + scipy · opencv · openai · fastapi 등, cobot-native 는 그대로 둠)
#             로봇 URDF (rokey-b3-project1 의 xacro — COBOT_RG2_SRC 로 위치 지정 가능)
# 웹 데이터는 .sim_runtime 에 따로 (pickup_web/data/runtime 의 실제 주문 · 재고와 섞이지 않게, 계정 파일만 복사)
# Ctrl+C → 전부 닫음
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM="$(cd "$HERE/.." && pwd)"                   # pickplace_LLM
REPO="$(cd "$LLM/.." && pwd)"
VENV="$LLM/.sim_venv"
RUNTIME="$LLM/.sim_runtime"
URDF_DIR="$LLM/packing_planner/experiments/rviz/.cache"
ENV_NAME="${COBOT_NATIVE_ENV:-cobot-native}"
PORT="${PORT:-8000}"

set +eu
eval "$("${CONDA_EXE:-conda}" shell.bash hook)"
conda activate "$ENV_NAME" || { echo "conda 환경 $ENV_NAME 이 없습니다 (rokey-b3-project1/ws_cobot_pjt/native/environment.yml)"; exit 1; }
set -eu
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST  # 같은 네트워크의 다른 ROS 와 섞이지 않게
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-73}"

if [[ ! -x "$VENV/bin/python" ]]; then
    echo "[sim] 처음 한 번: $VENV 만드는 중 (몇 분 걸림)"
    python -m venv --system-site-packages "$VENV"
    # (pip 업그레이드 없이 python -m pip — cobot-native 의 pip 와 섞이지 않게)
    "$VENV/bin/python" -m pip install -q scipy opencv-python-headless openai python-dotenv langchain-openai langchain-core \
        fastapi uvicorn "qrcode[pil]" xacro
fi
PY="$VENV/bin/python"
if [[ ! -f "$URDF_DIR/rsp.yaml" ]]; then
    "$PY" "$LLM/packing_planner/experiments/rviz/make_robot_urdf.py" --out "$URDF_DIR"
fi
mkdir -p "$RUNTIME"
if [[ ! -f "$RUNTIME/users.json" && -f "$REPO/pickup_web/data/runtime/users.json" ]]; then
    cp "$REPO/pickup_web/data/runtime/users.json" "$RUNTIME/"      # 로그인 계정만
fi

PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT INT TERM
"$CONDA_PREFIX/lib/robot_state_publisher/robot_state_publisher" --ros-args --params-file "$URDF_DIR/rsp.yaml" \
    >"$RUNTIME/rsp.log" 2>&1 &
PIDS+=($!)
rviz2 -d "$HERE/robot_sim.rviz" >"$RUNTIME/rviz.log" 2>&1 &
PIDS+=($!)
(cd "$LLM/pickplace_sam3" && exec "$PY" -u robot_server.py --sim "$@") 2>&1 | sed -u 's/^/[robot] /' &
PIDS+=($!)
(cd "$REPO/pickup_web" && PICKUP_RUNTIME_DIR="$RUNTIME" exec "$PY" -u web_server.py --port "$PORT") 2>&1 | sed -u 's/^/[web] /' &
PIDS+=($!)
echo "[sim] 웹 http://localhost:$PORT  /  RViz 창  /  음성(키보드): pickplace_LLM/sim/voice_mac.sh  —  Ctrl+C 로 끝"
wait
