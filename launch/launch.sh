#!/usr/bin/env bash
# Native simulation viewer. Ubuntu: bash benchmark/ubuntu.sh view --pose scan_pose
set -euo pipefail
BENCHMARK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARK_PYTHON="${BENCHMARK_PYTHON:-$BENCHMARK_ROOT/.venv/bin/python}"
if [[ "$(uname -s)" == Darwin ]]; then
    BENCHMARK_PYTHON="$(dirname "$BENCHMARK_PYTHON")/mjpython"
fi
cd "$BENCHMARK_ROOT"
export MUJOCO_GL=glfw
exec "$BENCHMARK_PYTHON" -m sim.simulation "$@"
