#!/usr/bin/env bash
# Native M0609 simulation (Ubuntu venv of benchmark/ubuntu.sh setup; mjpython on macOS). Teleop keys need this
# terminal focused; key i sends an instruction to the detector.
#   bash launch/launch.sh                              viewer + wrist color/depth windows (scan_pose)
#   bash launch/launch.sh --pose homepose --no-teleop  other start pose, no keyboard teleop
#   bash launch/launch.sh --detect --grasp [--top-k 3] scan_pose -> upper categories (SAM2.1-small + DINOv3) ->
#                                                      an English instruction selects a category -> approach ->
#                                                      stage 2 -> pre-grasp re-observation -> grasp poses
#   bash launch/launch.sh --detect --grasp --pick      ... then execute the best pose (open, pre-grasp, in, close,
#                                                      lift 10 mm, back out)
#   bash launch/launch.sh --detect --place             --grasp --pick, then carry it over the open box on the table,
#                                                      release it 30 mm above the rim, back to scan_pose
#                                                      (--place-at X Y Z: box opening top center, base frame m)
#   bash launch/launch.sh --detect --place --model sam3 --instruction "coke, pepero, cup noodle"
#                                                      SAM3.1: no upper categories, the instruction is the SAM3 text
#                                                      prompt (configs/inventory.json item names use their
#                                                      sam3_prompts); a list (also via key i, "[a, b]" too) runs in
#                                                      order, each item from a fresh scan at scan_pose
#   bash launch/launch.sh --detect --grasp --grasp-backend mesh
#                                                      mesh-library registration grasp (configs/m0609/grasp_pose.json)
#   bash launch/launch.sh --inventory [--model sam3]   visit every observed upper category and count
#                                                      configs/inventory.json items
# Every --detect option: python -m vision.detect_obj --help
set -euo pipefail
BENCHMARK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARK_PYTHON="${BENCHMARK_PYTHON:-$BENCHMARK_ROOT/.venv/bin/python}"
if [[ "$(uname -s)" == Darwin ]]; then
    BENCHMARK_PYTHON="$(dirname "$BENCHMARK_PYTHON")/mjpython"
fi
cd "$BENCHMARK_ROOT"
export MUJOCO_GL=glfw
exec "$BENCHMARK_PYTHON" -m sim.simulation "$@"
