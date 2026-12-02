#!/usr/bin/env bash
# Ubuntu 24.04 / Python 3.12, native venv; no ROS or Docker is required.
#
# bash benchmark/ubuntu.sh setup
# Copy package branch's complete model/ directory (source AND checkpoints) to ./model/.
# bash benchmark/ubuntu.sh check
# bash benchmark/ubuntu.sh capture
# bash benchmark/ubuntu.sh run --step 100 --device cuda
# bash benchmark/ubuntu.sh graphs --input benchmark/results
# bash benchmark/ubuntu.sh view --pose scan_pose
# bash launch/launch.sh --detect --place --model sam3 --instruction "coke, pepero, cup noodle"   (options: launch.sh)
#
# all = capture + run (new dataset directory required).
# Override BENCHMARK_VENV for the venv directory; BENCHMARK_PYTHON for its interpreter.
# TORCH_INDEX_URL selects the GPU wheel repository during setup (default cu128).
# CPU setup: TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu bash benchmark/ubuntu.sh setup
# Headless fallback: MUJOCO_GL=osmesa bash benchmark/ubuntu.sh capture
# Official installation references:
# https://pytorch.org/get-started/locally/
# https://github.com/google-deepmind/mujoco/blob/main/doc/skills/rendering/SKILL.md
set -euo pipefail
BENCHMARK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARK_VENV="${BENCHMARK_VENV:-$BENCHMARK_ROOT/.venv}"
BENCHMARK_ACTION="${1:-help}"
if (($#)); then shift; fi
cd "$BENCHMARK_ROOT"

if [[ "$BENCHMARK_ACTION" == setup ]]; then
    [[ "$(uname -s)" == Linux ]] || { echo 'setup requires Ubuntu Linux.' >&2; exit 1; }
    sudo apt-get update
    sudo apt-get install -y python3-venv python3-dev build-essential pkg-config \
        libgl1 libegl1 libglfw3 libosmesa6 libglib2.0-0 libsm6 libxext6 libxrender1
    BENCHMARK_BOOTSTRAP="${BENCHMARK_BOOTSTRAP:-python3}"
    "$BENCHMARK_BOOTSTRAP" -c 'import sys; assert sys.version_info >= (3,12), "Python >=3.12 required; use Ubuntu 24.04 or set BENCHMARK_BOOTSTRAP"'
    "$BENCHMARK_BOOTSTRAP" -m venv "$BENCHMARK_VENV"
    "$BENCHMARK_VENV/bin/python" -m pip install --upgrade pip
    "$BENCHMARK_VENV/bin/python" -m pip install 'torch>=2.7' 'torchvision>=0.22' \
        --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
    "$BENCHMARK_VENV/bin/python" -m pip install -r benchmark/requirements-ubuntu.txt
    echo 'Environment ready. Copy model/ from package, then run: bash benchmark/ubuntu.sh check'
    exit 0
fi

if [[ "$BENCHMARK_ACTION" == help || "$BENCHMARK_ACTION" == --help || "$BENCHMARK_ACTION" == -h ]]; then
    sed -n '2,20p' "$0"
    exit 0
fi
BENCHMARK_PYTHON="${BENCHMARK_PYTHON:-$BENCHMARK_VENV/bin/python}"
[[ -x "$BENCHMARK_PYTHON" ]] || { echo 'Python environment missing. Run: bash benchmark/ubuntu.sh setup' >&2; exit 1; }

case "$BENCHMARK_ACTION" in
    capture|all)
        export MUJOCO_GL="${MUJOCO_GL:-egl}"
        exec "$BENCHMARK_PYTHON" benchmark/segmentation.py "$BENCHMARK_ACTION" "$@"
        ;;
    run)
        exec "$BENCHMARK_PYTHON" benchmark/segmentation.py run "$@"
        ;;
    graphs)
        exec "$BENCHMARK_PYTHON" benchmark/draw_graph.py "$@"
        ;;
    view)
        export MUJOCO_GL=glfw
        exec "$BENCHMARK_PYTHON" -m sim.simulation "$@"
        ;;
    check)
        "$BENCHMARK_PYTHON" - <<'PY'
from pathlib import Path
import sys
import importlib
required = [
    'model/CLIP/instruction.py', 'model/DINOv3/group.py', 'model/sam2/eval.py', 'model/sam3/runtime.py',
    'model/DINOv3/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    'model/sam3/checkpoints/sam3.1_multiplex.pt',
]
missing = [name for name in required if not Path(name).is_file()]
if missing:
    print('Missing model files (copy source and weights from package):\n' + '\n'.join(missing))
    raise SystemExit(1)
for name in ('model/sam2/checkpoints/sam2.1_hiera_tiny.pt',
             'model/sam2/checkpoints/sam2.1_hiera_small.pt',
             'model/fastsam/checkpoints/FastSAM-s.pt', 'model/CLIP/checkpoints/ViT-B-32.pt'):
    if not Path(name).is_file():
        print('Will download on first use:', name)
for name in ('torch', 'torchvision', 'mujoco', 'numpy', 'cv2', 'matplotlib', 'ultralytics', 'timm', 'hydra',
             'open3d'):
    module = importlib.import_module(name)
    print(name, getattr(module, '__version__', 'OK'))
sys.path.insert(0, str(Path('model/DINOv3').resolve()))
import group
from model.sam3.runtime import Sam3Detector
from vision.bridge import create_sim_parser  # launch.sh --detect pipeline
import torch
import mujoco
model = mujoco.MjModel.from_xml_path(str(Path('assets/scene/scene.mjcf').resolve()))
print('Scene loaded:', model.nbody, 'bodies;', model.ncam, 'cameras')
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name())
print('Source, assets and checkpoint paths OK. No model inference performed.')
PY
        ;;
    *)
        echo "Unknown command: $BENCHMARK_ACTION (setup/check/capture/run/all/graphs/view/help)" >&2
        exit 2
        ;;
esac
