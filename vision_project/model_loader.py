"""model/DINOv3/grasp_clustering.py를 이름 검색(sys.path) 대신 파일 경로로 직접 불러옵니다.
model 위치는 VISION_MODEL_DIR 환경변수(docker 이미지 기본값 /ros2_ws/src/vision_project/model)로 정하고,
없으면 소스 기준 vision_project/model을 씁니다. 그래서 colcon --symlink-install 여부와 같은 이름의 다른 모듈에 영향받지 않습니다."""

import importlib.util
import os
from pathlib import Path
import sys
from functools import lru_cache


def package_resource(name):
    local = Path(__file__).resolve().parents[1] / 'resource' / name
    if local.exists():
        return local
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('vision_project')) / 'resource' / name


def products(path=None):
    """웹 상품 id -> 로봇 상품 정보 (resource/products.json, '_'로 시작하는 키는 설명)."""
    import json
    rows = json.loads(Path(path or package_resource('products.json')).read_text())
    return {pid: row for pid, row in rows.items() if not pid.startswith('_')}


def model_directory():
    if os.environ.get('VISION_MODEL_DIR'):
        return Path(os.environ['VISION_MODEL_DIR']).expanduser().resolve()
    local = Path(__file__).resolve().parents[1] / 'model'
    if local.is_dir():
        return local
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('vision_project')) / 'model'


MODEL_DIR = model_directory()


@lru_cache(maxsize=1)
def load_grasp_clustering():
    """MODEL_DIR/DINOv3/grasp_clustering.py 모듈을 반환합니다 (GraspStream, create_parser 등)."""
    spec = importlib.util.spec_from_file_location("grasp_clustering", MODEL_DIR / "DINOv3" / "grasp_clustering.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load_sam3():
    path = MODEL_DIR / 'sam3' / 'runtime.py'
    spec = importlib.util.spec_from_file_location('_vision_project_sam3', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load_completion():
    """Load the OctMAE completion grasp backend (vendored ocnn; checkpoint downloaded on first use)."""
    path = MODEL_DIR / 'octmae' / 'completion.py'
    spec = importlib.util.spec_from_file_location('_vision_project_completion', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load_affordance():
    """Load the DINOv3 grasp heatmap without OrbitGrasp or simulator imports."""
    path = MODEL_DIR / 'DINOv3' / 'affordance.py'
    spec = importlib.util.spec_from_file_location('_vision_project_affordance', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load_foundationpose():
    """Official networks with portable CUDA/MPS/CPU inference and Open3D rendering."""
    path = MODEL_DIR / 'FoundationPose' / 'runtime.py'
    spec = importlib.util.spec_from_file_location('_vision_project_foundationpose', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
