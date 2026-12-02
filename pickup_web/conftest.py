"""pytest 공통 (pickup_web 맨 위) — 무엇보다 먼저 테스트 격리 (tests/isolate_env.py)

tests/conftest.py 가 아니라 여기인 이유: ROS2 launch_testing pytest 플러그인이 수집 중에 pickup/ 를 import 하는데,
그때 PICKUP_RUNTIME_DIR 가 없으면 pickup.config 가 실제 data/runtime 으로 정해짐 (테스트 setUp 이 그 파일들을 지움)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
import isolate_env  # noqa: E402


def pytest_collection_finish(session):
    isolate_env.check_runtime()


def pytest_runtest_setup(item):
    isolate_env.check_runtime()
