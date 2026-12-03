"""테스트 격리 — pickup 패키지를 import 하기 전에 불러야 함 (실제 data/runtime · plan_log.jsonl 을 건드리지 않게)

  pytest:            pickup_web/conftest.py 가 수집 전에 부름
                     (ROS2 launch_testing pytest 플러그인이 수집 중에 pickup/ 를 import 해서 tests/conftest.py 로는 늦음)
  unittest discover: 각 테스트 파일 맨 위의 `import isolate_env`

- PICKUP_RUNTIME_DIR → 임시 폴더 (테스트 setUp 이 그 폴더 파일을 지우므로 실제 폴더면 기록이 사라짐)
- packing_planner 기록 plan_log.jsonl → 같은 임시 폴더 (plan_order 의 log_file 기본값을 바꿈 — 로봇 코드는 그대로)
- 주문 때 담는 순서 계획은 무게 순서 · 응답 전에 (실제 OpenAI 를 부르지 않게. LLM 은 test_plan.py 에서 가짜로)
- MockRobot 샘플 봉투 사진은 끔 (RUNTIME/bag_photos 폴더가 생기지 않게 — 사진은 test_bag_photo.py 에서만 켬)
- 끝나면 임시 폴더를 지움 (atexit)
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent
PICKPLACE_LLM = WEB.parent / "pickplace_LLM"
REAL_RUNTIME = (WEB / "data" / "runtime").resolve()

TMP = Path(tempfile.mkdtemp(prefix="pickup_test_"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)

if os.environ.get("PICKUP_RUNTIME_DIR") and Path(os.environ["PICKUP_RUNTIME_DIR"]).resolve() != REAL_RUNTIME:
    RUNTIME = Path(os.environ["PICKUP_RUNTIME_DIR"])          # 밖에서 임시 폴더를 정했으면 그대로
else:
    RUNTIME = TMP / "runtime"
    os.environ["PICKUP_RUNTIME_DIR"] = str(RUNTIME)
os.environ.setdefault("PACKING_RESULTS_DIR", str(TMP / "no_packing_results"))
os.environ.setdefault("PICKUP_PLAN_PRIORITY", "weight")
os.environ.setdefault("PICKUP_PLAN_ASYNC", "0")          # 주문 응답 전에 /order 까지 (기존 테스트가 바로 확인함)
os.environ.setdefault("PICKUP_MOCK_PHOTO", "0")          # 다른 테스트의 setUp 이 RUNTIME 파일을 unlink 로 지움 (폴더면 실패)

PLAN_LOG = TMP / "plan_log.jsonl"
try:                                                      # pick_place._packing_planner 와 같은 모듈 (pickplace_LLM 을 sys.path 뒤에)
    if str(PICKPLACE_LLM) not in sys.path:
        sys.path.append(str(PICKPLACE_LLM))
    from packing_planner import planner as _planner
    _planner.LOG_FILE = str(PLAN_LOG)
    _planner.plan_order.__kwdefaults__["log_file"] = str(PLAN_LOG)
except ImportError:                                       # 로봇 코드가 없는 PC — 계획 테스트는 어차피 건너뜀
    pass


def check_runtime():
    """pickup.config 가 실제 data/runtime 을 쓰고 있으면 AssertionError (pytest 는 수집 뒤 conftest 에서 확인)"""
    cfg = sys.modules.get("pickup.config")
    if cfg is not None and Path(cfg.RUNTIME).resolve() == REAL_RUNTIME:
        raise AssertionError(f"테스트가 실제 기록 폴더를 쓰려고 함: {cfg.RUNTIME}")
