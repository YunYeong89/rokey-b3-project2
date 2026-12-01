"""사진으로 추정한 배치로 로봇 서버 시뮬레이션 (가상 팔 · RViz). 실제 팔에는 쓰지 않는다.

  python3 sim/photo_sim.py [--speed 3] [--priority weight|llm]     # 보통은 sim/run_photo.sh 로 실행

config.py 는 바꾸지 않고, 이 프로세스 안에서만 봉투 자리와 집는 방법을 사진 배치에 맞춘다.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PP_DIR = os.path.join(HERE, "..", "pickplace_sam2")
sys.path.insert(0, PP_DIR)
import config                                                     # noqa: E402

# 상자 (단단함): 바깥 220 x 170 x 210, 안쪽 200 x 150 x 200 (벽 · 바닥 10mm). 사진 4~6 에서 중심 (646, 6), 긴 쪽이 y (기울기 -0.7°)
#   여기서 '봉투' = 상자 안쪽. z = 상자 안 바닥 높이 (10mm), 윗면 210mm
#   → 로봇에서 50cm 지점으로 옮기기로 함: 중심 (500, 6), 긴 쪽이 y. (사진 자리로 보기: PHOTO_BAG=646,6 PHOTO_BAG_YAW=89.3)
config.BASKET_CENTER = [500.0, 6.0, 10.0, 0.0, 180.0, -90.0]
config.BASKET_SIZE, config.BASKET_YAW = (200.0, 150.0), 90.0
BOX_WALL = 10.0                                                    # 상자 벽 두께
# 아랫칸은 위 판에 막혀 위에서 집을 수 없음 (역기구학도 안 풀림) → 정면 집기
config.FRONT_GRASP = set(config.FRONT_GRASP) | {"tuna_can", "spam_can", "snack_bag", "pepero"}
# 사진에서 잰 크기 (config 의 예시값과 다른 것만)
config.PRODUCT_SPECS["cider"]["size"] = (53, 53, 133)
config.PRODUCT_SPECS["tuna_can"]["size"] = (86, 86, 36)
config.PRODUCT_SPECS["spam_can"]["size"] = (92, 54, 56)
config.PRODUCT_SPECS["pepero"]["size"] = (88, 22, 160)
config.PRODUCT_SPECS["snack_bag"]["size"] = (90, 40, 115)

# 바꿔 보기: PHOTO_BAG="x,y" (상자 중심), PHOTO_BAG_WALL=높이 (상자 옆면, 안 바닥에서)
#            PHOTO_BAG=파일.json → RealSense + SAM 으로 인식해 저장한 봉투 (pickplace_sam2/data/bag_rect.json)
#            PHOTO_BAG_SIZE="200,150" · PHOTO_BAG_YAW=89.3 (긴 쪽이 base x 축과 이루는 각)
if os.environ.get("PHOTO_BAG", "").endswith(".json"):
    import json
    r = json.load(open(os.environ["PHOTO_BAG"], encoding="utf-8"))
    config.BASKET_CENTER[:2] = [r["x"], r["y"]]
    config.BASKET_YAW, config.BASKET_SIZE = r["yaw"], (r["long"], r["short"])
elif os.environ.get("PHOTO_BAG"):
    config.BASKET_CENTER[:2] = [float(v) for v in os.environ["PHOTO_BAG"].split(",")]
if os.environ.get("PHOTO_BAG_SIZE"):
    config.BASKET_SIZE = tuple(float(v) for v in os.environ["PHOTO_BAG_SIZE"].split(","))
if os.environ.get("PHOTO_BAG_YAW"):
    config.BASKET_YAW = float(os.environ["PHOTO_BAG_YAW"])
config.SIM_BAG_WALL = float(os.environ.get("PHOTO_BAG_WALL") or 205.0)   # 안 바닥에서 벽 윗면까지 (200 + 겉에 접은 비닐 5)
config.SIM_WALL_THICK = BOX_WALL + 8.0                             # 벽 + 겉에 접어 내린 비닐

import robot_server                                               # noqa: E402

# 매대 촬영 자세(config)는 예전 배치 기준이라 쓰지 않음 — 고정 매대(실제 팔)처럼 대기 자세에서 출발
robot_server.SimBackend.view_moves = False
robot_server.SimBackend.before_pick = lambda self, slot: self.arm.home()

if __name__ == "__main__":
    from planned_backend import PlannedBackend                    # 걸리지 않게 계획한 동작 (sim/motion_plan.py)
    robot_server.SimBackend = PlannedBackend
    args = sys.argv[1:]
    if "--priority" not in args:
        args += ["--priority", "weight"]
    robot_server.main(["--sim", "--fixed-shelf", os.path.join(PP_DIR, "data", "fixed_shelf_photo.json")] + args)
