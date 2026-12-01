"""상자 벽 피하기 점검 — 로봇은 움직이지 않는다. TCP · 대기 자세 여유 · 상품마다 넣을 수 있는지만 계산해서 보여 준다.

  python3 box_check.py              # 실제 로봇에서 관절 · TCP 를 읽어서 (bringup 필요)
  python3 box_check.py --sim        # 로봇 없이 계산만
  python3 box_check.py --sim --box 500 6 90     # 상자 자리를 바꿔 보기 (중심 x y, 긴 쪽 각도)
"""
import argparse
import contextlib
import io
import sys
import warnings

import config
from logic import box_walls
from logic import pick_place as PP
from logic import sim_world as W


def main():
    ap = argparse.ArgumentParser(description="상자 벽 피하기 점검 (로봇은 안 움직임)")
    ap.add_argument("--sim", action="store_true", help="로봇 없이 계산만")
    ap.add_argument("--box", type=float, nargs=3, metavar=("x", "y", "각도"), help="상자 안쪽 중심과 긴 쪽 각도 (기본: 티칭한 값)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    if not box_walls.active():
        sys.exit("상자 벽 피하기가 꺼져 있습니다 (config.BOX_WALL_HEIGHT = 0)")
    if args.box:
        config.BASKET_CENTER[:2], config.BASKET_YAW = args.box[:2], args.box[2]
        if args.sim and not config.BASKET_CENTER[2]:
            config.BASKET_CENTER[2:] = [10.0, 0.0, 180.0, -90.0]
        config.UNTAUGHT_POSITIONS = [n for n in config.UNTAUGHT_POSITIONS if n != "봉투 바닥 중심"]
    if args.sim:
        from robot.sim_arm import SimArm
        arm = SimArm(speed=500)
    else:
        from robot.robot_arm import DoosanArm
        arm = DoosanArm(gripper="ros")
    print(f"상자 안쪽 중심 ({config.BASKET_CENTER[0]:.0f}, {config.BASKET_CENTER[1]:.0f}), 안 바닥 z {config.BASKET_CENTER[2]:.0f}, "
          f"{config.BASKET_SIZE[0]:.0f}x{config.BASKET_SIZE[1]:.0f}, 긴 쪽 {config.BASKET_YAW:.0f}°, 벽 윗면 z {box_walls.rim_z():.0f}")
    pp = PP.PickPlace(arm, None, None, PP.load_products())
    pp.scan_basket = lambda: W.virtual_map(pp.placed)
    try:
        pp.use_box_guard()
    except RuntimeError as e:
        sys.exit(f"✗ {e}")
    print(f"대기 자세에서 손과 벽 {pp._ready_gap(arm.guard):.0f}mm")
    for pid, p in pp.info.items():
        with contextlib.redirect_stdout(io.StringIO()):
            spot = pp.prepare_basket(pid)
        if spot is None:
            print(f"  ✗ {p['name']}: 벽에 안 닿고 넣을 자리가 없음")
            continue
        b = pp.box_spot
        print(f"  ○ {p['name']}: ({spot.x:.0f}, {spot.y:.0f}) {'눕혀서' if b['mode'] == 'lying' else '위에서'}, "
              f"손과 벽 {box_walls.hand_gap(box_walls.pose_T(b['pose']), b['width']):.0f}mm, {b['width']:.0f}mm 만 벌림, 벽 위 z {b['above']:.0f} 에서 내려감")
    if not args.sim:
        arm.shutdown()


if __name__ == "__main__":
    main()
