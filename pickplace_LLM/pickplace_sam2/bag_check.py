"""봉투 인식 확인 — 로봇은 움직이지 않고, 지금 자세에서 RealSense 로 봉투를 찾아 직사각형을 그려 본다.

  # 터미널 1: ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100 camera:=true
  #           → 팔을 봉투 촬영 자세로 (카메라가 봉투 바로 위, 바닥에서 75cm 쯤)
  python3 bag_check.py --robot                # 지금 로봇 자세를 읽어 로봇 좌표로 (data/bag_rect.json 저장)
  python3 bag_check.py                        # 로봇 없이 카메라만 (자세는 config.BASKET_VIEW_POSE 라고 봄 — 좌표는 대략)
  python3 bag_check.py --image 사진.jpg        # 사진 한 장으로 테두리(SAM)만
결과 그림: data/last_bag.jpg (파랑 테두리 · 빨강 중앙 점 · 초록 20x15cm)
"""
import argparse
import sys

import cv2
import numpy as np

import config
from vision import bag
from vision.factory import CHOICES, make_detector


def main():
    ap = argparse.ArgumentParser(description="봉투 인식 확인 (로봇은 안 움직임)")
    ap.add_argument("--robot", action="store_true", help="로봇 자세를 읽어 로봇 좌표로 (bringup 필요)")
    ap.add_argument("--image", help="사진 파일로 테두리만 확인 (깊이 · 좌표 없음)")
    ap.add_argument("--detector", choices=CHOICES, default=None,
                    help="sam2_dinov3: 매대 인식기의 모델을 같이 씀 / 없으면: Grounding DINO + SAM2 만 (작은 PC)")
    args = ap.parse_args()
    masker = bag.BagMasker(make_detector(args.detector) if args.detector else None)

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"사진을 열 수 없습니다: {args.image}")
        if max(img.shape[:2]) > 1600:
            k = 1600 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        found = masker.masks(img, (img.shape[1] / 2, img.shape[0] / 2))
        if not found:
            sys.exit("봉투를 찾지 못했습니다")
        cs, _ = cv2.findContours(found[0][1].astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (255, 120, 0), 3)
        cv2.imwrite(config.LAST_BAG_IMAGE, img)
        print(f"봉투 테두리 점수 {found[0][0]:.2f}, 사진의 {found[0][1].mean() * 100:.0f}% — 그림: {config.LAST_BAG_IMAGE}")
        return

    import rclpy
    from vision.camera import Camera
    if not rclpy.ok():
        rclpy.init()
    if args.robot:
        from robot.robot_arm import DoosanArm
        posx = DoosanArm(gripper="ros").current_posx()
    else:
        from robot.sim_arm import fk, matrix_to_pose
        posx = matrix_to_pose(fk(config.BASKET_VIEW_POSE))
        print("⚠️ 로봇 자세를 읽지 않아 좌표는 대략입니다 (--robot)")
    camera = Camera()
    try:
        r = bag.BagFinder(masker=masker).locate(lambda: camera.capture(rclpy), posx)
    except RuntimeError as e:
        sys.exit(f"✗ {e}")
    print("네 귀퉁이: " + ", ".join(f"({c[0]:.0f}, {c[1]:.0f})" for c in np.array(r.corners())))
    print(f"저장: {config.BAG_RECT_FILE} — 그림: {config.LAST_BAG_IMAGE}")


if __name__ == "__main__":
    main()
