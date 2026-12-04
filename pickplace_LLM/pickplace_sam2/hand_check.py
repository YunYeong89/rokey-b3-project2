"""손 감지 확인 — 손목 RealSense 화면에 손 스켈레톤 · 거리 · 판정을 겹쳐 보여 준다 (로봇은 움직이지 않음).

  # 터미널 1 — 카메라
  ros2 launch m0609_rg2_bringup bringup.launch.py camera:=true
  # 터미널 2
  cd ~/corecode/pickplace_LLM/pickplace_sam2 && python3 hand_check.py
     창에서  s: 지금 사진 저장 (data/hand_check/)   p: 판정 JSON 출력   q / Esc / 창 X / 터미널 Ctrl+C: 끝
  python3 hand_check.py --no-window            # 화면 없이 (ssh) — 1초마다 판정만 출력
  python3 hand_check.py --dir data/hand_check  # 저장한 사진들로 다시 판정 (카메라 · ROS 없이, 값 바꾼 뒤 비교)

그림 색: 빨강 = 멈춤 대상 손 / 노랑 = 진짜 손이지만 멀다 / 회색 = 평평함(인쇄물?) 또는 확신도 낮음 / 파랑 선 = 무시 영역
맨 위 띠: 빨강 STOP(이유) / 초록 OK + 손이 안 보인 시간
라벨: <가까움>mm gap <배경−손> spr <관절점 깊이 폭> <이유>

확인할 것 (config.py 11절):
  1) 손을 카메라 앞 20 · 40 · 60cm 에 → HAND_NEAR_MM 경계에서 빨강/노랑이 바뀌는지
  2) 렌즈 바로 앞 (최소 거리 안) → "no depth" 빨강, 렌즈를 덮으면 STOP(lens_blocked)
  3) 매대 · 봉투 촬영 자세에서 상품 포장(인쇄된 손 · 얼굴) → 회색이거나 안 잡혀야 함. 잡히면 HAND_GAP_MM · HAND_SPREAD_MM
  4) 그리퍼 손가락이 화면에 보이면 그 영역을 HAND_IGNORE_REGIONS 에 (s 로 저장한 사진에서 좌표 재기)
  5) 손을 뺀 뒤 clear 가 HAND_CLEAR_SEC 를 넘는지
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

import config
from vision import hand_guard

SAVE_DIR = os.path.join(config.DATA_DIR, "hand_check")
OUT = os.path.join(config.DATA_DIR, "hand_check.jpg")
WIN = "hand_check"


def window_closed():
    """창의 X 를 눌렀는지 (OpenCV 는 닫힌 창에 imshow 하면 새로 만들어서, 직접 보지 않으면 안 꺼짐)"""
    try:
        return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def save_pair(color, depth):
    os.makedirs(SAVE_DIR, exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    cv2.imwrite(os.path.join(SAVE_DIR, name + "_color.png"), color)
    if depth is not None:
        np.save(os.path.join(SAVE_DIR, name + "_depth.npy"), depth)
    print(f"  💾 저장: {SAVE_DIR}/{name}_color.png" + (" + _depth.npy" if depth is not None else " (깊이 없음)"))


def print_report(report, name=""):
    state = f"STOP({report.reason})" if report.present else f"OK (clear {min(report.clear_sec, 999):.1f}s)"
    frac = "-" if report.blocked_frac is None else f"{report.blocked_frac:.2f}"
    print(f"{name}{state}  손 {len(report.hands)}  깊이없음비율 {frac}  {report.fps:.0f}fps")
    f = lambda v: "-" if v is None else f"{v:.0f}"
    for i, h in enumerate(report.hands):
        print(f"    손{i + 1}: 가까움 {f(h.near_mm)}mm  gap {f(h.gap_mm)}  spread {f(h.spread_mm)}  "
              f"깊이점 {h.n_valid}  score {h.score:.2f}  → {'멈춤' if h.counted else '무시'} ({h.why})")


def run_dir(folder, window):
    """저장한 사진으로 다시 판정 — 한 장씩 따로 (디바운스 없이 이 프레임 판정 raw 를 봄)"""
    files = sorted(glob.glob(os.path.join(folder, "*_color.png")))
    if not files:
        raise SystemExit(f"{folder} 에 *_color.png 가 없습니다 (라이브 모드에서 s 로 저장)")
    det = hand_guard.make_detector()
    for k, path in enumerate(files):
        color = cv2.imread(path)
        dpath = path.replace("_color.png", "_depth.npy")
        depth = np.load(dpath) if os.path.exists(dpath) else None
        guard = hand_guard.HandGuard(det, now=-1e9)            # 장마다 새로 (앞 사진의 디바운스가 섞이지 않게)
        guard.deb.enter = 1
        report = guard.process(color, depth, now=float(k), depth_ok=depth is not None)
        print_report(report, f"{os.path.basename(path)}: ")
        img = hand_guard.draw(color, report)
        cv2.imwrite(OUT, img)
        if window:
            cv2.imshow(WIN, img)
            key = -1
            while key == -1 and not window_closed():   # 아무 키 → 다음 장 / q · Esc · 창 닫기 → 끝
                key = cv2.waitKey(100)
            if key == -1 or key & 0xFF in (ord("q"), 27):
                break
    print(f"마지막 그림: {OUT}")


def run_live(window):
    import rclpy
    from hand_guard_node import HandGuardNode

    latest = {}

    def on_report(report, color, depth):
        latest.update(report=report, color=color, depth=depth)

    rclpy.init()
    node = HandGuardNode(hand_guard.HandGuard(hand_guard.make_detector()), on_report=on_report)
    last_print, shown = 0.0, False
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            report, color = latest.get("report"), latest.get("color")
            if report is None:
                continue
            if not window:
                if time.monotonic() - last_print > 1.0:
                    last_print = time.monotonic()
                    print_report(report)
                continue
            if color is None:                       # 카메라 끊김 — 검은 화면에 띠만
                color = np.zeros((480, 640, 3), np.uint8)
            img = hand_guard.draw(color, report)
            if shown and window_closed():       # X 로 닫음 → 끝 (그대로 imshow 하면 창이 다시 생김)
                break
            cv2.imshow(WIN, img)
            shown = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and latest.get("color") is not None:
                save_pair(latest["color"], latest.get("depth"))
                cv2.imwrite(OUT, img)
            if key == ord("p"):
                print(report.to_json())
                print_report(report)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", help="저장한 사진 폴더로 다시 판정 (카메라 · ROS 없이)")
    ap.add_argument("--no-window", action="store_true", help="화면 없이 판정만 출력")
    args = ap.parse_args()
    if args.dir:
        run_dir(args.dir, not args.no_window)
    else:
        run_live(not args.no_window)


if __name__ == "__main__":
    main()
