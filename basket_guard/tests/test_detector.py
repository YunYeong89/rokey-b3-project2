"""인식 모듈 — 합성 이미지로 ArUco · QR · 색상 등록 · 움직임 확인 (YOLO · 카메라 불필요)."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from detector import (BasketDetector, MotionDetector, QRReader, aruco_api, box_center, overlap_ratio,  # noqa: E402
                      rect_distance)


def blank(color=(90, 90, 90)):
    return np.full((720, 1280, 3), color, np.uint8)


def paste(img, gray_patch, x, y):
    h, w = gray_patch.shape[:2]
    img[y:y + h, x:x + w] = cv2.cvtColor(gray_patch, cv2.COLOR_GRAY2BGR)
    return img


def test_geometry():
    assert overlap_ratio((0, 0, 10, 10), (5, 0, 20, 10)) == pytest.approx(0.5)
    assert rect_distance((5, 5), (0, 0, 10, 10)) == 0
    assert rect_distance((13, 14), (0, 0, 10, 10)) == pytest.approx(5.0)
    assert box_center((0, 0, 10, 20)) == (5, 10)


def test_aruco_basket_found_and_other_ids_ignored():
    _, generate = aruco_api()
    mid = config.ARUCO_BASKET_IDS[0]
    marker = cv2.copyMakeBorder(generate(mid, 120), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    other = cv2.copyMakeBorder(generate(mid + 1, 120), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    img = paste(paste(blank(), marker, 800, 400), other, 200, 100)
    det = BasketDetector("aruco").detect(img)
    assert det is not None and det.source == "aruco" and det.label == f"aruco#{mid}"
    cx, cy = det.center
    assert 800 < cx < 960 and 400 < cy < 560


def test_qr_opencv_decodes_valid_code():
    code = sorted(config.VALID_QR_CODES)[0]
    qr = cv2.resize(cv2.QRCodeEncoder.create().encode(code), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    img = paste(blank((200, 200, 200)), cv2.copyMakeBorder(qr, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255), 300, 200)
    texts = [r.text for r in QRReader("opencv").decode(img)]
    assert code in texts and config.is_valid_qr(code)
    assert not config.is_valid_qr("SOMETHING-ELSE")


def test_color_calibration_and_tracking():
    img = blank()
    cv2.rectangle(img, (850, 420), (1010, 560), (30, 30, 220), -1)       # 빨간 장바구니
    det = BasketDetector("color")
    ok, msg = det.calibrate_color(img, (930, 490))
    assert ok, msg
    assert det.methods() == ["color"]
    found = det.detect(img)
    assert found is not None and abs(found.center[0] - 930) < 10
    moved = blank()
    cv2.rectangle(moved, (300, 300), (460, 440), (30, 30, 220), -1)
    assert abs(det.detect(moved).center[0] - 380) < 10
    assert det.detect(blank()) is None


def test_color_calibration_rejects_gray():
    ok, _ = BasketDetector("color").calibrate_color(blank((128, 128, 128)), (640, 360))
    assert not ok


def test_motion_in_zone_only_and_lighting_ignored():
    m = MotionDetector()
    zone = (700, 360, 1100, 660)
    m.update(blank(), [zone])
    outside = blank()
    cv2.rectangle(outside, (50, 50), (300, 300), (250, 250, 250), -1)
    assert not m.update(outside, [zone]).motion
    m.reset()
    m.update(blank(), [zone])
    inside = blank()
    cv2.rectangle(inside, (800, 400), (1000, 600), (250, 250, 250), -1)
    r = m.update(inside, [zone])
    assert r.motion and r.boxes
    m.reset()
    m.update(blank((40, 40, 40)), [zone])
    assert m.update(blank((200, 200, 200)), [zone]).lighting


def test_text_candidates_filtered_by_source_and_size():
    """문구(YOLO-World) 후보: text 출처만 쓰고, 선반 전체처럼 화면의 25% 넘는 상자는 버림."""
    from detector import Detection
    img = blank()
    shelf = Detection((0, 107, 629, 718), 0.9, "white box", "text")        # 화면의 42%
    box = Detection((193, 117, 440, 403), 0.8, "white box", "text")
    bag = Detection((650, 450, 860, 710), 0.9, "handbag", "coco")
    det = BasketDetector("text")
    assert det.methods() == ["text"]
    assert det.detect(img, [shelf, bag]) is None
    assert det.detect(img, [shelf, box, bag]).box == box.box


def test_presence_checker_box_vs_empty_shelf():
    """상자 모습 기억 → 그리퍼가 일부를 가려도 '그대로', 상자를 빼서 나무 선반만 보이면 '달라짐'."""
    from detector import PresenceChecker
    rng = np.random.default_rng(1)
    wood = np.clip(np.full((720, 1280, 3), (120, 170, 205), np.float32) + rng.normal(0, 6, (720, 1280, 3)), 0, 255).astype(np.uint8)
    box = (200, 150, 440, 450)
    with_box = wood.copy()
    cv2.rectangle(with_box, box[:2], box[2:], (235, 235, 235), -1)
    cv2.rectangle(with_box, (240, 190), (400, 330), (150, 150, 150), -1)          # 상자 안쪽 그림자
    gripper = with_box.copy()
    cv2.rectangle(gripper, (280, 150), (360, 300), (40, 40, 40), -1)             # 그리퍼가 위에서 들어옴
    pc = PresenceChecker()
    assert pc.check(with_box, box) is None
    pc.remember(with_box, box, t=0.0)
    assert pc.check(with_box, box) is True
    assert pc.check(gripper, box) is True
    assert pc.check(wood, box) is False


def test_scene_checker_person_vs_camera_moved():
    """사람이 일부를 가리는 정도는 '평소 화면', 카메라가 돌아간 화면은 '바뀜'."""
    from detector import SceneChecker
    scene = np.full((720, 1280, 3), 150, np.uint8)                       # 바닥
    cv2.rectangle(scene, (0, 150), (610, 600), (170, 200, 220), -1)     # 선반
    cv2.rectangle(scene, (180, 200), (400, 480), (240, 240, 240), -1)   # 장바구니
    cv2.rectangle(scene, (0, 0), (520, 140), (230, 230, 230), -1)       # 책상
    for x in range(700, 1280, 120):
        cv2.line(scene, (x, 0), (x, 720), (110, 110, 110), 6)           # 바닥 무늬
    sc = SceneChecker()
    assert sc.check(scene) is True                    # 기억한 화면 없음
    sc.remember(scene, t=0.0)
    person = scene.copy()
    cv2.rectangle(person, (1000, 450), (1250, 720), (90, 90, 90), -1)   # 오른쪽 아래에 앉은 사람
    assert sc.check(person) is True
    moved = np.roll(scene, 300, axis=1)
    assert sc.check(moved) is False
