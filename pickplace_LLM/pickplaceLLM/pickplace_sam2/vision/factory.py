"""인식기 고르기 — config.DETECTOR (또는 --detector) 에 따라 만든다.

  from vision.factory import make_detector, add_detector_arg
  detector = make_detector()            # config.DETECTOR
  detector = make_detector("gdino")     # 직접 고르기

모든 인식기는 find_all(bgr, targets) → ({이름: [Box]}, 전체 Box 목록) 으로 같은 모양 (vision/detector.py)
"""
import config

CHOICES = ("external", "gdino")   # 상품 인식은 다른 조원 코드 (external). SAM2 + DINOv3 는 이 폴더에 넣지 않음 (pickplace_LLM/pickplace_sam2 에 있음)


def add_detector_arg(ap):
    """argparse 에 --detector 옵션 추가"""
    ap.add_argument("--detector", choices=CHOICES, default=None,
                    help=f"물체 인식기 (기본: config.DETECTOR = {config.DETECTOR})")


def make_detector(name=None):
    name = (name or config.DETECTOR).lower()
    config.DETECTOR = name
    if name == "gdino":
        from vision.detector import Detector
        return Detector()
    if name == "external":
        from vision.external import ExternalDetector
        return ExternalDetector()
    raise SystemExit(f"모르는 인식기: {name} (고를 수 있는 것: {', '.join(CHOICES)})")
