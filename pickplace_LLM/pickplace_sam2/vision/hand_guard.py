"""손목 카메라 앞에 손이 들어왔는지 판정 — 손 스켈레톤(MediaPipe 21점) + 정렬된 깊이.

ROS 와 카메라 없이도 쓰는 판정 부분만 여기 있다 (hand_guard_node.py · hand_check.py · tests 가 같이 씀).

한 프레임 판정 (HandGuard.process):
  1) 손 스켈레톤 찾기 (detector.detect → Hand 목록)
  2) 손마다: 무시 영역(RG2 손가락 등) 밖의 관절점만 → 관절점 둘레 깊이
       - 깊이가 잡힌 점이 HAND_MIN_VALID 보다 적음 → 카메라 최소 거리보다 가까움 → '들어옴'
       - 가까움 = 관절점 깊이 하위 20%. HAND_NEAR_MM 안이면 '들어옴' 후보
       - 인쇄된 손 거르기: 손 둘레(배경)보다 HAND_GAP_MM 이상 떠 있거나, 관절점 깊이 폭이 HAND_SPREAD_MM 이상이면 진짜 손
  3) 렌즈 가림: 가운데 영역 깊이가 대부분 없고, 어둡거나 무늬가 없음 (손이 렌즈를 덮으면 스켈레톤이 안 잡힘)
  4) 디바운스: HAND_ENTER_FRAMES 연속 → present, HAND_EXIT_FRAMES 연속 없음 → 해제.
     clear_sec = 마지막으로 잡힌(한 프레임이라도) 뒤 지난 시간 — 로봇은 clear_sec ≥ HAND_CLEAR_SEC 일 때 다시 움직임
카메라 사진이 HAND_STALE_SEC 넘게 안 오면 stale → present (못 보는 중 = 있다고 봄)
"""
import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

import config

# MediaPipe 손 관절 연결 (0 = 손목, 4 = 엄지 끝, 8 = 검지 끝 …)
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


@dataclass
class Hand:
    """detector 결과 — points: (N, 2) 픽셀 좌표 (x, y), score: 확신도"""
    points: np.ndarray
    score: float = 1.0


@dataclass
class HandInfo:
    points: np.ndarray                 # 판정에 쓴 관절점 (무시 영역 밖)
    score: float
    near_mm: Optional[float]           # 관절점 깊이 하위 20% (깊이 없음이면 0)
    n_valid: int                       # 깊이가 잡힌 관절점 수
    gap_mm: Optional[float]            # 배경 깊이 − 손 깊이 (배경 깊이 없음이면 None)
    spread_mm: Optional[float]         # 관절점 깊이 90% − 10%
    real: bool                         # 인쇄물이 아닌 진짜 손으로 봄
    counted: bool                      # 이 손 때문에 멈춤
    why: str

    def summary(self):
        r = lambda v: None if v is None else round(float(v), 1)
        return {"near_mm": r(self.near_mm), "n_valid": self.n_valid, "gap_mm": r(self.gap_mm),
                "spread_mm": r(self.spread_mm), "score": round(float(self.score), 2),
                "real": self.real, "counted": self.counted, "why": self.why}


@dataclass
class Report:
    stamp: float                       # time.time() (다른 프로세스와 비교용)
    raw: bool                          # 이 프레임에서 잡힘 (손 또는 렌즈 가림)
    present: bool                      # 디바운스한 결과 — 로봇은 이것으로 멈춤
    reason: str                        # "hand" / "lens_blocked" / "camera_stale" / ""
    clear_sec: float                   # 마지막으로 잡힌 뒤 지난 초
    hands: List[HandInfo] = field(default_factory=list)
    nearest_mm: Optional[float] = None
    blocked: bool = False
    blocked_frac: Optional[float] = None
    fps: float = 0.0
    depth_ok: bool = True
    hand_clear_sec: Optional[float] = None   # 손(렌즈 가림 빼고)이 마지막으로 잡힌 뒤 지난 초 — 상품이 렌즈 앞에 있는 단계용

    def to_dict(self):
        return {"stamp": round(self.stamp, 3), "present": self.present, "raw": self.raw, "reason": self.reason,
                "clear_sec": round(min(self.clear_sec, 9999.0), 2),
                "nearest_mm": None if self.nearest_mm is None else round(float(self.nearest_mm), 1),
                "blocked": self.blocked,
                "blocked_frac": None if self.blocked_frac is None else round(float(self.blocked_frac), 3),
                "depth_ok": self.depth_ok, "fps": round(self.fps, 1),
                "hand_clear_sec": round(min(self.clear_sec if self.hand_clear_sec is None else self.hand_clear_sec,
                                            9999.0), 2),
                "hands": [h.summary() for h in self.hands]}

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ==================================================================== 한 손 판정
def _in_regions(x, y, regions, w, h):
    for poly in regions:
        pts = np.asarray(poly, dtype=np.float32) * np.float32([w, h])
        if cv2.pointPolygonTest(pts, (float(x), float(y)), False) >= 0:
            return True
    return False


def _point_depth(depth, x, y, r=2):
    """관절점 둘레 (2r+1)² 에서 0 이 아닌 깊이의 중앙값 (없으면 0) — 관절점 한 픽셀은 손가락 가장자리에 걸려 0 일 때가 많음"""
    h, w = depth.shape[:2]
    xi, yi = int(round(x)), int(round(y))
    win = depth[max(yi - r, 0):min(yi + r + 1, h), max(xi - r, 0):min(xi + r + 1, w)]
    win = win[win > 0]
    return float(np.median(win)) if win.size else 0.0


def _background_depth(depth, pts, margin=0.3):
    """손 관절점 상자를 margin 만큼 넓힌 테두리(손 상자 바깥)의 깊이 70% 값 — 손 뒤 물체 (없으면 None)"""
    h, w = depth.shape[:2]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    mx, my = max((x2 - x1) * margin, 10.0), max((y2 - y1) * margin, 10.0)
    X1, Y1 = int(max(x1 - mx, 0)), int(max(y1 - my, 0))
    X2, Y2 = int(min(x2 + mx, w - 1)), int(min(y2 + my, h - 1))
    ring = np.zeros((h, w), bool)
    ring[Y1:Y2 + 1, X1:X2 + 1] = True
    ring[int(max(y1, 0)):int(min(y2, h - 1)) + 1, int(max(x1, 0)):int(min(x2, w - 1)) + 1] = False
    vals = depth[ring]
    vals = vals[vals > 0]
    return float(np.percentile(vals, 70)) if vals.size >= 20 else None


def measure_hand(hand, depth, depth_ok=True, regions=None):
    """Hand 하나 → HandInfo (무시 영역 밖 관절점이 없으면 None)"""
    regions = config.HAND_IGNORE_REGIONS if regions is None else regions
    h, w = depth.shape[:2] if depth is not None else (0, 0)
    pts = np.asarray(hand.points, dtype=np.float64).reshape(-1, 2)
    if depth is not None:
        keep = [(0 <= x < w and 0 <= y < h and not _in_regions(x, y, regions, w, h)) for x, y in pts]
        pts = pts[np.asarray(keep, bool)] if len(pts) else pts
    if not len(pts):
        return None
    if hand.score < config.HAND_MIN_SCORE:
        return HandInfo(pts, hand.score, None, 0, None, None, False, False, f"low score {hand.score:.2f}")

    vals = np.array([_point_depth(depth, x, y) for x, y in pts]) if (depth_ok and depth is not None) else np.zeros(0)
    valid = vals[vals > 0]
    if valid.size < config.HAND_MIN_VALID:
        why = "no depth (closer than min range)" if depth_ok else "depth not synced"
        return HandInfo(pts, hand.score, 0.0, int(valid.size), None, None, True, True, why)

    near = float(np.percentile(valid, 20))
    spread = float(np.percentile(valid, 90) - np.percentile(valid, 10))
    bg = _background_depth(depth, pts)
    gap = None if bg is None else bg - float(np.median(valid))
    real = (not config.HAND_IGNORE_FLAT or gap is None
            or gap >= config.HAND_GAP_MM or spread >= config.HAND_SPREAD_MM)
    if not real:
        return HandInfo(pts, hand.score, near, int(valid.size), gap, spread, False, False, "flat (printed?)")
    if near >= config.HAND_NEAR_MM:
        return HandInfo(pts, hand.score, near, int(valid.size), gap, spread, True, False, "far")
    return HandInfo(pts, hand.score, near, int(valid.size), gap, spread, True, True, "near")


def lens_blocked(color, depth):
    """(가림?, 가운데 깊이 없음 비율, 밝기, 무늬) — 가운데 60% 영역"""
    h, w = depth.shape[:2]
    ys, xs = slice(int(h * 0.2), int(h * 0.8)), slice(int(w * 0.2), int(w * 0.8))
    frac = float(np.mean(depth[ys, xs] == 0))
    gray = cv2.cvtColor(color[ys, xs], cv2.COLOR_BGR2GRAY) if color.ndim == 3 else color[ys, xs]
    bright = float(gray.mean())
    texture = float(cv2.Laplacian(gray, cv2.CV_64F).std())
    blocked = frac >= config.HAND_BLOCK_INVALID_FRAC and (bright < config.HAND_BLOCK_DARK
                                                          or texture < config.HAND_BLOCK_TEXTURE)
    return blocked, frac, bright, texture


# ==================================================================== 디바운스
class Debouncer:
    def __init__(self, enter=None, exit_=None, now=None):
        self.enter = config.HAND_ENTER_FRAMES if enter is None else enter
        self.exit = config.HAND_EXIT_FRAMES if exit_ is None else exit_
        self.present = False
        self.hits = self.misses = 0
        self.last_hit = time.monotonic() if now is None else now   # 시작 직후는 '방금 봤다' 고 봄 (바로 움직이지 않게)

    def update(self, hit, now):
        if hit:
            self.hits, self.misses, self.last_hit = self.hits + 1, 0, now
            if self.hits >= self.enter:
                self.present = True
        else:
            self.hits, self.misses = 0, self.misses + 1
            if self.misses >= self.exit:
                self.present = False
        return self.present

    def force(self, now):
        """카메라가 끊김 → 바로 있음 (clear 시간도 처음부터)"""
        self.present, self.hits, self.misses, self.last_hit = True, self.enter, 0, now

    def clear_sec(self, now):
        return max(now - self.last_hit, 0.0)


# ==================================================================== 프레임 → Report
class HandGuard:
    def __init__(self, detector, now=None):
        self.detector = detector
        self.deb = Debouncer(now=now)
        self._times = []
        self._reason = "hand"
        self.last_hand = self.deb.last_hit     # 손만 (렌즈 가림 빼고) 마지막으로 잡힌 시각

    def _fps(self, now):
        self._times = [t for t in self._times if now - t < 1.0] + [now]
        return float(len(self._times))

    def process(self, color, depth, now=None, depth_ok=True):
        """color: BGR, depth: 컬러에 맞춘 깊이 mm (uint16) 또는 None, now: time.monotonic()"""
        now = time.monotonic() if now is None else now
        if depth is None:
            depth, depth_ok = np.zeros(color.shape[:2], np.uint16), False
        hands = []
        for hand in self.detector.detect(color, now * 1000.0):
            info = measure_hand(hand, depth, depth_ok)
            if info is not None:
                hands.append(info)
        counted = [h for h in hands if h.counted]
        blocked, frac = False, None
        if depth_ok:
            blocked, frac, _, _ = lens_blocked(color, depth)
        raw = bool(counted) or blocked
        if counted:
            self.last_hand = now
        present = self.deb.update(raw, now)
        reason = "hand" if counted else ("lens_blocked" if blocked else "")
        if reason:
            self._reason = reason
        elif present:
            reason = self._reason               # 디바운스 해제 전 (방금까지 있었던 이유)
        near = min((h.near_mm for h in hands if h.real and h.near_mm is not None), default=None)
        return Report(time.time(), raw, present, reason if present else "", self.deb.clear_sec(now), hands, near,
                      blocked, frac, self._fps(now), depth_ok, max(now - self.last_hand, 0.0))

    def stale(self, now=None):
        """카메라 사진이 안 옴 → 있음"""
        now = time.monotonic() if now is None else now
        self.deb.force(now)
        self.last_hand = now
        self._reason = "camera_stale"
        return Report(time.time(), True, True, "camera_stale", 0.0, depth_ok=False)


# ==================================================================== MediaPipe 손 스켈레톤
class MediaPipeHands:
    """MediaPipe 손 21점. HAND_MODEL_FILE(hand_landmarker.task) 이 있으면 Tasks API, 없으면 옛 mp.solutions.hands"""

    def __init__(self, model_file=None, max_hands=None, min_score=None):
        try:
            import mediapipe as mp
        except ImportError as e:
            raise RuntimeError("mediapipe 가 없습니다 — pip install mediapipe (README 15절)") from e
        self.mp = mp
        model_file = model_file or config.HAND_MODEL_FILE
        max_hands = max_hands or config.HAND_MAX_HANDS
        # 판정에서 HAND_MIN_SCORE 로 다시 거르므로 모델 문턱은 조금 낮게 (손을 덜 놓치게)
        th = 0.8 * (min_score if min_score is not None else config.HAND_MIN_SCORE)
        self._last_ts = -1
        if os.path.exists(model_file):
            from mediapipe.tasks.python import BaseOptions, vision
            opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_file), running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands, min_hand_detection_confidence=th, min_hand_presence_confidence=th,
                min_tracking_confidence=th)
            self._lm, self.kind = vision.HandLandmarker.create_from_options(opts), "tasks"
        elif hasattr(mp, "solutions"):
            self._lm = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=max_hands, model_complexity=0,
                                                min_detection_confidence=th, min_tracking_confidence=th)
            self.kind = "solutions"
        else:
            raise RuntimeError(f"손 모델 파일이 없습니다: {model_file}\n"
                               "  이 mediapipe 버전에는 mp.solutions 가 없어 Tasks 모델 파일이 필요합니다 (README 15절)")

    def detect(self, bgr, t_ms):
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        out = []
        if self.kind == "tasks":
            ts = max(int(t_ms), self._last_ts + 1)          # VIDEO 모드는 시각이 계속 늘어야 함
            self._last_ts = ts
            res = self._lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
            for lms, hd in zip(res.hand_landmarks, res.handedness):
                pts = np.array([[l.x * w, l.y * h] for l in lms])
                out.append(Hand(pts, float(hd[0].score) if hd else 1.0))
        else:
            res = self._lm.process(rgb)
            for i, lms in enumerate(res.multi_hand_landmarks or []):
                pts = np.array([[l.x * w, l.y * h] for l in lms.landmark])
                score = res.multi_handedness[i].classification[0].score if res.multi_handedness else 1.0
                out.append(Hand(pts, float(score)))
        return out


def make_detector():
    return MediaPipeHands()


# ==================================================================== 그림 (hand_check · 디버그 토픽)
RED, YELLOW, GRAY, GREEN, BLUE = (0, 0, 255), (0, 220, 255), (150, 150, 150), (0, 200, 0), (255, 120, 0)


def draw(color, report, regions=None):
    img = color.copy()
    h, w = img.shape[:2]
    regions = config.HAND_IGNORE_REGIONS if regions is None else regions
    for poly in regions:
        pts = (np.asarray(poly, dtype=np.float32) * np.float32([w, h])).astype(np.int32)
        cv2.polylines(img, [pts], True, BLUE, 2)
    for hi in report.hands:
        c = RED if hi.counted else (YELLOW if hi.real else GRAY)
        p = hi.points
        if len(p) == 21:
            for a, b in HAND_CONNECTIONS:
                cv2.line(img, tuple(map(int, p[a])), tuple(map(int, p[b])), c, 2)
        for x, y in p:
            cv2.circle(img, (int(x), int(y)), 3, c, -1)
        f = lambda v: "-" if v is None else f"{v:.0f}"
        label = f"{f(hi.near_mm)}mm gap {f(hi.gap_mm)} spr {f(hi.spread_mm)} {hi.why}"
        x0, y0 = int(p[:, 0].min()), max(int(p[:, 1].min()) - 8, 14)
        cv2.putText(img, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, label, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    if report.present:
        banner, c = f"STOP ({report.reason})", RED
    else:
        banner, c = f"OK  clear {min(report.clear_sec, 999):.1f}s", GREEN
    extra = f"  blocked {report.blocked_frac:.2f}" if report.blocked_frac is not None else "  depth: none"
    cv2.rectangle(img, (0, 0), (w, 26), c, -1)
    cv2.putText(img, banner + extra + f"  {report.fps:.0f}fps", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)
    return img
