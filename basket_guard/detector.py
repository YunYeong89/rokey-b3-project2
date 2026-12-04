"""인식 — 사람(YOLOv8n) · 장바구니(ArUco / 커스텀 YOLO / 색상 / COCO 대용) · QR · 움직임.

장바구니는 COCO 에 없는 물체라 커스텀 가중치가 없으면 바로 못 찾는다. 그래서 학습 없이 쓸 수 있는 방법을 같이 둔다.
  aruco : 장바구니에 마커 한 장 (python main.py --make-markers). 가장 확실하고 가볍다 (권장)
  yolo  : models/basket.pt 가 있으면 (직접 학습한 가중치)
  color : 실행 화면에서 C 키 → 장바구니 클릭 → 그 색 덩어리를 추적
  coco  : 테스트용으로 COCO 물체(가방·캐리어 등)를 장바구니 대신 (config.BASKET_COCO_CLASSES)
"""
from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

import config


# ==================================================================== 상자 계산 (state_manager 도 사용)
def box_area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def box_center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def overlap_ratio(a, b):
    """a 의 넓이 중 b 와 겹치는 비율 (0~1)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = box_area(a)
    return (ix * iy) / area if area > 0 else 0.0


def rect_distance(pt, r):
    """점이 사각형 안이면 0, 밖이면 가장 가까운 변까지 거리."""
    dx = max(r[0] - pt[0], 0, pt[0] - r[2])
    dy = max(r[1] - pt[1], 0, pt[1] - r[3])
    return math.hypot(dx, dy)


def norm_to_px(rect, w, h):
    x1, y1, x2, y2 = rect
    return (int(round(min(x1, x2) * w)), int(round(min(y1, y2) * h)),
            int(round(max(x1, x2) * w)), int(round(max(y1, y2) * h)))


@dataclass
class Detection:
    box: tuple            # (x1, y1, x2, y2) px
    conf: float = 1.0
    label: str = ""
    source: str = ""      # yolo / aruco / color / coco / motion

    @property
    def center(self):
        return box_center(self.box)


# ==================================================================== 사람 (YOLOv8n)
def _torch_threads():
    import torch
    torch.set_num_threads(int(config.YOLO_THREADS or max(1, min(4, (os.cpu_count() or 2) // 2))))


class PersonDetector:
    """사람(YOLOv8n, COCO) — 매 프레임. (설정 시) COCO 대용 물체도 같이."""

    def __init__(self, weights=config.YOLO_WEIGHTS, imgsz=None, conf=config.YOLO_CONF,
                 device=config.YOLO_DEVICE, proxy_classes=config.BASKET_COCO_CLASSES):
        self.weights, self.conf, self.device = weights, conf, device
        self.imgsz = imgsz or config.YOLO_IMGSZ
        self.proxy_names = set(proxy_classes or [])
        self.model = None
        self.kind = "YOLOv8n"
        self.error = None
        self.classes = [0]
        self.proxy_ids = {}      # 클래스 번호 → 이름 (COCO 대용 물체)
        self.last_ms = 0.0

    @property
    def available(self):
        return self.model is not None

    def load(self):
        try:
            from ultralytics import YOLO
        except Exception as e:   # ImportError 외에 torch/torchvision 버전 문제도 여기서 난다
            self.error = f"ultralytics 를 불러오지 못함 ({type(e).__name__}: {str(e)[:80]})"
            return False
        try:
            _torch_threads()
            os.makedirs(os.path.dirname(self.weights) or ".", exist_ok=True)
            self.model = YOLO(self.weights)    # 파일이 없으면 이 경로로 자동 다운로드
            self.proxy_ids = {i: n for i, n in self.model.names.items() if n in self.proxy_names}
            self.classes = [0] + sorted(self.proxy_ids)
            self.model.predict(np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), np.uint8),
                               imgsz=self.imgsz, device=self.device, verbose=False)   # 첫 추론 지연 미리
            return True
        except Exception as e:
            self.model = None
            self.error = f"YOLOv8n 를 불러오지 못함 ({type(e).__name__}: {str(e)[:80]})"
            return False

    def detect(self, frame):
        """(사람 목록, COCO 대용 장바구니 후보 목록)."""
        t0 = time.perf_counter()
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=self.classes,
                               device=self.device, verbose=False)[0]
        persons, proxies = [], []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            for b, k, c in zip(xyxy, cls, confs):
                box = tuple(int(v) for v in b)
                if k == 0:
                    persons.append(Detection(box, float(c), "person", "yolo"))
                elif k in self.proxy_ids:
                    proxies.append(Detection(box, float(c), self.proxy_ids[k], "coco"))
        self.last_ms = (time.perf_counter() - t0) * 1000
        return persons, proxies


def load_world_model(prompts):
    """문구를 심은 YOLO-World 를 models/ 에 저장해 두고 다음부터 그대로 쓴다 (CLIP 은 문구가 바뀔 때 한 번만 필요)."""
    import hashlib

    from ultralytics import YOLO
    names = list(prompts)
    tag = hashlib.sha1(("|".join(names) + os.path.basename(config.OPEN_VOCAB_WEIGHTS)).encode()).hexdigest()[:8]
    cached = os.path.join(config.MODELS_DIR, f"world_{tag}.pt")
    if not os.path.exists(cached):
        from ultralytics import YOLOWorld
        os.makedirs(config.MODELS_DIR, exist_ok=True)
        world = YOLOWorld(config.OPEN_VOCAB_WEIGHTS)      # 없으면 자동 다운로드
        world.set_classes(names)                          # CLIP 텍스트 인코더로 문구 → 특징 (처음 한 번)
        world.save(cached)
    return YOLO(cached)


def dedupe(dets, overlap=0.5):
    """같은 장바구니를 여러 방법이 잡은 것 · 큰 상자 안의 작은 상자를 하나로 (먼저 온 것이 우선)."""
    kept = []
    for d in dets:
        if any(overlap_ratio(d.box, k.box) >= overlap or overlap_ratio(k.box, d.box) >= overlap for k in kept):
            continue
        kept.append(d)
    return kept


def green_baskets(frame, work_width=640):
    """초록 장바구니 (색으로). 탁자 · 바닥에는 진한 초록이 없어서 색만으로 잘 갈린다."""
    scale = work_width / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = cv2.inRange(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), (35, 80, 40), (85, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if cv2.contourArea(c) / (scale * scale) < config.COLOR_MIN_AREA * 2:
            continue
        x, y, w, h = cv2.boundingRect(c)
        out.append(Detection((int(x / scale), int(y / scale), int((x + w) / scale), int((y + h) / scale)),
                             0.6, "green basket", "color"))
    return out


class BasketScanner:
    """장바구니 여러 개를 BASKET_DETECT_SEC 마다 별도 스레드에서 찾는다 (사람 인식 FPS 에 영향을 줄이려고).
    YOLO-World 문구(흰 상자 · 초록 장바구니) + 초록 색 + ArUco + (등록했으면) 색상. 결과는 latest()."""

    def __init__(self, prompts=config.BASKET_TEXT_PROMPTS, period=config.BASKET_DETECT_SEC, color_calib=None):
        self.prompts = [p for p in (prompts or []) if p.strip()]
        self.period = period
        self.helper = BasketDetector("auto", color_calib)     # ArUco · 등록 색상
        self.model = None
        self.error = None
        self.last_ms = 0.0
        self._cond = threading.Condition()
        self._frame, self._frame_t, self._frame_seq = None, 0.0, 0
        self._result = (0, [], 0.0)          # (번호, 장바구니 목록, 그 프레임 시각)
        self._running = False

    def methods(self):
        out = (["YOLO-World(" + ", ".join(self.prompts) + ")"] if self.model is not None else [])
        out += ["초록 색"] if config.BASKET_GREEN_COLOR else []
        out += [m for m in self.helper.methods() if m in ("aruco", "color")]
        return out

    def load(self):
        if not self.prompts:
            return True
        try:
            _torch_threads()
            self.model = load_world_model(self.prompts)
            self.model.predict(np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), np.uint8),
                               imgsz=config.BASKET_IMGSZ, verbose=False)
            return True
        except Exception as e:
            self.model = None
            self.error = f"YOLO-World(장바구니) 를 불러오지 못함 ({type(e).__name__}: {str(e)[:80]}) — 색 · 마커로만"
            return False

    def start(self):
        self._running = True
        threading.Thread(target=self._loop, daemon=True, name="basket-scan").start()

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()

    def submit(self, frame, t):
        with self._cond:
            self._frame, self._frame_t, self._frame_seq = frame, t, self._frame_seq + 1
            self._cond.notify()

    def latest(self):
        with self._cond:
            return self._result

    def _loop(self):
        done_seq, last = 0, 0.0
        while self._running:
            with self._cond:
                while self._running and self._frame_seq == done_seq:
                    self._cond.wait(0.5)
                frame, ft, done_seq = self._frame, self._frame_t, self._frame_seq
            if not self._running or frame is None:
                continue
            rest = self.period - (time.monotonic() - last)
            if rest > 0:
                time.sleep(rest)
                with self._cond:                    # 기다리는 동안 들어온 최신 프레임으로
                    frame, ft, done_seq = self._frame, self._frame_t, self._frame_seq
            last = time.monotonic()
            try:
                dets = self.scan(frame)
            except Exception as e:
                self.error = f"장바구니 찾기 오류 ({type(e).__name__}: {str(e)[:60]})"
                continue
            with self._cond:
                self._result = (self._result[0] + 1, dets, ft)

    def scan(self, frame):
        t0 = time.perf_counter()
        out = []
        if self.model is not None:
            r = self.model.predict(frame, imgsz=config.BASKET_IMGSZ, conf=config.BASKET_TEXT_CONF, verbose=False)[0]
            if r.boxes is not None:
                for b, k, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    out.append(Detection(tuple(int(v) for v in b), float(c), self.model.names[int(k)], "text"))
        if self.helper._aruco_detect is not None:
            out += self.helper._detect_aruco(frame)
        if config.BASKET_GREEN_COLOR:
            out += green_baskets(frame)
        if self.helper.color is not None:
            out += self.helper._detect_color(frame)
        limit = config.BASKET_MAX_AREA * frame.shape[0] * frame.shape[1]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return dedupe([d for d in out if box_area(d.box) <= limit])


# ==================================================================== 장바구니
def aruco_api():
    """OpenCV 4.7 전/후 API 차이를 감춘 (detect(gray), generate(id, size))."""
    if not hasattr(cv2, "aruco"):
        return None, None
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, config.ARUCO_DICT))
    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())
        detect = detector.detectMarkers
    else:
        params = aruco.DetectorParameters_create()
        detect = lambda gray: aruco.detectMarkers(gray, dictionary, parameters=params)   # noqa: E731
    if hasattr(aruco, "generateImageMarker"):
        generate = lambda mid, size: aruco.generateImageMarker(dictionary, mid, size)    # noqa: E731
    else:
        generate = lambda mid, size: aruco.drawMarker(dictionary, mid, size)              # noqa: E731
    return detect, generate


class BasketDetector:
    ORDER = ("aruco", "yolo", "text", "color", "coco")   # auto 일 때 우선순위

    def __init__(self, method=config.BASKET_METHOD, color_calib=None):
        self.method = method
        self.color = color_calib            # {"hue":, "s_min":, "v_min":, "hue_tol":, "ref_area":} 또는 None
        self._aruco_detect, _ = aruco_api()
        self._yolo = None
        self._yolo_ids = None
        self.error = None
        self.last_source = ""

    def load(self):
        if self.method in ("auto", "yolo") and os.path.exists(config.BASKET_YOLO_WEIGHTS):
            try:
                from ultralytics import YOLO
                self._yolo = YOLO(config.BASKET_YOLO_WEIGHTS)
                wanted = {n.lower() for n in config.BASKET_YOLO_CLASSES}
                ids = [i for i, n in self._yolo.names.items() if n.lower() in wanted]
                self._yolo_ids = ids or None          # 이름이 안 맞으면 모든 클래스
            except Exception as e:
                self._yolo = None
                self.error = f"장바구니 가중치 실패 ({type(e).__name__}: {str(e)[:60]})"

    def methods(self):
        """지금 쓸 수 있는 방법 (화면 표시용)."""
        ok = {"aruco": self._aruco_detect is not None, "yolo": self._yolo is not None,
              "text": bool(config.BASKET_TEXT_PROMPTS),
              "color": self.color is not None, "coco": bool(config.BASKET_COCO_CLASSES)}
        order = self.ORDER if self.method == "auto" else (self.method,)
        return [m for m in order if ok.get(m)]

    def detect(self, frame, proxies=(), last_box=None, zone=None):
        """장바구니 하나 (없으면 None). 앞 순서 방법에서 찾으면 뒤는 돌리지 않는다."""
        for m in self.methods():
            if m == "aruco":
                cands = self._detect_aruco(frame)
            elif m == "yolo":
                cands = self._detect_yolo(frame)
            elif m == "color":
                cands = self._detect_color(frame)
            else:                                   # text / coco: 사람 검출과 같은 추론에서 나온 후보
                cands = [d for d in proxies if d.source == m]
            limit = config.BASKET_MAX_AREA * frame.shape[0] * frame.shape[1]
            cands = [d for d in cands if box_area(d.box) <= limit]
            if cands:
                self.last_source = m
                return self._pick(cands, last_box, zone)
        return None

    @staticmethod
    def _pick(cands, last_box, zone):
        if last_box is not None:      # 직전 위치에서 가장 가까운 것 (여러 개일 때 바뀌지 않게)
            lc = box_center(last_box)
            return min(cands, key=lambda d: math.dist(d.center, lc))
        if zone is not None:
            inside = [d for d in cands if rect_distance(d.center, zone) == 0]
            if inside:
                return max(inside, key=lambda d: box_area(d.box))
        return max(cands, key=lambda d: box_area(d.box) * d.conf)

    def _detect_aruco(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._aruco_detect(gray)
        out = []
        if ids is None:
            return out
        wanted = set(config.ARUCO_BASKET_IDS or [])
        for c, mid in zip(corners, ids.flatten()):
            if wanted and int(mid) not in wanted:
                continue
            pts = c.reshape(-1, 2)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            out.append(Detection((int(x1), int(y1), int(x2), int(y2)), 1.0, f"aruco#{int(mid)}", "aruco"))
        return out

    def _detect_yolo(self, frame):
        r = self._yolo.predict(frame, imgsz=config.YOLO_IMGSZ, conf=config.YOLO_CONF, classes=self._yolo_ids,
                               device=config.YOLO_DEVICE, verbose=False)[0]
        out = []
        if r.boxes is not None:
            for b, k, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                out.append(Detection(tuple(int(v) for v in b), float(c), self._yolo.names[int(k)], "yolo"))
        return out

    # ---------------------------------------------------------- 색상
    @staticmethod
    def _color_mask(hsv, calib):
        h, tol = int(calib["hue"]), int(calib.get("hue_tol", config.COLOR_HUE_TOL))
        s_min, v_min = int(calib["s_min"]), int(calib["v_min"])
        lo, hi = h - tol, h + tol
        ranges = [(max(lo, 0), min(hi, 179))]
        if lo < 0:                         # 빨강처럼 0/179 경계를 넘는 색
            ranges.append((180 + lo, 179))
        if hi > 179:
            ranges.append((0, hi - 180))
        mask = None
        for a, b in ranges:
            m = cv2.inRange(hsv, (a, s_min, v_min), (b, 255, 255))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    def _detect_color(self, frame, work_width=640):
        scale = work_width / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = self._color_mask(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), self.color)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ref = float(self.color.get("ref_area") or 0)
        min_area = max(config.COLOR_MIN_AREA, 0.25 * ref)
        max_area = 4.0 * ref if ref else float("inf")
        out = []
        for c in contours:
            area = cv2.contourArea(c) / (scale * scale)
            if not (min_area <= area <= max_area):
                continue
            x, y, w, h = cv2.boundingRect(c)
            box = (int(x / scale), int(y / scale), int((x + w) / scale), int((y + h) / scale))
            conf = min(1.0, area / ref) if ref else 0.5
            out.append(Detection(box, conf, "color", "color"))
        return out

    def calibrate_color(self, frame, point):
        """클릭한 곳의 색을 장바구니 색으로 등록. (성공 여부, 메시지)."""
        h, w = frame.shape[:2]
        x, y = int(point[0]), int(point[1])
        r = max(4, w // 160)
        patch = cv2.cvtColor(frame[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1], cv2.COLOR_BGR2HSV)
        if patch.size == 0:
            return False, "화면 밖을 클릭했습니다"
        hue_ang = patch[..., 0].astype(np.float32) * (2 * np.pi / 180)      # 빨강 경계 때문에 원형 평균
        hue = (math.degrees(math.atan2(np.sin(hue_ang).mean(), np.cos(hue_ang).mean())) / 2) % 180
        sat, val = float(np.median(patch[..., 1])), float(np.median(patch[..., 2]))
        if sat < config.COLOR_MIN_SAT:
            return False, f"채도가 낮은 색(흰/회/검, S={sat:.0f})은 색상 인식이 어렵습니다 — ArUco 마커를 붙여 주세요"
        calib = {"hue": round(hue), "hue_tol": config.COLOR_HUE_TOL,
                 "s_min": int(max(config.COLOR_MIN_SAT, sat * 0.5)), "v_min": int(max(40, val * 0.4)), "ref_area": 0}
        mask = self._color_mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), calib)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        lab = labels[min(y, h - 1), min(x, w - 1)]
        if lab == 0:
            return False, "클릭한 곳에서 색 덩어리를 찾지 못했습니다 — 장바구니 몸통을 클릭해 주세요"
        calib["ref_area"] = int(stats[lab, cv2.CC_STAT_AREA])
        if calib["ref_area"] < config.COLOR_MIN_AREA:
            return False, f"색 덩어리가 너무 작습니다 ({calib['ref_area']}px) — 장바구니를 더 크게 비춰 주세요"
        self.color = calib
        return True, f"장바구니 색상 등록 (H={calib['hue']}, 면적 {calib['ref_area']}px)"


class PresenceChecker:
    """장바구니 인식이 끊겼을 때 '마지막 자리에 아직 그 모습이 있나' 확인.
    로봇 그리퍼가 상자 안에 들어가거나 잠깐 인식이 흔들려도 상자 몸통 · 벽은 그대로 보이므로 4x4 칸 색과 밝기 무늬로 비교한다.
    (실측: 그리퍼가 들어간 상자 일치율 0.75~0.88 · 상관 0.58~0.70 / 빈 선반 · 바닥 0~0.19 · 0.04~0.17)"""

    def __init__(self, match_min=config.PRESENCE_MATCH_MIN, ncc_min=config.PRESENCE_NCC_MIN, refresh_sec=2.0):
        self.match_min, self.ncc_min, self.refresh_sec = match_min, ncc_min, refresh_sec
        self.ref = None
        self._ref_t = -math.inf
        self.last_score = None

    @staticmethod
    def _feature(frame, box):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        patch = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV).astype(np.float32)
        cells = hsv.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3))
        gray = cv2.cvtColor(cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return cells, (gray - gray.mean()) / (gray.std() + 1e-6)

    def reset(self):
        self.ref, self._ref_t = None, -math.inf

    def remember(self, frame, box, t):
        """장바구니가 보관 구역에서 잘 보일 때 그 모습을 기억 (refresh_sec 마다 새로 — 조명 변화 따라감)."""
        if t - self._ref_t >= self.refresh_sec:
            f = self._feature(frame, box)
            if f is not None:
                self.ref, self._ref_t = f, t

    def check(self, frame, box):
        """True: 그 모습 그대로 / False: 달라짐 / None: 기억한 모습 없음."""
        if self.ref is None or box is None:
            return None
        f = self._feature(frame, box)
        if f is None:
            return None
        (rc, rg), (cc, cg) = self.ref, f
        match = float(((np.abs(rc[..., 1] - cc[..., 1]) < 22) & (np.abs(rc[..., 2] - cc[..., 2]) < 28)).mean())
        ncc = float((rg * cg).mean())
        self.last_score = (round(match, 2), round(ncc, 2))
        return match >= self.match_min and ncc >= self.ncc_min


class SceneChecker:
    """화면 전체 모습(160x90 흑백)이 기억한 것과 비슷한지 — 카메라가 흔들리거나 움직이거나 가려졌는지 알아챈다.
    사람이 지나가는 정도로는 크게 안 떨어지고, 카메라가 돌아가면 상관계수가 0 근처로 떨어진다."""

    def __init__(self, ncc_min=config.SCENE_NCC_MIN, size=(160, 90), refresh_sec=10.0):
        self.ncc_min, self.size, self.refresh_sec = ncc_min, size, refresh_sec
        self.ref = None
        self._ref_t = -math.inf
        self.last_ncc = None

    def _small(self, frame):
        g = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
        return (g - g.mean()) / (g.std() + 1e-6)

    def reset(self):
        self.ref, self._ref_t, self.last_ncc = None, -math.inf, None

    def remember(self, frame, t):
        """장바구니가 보관 구역에 잘 보이고 화면이 안정적일 때 (refresh_sec 마다) 기억."""
        if t - self._ref_t >= self.refresh_sec:
            self.ref, self._ref_t = self._small(frame), t

    def check(self, frame):
        """True: 평소 화면 / False: 크게 바뀜. 기억한 화면이 없으면 True."""
        if self.ref is None:
            return True
        self.last_ncc = float((self._small(frame) * self.ref).mean())
        return self.last_ncc >= self.ncc_min


# ==================================================================== QR
@dataclass
class QRResult:
    text: str
    points: np.ndarray | None
    t: float


class QRReader:
    def __init__(self, engine=config.QR_ENGINE):
        self.engine = None
        if engine in ("auto", "pyzbar"):
            try:
                from pyzbar import pyzbar     # libzbar0 가 없으면 여기서 실패 → OpenCV 사용
                self._zbar = pyzbar
                self.engine = "pyzbar"
            except Exception:
                pass
        if self.engine is None:
            # 4.8+ 의 QRCodeDetectorAruco 가 기울어진 QR 에 더 강하다
            self._cv = cv2.QRCodeDetectorAruco() if hasattr(cv2, "QRCodeDetectorAruco") else cv2.QRCodeDetector()
            self.engine = "opencv"

    def decode(self, frame):
        now = time.monotonic()
        out = []
        if self.engine == "pyzbar":
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for r in self._zbar.decode(gray, symbols=[self._zbar.ZBarSymbol.QRCODE]):
                pts = np.array([(p.x, p.y) for p in r.polygon], np.float32) if r.polygon else None
                out.append(QRResult(r.data.decode("utf-8", "replace"), pts, now))
            return out
        try:
            ok, texts, points, _ = self._cv.detectAndDecodeMulti(frame)
        except cv2.error:
            return out
        if ok and texts is not None:
            for text, pts in zip(texts, points if points is not None else [None] * len(texts)):
                if text:
                    out.append(QRResult(text, None if pts is None else np.asarray(pts, np.float32), now))
        return out


class AsyncQRScanner:
    """QR 을 별도 스레드에서 읽는다 (메인 루프 FPS 에 영향 없음). camera 를 주면 그 카메라를 직접 읽는다."""

    def __init__(self, reader=None, camera=None):
        self.reader = reader or QRReader()
        self.camera = camera
        self.enabled = False
        self.recent = []                 # 화면 표시용 (최근 1초)
        self._results = []
        self._frame = None
        self._cond = threading.Condition()
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="qr")
        self._thread.start()

    def submit(self, frame):
        if self.camera is not None or not self.enabled:
            return
        with self._cond:
            self._frame = frame
            self._cond.notify()

    def take(self):
        """지난번 이후 새로 읽힌 QR 목록."""
        with self._cond:
            out, self._results = self._results, []
        now = time.monotonic()
        self.recent = [r for r in self.recent if now - r.t < 1.0]
        return out

    def _loop(self):
        seq = -1
        while self._running:
            if not self.enabled:
                if self.camera is not None:
                    self.camera.decode_all = False
                time.sleep(0.1)
                continue
            if self.camera is not None:
                self.camera.decode_all = True
                frame, _, seq = self.camera.read(after_seq=seq, timeout=0.5)
            else:
                with self._cond:
                    if self._frame is None:
                        self._cond.wait(0.5)
                    frame, self._frame = self._frame, None
            if frame is None:
                continue
            results = self.reader.decode(frame)
            if results:
                with self._cond:
                    self._results.extend(results)
                self.recent = [r for r in self.recent if results[0].t - r.t < 1.0] + results
            time.sleep(1.0 / config.QR_SCAN_HZ)

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


# ==================================================================== 움직임
@dataclass
class MotionResult:
    motion: bool = False
    ratio: float = 0.0
    boxes: tuple = ()          # 움직인 덩어리 (YOLO 를 못 쓸 때 사람 대신)
    lighting: bool = False     # 화면 전체가 바뀜 → 조명 변화로 보고 무시


class MotionDetector:
    def __init__(self, width=config.MOTION_WIDTH, threshold=config.MOTION_DIFF_THRESHOLD,
                 min_ratio=config.MOTION_MIN_RATIO, alpha=0.08):
        self.width, self.threshold, self.min_ratio, self.alpha = width, threshold, min_ratio, alpha
        self._bg = None

    def reset(self):
        self._bg = None

    def update(self, frame, rects):
        """rects(px) 안에서 움직임이 있는지. 배경은 천천히 따라간다."""
        h, w = frame.shape[:2]
        scale = self.width / w
        small = cv2.resize(frame, (self.width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self._bg is None or self._bg.shape != gray.shape:
            self._bg = gray.astype(np.float32)
            return MotionResult()
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self._bg))
        _, changed = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        cv2.accumulateWeighted(gray, self._bg, self.alpha)
        if cv2.countNonZero(changed) / changed.size > config.MOTION_LIGHT_CHANGE_RATIO:
            self._bg = gray.astype(np.float32)
            return MotionResult(lighting=True)
        zone = np.zeros_like(changed)
        for r in rects:
            x1, y1, x2, y2 = (int(v * scale) for v in r)
            zone[max(0, y1):y2, max(0, x1):x2] = 255
        area = cv2.countNonZero(zone)
        if area == 0:
            return MotionResult()
        changed = cv2.bitwise_and(changed, zone)
        ratio = cv2.countNonZero(changed) / area
        boxes = []
        if ratio >= self.min_ratio:
            blobs = cv2.dilate(changed, np.ones((5, 5), np.uint8), iterations=2)
            contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if cv2.contourArea(c) < 0.004 * changed.size:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                boxes.append(Detection((int(x / scale), int(y / scale), int((x + bw) / scale), int((y + bh) / scale)),
                                       0.5, "motion", "motion"))
        return MotionResult(ratio >= self.min_ratio, ratio, tuple(boxes))
