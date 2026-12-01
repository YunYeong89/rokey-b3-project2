"""봉투 · 상자 테두리 → 20 x 15cm 직사각형 (물건을 집기 전에, 봉투마다 한 번)

  1. 봉투 마스크 : SAM3 가 있으면 글자("plastic bag")로, 없으면 Grounding DINO 상자 → SAM2.1 tiny (작은 모델, CPU 1~2초)
  2. 마스크 픽셀 + RealSense 깊이 → 로봇 base 좌표 (깊이가 빈 픽셀은 가까운 값) → 위에서 본 모양 (4mm 격자)
  3. 손잡이 · 꼬리처럼 가는 부분은 떼고 (중심이 쏠리지 않게), 남은 모양의 넓이 중심 = 중앙 점
  4. 테두리를 감싸는 가장 작은 직사각형의 긴 쪽 = 긴 변 방향 → 중앙 점에 BAG_LONG x BAG_SHORT 직사각형
  5. 확인: 직사각형이 봉투 안에 들어가나 · 티칭한 자리에서 너무 멀지 않나 · 여러 장이 서로 맞나 → 아니면 BagError (로봇을 움직이지 않음)
  6. data/bag_rect.json 에 저장, config.BASKET_CENTER · BASKET_YAW · BASKET_SIZE 를 이 값으로 (바닥 높이 · 그리퍼 방향은 티칭 값)
"""
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy import ndimage

import config
from vision import geometry

CELL = 4.0                       # 위에서 본 격자 한 칸 (mm)


class BagError(RuntimeError):
    """봉투를 믿을 만하게 찾지 못함 — 담기를 시작하지 않는다"""


@dataclass
class BagRect:
    x: float                     # 중앙 점 (base mm)
    y: float
    yaw: float                   # 긴 변이 base x 축과 이루는 각 (deg, -90 ~ 90)
    long: float                  # 직사각형 크기 (mm)
    short: float
    cover: float                 # 직사각형 중 봉투 안에 있는 비율
    seen_long: float             # 인식한 테두리(손잡이 뺀)를 감싸는 직사각형 크기 (mm)
    seen_short: float
    area_cm2: float
    score: float = 0.0           # SAM 점수
    shifted: float = 0.0         # 봉투 안에 들어가게 중앙 점을 옮긴 거리 (mm)
    spread: float = 0.0          # 여러 장 사이 중심 차이 (mm)
    height: float = 0.0          # 봉투 높이 (바닥 기준, 90% 값 mm)

    def corners(self):
        a = math.radians(self.yaw)
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        c = np.array([self.x, self.y])
        return [c + su * u * self.long / 2 + sv * v * self.short / 2 for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def base_to_pixel(p, intrinsics, posx):
    """base 좌표 (mm) → 픽셀 (u, v)"""
    q = np.linalg.inv(geometry.pose_matrix(posx) @ geometry._GRIPPER2CAM) @ np.array([p[0], p[1], p[2], 1.0])
    return (q[0] / q[2] * intrinsics["fx"] + intrinsics["ppx"], q[1] / q[2] * intrinsics["fy"] + intrinsics["ppy"])


def norm_yaw(deg):
    """직사각형은 180° 돌려도 같음 → (-90, 90]"""
    d = (deg + 90.0) % 180.0 - 90.0
    return 90.0 if d == -90.0 else d


# ==================================================================== 1. 마스크
class BagMasker:
    """봉투 마스크 후보 [(점수, 마스크)] — SAM3 (이미 떠 있으면) 또는 Grounding DINO 상자 + SAM2"""

    def __init__(self, detector=None):
        self.detector = detector
        self.sam = None
        self.box = None                                            # 같은 자리에서 여러 장 찍을 때 상자는 한 번만 찾음

    def new_scene(self):
        self.box = None

    def masks(self, bgr, hint=None):
        """hint: 봉투가 있을 것으로 보는 픽셀 (u, v) — 상자를 못 찾았을 때만 씀"""
        if hasattr(self.detector, "segment_words"):
            return self.detector.segment_words(bgr, config.BAG_PROMPTS, config.BAG_MIN_SCORE)
        if self.box is None:
            self.box = self._box(bgr)
        return self._sam2(bgr, self.box, hint)

    def _box(self, bgr):
        """Grounding DINO 로 봉투 상자 → [x1, y1, x2, y2] 또는 None"""
        if not hasattr(self.detector, "detect"):
            try:
                from vision.detector import Detector
                self.detector = Detector()
            except Exception as e:
                print(f"    [bag] Grounding DINO 를 못 써서 티칭한 자리의 점으로 찾습니다 ({type(e).__name__})")
                self.detector = False
        if not self.detector:
            return None
        names = [p.lower() for p in config.BAG_PROMPTS]
        boxes = [b for p in names for b in self.detector.detect(bgr, p) if b.score >= config.BAG_MIN_SCORE]
        best = max(boxes, key=lambda b: b.score, default=None)
        return None if best is None else [best.x1, best.y1, best.x2, best.y2]

    def _load_sam2(self):
        import torch
        from transformers import Sam2Model, Sam2Processor
        print(f"    [bag] SAM2 불러오는 중 ({config.SAM2_MODEL}) ...")
        dev = config.DEVICE if config.DEVICE != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch, self.device = torch, dev
        self.proc = Sam2Processor.from_pretrained(config.SAM2_MODEL)
        self.sam = Sam2Model.from_pretrained(config.SAM2_MODEL).to(dev).eval()

    def _sam2(self, bgr, box, hint):
        from PIL import Image
        if box is None and hint is None:
            return []
        if self.sam is None:
            self._load_sam2()
        kw = {}
        if box is not None:
            kw["input_boxes"] = [[[float(v) for v in box]]]
        else:                                                      # 티칭한 자리 둘레 점 5개
            u, v = hint
            r = 0.06 * max(bgr.shape[:2])
            kw["input_points"] = [[[[u, v], [u - r, v], [u + r, v], [u, v - r], [u, v + r]]]]
            kw["input_labels"] = [[[1] * 5]]
        x = self.proc(images=Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), return_tensors="pt", **kw).to(self.device)
        with self.torch.no_grad():
            o = self.sam(**x, multimask_output=True)
        ms = self.proc.post_process_masks(o.pred_masks.cpu(), x["original_sizes"].cpu())[0][0].numpy().astype(bool)
        sc = o.iou_scores[0, 0].float().cpu().numpy()
        return sorted(((float(s), m) for s, m in zip(sc, ms) if s >= config.BAG_MIN_SCORE), key=lambda t: -t[0])


# ==================================================================== 2 ~ 4. 마스크 → 직사각형
def _largest(mask):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    return lab == 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))


def mask_points(mask, depth, intrinsics, posx):
    """마스크 픽셀 → base 좌표 점 (N, 3). 깊이가 비었거나 엉뚱한 픽셀은 마스크 안 가까운 깊이로 채움 → (점, 믿을 만한 깊이 비율)"""
    mask = _largest(ndimage.binary_fill_holes(mask))
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return np.zeros((0, 3)), 0.0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m, z = mask[y0:y1, x0:x1], depth[y0:y1, x0:x1].astype(float)
    T = geometry.pose_matrix(posx) @ geometry._GRIPPER2CAM
    vv, uu = np.mgrid[y0:y1, x0:x1]
    rx, ry = (uu - intrinsics["ppx"]) / intrinsics["fx"], (vv - intrinsics["ppy"]) / intrinsics["fy"]
    height = T[2, 0] * rx * z + T[2, 1] * ry * z + T[2, 2] * z + T[2, 3] - config.BASKET_CENTER[2]
    good = m & (z > 0) & (height > -25.0) & (height < config.BAG_MAX_HEIGHT)          # 바닥 아래 · 너무 높은 깊이 = 잘못 잰 것
    ratio = float(good.sum()) / float(m.sum())
    if ratio < config.BAG_MIN_DEPTH:
        return np.zeros((0, 3)), ratio
    idx = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
    z = ndimage.median_filter(z[tuple(idx)], 5)
    zz, a, b = z[m], rx[m], ry[m]
    P = (T @ np.stack([a * zz, b * zz, zz, np.ones_like(zz)]))[:3].T
    return P, ratio


def cut_off(P, mask, g, org):
    """봉투 몸통(손잡이 뺀 모양 g)이 사진 가장자리에서 잘린 길이 (mm)"""
    m = _largest(ndimage.binary_fill_holes(mask))
    ys, xs = np.where(m)                                               # mask_points 의 점 순서와 같음
    edge = (ys < 2) | (xs < 2) | (ys >= m.shape[0] - 2) | (xs >= m.shape[1] - 2)
    if not edge.any():
        return 0.0
    ij = np.unique(np.floor((P[edge, :2] - org) / CELL).astype(int), axis=0)
    near = ndimage.binary_dilation(g, iterations=2)
    ij = ij[(ij >= 0).all(1) & (ij < np.array(g.shape)).all(1)]
    ij = ij[near[ij[:, 0], ij[:, 1]]] if len(ij) else ij
    return float(np.linalg.norm((ij.max(0) - ij.min(0)) * CELL)) if len(ij) else 0.0


def top_view(P):
    """base 점 → (위에서 본 모양 (격자 bool), 격자 원점 xy) — 구멍을 메우고 손잡이 · 꼬리를 뗌"""
    pad = 60.0
    org = P[:, :2].min(0) - pad
    n = np.ceil((P[:, :2].max(0) + pad - org) / CELL).astype(int)
    g = np.zeros(n, bool)
    ij = np.floor((P[:, :2] - org) / CELL).astype(int)
    g[ij[:, 0], ij[:, 1]] = True

    def disc(mm):
        r = max(int(round(mm / CELL)), 1)
        a, b = np.mgrid[-r:r + 1, -r:r + 1]
        return a * a + b * b <= r * r
    g = ndimage.binary_fill_holes(ndimage.binary_closing(g, disc(12.0)))
    body = _largest(ndimage.binary_opening(g, disc(config.BAG_HANDLE / 2)))
    return (body if body.any() else _largest(g)), org


def _cover(g, org, x, y, yaw, L, S, step=5.0):
    a = math.radians(yaw)
    u, v = np.meshgrid(np.arange(-L / 2, L / 2 + .1, step), np.arange(-S / 2, S / 2 + .1, step))
    px, py = x + u * math.cos(a) - v * math.sin(a), y + u * math.sin(a) + v * math.cos(a)
    i, j = np.floor((px - org[0]) / CELL).astype(int), np.floor((py - org[1]) / CELL).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < g.shape[0]) & (j < g.shape[1])
    return float(g[i[ok], j[ok]].sum()) / u.size


def fit_rect(g, org, default_yaw=0.0):
    """위에서 본 모양 → BagRect (조건에 안 맞으면 BagError)"""
    ij = np.argwhere(g)
    area = len(ij) * CELL * CELL
    L, S = config.BAG_LONG, config.BAG_SHORT
    lo, hi = config.BAG_AREA_CM2
    if not lo <= area / 100 <= hi:
        raise BagError(f"봉투로 본 넓이가 {area / 100:.0f}cm² — {lo:.0f}~{hi:.0f}cm² 여야 함 (다른 것을 봉투로 봤거나 봉투가 덜 펼쳐짐)")
    xy = org + (ij + 0.5) * CELL
    c = xy.mean(0)                                                    # 중앙 점 = 넓이 중심
    (_, (w, h), ang) = cv2.minAreaRect(cv2.convexHull(xy.astype(np.float32)))
    yaw, lw, sw = (ang, w, h) if w >= h else (ang + 90.0, h, w)
    if lw / max(sw, 1e-6) < config.BAG_MIN_ASPECT:                    # 거의 둥글거나 정사각형 → 긴 쪽을 알 수 없음
        print(f"    [bag] 긴 쪽이 뚜렷하지 않음 ({lw:.0f}x{sw:.0f}mm) → 티칭한 방향 {default_yaw:.0f}° 을 씁니다")
        yaw = default_yaw
    yaw = norm_yaw(yaw)
    best = (_cover(g, org, c[0], c[1], yaw, L, S), 0.0, c)
    if best[0] < 0.98:                                                # 조금 옮기면 봉투 안에 더 들어가나 (가장 적게 옮기는 것)
        r = config.BAG_MAX_NUDGE
        for dx in np.arange(-r, r + 1, 8.0):
            for dy in np.arange(-r, r + 1, 8.0):
                d = math.hypot(dx, dy)
                if d <= r:
                    k = _cover(g, org, c[0] + dx, c[1] + dy, yaw, L, S)
                    if k - 0.002 * d > best[0] - 0.002 * best[1]:
                        best = (k, d, c + [dx, dy])
    cover, moved, c = best
    if cover < config.BAG_MIN_COVER:
        raise BagError(f"{L / 10:.0f}x{S / 10:.0f}cm 직사각형이 봉투 안에 {cover * 100:.0f}% 만 들어감 (최소 {config.BAG_MIN_COVER * 100:.0f}%) "
                       f"— 봉투를 더 펼쳐 주세요 (인식한 크기 {lw:.0f}x{sw:.0f}mm)")
    return BagRect(float(c[0]), float(c[1]), float(yaw), L, S, cover, float(lw), float(sw), area / 100, shifted=moved)


# ==================================================================== 5 ~ 6. 여러 장 확인 · 저장
class BagFinder:
    def __init__(self, detector=None, masker=None):
        self.masker = masker or BagMasker(detector)
        # 티칭한(또는 예시) 자리 — 인식한 값을 config 에 덮어써도 기준은 이대로
        self.home, self.home_yaw = list(config.BASKET_CENTER), float(config.BASKET_YAW)

    def one(self, color, depth, intrinsics, posx):
        """사진 한 장 → (BagRect, 마스크). 못 찾으면 BagError"""
        hint = base_to_pixel(self.home[:3], intrinsics, posx)
        why = "봉투가 보이지 않음 (봉투 촬영 자세 · 조명 확인)"
        for score, mask in self.masker.masks(color, hint):
            P, ratio = mask_points(mask, depth, intrinsics, posx)
            if len(P) == 0:
                why = f"봉투 깊이를 {ratio * 100:.0f}% 만 읽음 (최소 {config.BAG_MIN_DEPTH * 100:.0f}%) — 조명 반사 · 카메라 거리 확인"
                continue
            g, org = top_view(P)
            cut = cut_off(P, mask, g, org)
            if cut > config.BAG_MAX_CUT:
                why = (f"봉투가 사진 밖으로 나감 ({cut:.0f}mm 잘림 — 중심이 쏠림) "
                       "— 봉투를 화면 가운데로 옮기거나 봉투 촬영 자세를 더 높게 (teach.py 봉투촬영)")
                continue
            try:
                r = fit_rect(g, org, default_yaw=self.home_yaw)
            except BagError as e:
                why = str(e)
                continue
            d = math.hypot(r.x - self.home[0], r.y - self.home[1])
            if d > config.BAG_MAX_SHIFT:
                why = (f"봉투 중심 ({r.x:.0f}, {r.y:.0f}) 이 티칭한 자리 ({self.home[0]:.0f}, {self.home[1]:.0f}) 에서 {d:.0f}mm — "
                       f"{config.BAG_MAX_SHIFT:.0f}mm 넘게 떨어짐 (봉투를 옮기거나 teach.py 봉투바닥)")
                continue
            r.score = score
            r.height = float(np.percentile(P[:, 2] - self.home[2], 90))
            return r, mask
        raise BagError(why)

    def locate(self, capture, posx, save=True):
        """capture() → (컬러, 깊이, 내부값). BAG_SHOTS 장을 찍어 서로 맞는지 보고 평균 → BagRect"""
        got, why, shot, t0 = [], "", None, time.time()
        getattr(self.masker, "new_scene", lambda: None)()
        for _ in range(config.BAG_SHOTS + 2):                         # 실패한 장이 있으면 두 장까지 더
            shot = capture()
            try:
                got.append((*self.one(*shot, posx), shot))
            except BagError as e:
                why = str(e)
            if len(got) >= config.BAG_SHOTS:
                break
        if len(got) < max(2, (config.BAG_SHOTS + 1) // 2) and len(got) < config.BAG_SHOTS:
            raise BagError(f"봉투를 찾지 못했습니다 — {why}")
        C = np.array([[r.x, r.y] for r, _, _ in got])
        mid = np.median(C, axis=0)
        spread = float(np.linalg.norm(C - mid, axis=1).max())
        z = np.exp(2j * np.radians([r.yaw for r, _, _ in got])).mean()     # 180° 대칭인 각의 평균
        yaw = norm_yaw(math.degrees(np.angle(z)) / 2)
        turn = max(abs((r.yaw - yaw + 90) % 180 - 90) for r, _, _ in got)
        if spread > config.BAG_MAX_SPREAD or turn > config.BAG_MAX_TURN:
            raise BagError(f"찍을 때마다 봉투가 다르게 보임 (중심 {spread:.0f}mm · 방향 {turn:.0f}° 차이) — 봉투가 움직이거나 조명이 흔들리는지 확인")
        k = int(np.argmin(np.linalg.norm(C - mid, axis=1)))
        r, mask, shot = got[k]
        r.x, r.y, r.yaw, r.spread = float(mid[0]), float(mid[1]), yaw, spread
        if save:
            save_rect(r, mask, shot, posx)
        print(f"    [bag] 봉투 인식: 중심 ({r.x:.0f}, {r.y:.0f}) 긴 변 방향 {r.yaw:.0f}° → {r.long / 10:.0f}x{r.short / 10:.0f}cm 직사각형 "
              f"(테두리 {r.seen_long:.0f}x{r.seen_short:.0f}mm, 봉투 안 {r.cover * 100:.0f}%, SAM {r.score:.2f}, "
              f"{len(got)}장 차이 {spread:.0f}mm, {time.time() - t0:.1f}s)")
        return r


def save_rect(r, mask, shot, posx):
    """data/bag_rect.json + 확인용 그림 data/last_bag.jpg"""
    data = {**{k: round(v, 3) for k, v in asdict(r).items()}, "corners": [[round(float(v), 1) for v in c] for c in r.corners()],
            "floor_z": config.BASKET_CENTER[2], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = config.BAG_RECT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, config.BAG_RECT_FILE)
    img, (_, _, intr) = shot[0].copy(), shot
    cs, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (255, 120, 0), 2)
    zf = config.BASKET_CENTER[2]
    q = np.array([base_to_pixel([*c, zf], intr, posx) for c in r.corners()], int)
    cv2.polylines(img, [q], True, (0, 220, 0), 2)
    u, v = base_to_pixel([r.x, r.y, zf], intr, posx)
    cv2.circle(img, (int(u), int(v)), 6, (0, 0, 255), -1)
    cv2.imwrite(config.LAST_BAG_IMAGE, img)


def apply_rect(r):
    """인식한 직사각형을 봉투 자리로 (바닥 높이 · 그리퍼 방향은 티칭 값 그대로)"""
    config.BASKET_CENTER = [r.x, r.y] + list(config.BASKET_CENTER[2:])
    config.BASKET_YAW = r.yaw
    config.BASKET_SIZE = (r.long, r.short)
