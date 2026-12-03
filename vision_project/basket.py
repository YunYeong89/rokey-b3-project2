"""봉투 높이 지도와 넣을 자리 (pickplace_sam2 logic/basket.py 포팅, 단위 mm, 설정은 resource/place.json).

봉투 안을 격자로 나눠 칸마다 높이(바닥 기준)를 잰다: 바닥보다 occupied_height 이상 = 물건, 깊이 없음 = 모름
(단, 카메라와 그 바닥 사이를 물건이 가로막는 칸은 가려진 바닥으로 보고 비었다고 취급).
상품 자리(크기 + 안전 여유)를 봉투 가로/세로 두 방향으로 찾는다: 받침면 = 자리 안 가장 높은 곳,
그 높이 근처 칸이 min_support_ratio 이상, 받침면 + 상품 높이 <= fill_limit, 깨지기 쉬운 물건 · 더 가벼운 물건 위에는
쌓지 않음 -> 낮은 받침면, 로봇에 가까운 자리, 구석 순서. 상품은 정면(수평)으로 쥐고 넣으므로 둘레 손가락 자리
검사와 안 물건 옮기기는 없음 (그리퍼 몸통은 place.py가 검사).
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
from scipy import ndimage


TOP_CELL = 4.  # mm, top-view grid of the bag outline


# ---------------------------------------------------------------- bag rectangle (pickplace_sam2 vision/bag.py)
# SAM3 bag mask + depth -> base points -> top-view outline without handles -> area centroid = center, long side of
# the outline's minimum-area rectangle = yaw -> config.size [long, short] rectangle that must lie inside the outline;
# several frames must agree. Floor z = the lowest broad level under the mask.
def norm_yaw(deg):
    """A rectangle is the same turned by 180 deg -> (-90, 90]"""
    deg = (deg+90.) % 180.-90.
    return 90. if deg == -90. else deg


def largest(mask):
    labels, count = ndimage.label(mask)
    return mask if count == 0 else labels == 1+int(np.argmax(ndimage.sum(mask, labels, range(1, count+1))))


def disc(mm):
    r = max(int(round(mm/TOP_CELL)), 1)
    a, b = np.mgrid[-r:r+1, -r:r+1]
    return a*a+b*b <= r*r


def mask_points(mask, depth, intrinsics, pose, geometry, config):
    """Bag mask -> (base points mm of every mask pixel, floor z mm, readable depth ratio, filled mask). Pixels with no
    depth or readings below the floor / above basket_max_height take the nearest good depth (plastic reads poorly)."""
    mask = largest(ndimage.binary_fill_holes(mask))
    v, u = np.nonzero(mask)
    v0, v1, u0, u1 = v.min(), v.max()+1, u.min(), u.max()+1
    inside, d = mask[v0:v1, u0:u1], np.asarray(depth[v0:v1, u0:u1], float)
    fx, fy, cx, cy = intrinsics
    vv, uu = np.mgrid[v0:v1, u0:u1]
    rays = np.stack([(uu-cx)/fx, (vv-cy)/fy, np.ones(inside.shape)], -1)
    camera = geometry.base_camera(pose)
    valid = inside & np.isfinite(d) & (d > .15) & (d < 2.)
    if valid.sum() < 20:
        raise ValueError('bag depth unreadable')
    z = ((rays @ camera[2, :3])*np.where(valid, d, 0.)+camera[2, 3])*1000
    low = np.percentile(z[valid], 10)
    floor = float(np.median(z[valid & (abs(z-low) <= config.support_tol)]))
    good = valid & (z > floor-25.) & (z < floor+config.basket_max_height)
    ratio = float(good.sum()/inside.sum())
    if ratio < config.basket_min_depth:
        raise ValueError(f'bag depth readable for {ratio:.0%} (min {config.basket_min_depth:.0%})')
    index = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
    d = ndimage.median_filter(d[tuple(index)], 5)
    points = (rays[inside]*d[inside][:, None]) @ camera[:3, :3].T+camera[:3, 3]
    return points*1000, floor, ratio, mask


def top_view(points, handle):
    """Base points -> (top-view outline grid, its origin xy): holes filled, handles / tails thinner than handle mm cut"""
    pad = 60.
    origin = points[:, :2].min(0)-pad
    grid = np.zeros(np.ceil((points[:, :2].max(0)+pad-origin)/TOP_CELL).astype(int), bool)
    ij = np.floor((points[:, :2]-origin)/TOP_CELL).astype(int)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_fill_holes(ndimage.binary_closing(grid, disc(12.)))
    body = largest(ndimage.binary_opening(grid, disc(handle/2)))
    return (body if body.any() else largest(grid)), origin


def cut_off(points, mask, body, origin):
    """Length (mm) of the bag outline cut by the image border (the centroid would shift)"""
    v, u = np.nonzero(mask)  # same order as the mask_points points
    edge = (v < 2) | (u < 2) | (v >= mask.shape[0]-2) | (u >= mask.shape[1]-2)
    if not edge.any():
        return 0.
    ij = np.unique(np.floor((points[edge, :2]-origin)/TOP_CELL).astype(int), axis=0)
    ij = ij[(ij >= 0).all(1) & (ij < np.array(body.shape)).all(1)]
    ij = ij[ndimage.binary_dilation(body, iterations=2)[ij[:, 0], ij[:, 1]]] if len(ij) else ij
    return float(np.linalg.norm((ij.max(0)-ij.min(0))*TOP_CELL)) if len(ij) else 0.


def cover(body, origin, x, y, yaw, length, width, step=5.):
    """Fraction of the rectangle inside the outline"""
    a = math.radians(yaw)
    u, v = np.meshgrid(np.arange(-length/2, length/2+.1, step), np.arange(-width/2, width/2+.1, step))
    i = np.floor((x+u*math.cos(a)-v*math.sin(a)-origin[0])/TOP_CELL).astype(int)
    j = np.floor((y+u*math.sin(a)+v*math.cos(a)-origin[1])/TOP_CELL).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < body.shape[0]) & (j < body.shape[1])
    return float(body[i[ok], j[ok]].sum())/u.size


def fit_rect(body, origin, config):
    """Outline -> rectangle dict: center = area centroid (nudged up to basket_max_nudge mm to fit inside), yaw = long
    side of the outline (config.yaw when nearly square), size = config.size [long, short]"""
    cells = np.argwhere(body)
    area = len(cells)*TOP_CELL**2/100
    low, high = config.basket_area_cm2
    if not low <= area <= high:
        raise ValueError(f'bag outline {area:.0f} cm^2, expected {low:g}-{high:g} cm^2 (other object or bag not open)')
    xy = origin+(cells+.5)*TOP_CELL
    center = xy.mean(0)
    _, (w, h), angle = cv2.minAreaRect(cv2.convexHull(xy.astype(np.float32)))
    yaw, seen_long, seen_short = (angle, w, h) if w >= h else (angle+90., h, w)
    if seen_long/max(seen_short, 1e-6) < config.basket_min_aspect:
        yaw = config.yaw  # no clear long side
    yaw = norm_yaw(yaw)
    length, width = config.size
    best = cover(body, origin, *center, yaw, length, width), 0., center
    if best[0] < .98:  # smallest shift that fits the rectangle better
        r = config.basket_max_nudge
        for dx in np.arange(-r, r+1, 8.):
            for dy in np.arange(-r, r+1, 8.):
                if (d := math.hypot(dx, dy)) <= r:
                    k = cover(body, origin, center[0]+dx, center[1]+dy, yaw, length, width)
                    if k-.002*d > best[0]-.002*best[1]:
                        best = k, d, center+[dx, dy]
    fraction, shifted, center = best
    if fraction < config.basket_min_cover:
        raise ValueError(f'{length:g}x{width:g} mm rectangle {fraction:.0%} inside the bag (min '
                         f'{config.basket_min_cover:.0%}, outline {seen_long:.0f}x{seen_short:.0f} mm)')
    return dict(x=float(center[0]), y=float(center[1]), yaw=yaw, cover=round(fraction, 3),
                seen_size_mm=[round(float(seen_long), 1), round(float(seen_short), 1)], area_cm2=round(area, 1),
                shifted_mm=round(shifted, 1))


def bag_rect(detections, depth, intrinsics, pose, geometry, config):
    """One RGB-D frame -> (rectangle dict, mask) from the best-scoring SAM3 mask that passes every check"""
    failures = []
    for index in np.argsort(-detections.scores, kind='stable'):
        mask = np.asarray(detections.masks[index], bool)
        if not mask.any():
            continue
        try:
            points, floor, ratio, mask = mask_points(mask, depth, intrinsics, pose, geometry, config)
            body, origin = top_view(points, config.basket_handle)
            if (cut := cut_off(points, mask, body, origin)) > config.basket_max_cut:
                raise ValueError(f'bag cut by the image border ({cut:.0f} mm)')
            rect = fit_rect(body, origin, config)
        except ValueError as error:
            failures.append(str(error))
            continue
        rect.update(floor=floor, height_mm=round(float(np.percentile(points[:, 2]-floor, 90)), 1),
                    depth_ratio=round(ratio, 3), score=round(float(detections.scores[index]), 4),
                    prompt_index=int(detections.prompts[index]))
        return rect, mask
    raise ValueError('Basket not localized: '+('; '.join(dict.fromkeys(failures)) if failures else 'no SAM3 basket mask'))


def basket_location(shots, config):
    """Rectangles of several frames -> median center, 180-deg-symmetric mean yaw, median floor; the frames must agree
    within basket_max_spread mm / basket_max_turn deg. frame = index of the frame nearest the result."""
    centers = np.array([[shot['x'], shot['y']] for shot in shots])
    middle = np.median(centers, 0)
    offsets = np.linalg.norm(centers-middle, axis=1)
    yaws = np.array([shot['yaw'] for shot in shots])
    yaw = norm_yaw(math.degrees(np.angle(np.exp(2j*np.radians(yaws)).mean()))/2)
    turn = float(np.max(abs((yaws-yaw+90.) % 180.-90.)))
    if offsets.max() > config.basket_max_spread or turn > config.basket_max_turn:
        raise ValueError(f'Basket not localized: frames disagree by {offsets.max():.0f} mm / {turn:.0f} deg '
                         '(bag moving or flickering light)')
    frame = int(np.argmin(offsets))
    found = {k: v for k, v in shots[frame].items() if k not in ('x', 'y', 'floor')}
    floor = float(np.median([shot['floor'] for shot in shots]))
    found.update(center=[round(float(middle[0]), 1), round(float(middle[1]), 1), round(floor, 1)], yaw=round(yaw, 2),
                 size=list(config.size), spread_mm=round(float(offsets.max()), 1), shots=len(shots), frame=frame)
    return found


def draw_rect(bgr, mask, found, intrinsics, pose, geometry):
    """Check image: SAM3 outline (blue), fitted rectangle on the floor (green), center (red)"""
    image = bgr.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, (255, 120, 0), 2)
    camera = np.linalg.inv(geometry.base_camera(pose))
    fx, fy, cx, cy = intrinsics

    def pixel(point):
        q = camera[:3, :3] @ (np.asarray(point, float)/1000)+camera[:3, 3]
        return int(round(q[0]/q[2]*fx+cx)), int(round(q[1]/q[2]*fy+cy))
    x, y, z = found['center']
    a, (length, width) = math.radians(found['yaw']), found['size']
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    corners = [pixel([*(np.array([x, y])+su*u*length/2+sv*v*width/2), z]) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    cv2.polylines(image, [np.array(corners, np.int32)], True, (0, 220, 0), 2)
    cv2.circle(image, pixel([x, y, z]), 6, (0, 0, 255), -1)
    return image


@dataclass
class Item:
    pid: str
    weight: float
    length: float   # 긴 수평 변
    width: float    # 짧은 수평 변
    height: float
    fragile: bool = False


@dataclass
class Placed:
    """봉투에 넣은 기록 — 쌓기 규칙(깨지기 쉬운 · 더 가벼운 물건 위 금지)에 씀"""
    pid: str
    x: float
    y: float
    du: float
    dv: float
    base: float
    top: float
    weight: float
    fragile: bool


@dataclass
class Spot:
    x: float          # 상품 중심 (base mm)
    y: float
    i0: int
    j0: int
    fu: int
    fv: int
    base: float       # 받침면 높이 (바닥 기준 mm)
    du: float         # 봉투 가로(u) 방향으로 차지하는 길이 (여유 포함)
    dv: float
    rotated: bool     # False: 상품 긴 변이 봉투 가로(u) / True: 세로(v)


class BasketMap:
    def __init__(self, points, config, camera=None, placed=()):
        """points: base 좌표 점 (N, 3) mm, camera: 촬영 때 카메라 위치 (mm), placed: [Placed]"""
        self.c = config
        self.camera = None if camera is None else np.asarray(camera, float)
        self.placed = list(placed)
        self.cell = config.cell
        self.length, self.width = config.size
        self.cx, self.cy, self.floor = config.center[:3]
        self.yaw = math.radians(config.yaw)
        self.nu, self.nv = int(self.length//self.cell), int(self.width//self.cell)
        self.margin = int(math.ceil(config.wall_margin/self.cell))
        self.fill_limit = config.fill[0]
        self._build(np.asarray(points, float).reshape(-1, 3))

    def _to_uv(self, xy):
        d = xy-np.array([self.cx, self.cy])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.stack([d[:, 0]*c+d[:, 1]*s, -d[:, 0]*s+d[:, 1]*c], axis=1)

    def _to_xy(self, u, v):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.cx+u*c-v*s, self.cy+u*s+v*c

    def _cells(self, xy):
        uv = self._to_uv(xy)
        i = np.floor((uv[:, 0]+self.length/2)/self.cell).astype(int)
        j = np.floor((uv[:, 1]+self.width/2)/self.cell).astype(int)
        return i, j, (i >= 0) & (i < self.nu) & (j >= 0) & (j < self.nv)

    def _build(self, pts):
        i, j, inside = self._cells(pts[:, :2])
        i, j, h = i[inside], j[inside], pts[inside, 2]-self.floor
        flat, n = i*self.nv+j, self.nu*self.nv
        total = np.bincount(flat, minlength=n)
        high = np.bincount(flat, weights=(h > self.c.occupied_height).astype(float), minlength=n)
        hmax = np.full(n, -np.inf)
        np.maximum.at(hmax, flat, h)
        self.points_inside = int(inside.sum())
        self.unknown = (total == 0).reshape(self.nu, self.nv)
        self.occupied = (high/np.maximum(total, 1) >= .5).reshape(self.nu, self.nv)
        self.height = np.where(np.isfinite(hmax), hmax, 0.).reshape(self.nu, self.nv)
        self.edge = np.zeros_like(self.occupied)
        m = self.margin
        if m > 0:
            self.edge[:m, :] = self.edge[-m:, :] = self.edge[:, :m] = self.edge[:, -m:] = True
        self.occupied &= ~self.edge
        labels, count = ndimage.label(self.occupied, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel(), minlength=count+1)
        self.occupied &= sizes[labels] >= self.c.min_object_area/self.cell**2  # 작은 덩어리는 잡음
        self.unknown &= ~self._occluded_floor()

    def heights_at(self, xs, ys):
        """base 점들의 칸 높이 (바닥 기준 mm). 봉투 밖 점은 NaN, 모르는 칸은 0"""
        i, j, ok = self._cells(np.stack([np.ravel(xs), np.ravel(ys)], axis=1))
        grid = np.nan_to_num(self.height_grid(), nan=0.)
        out = np.full(len(i), np.nan)
        out[ok] = grid[i[ok], j[ok]]
        return out

    def height_grid(self):
        """칸별 높이: 물건 없는 칸 0, 모르는 칸 NaN, 벽 가장자리 0"""
        grid = np.where(self.occupied, self.height, 0.)
        grid[self.unknown] = np.nan
        grid[self.edge] = 0.
        return grid

    def _occluded_floor(self):
        """모르는 칸 중 그 칸 바닥 -> 카메라 직선이 그보다 높은 물건에 가로막히는 칸"""
        shadow = np.zeros_like(self.unknown)
        if self.camera is None or not self.occupied.any():
            return shadow
        ii, jj = np.nonzero(self.unknown & ~self.edge)
        if not len(ii):
            return shadow
        x0, y0 = self._to_xy((ii+.5)*self.cell-self.length/2, (jj+.5)*self.cell-self.width/2)
        cam_h = self.camera[2]-self.floor
        dx, dy = self.camera[0]-x0, self.camera[1]-y0
        reach = np.hypot(dx, dy)*float(self.height[self.occupied].max())/max(cam_h, 1.)
        hit = np.zeros(len(ii), bool)
        for k in range(1, int(np.ceil(reach.max()/(self.cell/2)))+2):
            t = np.minimum(k*(self.cell/2)/np.maximum(np.hypot(dx, dy), 1e-6), 1.)
            ci, cj, ok = self._cells(np.stack([x0+t*dx, y0+t*dy], axis=1))
            blocked = np.zeros(len(ii), bool)
            blocked[ok] = self.occupied[ci[ok], cj[ok]] & (self.height[ci[ok], cj[ok]] >= (t*cam_h)[ok])
            hit |= blocked
        shadow[ii[hit], jj[hit]] = True
        return shadow

    def find_spot(self, item, grid=None, lookahead=True):
        """item 자리 (바닥 또는 다른 물건 위) -> Spot 또는 None. 두 방향 다 되면 같은 상품이 바닥에 하나 더 들어가는 쪽"""
        grid = self.height_grid() if grid is None else grid
        found = []
        for rotated in (False, True):
            du, dv = (item.width, item.length) if rotated else (item.length, item.width)
            spot = self._find_oriented(item, grid, du+2*self.c.spot_safety, dv+2*self.c.spot_safety, rotated)
            if spot:
                found.append(spot)
            if item.length == item.width:
                break
        if not found:
            return None
        if lookahead and len(found) > 1:
            def leaves_room(f):
                s = f[1]
                after = np.array(grid, float, copy=True)
                after[s.i0:s.i0+s.fu, s.j0:s.j0+s.fv] = s.base+item.height
                nxt = self.find_spot(item, after, lookahead=False)
                return nxt is not None and nxt.base <= self.c.occupied_height
            return min(found, key=lambda f: (not leaves_room(f), f[0]))[1]
        return min(found, key=lambda f: f[0])[1]

    def _find_oriented(self, item, grid, du, dv, rotated):
        c = self.c
        cu, cv = int(math.ceil(du/self.cell)), int(math.ceil(dv/self.cell))
        m = self.margin
        if cu > self.nu-2*m or cv > self.nv-2*m:
            return None  # 봉투보다 큼
        core = windows(grid, (cu, cv))
        unknown = np.isnan(core).sum(axis=(-2, -1))
        base = np.where(np.isnan(core), 0., core).max(axis=(-2, -1))
        on_floor = base <= c.occupied_height
        base = np.where(on_floor, 0., base)
        support = np.where(on_floor, 1., (core >= (base-c.support_tol)[..., None, None]).sum(axis=(-2, -1))/(cu*cv))
        ok = ((unknown <= c.max_unknown_ratio*cu*cv) & (support >= c.min_support_ratio)
              & (base+item.height <= self.fill_limit) & (on_floor | c.stacking))
        inside = np.zeros_like(ok)
        inside[m:self.nu-m-cu+1, m:self.nv-m-cv+1] = True
        i0, j0 = np.nonzero(ok & inside)
        if not len(i0):
            return None
        level = np.round(base[i0, j0]/10.)
        corner = np.minimum(i0-m, self.nu-m-(i0+cu))+np.minimum(j0-m, self.nv-m-(j0+cv))
        sx, sy = self._to_xy((i0+cu/2)*self.cell-self.length/2, (j0+cv/2)*self.cell-self.width/2)
        near = np.round(np.hypot(sx, sy)/10.)  # 로봇 받침 축에서 거리 (1 cm)
        for k in np.lexsort((j0, corner, i0, near, level)):  # 낮은 받침면 -> 로봇에 가까운 자리 -> 구석
            a, b = int(i0[k]), int(j0[k])
            if not self._stack_allowed(item, a, b, cu, cv, float(base[a, b])):
                continue
            return (float(level[k]), float(near[k]), int(corner[k])), Spot(
                float(sx[k]), float(sy[k]), a, b, cu, cv, float(base[a, b]), cu*self.cell, cv*self.cell, rotated)
        return None

    def _stack_allowed(self, item, a, b, cu, cv, base):
        """받침이 되는 넣은 물건 중 깨지기 쉬운 것(아주 가벼운 상품은 예외) / 더 가벼운 것이 있으면 안 됨"""
        if base <= self.c.occupied_height or not self.placed:
            return True
        area = np.zeros((self.nu, self.nv), bool)
        area[a:a+cu, b:b+cv] = True
        for p in self.placed:
            u, v = self._to_uv(np.array([[p.x, p.y]]))[0]
            i0 = int(np.floor((u-p.du/2+self.length/2)/self.cell))
            j0 = int(np.floor((v-p.dv/2+self.width/2)/self.cell))
            under = np.zeros_like(area)
            under[max(0, i0):max(0, i0+int(np.ceil(p.du/self.cell))),
                  max(0, j0):max(0, j0+int(np.ceil(p.dv/self.cell)))] = True
            if abs(p.top-base) > self.c.support_tol+10 or not (under & area).any():
                continue
            if p.fragile and item.weight > self.c.fragile_top_max_g:
                return False
            if self.c.no_heavier_on_lighter and p.weight < item.weight:
                return False
        return True
