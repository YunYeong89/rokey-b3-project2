"""RealSense 깊이로 상자 안 높이 지도를 만들고, 다음 상품이 들어갈 자리가 있는지 판단 (numpy 만 — 실제 카메라 깊이에도 그대로 쓸 수 있음)

  높이 지도 H[i, j]: 봉투 좌표 (u = 긴 쪽, v = 짧은 쪽, 가운데 원점) 칸마다 안 바닥에서 잰 윗면 높이 mm (안 보이는 칸은 NaN)
  눕힌 둥근 것: 윗면을 따라 굴려 보고 멈추는 '골' 을 찾음 · 나머지: 놓을 네모 안의 가장 높은 곳이 받침
"""
import math

import numpy as np

CELL = 4.0
EDGE = 6.0              # 벽에서 이만큼 안쪽만 봄 (벽 안쪽 면이 섞이지 않게) mm
TOL = 12.0              # 잰 높이가 계획과 이만큼까지 달라도 됨 mm
NEED = 3.0              # 이만큼 턱이 있어야 굴러가지 않고 멈춘 것으로 봄 mm


def height_map(P, center, yaw, size, floor):
    """base 좌표 점 P (mm) → (H, us, vs)"""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(P, float)[:, :2] - np.asarray(center, float)[:2]
    u, v = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    z = np.asarray(P, float)[:, 2] - floor
    hu, hv = size[0] / 2 - EDGE, size[1] / 2 - EDGE
    n, m = int(2 * hu / CELL), int(2 * hv / CELL)
    ok = (np.abs(u) < n * CELL / 2) & (np.abs(v) < m * CELL / 2) & (z > -20) & (z < 400)
    i, j = ((u[ok] + n * CELL / 2) / CELL).astype(int), ((v[ok] + m * CELL / 2) / CELL).astype(int)
    z = z[ok]
    H = np.full((n, m), np.nan)
    k = i * m + j
    o = np.argsort(k, kind="stable")
    k, z = k[o], z[o]
    st = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if len(k) else np.array([], int)
    for a, b in zip(st, np.r_[st[1:], len(k)]):
        if b - a >= 2:
            H[k[a] // m, k[a] % m] = np.median(z[a:b])
    return H, (np.arange(n) + 0.5) * CELL - n * CELL / 2, (np.arange(m) + 0.5) * CELL - m * CELL / 2


def roll(H, us, vs, r, v, half_len):
    """(u 방향으로) 축이 v 와 나란한 반지름 r 원통을 u 자리에 놓을 때 중심 높이 F(x) → (xs, F)"""
    band = H[:, np.abs(vs - v) <= half_len]
    with np.errstate(all="ignore"):
        p = np.array([np.nanpercentile(q, 90) if np.isfinite(q).any() else np.nan for q in band])
    ok = np.isfinite(p)
    xs = np.arange(us[0], us[-1] + 0.1, 1.0)
    F = np.full(len(xs), r)
    for u, h in zip(us[ok], np.maximum(p[ok], 0)):
        dx = np.abs(xs - u)
        w = dx < r
        F[w] = np.maximum(F[w], h + np.sqrt(r * r - dx[w] ** 2))
    return xs, F


def valleys(xs, F, need=NEED):
    """양쪽으로 need 넘게 올라가야 하는 낮은 자리 → [(x, F)]"""
    out, i, n = [], 1, len(xs)
    while i < n - 1:
        j = i
        while j < n - 1 and abs(F[j + 1] - F[i]) < 1e-9:
            j += 1
        if F[i - 1] > F[i] and j < n - 1 and F[j + 1] > F[i]:
            side = []
            for rng in (range(i - 1, -1, -1), range(j + 1, n)):
                side.append(next((F[k] > F[i] for k in rng if F[k] < F[i] - 1e-9 or F[k] >= F[i] + need), False))
            if all(side):
                out.append((float((xs[i] + xs[j]) / 2), float(F[i])))
        i = j + 1
    return out


def flat(H, us, vs, u, v, hu, hv):
    """네모 (u±hu, v±hv) 의 (받침 높이, 받침 높이 근처인 칸 비율) — 보이는 칸이 거의 없으면 None"""
    q = H[np.ix_(np.abs(us - u) <= hu, np.abs(vs - v) <= hv)]
    q = q[np.isfinite(q)]
    if len(q) < 6:
        return None
    b = float(np.percentile(q, 95))
    return b, float((q > b - TOL).mean())


def tilt(H, us, vs, u, v, d, limit, max_deg=48.0):
    """길쭉한 판(d: 넓은 쪽 v · 두께 · 긴 쪽 u)을 u 에 놓으면 걸쳐 기우는 자세 → (중심 높이, 윗면, 기울기°) 또는 None"""
    band = H[:, np.abs(vs - v) <= d[0] / 2 - 4]
    p = np.array([np.nanpercentile(q, 90) if np.isfinite(q).any() else 0.0 for q in band])
    ph = 0.0
    for _ in range(3):
        w = np.abs(us - u) <= d[2] / 2 * math.cos(ph)
        hull = []
        for q in zip(us[w], p[w]):
            while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (q[1] - hull[-2][1]) >= (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]):
                hull.pop()
            hull.append(q)
        k = next((k for k in range(len(hull) - 1) if hull[k][0] <= u <= hull[k + 1][0]), None)
        if k is None:
            return None
        (xa, za), (xb, zb) = hull[k], hull[k + 1]
        ph = math.atan2(zb - za, xb - xa)
    if min(u - xa, xb - u) < 8.0 or abs(math.degrees(ph)) > max_deg:
        return None
    z = za + (u - xa) * math.tan(ph) + d[1] / 2 * math.cos(ph)
    top = z + d[2] / 2 * abs(math.sin(ph)) + d[1] / 2 * math.cos(ph)
    return (z, top, math.degrees(ph)) if top <= limit + 5 else None


def search(H, us, vs, d, rnd, lying, upright, hi, limit=200.0, long_flat=False):
    """깊이 높이 지도에서 이 상품이 안정되게 놓일 빈자리를 모두 찾음 (그리퍼는 안 봄) → [(윗면, 모양, u, v, 받침 또는 중심 높이)] 윗면 낮은 순"""
    out = []
    if lying and rnd:
        r = d[0] / 2
        for v in np.arange(-(hi[1] - d[2] / 2 - 3), hi[1] - d[2] / 2 - 3 + 0.1, 5.0):
            for x, z in valleys(*roll(H, us, vs, r, v, d[2] / 2), 2.0):
                if abs(x) + r <= hi[0] and z + r <= limit + 3:
                    out.append((z + r, "골", x, v, z))
        for u in np.arange(-(hi[0] - d[2] / 2 - 3), hi[0] - d[2] / 2 - 3 + 0.1, 5.0):      # 긴 변과 나란히
            for x, z in valleys(*roll(H.T, vs, us, r, u, d[2] / 2), 2.0):
                if abs(x) + r <= hi[1] and z + r <= limit + 3:
                    out.append((z + r, "골", u, x, z))
        for hu, hv in ((r, d[2] / 2), (d[2] / 2, r)):                        # 빈 바닥에 눕힘
            for u in np.arange(-(hi[0] - hu - 1), hi[0] - hu - 1 + 0.1, 5.0):
                for v in np.arange(-(hi[1] - hv - 1), hi[1] - hv - 1 + 0.1, 5.0):
                    q = H[np.ix_(np.abs(us - u) <= hu - 3, np.abs(vs - v) <= hv - 3)]
                    q = q[np.isfinite(q)]
                    if len(q) > 6 and np.percentile(q, 97) < 10.0:
                        out.append((2 * r, "눕힘", u, v, 0.0))
    boxes = []
    if upright:
        boxes += [(d[0] / 2, d[1] / 2, d[2], "세움")] + ([] if rnd or abs(d[0] - d[1]) < 2 else [(d[1] / 2, d[0] / 2, d[2], "세움")])
    if lying and not rnd:
        boxes += [(d[2] / 2, d[0] / 2, d[1], "눕힘"), (d[0] / 2, d[2] / 2, d[1], "눕힘"), (d[2] / 2, d[1] / 2, d[0], "눕힘"), (d[1] / 2, d[2] / 2, d[0], "눕힘")]
    for hu, hv, h, how in boxes:
        for u in np.arange(-(hi[0] - hu - 3), hi[0] - hu - 3 + 0.1, 5.0):
            a = np.abs(us - u) <= hu - 2
            for v in np.arange(-(hi[1] - hv - 3), hi[1] - hv - 3 + 0.1, 5.0):
                q = H[np.ix_(a, np.abs(vs - v) <= hv - 2)]
                f = np.isfinite(q)
                if f.sum() < 6:
                    continue
                b = float(np.percentile(q[f], 95))
                if b + h > limit + 3:
                    continue
                on = f & (q > b - 8.0)                                           # 받치는 칸들이 무게 중심 양쪽에 있어야
                x, y = np.where(on)
                ub, vb = us[a][x] - u, vs[np.abs(vs - v) <= hv - 2][y] - v
                if min(-ub.min(), ub.max()) >= 0.2 * hu and min(-vb.min(), vb.max()) >= 0.2 * hv:
                    out.append((b + h, how, u, v, b))
    if long_flat:                                                            # 빼빼로처럼 길쭉한 판: 기대어 비스듬히도
        for u in np.arange(-(hi[0] - d[2] / 2 - 2) - 16, hi[0] - d[2] / 2 + 14 + 0.1, 6.0):
            for v in np.arange(-(hi[1] - d[0] / 2 - 3), hi[1] - d[0] / 2 - 3 + 0.1, 8.0):
                g = tilt(H, us, vs, u, v, d, limit)
                if g and abs(u) + d[2] / 2 * math.cos(math.radians(g[2])) <= hi[0]:
                    out.append((g[1], "기댐" if abs(g[2]) > 3 else "눕힘", u, v, g[0]))
    return sorted(out)


def places(found, size=30.0):
    """비슷한 자리끼리 묶은 대표 자리 (모양이 같고 size mm 안)"""
    out = []
    for f in found:
        if not any(f[1] == g[1] and math.hypot(f[2] - g[2], f[3] - g[3]) < size for g in out):
            out.append(f)
    return out


def near(found, kind, u, v, top, tol=16.0):
    """계획한 자리(kind · u · v · 윗면)와 맞는 탐색 결과 → 가장 가까운 것 또는 None"""
    ok = [f for f in found if (kind is None or f[1] in kind) and abs(f[2] - u) <= tol and abs(f[3] - v) <= tol and abs(f[0] - top) <= TOL + 3]
    return min(ok, key=lambda f: abs(f[2] - u) + abs(f[3] - v) + abs(f[0] - top)) if ok else None


def gap_width(H, below):
    """윗면이 below 보다 낮은 칸들의 u 폭 (mm)"""
    with np.errstate(all="ignore"):
        p = np.array([np.nanpercentile(q, 90) if np.isfinite(q).any() else np.nan for q in H])
    return float((p < below).sum() * CELL) + EDGE


def top_at(H, us, vs, u, v, hu, hv):
    """네모 안에서 잰 윗면 높이 (방금 놓은 상품 확인용)"""
    q = H[np.ix_(np.abs(us - u) <= max(hu - 4, 6), np.abs(vs - v) <= max(hv - 4, 6))]
    q = q[np.isfinite(q)]
    return float(np.percentile(q, 97)) if len(q) > 4 else None


def picture(H, us, vs, found, chosen, scale=2):
    """높이 지도 그림 (BGR) — 낮음 파랑 → 높음 빨강, 찾은 빈자리(흰 점) · 고른 자리(분홍)"""
    import cv2
    z = np.nan_to_num(H, nan=0.0)
    img = cv2.applyColorMap(np.clip(z / 200.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[~np.isfinite(H)] = (60, 60, 60)
    k = int(CELL * scale / 2)
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    at = lambda u, v: (int((v - vs[0]) / CELL * k + k / 2), int((u - us[0]) / CELL * k + k / 2))
    for f in found:
        cv2.circle(img, at(f[2], f[3]), 3, (255, 255, 255), -1)
    if chosen is not None:
        u, v, hu, hv = chosen
        cv2.rectangle(img, at(u - hu, v - hv), at(u + hu, v + hv), (255, 0, 255), 2)
    return img
