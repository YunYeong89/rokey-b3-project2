"""Support plane removal and product isolation for the preview pipeline."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

TABLE_DISTANCE_M = 0.003
TABLE_BAND_M = 0.05
LOW_BAND_M = 0.010
CLUSTER_VOXEL_M = 0.004


def find_table_plane(points, scan, distance_m, band_m):
    """ROI Z로 자르기 전 점군에서 지지면 근처의 넓은 평면을 RANSAC으로 찾는다."""
    lo, hi = np.asarray(scan["roi_min_m"]), np.asarray(scan["roi_max_m"])
    support = float(scan["support_z_m"])
    center_xy = (lo[:2] + hi[:2]) / 2
    candidates = points[
        (points[:, :2] >= lo[:2] - 0.05).all(axis=1)
        & (points[:, :2] <= hi[:2] + 0.05).all(axis=1)
        & (np.abs(points[:, 2] - support) <= band_m)
    ]
    if len(candidates) < 100:
        raise ValueError(
            "테이블 후보가 부족합니다. support_z_m과 --table-band-mm을 확인하세요."
        )

    # 밀집한 한 부분에 치우치지 않도록 4 mm마다 대표점을 선택한다. 표시할 원본은 유지한다.
    _, index = np.unique(
        np.floor(candidates / 0.004).astype(np.int64), axis=0, return_index=True
    )
    sample = candidates[index]
    rng = np.random.default_rng(42)
    if len(sample) > 12000:
        sample = sample[rng.choice(len(sample), 12000, replace=False)]
    if len(sample) < 80:
        raise ValueError("테이블 평면을 추정할 수 있는 점이 부족합니다.")

    cosine_limit = np.cos(np.deg2rad(15.0))
    minimum_span = np.clip((hi[:2] - lo[:2]) * 0.25, 0.025, 0.08)
    minimum_count = max(60, int(len(sample) * 0.15))
    best = None
    best_count = 0

    def valid(normal, offset):
        if normal[2] < cosine_limit:
            return False
        height = -(normal[:2] @ center_xy + offset) / normal[2]
        return abs(height - support) <= band_m

    for _ in range(350):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-10:
            continue
        normal /= length
        if normal[2] < 0:
            normal = -normal
        offset = -normal @ a
        if not valid(normal, offset):
            continue
        mask = np.abs(sample @ normal + offset) <= distance_m
        count = int(mask.sum())
        if count <= best_count or count < minimum_count:
            continue
        if np.any(np.ptp(sample[mask, :2], axis=0) < minimum_span):
            continue
        best, best_count = mask, count

    if best is None:
        raise ValueError(
            "지지면 근처에서 충분히 넓은 테이블 평면을 찾지 못했습니다. 높이 설정을 확인하세요."
        )
    for _ in range(3):
        inliers = sample[best]
        center = inliers.mean(axis=0)
        _, _, vt = np.linalg.svd(inliers - center, full_matrices=False)
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
        offset = -normal @ center
        best = np.abs(sample @ normal + offset) <= distance_m
        if best.sum() < minimum_count:
            raise ValueError(
                "테이블 평면 추정이 불안정합니다. 높이 설정과 촬영을 확인하세요."
            )
    if not valid(normal, offset) or np.any(
        np.ptp(sample[best, :2], axis=0) < minimum_span
    ):
        raise ValueError("추정 평면의 높이·기울기·범위가 테이블 조건과 맞지 않습니다.")
    residual = sample[best] @ normal + offset
    return (
        normal,
        float(offset),
        {
            "height_m": float(-(normal[:2] @ center_xy + offset) / normal[2]),
            "tilt_deg": float(np.rad2deg(np.arccos(np.clip(normal[2], -1, 1)))),
            "rms_mm": float(np.sqrt(np.mean(residual**2)) * 1000),
        },
    )


def alignment(normal, offset, scan):
    """테이블 법선을 +Z로 맞추는 최소 회전. 평면 위 ROI 중심의 XY를 보존한다."""
    vertical = np.array([0.0, 0.0, 1.0])
    v = np.cross(normal, vertical)
    cosine = float(normal @ vertical)
    if cosine <= -0.999:
        raise ValueError("테이블 법선은 위쪽을 향해야 합니다.")
    cross = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    matrix = np.eye(4)
    matrix[:3, :3] = np.eye(3) + cross + cross @ cross / (1 + cosine)
    xy = (np.asarray(scan["roi_min_m"][:2]) + np.asarray(scan["roi_max_m"][:2])) / 2
    anchor = np.r_[xy, -(normal[:2] @ xy + offset) / normal[2]]
    target = np.r_[xy, float(scan["support_z_m"])]
    matrix[:3, 3] = target - matrix[:3, :3] @ anchor
    return matrix


def align_table(points, normal, offset, scan):
    matrix = alignment(normal, offset, scan)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def remove_table(points, scan):
    """Aligned points above the support plane and the alignment that was applied."""
    normal, offset, _ = find_table_plane(points, scan, TABLE_DISTANCE_M, TABLE_BAND_M)
    matrix = alignment(normal, offset, scan)
    above = points[points @ normal + offset > TABLE_DISTANCE_M]
    return above @ matrix[:3, :3].T + matrix[:3, 3], matrix


def seen_twice(frames, distance):
    """Drop points that no other capture confirms, such as flying pixels."""
    trees = [cKDTree(frame) for frame in frames]
    out = []
    for i, frame in enumerate(frames):
        confirmed = np.zeros(len(frame), dtype=bool)
        for j, tree in enumerate(trees):
            if i != j:
                rest = np.flatnonzero(~confirmed)
                near = tree.query(frame[rest], distance_upper_bound=distance)[0]
                confirmed[rest] = np.isfinite(near)
        out.append(frame[confirmed])
    return out


def isolate_product(points, scan, voxel):
    """Remove table residue around the foot and keep the single product body."""
    support = float(scan["support_z_m"])
    height = points[:, 2] - support
    low = height < LOW_BAND_M
    # Residue may touch the foot, so compare with the body cross-section above it.
    ring = points[(height >= LOW_BAND_M) & (height < 2 * LOW_BAND_M), :2]
    if not len(ring):
        raise ValueError("No product surface just above the table")
    keep = ~low
    keep[low] = cKDTree(ring).query(points[low, :2])[0] <= 1.5 * voxel
    points = points[keep]
    size = max(CLUSTER_VOXEL_M, 2 * voxel)
    key = np.floor((points - points.min(axis=0)) / size).astype(int)
    grid = np.zeros(key.max(axis=0) + 1, dtype=bool)
    grid[tuple(key.T)] = True
    label = ndimage.label(grid, np.ones((3, 3, 3)))[0][tuple(key.T)]
    count = np.sort(np.bincount(label))[::-1]
    if len(count) > 1 and count[1] > 0.1 * count[0]:
        raise ValueError("ROI contains more than one object; shrink the ROI")
    points = points[label == np.bincount(label).argmax()]
    lo, hi = np.asarray(scan["roi_min_m"]), np.asarray(scan["roi_max_m"])
    wall = points.min(axis=0)[:2] < lo[:2] + voxel
    if wall.any() or (points.max(axis=0) > hi - voxel).any():
        raise ValueError("Product is cut by the ROI wall; enlarge or move the ROI")
    return points
