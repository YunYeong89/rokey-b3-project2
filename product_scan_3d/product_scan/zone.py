"""Finds the single object a person put down in the scan zone, from one depth cloud.

The robot looks from the observation pose (camera above the zone centre). The table is
removed, the rest inside the zone is clustered and exactly one object must remain. Its
centre, height and footprint size feed the orbit plan (collision cylinder) and the
recentred capture ROI. Ported from the voice scan (project2, feature/voice-scan).
"""

from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
import re
import tomllib

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from .table import remove_table

CLUSTER_VOXEL_M = 0.005
MIN_OBJECT_POINTS = 150
# A second cluster smaller than this share of the largest is noise, not an object.
SECOND_OBJECT_SHARE = 0.15
EDGE_MARGIN_M = 0.010
FOV_MARGIN_DEG = 2.0
# Convex footprint area / smallest enclosing rectangle: a disc gives pi/4 = 0.79.
ROUND_FILL_MAX = 0.88


class ZoneError(ValueError):
    """A problem the person can fix; `speech` is what the robot says.

    `code`: no_table | empty | several | edge | cut | too_tall.
    """

    def __init__(self, message, speech, code=""):
        super().__init__(message)
        self.speech, self.code = speech, code


@dataclass(frozen=True)
class Found:
    centre_xy: tuple
    height_m: float
    diameter_m: float  # of the upright cylinder around the footprint
    width_m: float  # long side of the smallest enclosing rectangle
    depth_m: float  # short side
    yaw_deg: float  # of the long side, from base X
    shape: str  # "round" or "rect", seen from above
    points: int

    def summary(self):
        return (
            f"X {self.centre_xy[0] * 1e3:.0f} Y {self.centre_xy[1] * 1e3:.0f} mm, "
            f"height {self.height_m * 1e3:.0f}, footprint {self.width_m * 1e3:.0f} x "
            f"{self.depth_m * 1e3:.0f} mm ({self.shape}), cylinder "
            f"{self.diameter_m * 1e3:.0f} mm"
        )


def _scan_dict(scan):
    return asdict(scan) if is_dataclass(scan) else dict(scan)


def min_area_rect(xy):
    """Width, depth (width >= depth), yaw (deg) and centre of the smallest rectangle."""
    hull = xy[ConvexHull(xy).vertices]
    best = None
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        edge = b - a
        length = np.linalg.norm(edge)
        if length < 1e-9:
            continue
        u = edge / length
        v = np.array([-u[1], u[0]])
        su, sv = hull @ u, hull @ v
        size = (su.max() - su.min(), sv.max() - sv.min())
        area = size[0] * size[1]
        if best is None or area < best[0]:
            mid = ((su.max() + su.min()) / 2) * u + ((sv.max() + sv.min()) / 2) * v
            best = (area, size, u, mid)
    _, (a, b), u, mid = best
    yaw = np.degrees(np.arctan2(u[1], u[0]))
    if b > a:
        a, b, yaw = b, a, yaw + 90
    return float(a), float(b), float((yaw + 90) % 180 - 90), mid


JOIN_GAP_M = 0.010


def _join_touching(xy, labels):
    """One label for pieces whose footprints overlap or nearly touch.

    Seen from the side, a product's face and its top rim can be separate pieces
    with overlapping footprints; two products put down apart do not overlap.
    """
    ids = [k for k in np.unique(labels) if k]
    boxes = {k: (xy[labels == k].min(axis=0), xy[labels == k].max(axis=0)) for k in ids}
    parent = {k: k for k in ids}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            (alo, ahi), (blo, bhi) = boxes[a], boxes[b]
            if (alo <= bhi + JOIN_GAP_M).all() and (blo <= ahi + JOIN_GAP_M).all():
                parent[root(b)] = root(a)
    out = labels.copy()
    for k in ids:
        out[labels == k] = root(k)
    return out


def _view_limits(points_camera):
    """Half angles (deg) of the camera view, measured from the cloud itself."""
    p = points_camera[points_camera[:, 2] > 0]
    if len(p) < 100:
        return None
    return (
        np.degrees(np.abs(np.arctan2(p[:, 0], p[:, 2]))).max(),
        np.degrees(np.abs(np.arctan2(p[:, 1], p[:, 2]))).max(),
    )


def find_object(points_base, scan, points_camera=None):
    """`points_base`: cloud in the robot base frame. `scan`: ScanSettings or dict.

    Optional `points_camera` (same points, camera frame) detects objects cut by the
    edge of the picture.
    """
    s = _scan_dict(scan)
    lo, hi = np.asarray(s["roi_min_m"], float), np.asarray(s["roi_max_m"], float)
    points = np.asarray(points_base, float).reshape(-1, 3)
    keep = np.isfinite(points).all(axis=1)
    points = points[keep]
    camera = None
    if points_camera is not None:
        camera = np.asarray(points_camera, float).reshape(-1, 3)[keep]
    try:
        above, align = remove_table(points, s)
    except ValueError as exc:
        raise ZoneError(
            f"Table not found: {exc}",
            "테이블이 보이지 않아요. 카메라와 로봇 자세를 확인해 주세요.",
            "no_table",
        ) from exc
    # remove_table returns aligned points; keep the camera points that belong to them.
    aligned = points @ align[:3, :3].T + align[:3, 3]
    support = float(s["support_z_m"])
    inside = (
        (aligned[:, :2] >= lo[:2]).all(axis=1)
        & (aligned[:, :2] <= hi[:2]).all(axis=1)
        & (aligned[:, 2] > support + 0.008)
        & (aligned[:, 2] < hi[2])
    )
    del above
    obj = aligned[inside]
    if len(obj) < MIN_OBJECT_POINTS:
        raise ZoneError(
            f"Only {len(obj)} points above the table in the zone",
            "스캔 영역에 물건이 보이지 않아요. 영역 안에 놓아 주세요.",
            "empty",
        )
    # Cluster the footprint, not the volume: a band without depth (a shiny label)
    # splits one product into stacked pieces, while separate products stand apart.
    key = np.floor((obj[:, :2] - obj[:, :2].min(axis=0)) / CLUSTER_VOXEL_M).astype(int)
    grid = np.zeros(key.max(axis=0) + 1, dtype=bool)
    grid[tuple(key.T)] = True
    labels = _join_touching(obj[:, :2], ndimage.label(grid, np.ones((3, 3)))[0][tuple(key.T)])
    counts = np.bincount(labels)
    counts[0] = 0
    order = np.argsort(counts)[::-1]
    if counts[order[0]] < MIN_OBJECT_POINTS:
        raise ZoneError(
            "No cluster is large enough",
            "스캔 영역에 물건이 보이지 않아요. 영역 안에 놓아 주세요.",
            "empty",
        )
    if len(order) > 1 and counts[order[1]] > SECOND_OBJECT_SHARE * counts[order[0]]:
        raise ZoneError(
            "More than one object in the zone",
            "스캔 영역에 물건이 여러 개 있어요. 하나만 놓아 주세요.",
            "several",
        )
    chosen = labels == order[0]
    body = obj[chosen]
    xy = body[:, :2]
    if (xy.min(axis=0) < lo[:2] + EDGE_MARGIN_M).any() or (
        xy.max(axis=0) > hi[:2] - EDGE_MARGIN_M
    ).any():
        raise ZoneError(
            "The object touches the zone border",
            "물건이 스캔 영역 가장자리에 걸쳐 있어요. 가운데 쪽으로 옮겨 주세요.",
            "edge",
        )
    if camera is not None:
        limits = _view_limits(camera)
        mine = camera[inside][chosen]
        if limits is not None and len(mine):
            u = np.degrees(np.abs(np.arctan2(mine[:, 0], mine[:, 2]))).max()
            v = np.degrees(np.abs(np.arctan2(mine[:, 1], mine[:, 2]))).max()
            if u > limits[0] - FOV_MARGIN_DEG or v > limits[1] - FOV_MARGIN_DEG:
                raise ZoneError(
                    "The object is cut by the edge of the camera picture",
                    "물건 일부가 카메라에 안 보여요. 가운데 쪽으로 옮겨 주세요.",
                    "cut",
                )
    width, depth, yaw, centre = min_area_rect(xy)
    fill = ConvexHull(xy).volume / max(width * depth, 1e-12)  # 2-D: volume is area
    # The rectangle centre, not the mean: the mean leans to the side the camera sees.
    # 99th percentile, not the maximum: stray edge pixels made the real cans up to
    # 20 mm wider. The plan adds its own margins on top.
    radius = np.percentile(np.linalg.norm(xy - centre, axis=1), 99)
    height = float(np.percentile(body[:, 2], 99) - support)
    return Found(
        centre_xy=(float(centre[0]), float(centre[1])),
        height_m=height,
        diameter_m=float(2 * radius),
        width_m=width,
        depth_m=depth,
        yaw_deg=yaw,
        shape="rect" if fill > ROUND_FILL_MAX else "round",
        points=int(len(body)),
    )


def recentred_roi(found, scan, margin_m=0.04, top_margin_m=0.05):
    """Capture ROI around the found object, inside the zone's height limits."""
    s = _scan_dict(scan)
    lo, hi = np.asarray(s["roi_min_m"], float), np.asarray(s["roi_max_m"], float)
    r = found.diameter_m / 2 + margin_m
    c = np.asarray(found.centre_xy)
    new_lo = [c[0] - r, c[1] - r, lo[2]]
    new_hi = [c[0] + r, c[1] + r, max(hi[2], found.height_m + top_margin_m)]
    return [round(float(v), 4) for v in new_lo], [round(float(v), 4) for v in new_hi]


def write_scan_config(base_text, roi_min, roi_max, expected_size_m=None):
    """Copy of a scan.toml text with another ROI (and expected size)."""

    def put(text, key, values):
        line = f"{key} = [{', '.join(f'{v:.4f}' for v in values)}]"
        pattern = re.compile(rf"^{key}\s*=.*$", re.MULTILINE)
        if not pattern.search(text):
            raise ValueError(f"{key} is missing in the scan configuration")
        return pattern.sub(line, text, count=1)

    text = put(base_text, "roi_min_m", roi_min)
    text = put(text, "roi_max_m", roi_max)
    if expected_size_m is not None:
        text = put(text, "expected_size_m", expected_size_m)
    return text


def load_zone(path, scan):
    """ScanSettings whose ROI X/Y is the [voice_scan] zone of the file, if it has one.

    The ROI heights stay: the bottom just above the table, the top above the tallest
    product.
    """
    with Path(path).open("rb") as stream:
        table = tomllib.load(stream).get("voice_scan")
    if not table:
        return scan
    lo = np.asarray(table["zone_min_m"], float)
    hi = np.asarray(table["zone_max_m"], float)
    if lo.shape != (2,) or hi.shape != (2,) or not np.isfinite([*lo, *hi]).all() or (hi <= lo).any():
        raise ValueError("[voice_scan] zone_min_m/zone_max_m: give X, Y with min < max")
    return replace(scan, roi_min_m=[*lo.tolist(), scan.roi_min_m[2]],
                   roi_max_m=[*hi.tolist(), scan.roi_max_m[2]])


DEFAULT_MAX_HEIGHT_M = 0.20


def load_voice_options(path):
    """Observation joints (deg, or None for the orbit home) and the tallest object."""
    with Path(path).open("rb") as stream:
        table = tomllib.load(stream).get("voice_scan") or {}
    observe = table.get("observe_deg")
    if observe is not None:
        observe = tuple(float(v) for v in observe)
        if len(observe) != 6 or not np.isfinite(observe).all():
            raise ValueError("[voice_scan] observe_deg: give six joint angles in degrees")
    height = float(table.get("max_height_m", DEFAULT_MAX_HEIGHT_M))
    if not 0.02 <= height <= 0.40:
        raise ValueError("[voice_scan] max_height_m must be between 0.02 and 0.40 m")
    return {"observe_deg": observe, "max_height_m": height}
