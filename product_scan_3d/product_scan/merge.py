"""Merge an upright and a flipped scan of one round product into a closed mesh.

Rotation about the axis of a round product cannot be observed, so the scans are
not registered point to point. Each scan gives an outer radius per height; the
flipped profile is mirrored, compared and then averaged. A bias shared by both
scans (camera pose, depth scale) is NOT visible in this comparison.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import least_squares

from .reconstruction import remove_outliers, voxel_average
from .session import read_views
from .surface import flatten, refine_surface, supported
from .table import isolate_product, seen_twice

SECTORS = 36
SEGMENTS = 96
FOOT_M = 0.008  # close to the table: residue, removed points, poor visibility
WALL_NORMAL_Z = 0.7
OUTER_BAND_M = 0.003
MIN_SECTORS = 0.5
MAX_GAP_BINS = 3
MAX_EMPTY_SECTORS = SECTORS // 3  # 120 degrees
EDGE_M = 0.010
FACE_NORMAL_Z = 0.5
# A recess must clearly exceed the height error of synthetic scans (up to 1.7 mm).
MIN_RECESS_M = 0.0025
MAX_RECESS = 0.25  # of the height; deeper insides are not seen reliably
MAX_FACE_SPREAD_M = 0.0015
MIXED_M = 0.001


@dataclass(frozen=True)
class Face:
    """Depth of the upper end face below its edge per radius; flat if not usable."""

    state: str  # "recessed", "flat" or the reason why it is kept flat
    radius: np.ndarray
    depth: np.ndarray

    @property
    def recessed(self):
        return self.state == "recessed"


FLAT = Face("not observed", np.empty(0), np.empty(0))


@dataclass(frozen=True)
class Profile:
    """Outer radius per height bin above the table; NaN where it was not observed."""

    points: np.ndarray  # axis at x = y = 0, table at z = 0
    radius: np.ndarray
    height_m: float
    roundness_m: float
    bin_m: float
    estimated: np.ndarray = None  # bins taken from the top outline, not the wall
    face: "Face" = None

    @property
    def z(self):
        return (np.arange(len(self.radius)) + 0.5) * self.bin_m


@dataclass(frozen=True)
class Merged:
    points: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    z: np.ndarray
    radius: np.ndarray
    volume_m3: float
    quality: dict


def load_scan(
    folder, settings, correction=None, remove_robot=False, robot_padding_m=None
):
    """Product points of one session and the mean viewing direction of each point."""
    frames, poses = read_views(
        folder,
        settings,
        correction,
        remove_table=True,
        remove_robot=remove_robot,
        robot_padding_m=robot_padding_m,
    )
    frames = seen_twice(frames, 2 * settings.voxel_m)
    fused = remove_outliers(
        voxel_average(np.concatenate(frames), settings.voxel_m), settings.voxel_m
    )
    # Flattening rounds edges, so it only selects points here; medians remove noise.
    refine_surface(fused, frames, settings.voxel_m)
    fused = supported(fused, frames, settings.voxel_m)
    fused = isolate_product(fused, asdict(settings), settings.voxel_m)
    toward = np.zeros_like(fused)
    for frame, pose in zip(frames, poses):
        if not len(frame):
            continue
        near = np.isfinite(
            cKDTree(frame).query(fused, distance_upper_bound=2 * settings.voxel_m)[0]
        )
        ray = pose[:3, 3] - fused[near]
        toward[near] += ray / np.linalg.norm(ray, axis=1)[:, None]
    fused[:, 2] -= settings.support_z_m
    return fused, toward


def normals(points, toward, radius):
    count = min(32, len(points))
    distance, index = cKDTree(points).query(
        points, k=count, distance_upper_bound=radius
    )
    found = np.isfinite(distance)
    near = points[np.where(found, index, 0)]
    total = np.maximum(found.sum(axis=1), 1)
    centre = (near * found[..., None]).sum(axis=1) / total[:, None]
    offset = (near - centre[:, None]) * found[..., None]
    covariance = np.einsum("nki,nkj->nij", offset, offset)
    normal = np.linalg.eigh(covariance)[1][:, :, 0]
    # Cameras decide the sign, so the inside of an open cup points inwards.
    normal[np.einsum("ni,ni->n", normal, toward) < 0] *= -1
    return normal


def fit_centre(points):
    """Axis position from a cone fit; robust against rims, handles and residue."""
    start = np.median(points[:, :2], axis=0)
    radius = np.median(np.hypot(*(points[:, :2] - start).T))
    middle = points[:, 2].mean()

    def residual(x):
        r = np.hypot(points[:, 0] - x[0], points[:, 1] - x[1])
        return r - (x[2] + x[3] * (points[:, 2] - middle))

    fit = least_squares(residual, [*start, radius, 0], loss="soft_l1", f_scale=0.001)
    return fit.x[:2]


def covered(seen):
    """Enough of the circle, without a large empty arc that would shift the centre."""
    if seen.sum() < MIN_SECTORS * len(seen):
        return False
    run = longest = 0
    for value in np.r_[seen, seen]:
        run = 0 if value else run + 1
        longest = max(longest, run)
    return longest <= MAX_EMPTY_SECTORS


def top_of(z):
    """Height of the top edge, even if it is only a thin foot ring.

    A plain quantile of all heights misses the ring of a recessed base, because
    the wall below it has many more points.
    """
    highest = np.quantile(z, 0.995)
    return float(np.quantile(z[z >= highest - 0.003], 0.7))


def measure_face(points, normal, sector, height, edge, bin_m):
    """Radial depth profile of the end face that the cameras see from above.

    Noise must not become a recess: an unreliable face stays flat and says why.
    """
    r = np.hypot(points[:, 0], points[:, 1])
    top = (normal[:, 2] > FACE_NORMAL_Z) & (points[:, 2] > height * (1 - MAX_RECESS))
    count = int(edge / bin_m)
    if count < 4:
        return FLAT
    grid = (np.arange(count) + 0.5) * bin_m
    depth, spread = np.full(count, np.nan), np.full(count, np.nan)
    near_top = points[:, 2] > height * (1 - MAX_RECESS)
    for i in range(count):
        here = top & (np.abs(r - grid[i]) < bin_m / 2)
        values = [
            np.median(points[here & (sector == s), 2]) for s in np.unique(sector[here])
        ]
        # Few sectors contain a point near the axis.
        need = MIN_SECTORS * min(SECTORS, 2 * np.pi * grid[i] / bin_m)
        if here.sum() >= 6 and len(values) >= need:
            depth[i] = height - np.median(values)
            # A median deviation misses noise that splits into two levels.
            spread[i] = np.diff(np.quantile(values, [0.15, 0.85]))[0] / 2
    inner = grid < 0.7 * edge
    seen = np.isfinite(depth)
    if seen[inner].mean() < 0.7:
        return Face("not observed", np.empty(0), np.empty(0))
    if np.median(spread[inner & seen]) > MAX_FACE_SPREAD_M:
        return Face("noisy", np.empty(0), np.empty(0))
    middle = float(np.median(depth[inner & seen]))
    if middle < MIN_RECESS_M:
        return Face("flat", np.empty(0), np.empty(0))
    # A narrow rim ring shares its bins with the walls beside it, so a median falls
    # into the gap. Follow the upper surface there, also without face normals.
    for i in range(count):
        here = near_top & (np.abs(r - grid[i]) < bin_m / 2)
        groups = [points[here & (sector == s), 2] for s in np.unique(sector[here])]
        if len(groups) < MIN_SECTORS * min(SECTORS, 2 * np.pi * grid[i] / bin_m):
            continue
        middle_z = np.median([np.median(z) for z in groups])
        upper = np.median([np.quantile(z, 0.8) for z in groups])
        if upper - middle_z > MIXED_M:
            depth[i] = height - upper
    seen = np.isfinite(depth)
    filled = np.interp(grid, grid[seen], depth[seen])
    if np.max(np.abs(np.diff(filled[inner]))) > 0.5 * middle + 2 * bin_m:
        return Face("noisy", np.empty(0), np.empty(0))
    # Bins without data next to the edge belong to the rim, not to the recess.
    last = grid[seen][-1]
    return Face("recessed", grid[grid <= last], np.maximum(filled[grid <= last], 0))


def make_profile(points, toward, bin_m):
    if len(points) < 200:
        raise ValueError("Too few product points for a height profile")
    normal = normals(flatten(points, bin_m), toward, 4 * bin_m)
    body = np.abs(normal[:, 2]) < WALL_NORMAL_Z
    body &= points[:, 2] > FOOT_M
    if body.sum() < 100:
        raise ValueError("Side wall was not observed; add low side views")
    centre = fit_centre(points[body])
    points = points - [*centre, 0]
    r = np.hypot(points[:, 0], points[:, 1])
    radial = points[:, :2] / np.maximum(r, 1e-9)[:, None]
    wall = np.abs(normal[:, 2]) < WALL_NORMAL_Z
    wall &= np.einsum("ni,ni->n", normal[:, :2], radial) > 0
    sector = ((np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi)) % 1) * SECTORS
    sector = np.minimum(sector.astype(int), SECTORS - 1)
    # Height: typical top of the sectors, not the single highest noisy point.
    edge = r > 0.5 * np.quantile(r, 0.95)
    tops = [
        top_of(points[edge & (sector == s), 2])
        for s in range(SECTORS)
        if (edge & (sector == s)).sum() >= 10
    ]
    if len(tops) < MIN_SECTORS * SECTORS:
        raise ValueError("Top edge was not observed all around")
    height = float(np.median(tops))
    count = max(int(np.ceil(height / bin_m)), 1)
    radius = np.full(count, np.nan)
    table = np.full((count, SECTORS), np.nan)
    level = (points[:, 2] / bin_m).astype(int)
    for i in range(count):
        if (i + 0.5) * bin_m < FOOT_M:
            continue
        here = np.flatnonzero(wall & (level == i))
        for s in np.unique(sector[here]):
            values = r[here[sector[here] == s]]
            outer = values[values >= np.quantile(values, 0.9) - OUTER_BAND_M]
            table[i, s] = np.median(outer)
        seen = np.isfinite(table[i])
        if covered(seen):
            radius[i] = np.median(table[i][seen])
    valid = np.isfinite(radius)
    if valid.sum() < 5:
        raise ValueError("Side wall was not observed all around; add low side views")
    deviation = table[valid] - radius[valid][:, None]
    deviation = np.nanmedian(deviation[:, np.isfinite(deviation).any(axis=0)], axis=0)
    roundness = float(np.quantile(np.abs(deviation), 0.9))
    if roundness > max(0.0025, 0.06 * float(np.nanmedian(radius))):
        raise ValueError(
            f"Product is not round (deviation {roundness * 1e3:.1f} mm); "
            "this merge only supports round products"
        )
    # A short rim is hidden among the points of the top face: use its outline.
    estimated = np.zeros(count, dtype=bool)
    for i in np.flatnonzero(~valid):
        if (i + 1) * bin_m < height - EDGE_M:
            continue
        here = np.flatnonzero(level == i)
        outline = np.full(SECTORS, np.nan)
        for s in np.unique(sector[here]):
            values = r[here[sector[here] == s]]
            if len(values) >= 3:
                outline[s] = np.quantile(values, 0.98)
        seen = np.isfinite(outline)
        if covered(seen):
            radius[i] = np.median(outline[seen])
            estimated[i] = True
    edge = radius[np.isfinite(radius)][-1]
    face = measure_face(points, normal, sector, height, edge, bin_m)
    return Profile(points, radius, height, roundness, bin_m, estimated, face)


def sample(profile, z):
    """Radius at z, interpolated only between neighbouring observed bins."""
    valid = np.flatnonzero(np.isfinite(profile.radius))
    grid, values = profile.z[valid], profile.radius[valid]
    out = np.interp(z, grid, values)
    position = np.searchsorted(grid, z)
    low = grid[np.clip(position - 1, 0, len(grid) - 1)]
    high = grid[np.clip(position, 0, len(grid) - 1)]
    half = 0.5 * profile.bin_m + 1e-9
    inside = (z >= grid[0] - half) & (z <= grid[-1] + half)
    near = np.minimum(np.abs(z - low), np.abs(high - z)) <= profile.bin_m
    return np.where(inside & near, out, np.nan)


def compare(a, b):
    both = np.isfinite(a) & np.isfinite(b)
    if both.sum() < 5:
        return None
    return float(np.median(np.abs(a - b)[both])), both


def lathe(z, radius):
    """Solid of revolution with flat ends; rings ordered by increasing z."""
    outline = [(0, z[0]), *zip(radius, z), (0, z[-1])]
    return revolve(outline)


def revolve(outline):
    """Watertight solid from (r, z) points running from bottom axis to top axis."""
    (_, bottom), *rings, (_, top) = outline
    radius, z = np.array(rings).T
    angle = 2 * np.pi * np.arange(SEGMENTS) / SEGMENTS
    ring = np.c_[np.cos(angle), np.sin(angle)]
    vertices = [np.c_[ring * r, np.full(SEGMENTS, h)] for h, r in zip(z, radius)]
    vertices = np.vstack([*vertices, [[0, 0, bottom], [0, 0, top]]])
    here = np.arange(SEGMENTS)
    after = (here + 1) % SEGMENTS
    faces = []
    for i in range(len(z) - 1):
        a, b = i * SEGMENTS, (i + 1) * SEGMENTS
        faces.append(np.c_[a + here, a + after, b + after])
        faces.append(np.c_[a + here, b + after, b + here])
    last = (len(z) - 1) * SEGMENTS
    faces.append(np.c_[np.full(SEGMENTS, len(vertices) - 2), after, here])
    faces.append(np.c_[np.full(SEGMENTS, len(vertices) - 1), last + here, last + after])
    return vertices, np.vstack(faces)


def mesh_volume(vertices, faces):
    tri = vertices[faces]
    cross = np.cross(tri[:, 1], tri[:, 2])
    return float(np.einsum("ij,ij->i", tri[:, 0], cross).sum() / 6)


def fill_gaps(z, radius):
    valid = np.isfinite(radius)
    if not valid.any():
        raise ValueError("No radius was observed")
    run = longest = 0
    for seen in valid:
        run = 0 if seen else run + 1
        longest = max(longest, run)
    if longest > MAX_GAP_BINS:
        raise ValueError(
            f"Wall was not observed over {longest} consecutive height bins; "
            "add low side views"
        )
    return np.interp(z, z[valid], radius[valid]), int((~valid).sum())


def flip(points, height):
    """Rotate by 180 degrees about a horizontal axis (no mirror image)."""
    return points * [1, -1, -1] + [0, 0, height]


def end_ring(face, edge, place):
    """Outline from the axis to the edge of one end of the solid."""
    if not face.recessed:
        return [(0.0, place(0.0))]
    inside = face.radius < edge - 0.001
    radius, depth = face.radius[inside], face.depth[inside]
    return [(0.0, place(depth[0])), *((r, place(d)) for r, d in zip(radius, depth))]


def merge_profiles(
    up,
    down,
    max_radius_m=0.0015,
    max_height_m=0.002,
    allow_mismatch=False,
    assume_flipped=False,
):
    height = (up.height_m + down.height_m) / 2
    count = max(int(round(height / up.bin_m)), 1)
    z = (np.arange(count) + 0.5) * height / count
    a, b = sample(up, z), sample(down, height - z)
    result = compare(a, b)
    if result is None:
        raise ValueError("The two scans share too little of the side wall")
    median, both = result
    p90 = float(np.quantile(np.abs(a - b)[both], 0.9))
    problems = []
    same = compare(a, sample(down, z))
    looks_unflipped = (
        same is not None and same[0] < 0.5 * median and median > max_radius_m
    )
    if looks_unflipped and not assume_flipped:
        # Mirrored averaging of equal poses is meaningless. Only a person who saw the
        # product turned over may skip this (e.g. both scans share a near-table error).
        raise ValueError(
            "The second scan does not look flipped; check the sessions. "
            "If it really was turned over, add --assume-flipped"
        )
    if abs(up.height_m - down.height_m) > max_height_m:
        problems.append(
            f"height differs by {abs(up.height_m - down.height_m) * 1e3:.1f} mm"
        )
    if median > max_radius_m or p90 > 2 * max_radius_m:
        problems.append(
            f"radius differs by {median * 1e3:.1f} mm (median), {p90 * 1e3:.1f} mm (p90)"
        )
    if looks_unflipped:
        problems.append(
            "second scan looked unflipped (not mirrored "
            f"{same[0] * 1e3:.1f} mm vs mirrored {median * 1e3:.1f} mm); "
            "flip confirmed by the user"
        )
    if problems and not allow_mismatch:
        raise ValueError("Upright and flipped scans disagree: " + "; ".join(problems))
    # Each scan is trusted less near its own table.
    wa = np.where(np.isfinite(a), np.clip(z / height, 0.1, 1), 0)
    wb = np.where(np.isfinite(b), np.clip(1 - z / height, 0.1, 1), 0)
    total = wa + wb
    radius = np.where(
        total > 0,
        (np.nan_to_num(a) * wa + np.nan_to_num(b) * wb) / np.maximum(total, 1e-9),
        np.nan,
    )
    radius, filled = fill_gaps(z, radius)
    wall = [(radius[0], 0.0), *zip(radius, z), (radius[-1], height)]
    top, bottom = up.face or FLAT, down.face or FLAT
    # The flipped scan shows the base from above, so its face is the lower end.
    lower = end_ring(bottom, radius[0], lambda d: d)
    upper = end_ring(top, radius[-1], lambda d: height - d)
    vertices, faces = revolve([*lower, *wall, *upper[::-1]])
    solid = mesh_volume(vertices, faces)
    flat = mesh_volume(*revolve([(0, 0.0), *wall, (0, height)]))
    points = np.vstack([up.points, flip(down.points, height)])
    quality = {
        "height_m": height,
        "height_upright_m": up.height_m,
        "height_flipped_m": down.height_m,
        "max_diameter_m": float(2 * radius.max()),
        "bottom_diameter_m": float(2 * radius[0]),
        "top_diameter_m": float(2 * radius[-1]),
        "radius_difference_median_m": median,
        "radius_difference_p90_m": p90,
        "radius_bias_up_minus_down_m": float(np.median((a - b)[both])),
        "compared_fraction": float(both.mean()),
        "interpolated_bins": filled,
        "outline_estimated_bins": sum(
            int(p.estimated.sum()) for p in (up, down) if p.estimated is not None
        ),
        "roundness_upright_m": up.roundness_m,
        "roundness_flipped_m": down.roundness_m,
        "top_face": top.state,
        "bottom_face": bottom.state,
        "top_recess_depth_m": float(np.median(top.depth)) if top.recessed else 0.0,
        "bottom_recess_depth_m": (
            float(np.median(bottom.depth)) if bottom.recessed else 0.0
        ),
        "recess_volume_m3": flat - solid,
        "problems": problems,
    }
    return Merged(points, vertices, faces, z, radius, solid, quality)


def merge_sessions(
    up_folder,
    down_folder,
    settings,
    up_correction=None,
    down_correction=None,
    allow_mismatch=False,
    down_settings=None,
    remove_robot=False,
    robot_padding_m=None,
    assume_flipped=False,
):
    names = [
        {p.name for p in folder.glob("view-*.npz")}
        for folder in (up_folder, down_folder)
    ]
    if names[0] & names[1]:
        raise ValueError("The two sessions contain the same captures")
    down_settings = down_settings or settings
    profiles = []
    for name, folder, config, correction in (
        ("upright", up_folder, settings, up_correction),
        ("flipped", down_folder, down_settings, down_correction),
    ):
        try:
            scan = load_scan(
                folder,
                config,
                correction,
                remove_robot=remove_robot,
                robot_padding_m=robot_padding_m,
            )
            profiles.append(make_profile(*scan, config.voxel_m))
        except ValueError as exc:
            hint = "" if correction else " (no camera correction was given)"
            raise ValueError(f"{name} session {folder}: {exc}{hint}") from exc
    up, down = profiles
    return merge_profiles(
        up, down, allow_mismatch=allow_mismatch, assume_flipped=assume_flipped
    )
