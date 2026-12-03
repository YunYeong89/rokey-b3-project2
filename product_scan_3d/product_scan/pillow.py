"""Pillow bag: a film tube sealed flat at the top and the bottom.

Local frame: x across the seal (width), y through the bag (depth), z up, origin at
the centre. The seals are flat fins as wide as `width`. Between them the bag puffs
to `depth` at mid height. The film is not stretched, so every cross-section has the
same perimeter as the flat tube (2 x width): where the bag is thick it is narrower.
Cross-sections are ellipses. This is a smooth idealisation: folds, creases and a
bag leaning to one side are not modelled.
"""

import numpy as np
from scipy.spatial import cKDTree

SEAL_THICKNESS_M = 0.002  # crimped seal fin
DEFAULT_SEAL_M = 0.010  # fin length from the edge of the bag to the puffed body
MIN_SEAL_M = 0.002
# A round tube reaches depth = 2/pi x width (0.64); keep clear of that limit.
MAX_DEPTH_RATIO = 0.6
RINGS = 48  # cross-sections of the body, denser near the seals
SEGMENTS = 72  # points around each cross-section (even)
CANDIDATES = 32  # triangles tried per point when projecting onto the mesh


def perimeter(a, b):
    """Ellipse perimeter, Ramanujan's second formula (0.04% for a flat ellipse)."""
    h = ((a - b) / (a + b)) ** 2
    return np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))


def _semi_width(b, length):
    """Semi-axis a >= b of the ellipse with semi-axis b and this perimeter."""
    low = np.array(b, float)
    high = np.maximum(np.full_like(low, length / 2), low)
    for _ in range(40):  # the perimeter grows with a
        middle = (low + high) / 2
        longer = perimeter(middle, b) > length
        high = np.where(longer, middle, high)
        low = np.where(longer, low, middle)
    return (low + high) / 2


def section(z, dims, seal=DEFAULT_SEAL_M):
    """Semi-axes (across, through) of the cross-sections at heights z."""
    width, depth, height = (float(v) for v in dims)
    body = max(height / 2 - seal, 1e-6)
    u = np.clip(np.abs(np.asarray(z, float)) / body, 0, 1)
    thin = min(SEAL_THICKNESS_M, depth)
    b = (thin + (depth - thin) * np.sqrt(1 - u**2)) / 2
    length = 2 * width  # film around the tube
    b = np.minimum(b, 0.999 * length / (2 * np.pi))  # no thicker than a round tube
    return _semi_width(b, length), b


def levels(dims, seal=DEFAULT_SEAL_M, rings=RINGS):
    height = float(dims[2])
    body = height / 2 - seal
    z = body * np.sin(np.linspace(-np.pi / 2, np.pi / 2, rings))
    fin = np.linspace(body, height / 2, 6)[1:]  # triangles about as tall as wide
    return np.r_[-fin[::-1], z, fin]


def mesh(dims, seal=DEFAULT_SEAL_M, rings=RINGS, segments=SEGMENTS):
    """Closed, outward oriented triangle mesh."""
    z = levels(dims, seal, rings)
    a, b = section(z, dims, seal)
    angle = np.arange(segments) * 2 * np.pi / segments
    ring = np.stack(
        [
            a[:, None] * np.cos(angle),
            b[:, None] * np.sin(angle),
            np.broadcast_to(z[:, None], (len(z), segments)),
        ],
        axis=-1,
    ).reshape(-1, 3)
    vertices = ring
    j = np.arange(segments)
    faces = []
    for i in range(len(z) - 1):
        q, r = i * segments + j, i * segments + (j + 1) % segments
        faces += [np.c_[q, r, r + segments], np.c_[q, r + segments, q + segments]]
    # Each flat end is closed across its narrow side, joining the point at angle t to
    # the one at -t: small triangles, unlike a fan from the centre.
    upper = np.arange(segments // 2)
    u0, u1 = upper, upper + 1
    l0, l1 = (segments - u0) % segments, (segments - u1) % segments
    cap = np.vstack([np.c_[l0, u0, u1], np.c_[l0, u1, l1]])
    cap = cap[
        (cap[:, 0] != cap[:, 1]) & (cap[:, 1] != cap[:, 2]) & (cap[:, 0] != cap[:, 2])
    ]
    last = (len(z) - 1) * segments
    faces += [cap[:, ::-1], cap + last]  # bottom faces down, top faces up
    return vertices, np.vstack(faces)


def volume_centroid(vertices, faces):
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    total = float(volume.sum())
    return total, ((a + b + c) / 4 * volume[:, None]).sum(axis=0) / total


def _profile(dims, seal, count=2001):
    """Cross-section semi-axes and their change with height, tabulated over |z|."""
    z = np.linspace(0, float(dims[2]) / 2, count)
    a, b = section(z, dims, seal)
    return z, a, b, np.gradient(a, z), np.gradient(b, z)


def _side_step(points, profile):
    """First-order signed distance to the side surface and its unit direction."""
    x, y, z = points.T
    grid, *values = profile
    a, b, da, db = (np.interp(np.abs(z), grid, v) for v in values)
    da, db = da * np.sign(z), db * np.sign(z)
    r = np.maximum(np.hypot(x / a, y / b), 1e-9)
    gradient = np.c_[
        x / (a**2 * r), y / (b**2 * r), -(x**2 * da / a**3 + y**2 * db / b**3) / r
    ]
    size = np.maximum(np.linalg.norm(gradient, axis=1), 1e-12)
    return (r - 1) / size, gradient / size[:, None]


def signed_distance(points, dims, seal=DEFAULT_SEAL_M, steps=2):
    """Signed distance (negative inside) for fitting.

    Newton steps onto the elliptic cross-sections, which change with height, then the
    flat ends. Within about 0.1 mm of the mesh distance on the body; coarser on the
    thin seal fins, which hold few observations.
    """
    points = np.asarray(points, float)
    half = float(dims[2]) / 2
    profile = _profile(dims, seal)
    distance, _ = _side_step(points, profile)
    sign = np.where(distance < 0, -1.0, 1.0)
    on = points.copy()
    for _ in range(steps):
        d, direction = _side_step(on, profile)
        on = on - d[:, None] * direction
        on[:, 2] = np.clip(on[:, 2], -half, half)
    side = sign * np.linalg.norm(points - on, axis=1)
    beyond = np.abs(points[:, 2]) - half  # positive above the top or below the bottom
    # Above an end: distance to the flat end face (the cross-section at that end).
    level = points.copy()
    level[:, 2] = np.clip(points[:, 2], -half, half)
    flat, _ = _side_step(level, profile)
    outside = np.hypot(beyond, np.maximum(flat, 0))
    return np.where(beyond > 0, outside, np.maximum(side, beyond))


def _closest_on_triangles(p, a, b, c):
    """Closest points on triangles abc to p (Ericson, Real-Time Collision Detection)."""
    ab, ac = b - a, c - a
    dot = lambda u, v: np.einsum("...i,...i->...", u, v)
    ap, bp, cp = p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = (
        dot(ab, ap),
        dot(ac, ap),
        dot(ab, bp),
        dot(ac, bp),
        dot(ab, cp),
        dot(ac, cp),
    )
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        result = a + ab * (vb / denom)[..., None] + ac * (vc / denom)[..., None]
        regions = [  # lowest priority first; the regions do not overlap
            (
                (va <= 0) & (d4 >= d3) & (d5 >= d6),
                b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[..., None],
            ),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / (d2 - d6))[..., None]),
            ((d6 >= 0) & (d5 <= d6), c),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / (d1 - d3))[..., None]),
            ((d3 >= 0) & (d4 <= d3), b),
            ((d1 <= 0) & (d2 <= 0), a),
        ]
        for mask, value in regions:
            result = np.where(
                mask[..., None], np.broadcast_to(value, result.shape), result
            )
    return result


def project(points, dims, seal=DEFAULT_SEAL_M):
    """Closest points on the mesh surface; points already on it stay where they are."""
    points = np.asarray(points, float)
    vertices, faces = mesh(dims, seal)
    triangles = vertices[faces]
    count = min(CANDIDATES, len(faces))
    _, index = cKDTree(triangles.mean(axis=1)).query(points, k=count)
    tri = triangles[index]  # n x k x 3 x 3
    near = _closest_on_triangles(
        points[:, None, :], tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
    )
    best = np.argmin(np.linalg.norm(near - points[:, None, :], axis=2), axis=1)
    return near[np.arange(len(points)), best]


def support_height(dims, rotation, seal=DEFAULT_SEAL_M):
    """Height of the centre above the table for this orientation (model to scene)."""
    vertices, _ = mesh(dims, seal, rings=17, segments=24)
    return float(-np.min(vertices @ np.asarray(rotation)[2]))
