"""Synthetic capture sessions of round products, upright or flipped."""

from dataclasses import asdict
import json

import numpy as np
from scipy.spatial.transform import Rotation

from product_scan.settings import ScanSettings

SCAN = ScanSettings(
    topic="t",
    base_frame="base_link",
    camera_frame="",
    roi_min_m=[0.3, -0.15, 0.002],
    roi_max_m=[0.6, 0.15, 0.35],
    front_yaw_deg=0.0,
    support_z_m=0.0,
    expected_size_m=[0.1, 0.1, 0.1],
    size_tolerance_m=0.006,
    voxel_m=0.002,
)
# (radius, height) outlines of the outer surface, bottom to top, closed at both ends
CUP = [
    (0, 0),
    (0.036, 0),
    (0.0475, 0.102),
    (0.0505, 0.102),
    (0.0505, 0.107),
    (0, 0.107),
]
CAN = [(0, 0), (0.033, 0), (0.033, 0.12), (0, 0.12)]
CONE = [(0, 0), (0.030, 0), (0.045, 0.09), (0, 0.09)]


def volume(outline):
    return sum(
        np.pi * (z1 - z0) * (r0 * r0 + r0 * r1 + r1 * r1) / 3
        for (r0, z0), (r1, z1) in zip(outline, outline[1:])
    )


def surface(outline, rng, step=0.0013, squash=1.0):
    points, normals = [], []
    for (r0, z0), (r1, z1) in zip(outline, outline[1:]):
        length = np.hypot(r1 - r0, z1 - z0)
        area = np.pi * (r0 + r1) * length
        count = int(area / step**2)
        t = rng.random(4 * count + 8)
        r = r0 + t * (r1 - r0)
        keep = rng.random(len(t)) * max(r0, r1) < r
        t, r = t[keep][:count], r[keep][:count]
        a = rng.uniform(0, 2 * np.pi, len(t))
        n = np.array([z1 - z0, -(r1 - r0)]) / length
        points.append(np.c_[r * np.cos(a), squash * r * np.sin(a), z0 + t * (z1 - z0)])
        normals.append(np.c_[n[0] * np.cos(a), n[0] * np.sin(a), np.full(len(t), n[1])])
    return np.vstack(points), np.vstack(normals)


def cameras(low=20, count=10):
    views = [(360 * i / count, low) for i in range(count)]
    views += [(360 * i / 6 + 20, 45) for i in range(6)]
    views += [(0, 75), (120, 75), (240, 75)]
    for azimuth, elevation in views:
        a, e = np.deg2rad([azimuth, elevation])
        yield 0.4 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])


def make_session(
    folder,
    outline,
    flipped=False,
    seed=0,
    noise=0.0006,
    squash=1.0,
    scale=1.0,
    views=None,
    shift=(0.0, 0.0),
    cavity=None,
    height=None,
    jitter=0.0,
    pose_error=(0.0005, 0.002),
):
    folder.mkdir()
    manifest = {"scan": asdict(SCAN), "format": 1}
    (folder / "session.json").write_text(json.dumps(manifest))
    rng = np.random.default_rng(seed)
    origin = np.array([0.45 + shift[0], shift[1], 0])
    height = height or max(z for _, z in outline)
    x, y = np.meshgrid(np.arange(0.28, 0.62, 0.003), np.arange(-0.17, 0.17, 0.003))
    table = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    table = table[np.hypot(*(table - origin)[:, :2].T) > 0.055]
    for i, camera in enumerate(cameras() if views is None else views):
        points, normal = surface(outline, rng, squash=squash)
        if flipped:
            points = points * [1, -1, -1] + [0, 0, height]
            normal = normal * [1, -1, -1]
        place = camera + origin + [0, 0, 0.05]
        points = points * scale + origin
        ray = place - points
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        seen = np.einsum("ij,ij->i", ray, normal) > 0.15
        if cavity is not None and cavity[0] == flipped:
            # The rim hides the inside of the recess from low cameras.
            _, depth, inner = cavity
            local = points - origin
            below = height * scale - local[:, 2]
            hidden = (below > 1e-4) & (below <= depth + 1e-6)
            hidden &= np.hypot(local[:, 0], local[:, 1]) < inner
            leave = local + ray * (below / np.maximum(ray[:, 2], 1e-6))[:, None]
            seen &= ~(hidden & (np.hypot(leave[:, 0], leave[:, 1]) > inner))
        points, ray = points[seen], ray[seen]
        wave = np.sin(points @ rng.normal(0, 250, 3) + rng.uniform(0, 6))
        points = points + ray * (noise * (wave + rng.normal(size=len(wave))))[:, None]
        # Sideways smear at edges, as seen in real depth images.
        points = points + rng.normal(0, 1, points.shape) * jitter * [1, 1, 0.3]
        points = np.vstack([points, table + rng.normal(0, 0.0005, table.shape)])
        error = np.eye(4)
        error[:3, :3] = Rotation.from_rotvec(
            rng.normal(0, pose_error[1], 3)
        ).as_matrix()
        error[:3, 3] = origin - error[:3, :3] @ origin + rng.normal(0, pose_error[0], 3)
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", 25 * i, degrees=True).as_matrix()
        pose[:3, 3] = place
        np.savez_compressed(
            folder / f"view-{seed:04d}{i:016d}-test.npz",
            points_camera_m=(points - place) @ pose[:3, :3],
            base_from_camera=error @ pose,
            stamp_ns=seed * 1000 + i,
            camera_frame="optical",
        )
    return folder
