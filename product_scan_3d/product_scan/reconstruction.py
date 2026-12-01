"""Fuse calibrated samples and construct a closed convex exterior mesh."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .session import read_views
from .surface import refine_surface
from .table import isolate_product, seen_twice


@dataclass(frozen=True)
class Model:
    points: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    equations: np.ndarray
    center_m: np.ndarray
    volume_m3: float
    size_m: np.ndarray
    base_from_object: np.ndarray
    point_colors: np.ndarray | None = None
    vertex_colors: np.ndarray | None = None


def voxel_average(points, voxel):
    keys = np.floor(points / voxel).astype(np.int64)
    _, index, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    index = index.reshape(-1)
    total = np.zeros((len(count), 3))
    np.add.at(total, index, points)
    return total / count[:, None]


def remove_outliers(points, voxel):
    if len(points) < 12:
        raise ValueError("Too few fused points")
    distances, _ = cKDTree(points).query(points, k=8)
    mean = distances[:, 1:].mean(axis=1)
    median = np.median(mean)
    mad = np.median(np.abs(mean - median))
    return points[mean <= median + max(4 * mad, 2 * voxel)]


def require_coverage(poses, center, rotation):
    positions = (poses[:, :3, 3] - center) @ rotation
    horizontal = np.linalg.norm(positions[:, :2], axis=1)
    side = horizontal > np.abs(positions[:, 2]) * 0.7
    angles = np.arctan2(positions[side, 1], positions[side, 0])
    quadrants = set(np.floor((angles + np.pi / 4) / (np.pi / 2)).astype(int) % 4)
    above = np.any(positions[:, 2] > horizontal * 0.7)
    if len(quadrants) != 4 or not above:
        raise ValueError("Capture front, rear, both sides and an upper view before building")


def convex_geometry(points):
    try:
        hull = ConvexHull(points)
    except QhullError as exc:
        raise ValueError("Points do not define a 3D volume") from exc
    # Orient each triangle outward using its hull plane normal.
    faces = hull.simplices.copy()
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    reverse = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    triangles = points[faces]
    interior = points[hull.vertices].mean(axis=0)
    tetra = triangles - interior
    volumes = np.abs(np.einsum("ij,ij->i", tetra[:, 0], np.cross(tetra[:, 1], tetra[:, 2]))) / 6
    volume = float(volumes.sum())
    if volume <= 0 or not np.isclose(volume, hull.volume):
        raise ValueError("Could not compute mesh volume")
    center = np.average((triangles.sum(axis=1) + interior) / 4, weights=volumes, axis=0)
    indices = np.full(len(points), -1, dtype=int)
    indices[hull.vertices] = np.arange(len(hull.vertices))
    return points[hull.vertices], indices[faces], hull.equations, center, volume


def build_model(folder, settings, correction=None, remove_table=False, check_size=True,
                remove_robot=False, robot_padding_m=None):
    frames, poses = read_views(folder, settings, correction, remove_table,
                               remove_robot=remove_robot, robot_padding_m=robot_padding_m)
    if remove_table:
        frames = seen_twice(frames, 2 * settings.voxel_m)
    fused = remove_outliers(voxel_average(np.concatenate(frames), settings.voxel_m), settings.voxel_m)
    if remove_table:
        fused = refine_surface(fused, frames, settings.voxel_m)
        fused = isolate_product(fused, asdict(settings), settings.voxel_m)
    rotation = Rotation.from_euler("z", settings.front_yaw_deg, degrees=True).as_matrix()
    aligned = fused @ rotation
    lo, hi = aligned.min(axis=0), aligned.max(axis=0)
    size = hi - lo
    size[2] = hi[2] - settings.support_z_m
    if check_size and np.any(np.abs(size - settings.expected_size_m) > settings.size_tolerance_m):
        raise ValueError(f"Scan dimensions {size.round(4)} m disagree with measured product size")
    if lo[2] - settings.support_z_m > settings.size_tolerance_m:
        raise ValueError("Bottom edge is missing: capture lower side views")
    origin = (lo + hi) / 2
    origin[2] = settings.support_z_m
    require_coverage(poses, origin @ rotation.T + rotation[:, 2] * size[2] / 2, rotation)
    points = aligned - origin
    # Close the small gap to the known flat support plane using observed lower edges.
    lower = points[points[:, 2] <= settings.size_tolerance_m].copy()
    lower[:, 2] = 0.0
    exterior = np.vstack([points, lower])
    vertices, faces, equations, center, volume = convex_geometry(exterior)
    base_from_object = np.eye(4)
    base_from_object[:3, :3] = rotation
    base_from_object[:3, 3] = origin @ rotation.T
    return Model(points, vertices, faces, equations, center, volume, size, base_from_object)


def ply_bytes(vertices, faces=None, *, colors=None):
    faces = np.empty((0, 3), dtype=int) if faces is None else faces
    lines = ["ply", "format ascii 1.0", f"element vertex {len(vertices)}",
             "property float x", "property float y", "property float z"]
    if colors is not None:
        colors = np.asarray(colors)
        if colors.dtype != np.uint8 or colors.shape != (len(vertices), 3):
            raise ValueError('PLY colors must be Nx3 uint8 RGB')
        lines.extend(['property uchar red', 'property uchar green', 'property uchar blue'])
    lines.extend([f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"])
    lines.extend(" ".join(f"{v:.9g}" for v in point) +
                 (" " + " ".join(str(int(c)) for c in colors[i]) if colors is not None else "")
                 for i, point in enumerate(vertices))
    lines.extend("3 " + " ".join(str(i) for i in face) for face in faces)
    return ("\n".join(lines) + "\n").encode("ascii")
