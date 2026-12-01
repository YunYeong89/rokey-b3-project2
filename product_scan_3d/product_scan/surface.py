"""Remove the outward bias that noisy multi-view surfaces give to a convex hull."""

import numpy as np
from scipy.spatial import cKDTree

NEIGHBOURS = 64
MAX_VIEWS = 6
ITERATIONS = 2


def neighbours(points, radius):
    count = min(NEIGHBOURS, len(points))
    distance, index = cKDTree(points).query(
        points, k=count, distance_upper_bound=radius
    )
    found = np.isfinite(distance)
    return np.where(found, distance, radius), np.where(found, index, 0), found


def supported(points, frames, voxel):
    """Keep points seen by about as many views as the surface around them.

    A fixed view count would erase sides that only a few captures observed.
    """
    views = np.zeros(len(points), dtype=int)
    for frame in frames:
        near = cKDTree(frame).query(points, distance_upper_bound=voxel)[0]
        views += np.isfinite(near)
    _, index, found = neighbours(points, 4 * voxel)
    around = np.sort(np.where(found, views[index], 0), axis=1)
    typical = around[:, -min(16, around.shape[1])]
    return points[views >= np.clip(np.ceil(typical / 2), 1, MAX_VIEWS)]


def flatten(points, voxel):
    """Move points along the local normal onto the fitted surface."""
    radius = 4 * voxel
    for _ in range(ITERATIONS):
        distance, index, found = neighbours(points, radius)
        weight = np.where(found, (1 - (distance / radius) ** 2) ** 2, 0)
        total = weight.sum(axis=1)
        near = points[index]
        centre = (weight[..., None] * near).sum(axis=1) / total[:, None]
        offset = near - centre[:, None]
        covariance = np.einsum("nk,nki,nkj->nij", weight, offset, offset)
        normal = np.linalg.eigh(covariance / total[:, None, None])[1][:, :, 0]
        move = np.einsum("ni,ni->n", points - centre, normal)
        move = np.where(found.sum(axis=1) >= 8, move, 0)
        points = points - move[:, None] * normal
    return points


def refine_surface(points, frames, voxel):
    kept = supported(points, frames, voxel)
    if len(kept) < 12:
        raise ValueError("Too few points are confirmed by several views")
    lost = cKDTree(kept).query(points)[0] > 4 * voxel
    if lost.mean() > 0.05:
        raise ValueError(
            "Surface filtering would erase part of the product; add more views"
        )
    return flatten(kept, voxel)
