"""Model-free top/middle centroids from an upright object's measured partial cloud.

No product dimensions, scene body labels, RGB features or neural weights enter fitting.
An unobserved box depth is explicitly reported as a prior, never as a measured dimension.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


UP = np.array([0., 0., 1.])


@dataclass
class GeometricCentroid:
    point: np.ndarray
    mode: str
    shape: str
    size: float
    height: float
    heat: float = .5
    axis: np.ndarray = None

    def __post_init__(self):
        self.axis = UP.copy()


@dataclass
class GeometricResult:
    points: np.ndarray
    normals: np.ndarray
    affordance: np.ndarray
    grasps: np.ndarray
    regions: int
    latency: dict
    centroids: list
    solid_points: np.ndarray
    model_points: np.ndarray
    model_normals: np.ndarray
    fit: dict
    pairs: object = None
    backends: object = None


def voxel_mean(points, size):
    _, index, counts = np.unique(np.floor(points/size).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(index, points[:, i])/counts for i in range(points.shape[1])])


def preprocess(points, camera, voxel=.0015):
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('Geometric input must be an (N, 3) point cloud in meters')
    points = voxel_mean(points[np.isfinite(points).all(1)], voxel)
    if len(points) < 12:
        raise ValueError('At least 12 finite distinct measured points are needed for geometric fitting')
    distances, _ = cKDTree(points).query(points, k=min(12, len(points)))
    density = distances[:, 1:].mean(1)
    median = np.median(density)
    mad = 1.4826*np.median(abs(density-median))
    points = points[density <= median+4.5*max(mad, voxel/2)]
    if len(points) < 12:
        raise ValueError('Not enough measured points remain after density outlier removal')
    _, indices = cKDTree(points).query(points, k=min(20, len(points)))
    neighbors = points[indices]
    neighbors -= neighbors.mean(1, keepdims=True)
    values, vectors = np.linalg.eigh(np.einsum('nki,nkj->nij', neighbors, neighbors)/neighbors.shape[1])
    normals = vectors[:, :, 0]
    normals *= np.where(((np.asarray(camera)-points)*normals).sum(1) >= 0, 1., -1.)[:, None]
    noise = float(np.sqrt(np.median(np.maximum(values[:, 0], 0))))
    return points, normals, noise


def circle_fit(points, normals, noise):
    low, high = np.quantile(points[:, 2], [.1, .9])
    side = (abs(normals[:, 2]) < .6) & (points[:, 2] >= low) & (points[:, 2] <= high)
    if side.sum() < 16:
        return None
    xy = voxel_mean(points[side, :2], .0015)
    if len(xy) < 12:
        return None
    tolerance = max(.0015, 3*noise)
    span = np.linalg.norm(np.ptp(xy, axis=0))
    rng, best = np.random.default_rng(0), None
    for _ in range(160):
        sample = xy[rng.choice(len(xy), 3, replace=False)]
        a, b = sample[1:]-sample[0]
        system = 2*np.array([a, b])
        if abs(np.linalg.det(system)) < 1e-9:
            continue
        center = np.linalg.solve(system, np.array([a@a, b@b]))+sample[0]
        radius = np.linalg.norm(sample[0]-center)
        if not .002 < radius < 2*span:
            continue
        residual = abs(np.linalg.norm(xy-center, axis=1)-radius)
        inliers = residual < tolerance
        key = (int(inliers.sum()), -float(np.median(residual)))
        if best is None or key > best[0]:
            best = key, center, radius
    if best is None:
        return None
    initial = np.r_[best[1], best[2]]
    fitted = least_squares(lambda p: np.linalg.norm(xy-p[:2], axis=1)-p[2], initial,
                           loss='soft_l1', f_scale=tolerance/2).x
    center, radius = fitted[:2], float(fitted[2])
    error = abs(np.linalg.norm(xy-center, axis=1)-radius)
    inliers = error < tolerance
    angles = np.sort(np.arctan2(*(xy[inliers]-center)[:, ::-1].T))
    if len(angles) < 3:
        return None
    arc = 2*np.pi-np.diff(np.r_[angles, angles[0]+2*np.pi]).max()
    radial = points[side, :2]-center
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    normal_xy = normals[side, :2]
    normal_xy /= np.maximum(np.linalg.norm(normal_xy, axis=1, keepdims=True), 1e-12)
    alignment = float(np.median(abs((radial*normal_xy).sum(1))))
    rms = float(np.sqrt(np.mean(error[inliers]**2)))
    if radius <= 0 or inliers.mean() < .75 or arc < np.pi/2 or alignment < .8 or rms > tolerance:
        return None
    return dict(center_xy=center, radius=radius, inlier_ratio=float(inliers.mean()),
                arc_deg=float(np.degrees(arc)), rms_m=rms, normal_alignment=alignment)


def box_fit(points, normals, camera, noise):
    side = abs(normals[:, 2]) < .35
    horizontal = normals[side, :2]
    horizontal /= np.maximum(np.linalg.norm(horizontal, axis=1, keepdims=True), 1e-12)
    fourth = np.mean((horizontal[:, 0]+1j*horizontal[:, 1])**4) if len(horizontal) else 1.+0j
    yaw = np.angle(fourth)/4
    axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    local = points[:, :2] @ axes
    bounds = np.quantile(local, [.001, .999], axis=0)
    # A visible side plane gives its position more accurately than a noisy coordinate extreme.
    for axis in range(2):
        aligned = abs(normals[:, :2] @ axes[:, axis]) > .95
        for end in (0, 1):
            near = aligned & (abs(local[:, axis]-bounds[end, axis]) < max(.003, 4*noise))
            if near.sum() >= 12:
                bounds[end, axis] = np.median(local[near, axis])
    prior = None
    thin, wide = np.argsort(np.ptp(bounds, axis=0))
    if bounds[1, thin]-bounds[0, thin] < max(.004, 4*noise):
        depth = .5*(bounds[1, wide]-bounds[0, wide])
        near_end = int((np.asarray(camera)[:2] @ axes[:, thin]) > bounds[:, thin].mean())
        bounds[1-near_end, thin] = bounds[near_end, thin]+(1 if near_end == 0 else -1)*depth
        prior = dict(axis=int(thin), depth_m=float(depth), rule='half_observed_face_width',
                     reason='no measured back/top depth extent; single-view depth is unidentifiable')
    return dict(center_xy=axes @ bounds.mean(0), axes=axes, bounds=bounds, yaw_rad=float(yaw),
                depth_prior=prior, plane_axis_coherence=float(abs(fourth)))


def model_support(fit, low, high, step=.004):
    height = high-low
    z = np.linspace(low, high, max(2, int(np.ceil(height/step))+1))
    center = np.asarray(fit['center_xy'])
    if fit['shape'] == 'round':
        radius = fit['radius']
        axis = np.linspace(-radius, radius, max(3, int(np.ceil(2*radius/step))+1))
        xy = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
        xy = xy[(xy**2).sum(1) <= radius**2]
        angles = np.linspace(0, 2*np.pi, 128, endpoint=False)
        radial = np.column_stack([np.cos(angles), np.sin(angles)])
        side = np.column_stack([np.tile(center+radius*radial, (len(z), 1)), np.repeat(z, len(radial))])
        side_normals = np.column_stack([np.tile(radial, (len(z), 1)), np.zeros(len(side))])
    else:
        axes, bounds = fit['axes'], fit['bounds']
        u, v = [np.linspace(bounds[0, i], bounds[1, i], max(2, int(np.ceil(np.ptp(bounds[:, i])/step))+1)) for i in (0, 1)]
        local = np.array(np.meshgrid(u, v)).reshape(2, -1).T
        xy = local @ axes.T-center
        side, side_normals = [], []
        for axis, other in ((0, 1), (1, 0)):
            for end in (0, 1):
                across = v if other == 1 else u
                coordinates = np.zeros((len(across), 2))
                coordinates[:, axis], coordinates[:, other] = bounds[end, axis], across
                face = np.column_stack([np.tile(coordinates @ axes.T, (len(z), 1)), np.repeat(z, len(across))])
                normal = np.r_[axes[:, axis]*(1 if end else -1), 0.]
                side.append(face)
                side_normals.append(np.tile(normal, (len(face), 1)))
        side, side_normals = np.concatenate(side), np.concatenate(side_normals)
    volume = np.column_stack([np.tile(center+xy, (len(z), 1)), np.repeat(z, len(xy))])
    caps = [np.column_stack([center+xy, np.full(len(xy), level)]) for level in (low, high)]
    surface = np.concatenate([side, *caps])
    normals = np.concatenate([side_normals, np.tile(-UP, (len(xy), 1)), np.tile(UP, (len(xy), 1))])
    return volume, surface, normals


class GeometricPipeline:
    """XYZ-in result envelope compatible with GraspSelector, with exactly two explicit anchors."""
    def __init__(self, args):
        self.processor = SimpleNamespace(camera=np.asarray(args.camera, float))
        self.device = 'cpu (geometry; no neural inference)'
        normal = getattr(args, 'shelf_normal', None)
        self.shelf_normal = np.asarray((0., 1., 0.) if normal is None else normal, float)

    def __call__(self, input_points):
        start = time.perf_counter()
        points, normals, noise = preprocess(input_points, self.processor.camera)
        fitted = circle_fit(points, normals, noise)
        if fitted is None:
            fitted = box_fit(points, normals, self.processor.camera, noise)
            fitted['shape'] = 'flat'
        else:
            fitted.update(shape='round', depth_prior=None)
        low, high = np.quantile(points[:, 2], [.001, .999])
        horizontal = abs(normals[:, 2]) > .8
        for top in (False, True):
            plane = horizontal & (points[:, 2] > (low+high)/2 if top else points[:, 2] < (low+high)/2)
            if plane.sum() >= 12:
                if top:
                    high = np.median(points[plane, 2])
                else:
                    low = np.median(points[plane, 2])
        if high <= low:
            raise ValueError('Measured point cloud does not determine a nonzero object height')
        fitted.update(z_bounds_m=[float(low), float(high)], noise_m=noise, measured_points=len(points),
                      orientation_assumption='upright in robot base +Z')
        solid, surface, surface_normals = model_support(fitted, low, high)
        closing = np.cross(-self.shelf_normal/np.linalg.norm(self.shelf_normal), UP)[:2]
        size = (2*fitted['radius'] if fitted['shape'] == 'round' else
                float(abs(fitted['axes'].T @ closing) @ np.ptp(fitted['bounds'], axis=0)))
        center = np.asarray(fitted['center_xy'])
        centroids = [GeometricCentroid(np.r_[center, high], 'top', fitted['shape'], size, float(high-low)),
                     GeometricCentroid(np.r_[center, (low+high)/2], 'middle', fitted['shape'], size, float(high-low))]
        augmented = np.vstack([points, *[c.point for c in centroids]])
        normal_values = np.vstack([normals, UP, self.shelf_normal/np.linalg.norm(self.shelf_normal)])
        return GeometricResult(augmented.astype(np.float32), normal_values.astype(np.float32), np.zeros(len(augmented)),
                               np.arange(len(points), len(points)+2), 0, {'geometry_ms': (time.perf_counter()-start)*1000},
                               centroids, solid, surface, surface_normals, fitted)
