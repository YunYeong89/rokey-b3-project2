"""FoundationPose/pointcloud frontal grasps (default), RGB-D fusion and M0609/RG2 planning."""
from argparse import Namespace
from dataclasses import dataclass
import json
from types import SimpleNamespace
import time

import cv2
import mujoco
import numpy as np
import open3d as o3d
import open3d.core as o3c
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree
from scipy.optimize import least_squares
from scipy.special import betaln
from scipy.spatial.transform import Rotation

from vision_project.mesh_grasp import FoundationPosePipeline, MeshGraspPlanner, MeshPipeline, mesh_scene
from vision_project.model_loader import load_affordance, load_completion
from vision_project.robot import CameraGeometry, ModelKinematics, GRIPPER_BASE
from vision_project.planning import (GraspPlanner, PlanningScene, scene_clouds, geom_points,
                                     fingers, within, PRE, LIFT, STEPS, COARSE, ARM_GAP, PATH_SAMPLES, JUMP,
                                     grasp_centroids, voxelize, UP, local_normals, spline_samples)

SCENE_DEPTH = 1.5


def frontal_center(points, depth_center, inward):
    """Mid-height and mid-width from the front, retaining the estimated depth."""
    points = np.asarray(points, float)
    inward = np.asarray(inward, float)
    inward = inward/np.linalg.norm(inward)
    across = np.cross(inward, UP)
    center = np.asarray(depth_center, float).copy()
    lateral = points@across
    center += ((lateral.min()+lateral.max())/2-center@across)*across
    center[2] = (points[:, 2].min()+points[:, 2].max())/2
    return center


def main_surface(depth, valid, erode=3, jump=.015):
    """마스크 깊이 중 물체 본체 면만 (정합 없을 때의 상자용): 테두리를 erode px 깎고 (앞 · 뒤 깊이가 섞인 픽셀), 이웃
    깊이가 jump m 넘게 튀는 곳을 끊어 가장 큰 연결 덩어리만 (번진 마스크 · 뒤 매대 · 반사로 튄 깊이 제외). 남는 것이 원래의
    20%보다 적으면 원래 마스크"""
    core = cv2.erode(valid.astype(np.uint8), np.ones((2*erode+1, 2*erode+1), np.uint8)).astype(bool)
    cut = np.zeros(depth.shape, bool)
    step = core[:, 1:] & core[:, :-1] & (abs(depth[:, 1:]-depth[:, :-1]) > jump)
    cut[:, 1:] |= step
    cut[:, :-1] |= step
    step = core[1:] & core[:-1] & (abs(depth[1:]-depth[:-1]) > jump)
    cut[1:] |= step
    cut[:-1] |= step
    keep = core & ~cut
    count, labels = cv2.connectedComponents(keep.astype(np.uint8), connectivity=4)
    if count > 2:
        keep = labels == np.bincount(labels[keep], minlength=count)[1:].argmax()+1
    return keep if keep.sum() >= max(10, .2*valid.sum()) else valid


def axis_box(points, inward, percentiles=(2, 98)):
    """정면 파지 축(가로 · 위 · 안쪽)으로 잰 보이는 점의 상자, 축마다 2 · 98 백분위 (튀는 점 몇 개에 끌리지 않음)
    -> (중심, (높이 아래, 위))"""
    inward = np.asarray(inward, float)
    inward = inward/np.linalg.norm(inward)
    axes = np.stack([np.cross(inward, UP), UP, inward])
    low, high = np.percentile(np.asarray(points, float) @ axes.T, percentiles, axis=0)
    return (low+high)/2 @ axes, (float(low[1]), float(high[1]))


@dataclass
class View:
    rgb: np.ndarray
    depths: list
    mask: np.ndarray
    ownership: np.ndarray
    intrinsics: tuple
    base_camera: np.ndarray
    name: str = 'view'
    stamp_ns: int = 0
    depth_stamp_ns: int = 0
    joints: np.ndarray = None


class GeometricCompletion:
    """Close only measured geometry: supported circular sections, otherwise a measured convex hull.

    No learned completion, product labels, assumed package depth or hidden-back priors.
    Unseen concavities and depth outside the observed support remain unknown.
    """
    def __init__(self):
        self.processor = SimpleNamespace(camera=np.zeros(3))
        self.view = self.depths = self.ownership = None
        self.views, self.complete_primary = (), True

    def __call__(self, points):
        start = time.perf_counter()
        points = voxelize(np.asarray(points, float), .002)
        if len(points) < 30:
            raise ValueError('Too few measured points for geometric reconstruction')
        distances = cKDTree(points).query(points, k=min(12, len(points)))[0][:, 1:].mean(1)
        median = np.median(distances)
        noise = max(float(1.4826*np.median(abs(distances-median))), .001)
        points = points[distances <= median+4.5*noise]
        sections = grasp_centroids(points, self.processor.camera, points, np.ones(len(points)), axis=UP)
        rounds = sorted((s for s in sections if s.shape == 'round'), key=lambda s: s.point[2])
        low, high = np.percentile(points, (1, 99), axis=0)
        method = 'measured_convex_hull'
        if rounds and len(rounds) >= max(1, len(sections)/2):
            z = np.linspace(low[2], high[2], max(2, int(np.ceil((high[2]-low[2])/.003))+1))
            levels = np.array([s.point[2] for s in rounds])
            centers = np.column_stack([np.interp(z, levels, [s.point[i] for s in rounds]) for i in (0, 1)])
            radii = np.interp(z, levels, [s.size/2 for s in rounds])
            angles = np.linspace(0, 2*np.pi, max(24, int(np.ceil(2*np.pi*radii.max()/.003))), endpoint=False)
            xy = centers[:, None]+radii[:, None, None]*np.column_stack([np.cos(angles), np.sin(angles)])[None]
            support = np.column_stack([xy.reshape(-1, 2), np.repeat(z, len(angles))])
            method = 'supported_round_sections'
        else:
            support = points
        centered = support-support.mean(0)
        singular = np.linalg.svd(centered, compute_uv=False)
        if singular[-1]/np.sqrt(len(support)) < .001:
            raise ValueError('No observed target thickness: side views are needed for geometric completion')
        try:
            hull = ConvexHull(support)
            triangles = support[hull.simplices]
            area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), axis=1)/2
            count = np.maximum(1, np.ceil(area/.003**2).astype(int))
            faces = np.repeat(triangles, count, axis=0)
            rng = np.random.default_rng(0)
            uv = rng.random((len(faces), 2))
            uv[uv.sum(1) > 1] = 1-uv[uv.sum(1) > 1]
            surface = voxelize(np.vstack([support, faces[:, 0]+uv[:, :1]*(faces[:, 1]-faces[:, 0])
                                         +uv[:, 1:]*(faces[:, 2]-faces[:, 0])]), .0025)
            axes = [np.arange(a+.002, b, .004) for a, b in zip(support.min(0), support.max(0))]
            grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
            solid = np.vstack([surface, grid[Delaunay(support[hull.vertices]).find_simplex(grid) >= 0]])
        except QhullError as error:
            raise ValueError('Measured geometry does not support a closed volume') from error
        low, high = np.percentile(surface, (1, 99), axis=0)
        center, size = (low+high)/2, high-low
        band = surface[surface[:, 2] >= high[2]-.005, :2]
        top = np.r_[np.percentile(band, (1, 99), axis=0).mean(0), high[2]]
        normals = local_normals(surface, self.processor.camera)
        normals *= np.where(((surface-center)*normals).sum(1) >= 0, 1., -1.)[:, None]
        measured_normals = local_normals(points, self.processor.camera)
        fit = dict(shape='geometric', method=method, selection='nearest', size_m=size.tolist(),
                   center=center.tolist(), top=top.tolist(), measured_points=len(points), completed_points=len(surface),
                   views=1+len(self.views), depth_supported=True,
                   uncertainty='Circle only where measured arcs support it; convex closure cannot recover unseen concavities')
        centroids = [SimpleNamespace(point=p, mode=mode, size=float(min(size[:2])), height=float(size[2]),
                                    shape='geometric', heat=.5, axis=UP.copy()) for p, mode in ((center, 'center'), (top, 'top'))]
        return SimpleNamespace(points=np.vstack([points, center, top]),
            normals=np.vstack([measured_normals, -UP, UP]), affordance=np.zeros(len(points)+2),
            grasps=np.array([len(points), len(points)+1]), centroids=centroids,
            model_points=np.vstack([surface, points]), model_normals=np.vstack([normals, measured_normals]),
            solid_points=solid, completed=surface, fit=fit, regions=0,
            latency=dict(geometry_ms=(time.perf_counter()-start)*1000))


def superquadric_log_radius(points, axes, exponents):
    """Log of the homogeneous superellipsoid radius (surface = 0), stable for box-like exponents."""
    e1, e2 = exponents
    logs = np.log(np.maximum(abs(points), 1e-15))-np.log(axes)
    xy = np.logaddexp(2/e2*logs[:, 0], 2/e2*logs[:, 1])
    return e1/2*np.logaddexp(e2/e1*xy, 2/e1*logs[:, 2])


def superquadric_distance(points, axes, exponents):
    """Signed radial distance to a convex superellipsoid; negative inside, meters if inputs are meters."""
    radius = np.linalg.norm(points, axis=1)
    log_radius = superquadric_log_radius(points, axes, exponents)
    return np.maximum(radius, 1e-12)*(-np.expm1(np.clip(-log_radius, -50, 50)))


def superquadric_normals(points, axes, exponents):
    e1, e2 = exponents
    absolute = np.maximum(abs(points), 1e-12)
    logs = np.log(absolute)-np.log(axes)
    xy = np.logaddexp(2/e2*logs[:, 0], 2/e2*logs[:, 1])
    total = np.logaddexp(e2/e1*xy, 2/e1*logs[:, 2])
    weights = np.column_stack([np.exp(e2/e1*xy-total+2/e2*logs[:, i]-xy) for i in (0, 1)]
                              +[np.exp(2/e1*logs[:, 2]-total)])
    normals = weights*np.sign(points)/absolute
    return normals/np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


class SuperquadricCompletion:
    """Independent, nonlearned superellipsoid fit: robust radial + normal + observed-free-space residuals.

    Convex superquadrics follow Liu et al., CVPR 2022 (doi:10.1109/CVPR52688.2022.00270).
    This is multi-start SciPy least squares, not a port of the authors' EMS implementation.
    No product labels, GT dimensions, or fixed hidden-depth prior enter the fit.
    """
    def __init__(self):
        self.processor = SimpleNamespace(camera=np.zeros(3))
        self.view = self.depths = self.ownership = None
        self.views, self.complete_primary = (), True

    def free_points(self):
        views = list(self.views)
        if self.view is not None and self.depths is not None:
            rgb, mask, K, camera = self.view
            views.insert(0, View(rgb, self.depths, mask if self.ownership is None else self.ownership,
                                 self.ownership, K, camera))
        free = []
        for view in views:
            mask = view.mask if view.ownership is None else view.ownership
            stack = np.asarray(view.depths)
            depth = np.ma.median(np.ma.masked_where(~np.isfinite(stack) | (stack <= 0), stack), axis=0).filled(0)
            valid = mask & (depth > 0)
            if not valid.any():
                continue
            region = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
            sample = np.zeros(mask.shape, bool)
            sample[::10, ::10] = True
            v, u = np.nonzero(sample & region & (depth > .02))
            # Full-depth rays, including just outside the silhouette, constrain actual empty space.
            y, x = np.nonzero(valid)
            middle = float(np.median(depth[valid]))
            span = middle*max(np.ptp(x)/view.intrinsics[0], np.ptp(y)/view.intrinsics[1])
            for offset in (-.5, 0., .25, .5, 1.):
                z = np.minimum(depth[v, u]-.01, max(.01, middle+offset*span))
                p = CameraGeometry.pixel_to_camera(u, v, z, view.intrinsics)
                free.append(p @ view.base_camera[:3, :3].T+view.base_camera[:3, 3])
        return voxelize(np.concatenate(free), .008) if free else np.empty((0, 3))

    def __call__(self, points):
        start = time.perf_counter()
        points = voxelize(np.asarray(points, float)[np.isfinite(points).all(1)], .002)
        if len(points) < 30:
            raise ValueError('Too few measured points for superquadric fitting')
        density = cKDTree(points).query(points, k=min(12, len(points)))[0][:, 1:].mean(1)
        median = np.median(density)
        points = points[density <= median+4.5*max(float(1.4826*np.median(abs(density-median))), .001)]
        fit_points = voxelize(points, .004)
        fit_points = fit_points[np.linspace(0, len(fit_points)-1, min(len(fit_points), 1000)).astype(int)]
        normals = local_normals(fit_points, self.processor.camera)
        reference = np.percentile(points, (2, 98), axis=0).mean(0)
        scale = max(float(np.ptp(points, axis=0).max()), .01)
        data = (fit_points-reference)/scale
        free = (self.free_points()-reference)/scale
        if len(free) > 1200:
            free = free[np.linspace(0, len(free)-1, 1200).astype(int)]
        pca = np.linalg.svd(data-data.mean(0), full_matrices=False)[2].T
        if np.linalg.det(pca) < 0:
            pca[:, -1] *= -1
        horizontal = pca[:, np.argmin(abs(pca[2]))].copy()
        horizontal[2] = 0
        horizontal /= np.linalg.norm(horizontal)
        upright = np.column_stack([horizontal, np.cross(UP, horizontal), UP])
        bases = [np.roll(basis, i, axis=1) for basis in (pca, upright) for i in range(3)]
        lower = np.r_[np.log(np.full(3, .001/scale)), [.06, .06], [-2*np.pi]*3, [-2.]*3]
        upper = np.r_[np.log(np.full(3, 2.5)), [2., 2.], [2*np.pi]*3, [2.]*3]
        noise = .002/scale
        observed_volume = float(np.prod(np.maximum(np.ptp(data, axis=0), .002/scale)))

        def residual(parameters, sample=data, observed_normals=normals):
            axes, exponents = np.exp(parameters[:3]), parameters[3:5]
            rotation = Rotation.from_rotvec(parameters[5:8]).as_matrix()
            local = (sample-parameters[8:]) @ rotation
            distance = superquadric_distance(local, axes, exponents)
            predicted = superquadric_normals(local, axes, exponents) @ rotation.T
            normal = .004/scale*(1-(predicted*observed_normals).sum(1))
            empty = superquadric_distance((free-parameters[8:]) @ rotation, axes, exponents)
            e1, e2 = exponents
            log_volume = (np.log(2)+np.log(axes).sum()+np.log(e1*e2)
                          +betaln(e1/2+1, e1)+betaln(e2/2, e2/2))
            # A partial flat face cannot identify rear depth. Prefer the smallest
            # supported volume instead of allowing an arbitrarily deep extrusion.
            volume_prior = np.sqrt(.1)*noise*np.sqrt(len(sample))*np.sqrt(np.exp(log_volume)/observed_volume)
            return np.r_[distance, normal, 2*np.minimum(empty, 0), volume_prior]

        def robust_loss(squared):
            root = np.sqrt(1+squared)
            loss = np.vstack([2*(root-1), 1/root, -.5/root**3])
            # Robustify measurement errors, not the volume regularizer itself.
            loss[:, -1] = squared[-1], 1., 0.
            return loss

        candidates = []
        for basis in bases:
            local = data @ basis
            low, high = np.percentile(local, (1, 99), axis=0)
            axes = np.maximum((high-low)/2, .002/scale)
            center = basis @ ((low+high)/2)
            for exponent in ((1., 1.), (.25, 1.), (.25, .25)):
                seed = np.r_[np.log(axes), exponent, Rotation.from_matrix(basis).as_rotvec(), center]
                solution = least_squares(residual, np.clip(seed, lower+1e-8, upper-1e-8), bounds=(lower, upper),
                                         loss=robust_loss, f_scale=noise, x_scale='jac', max_nfev=65)
                candidates.append(solution)
        candidates.sort(key=lambda result: result.cost)
        solution = least_squares(residual, candidates[0].x, bounds=(lower, upper), loss=robust_loss,
                                 f_scale=noise, x_scale='jac', max_nfev=200)
        parameters = solution.x
        axes, exponents = np.exp(parameters[:3])*scale, parameters[3:5]
        rotation = Rotation.from_rotvec(parameters[5:8]).as_matrix()
        center = reference+parameters[8:]*scale
        count = max(3000, int(np.ceil(8*(axes[0]*axes[1]+axes[1]*axes[2]+axes[2]*axes[0])/.0025**2)))
        index = np.arange(count)
        z = 1-2*(index+.5)/count
        angle = index*np.pi*(3-np.sqrt(5))
        directions = np.column_stack([np.sqrt(1-z*z)*np.cos(angle), np.sqrt(1-z*z)*np.sin(angle), z])
        local = directions*np.exp(-superquadric_log_radius(directions, axes, exponents))[:, None]
        surface = local @ rotation.T+center
        surface_normals = superquadric_normals(local, axes, exponents) @ rotation.T
        low, high = np.percentile(surface, (1, 99), axis=0)
        band = surface[surface[:, 2] >= high[2]-.005, :2]
        top = np.r_[np.percentile(band, (1, 99), axis=0).mean(0), high[2]]
        size = high-low
        grid_axes = [np.arange(-a+.002, a, .004) for a in axes]
        grid = np.stack(np.meshgrid(*grid_axes, indexing='ij'), -1).reshape(-1, 3)
        inside = grid[superquadric_log_radius(grid, axes, exponents) <= 0]
        measured_normals = local_normals(points, self.processor.camera)
        error = abs(superquadric_distance((points-center) @ rotation, axes, exponents))
        free_error = np.minimum(superquadric_distance((free*scale+reference-center) @ rotation, axes, exponents), 0)
        fit = dict(shape='superquadric', method='superquadric_robust_fit', selection='nearest', center=center.tolist(),
            top=top.tolist(), size_m=size.tolist(), axes_m=axes.tolist(), exponents=exponents.tolist(),
            rotation=rotation.tolist(), measured_points=len(points), completed_points=len(surface), views=1+len(self.views),
            median_error_m=float(np.median(error)), p90_error_m=float(np.percentile(error, 90)),
            free_space_violation_m=float(np.sqrt(np.mean(free_error**2))) if len(free_error) else 0.,
            converged=bool(solution.success), starts=len(candidates),
            regularization='minimum_supported_volume',
            volume_regularization_weight=.1,
            uncertainty='Unobserved dimensions depend on the fitted superquadric family; no true hidden thickness is guaranteed')
        centroids = [SimpleNamespace(point=p, mode=mode, size=float(min(size[:2])), height=float(size[2]),
            shape='superquadric', heat=.5, axis=UP.copy()) for p, mode in ((center, 'center'), (top, 'top'))]
        return SimpleNamespace(points=np.vstack([points, center, top]), normals=np.vstack([measured_normals, -UP, UP]),
            affordance=np.zeros(len(points)+2), grasps=np.array([len(points), len(points)+1]), centroids=centroids,
            model_points=np.vstack([surface, points]), model_normals=np.vstack([surface_normals, measured_normals]),
            solid_points=np.vstack([surface, inside @ rotation.T+center]), completed=surface, fit=fit, regions=0,
            latency=dict(geometry_ms=(time.perf_counter()-start)*1000))


class ObbQueries:
    """Measured 3D OBB queries, without shape completion or inferred contact normals."""
    def __init__(self):
        self.processor = SimpleNamespace(camera=np.zeros(3))
        self.view = self.depths = self.ownership = None
        self.views, self.complete_primary = (), True

    def __call__(self, points):
        start = time.perf_counter()
        points = np.asarray(points, float)
        points = points[np.isfinite(points).all(1)]
        if len(points) < 12:
            raise ValueError('Too few measured target points for a 3D OBB')
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        try:
            box = cloud.get_oriented_bounding_box()
            center, rotation, extent = np.asarray(box.center), np.asarray(box.R), np.asarray(box.extent)
        except RuntimeError:
            # An exactly planar cloud still has a well-defined, zero-thickness PCA box.
            rotation = np.linalg.svd(points-points.mean(0), full_matrices=False)[2].T
            if np.linalg.det(rotation) < 0:
                rotation[:, -1] *= -1
            local = points @ rotation
            low, high = local.min(0), local.max(0)
            center, extent = rotation @ ((low+high)/2), high-low
        top = np.r_[center[:2], points[:, 2].max()]
        axes = [np.linspace(-a/2, a/2, max(2, int(np.ceil(a/.004))+1)) for a in extent]
        local = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        solid = local @ rotation.T+center
        boundary = (np.isclose(abs(local), extent/2, atol=1e-10)).any(1)
        surface = solid[boundary]
        measured_normals = local_normals(points, self.processor.camera)
        size = np.ptp(surface, axis=0)
        fit = dict(shape='obb', method='measured_3d_obb', selection='nearest', center=center.tolist(),
            top=top.tolist(), size_m=size.tolist(), obb_extent_m=extent.tolist(), obb_rotation=rotation.tolist(),
            obb_corners=(np.array(np.meshgrid(*[[-a/2, a/2] for a in extent])).reshape(3, -1).T
                         @ rotation.T+center).tolist(), measured_points=len(points), completed_points=0,
            views=1+len(self.views), top_source='maximum_measured_z', contact_geometry='measured_only',
            uncertainty='OBB bounds the observed cloud; it does not estimate an unseen back surface')
        centroids = [SimpleNamespace(point=p, mode=mode, size=float(min(size[:2])), height=float(size[2]),
            shape='obb', heat=.5, axis=UP.copy()) for p, mode in ((center, 'center'), (top, 'top'))]
        return SimpleNamespace(points=np.vstack([points, center, top]), normals=np.vstack([measured_normals, -UP, UP]),
            affordance=np.zeros(len(points)+2), grasps=np.array([len(points), len(points)+1]), centroids=centroids,
            model_points=points, model_normals=measured_normals, solid_points=solid, completed=surface,
            fit=fit, regions=0, latency=dict(geometry_ms=(time.perf_counter()-start)*1000))


@dataclass
class AffordanceResult:
    points: np.ndarray
    normals: np.ndarray
    affordance: np.ndarray
    grasps: np.ndarray
    regions: int
    latency: dict


class PointCloudProcessor:
    """공식 test_grasp_single.py 전처리: outlier 제거 → normal 추정·카메라 방향 정렬 → voxel 다운샘플(normal 평균 후 재정규화).
    공식 voxel_down_sample의 테이블 높이(z 0.051~0.065) normal 보정은 pybullet 장면 전용이라 뺐습니다."""

    def __init__(self, voxel, camera):
        self.voxel, self.camera = voxel, np.asarray(camera, dtype=np.float64)

    def __call__(self, points):
        """(N, 3) m → 다운샘플 점 (M, 3), 단위 normal (M, 3) float32."""
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=4.0)
        pcd, _ = pcd.remove_radius_outlier(nb_points=30, radius=0.03)
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.04, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(30)
        pcd.orient_normals_towards_camera_location(self.camera)
        pcd = pcd.voxel_down_sample(self.voxel)
        normals = np.asarray(pcd.normals)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        return np.asarray(pcd.points, dtype=np.float32), normals.astype(np.float32)


class Fusion:
    """Incremental measured TSDF; every moving frame has its own optical transform."""
    def __init__(self, voxel=.002, views=1):
        self.grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=('tsdf', 'weight', 'color'), attr_dtypes=(o3c.float32,)*3,
            attr_channels=(1, 1, 3), voxel_size=voxel, block_resolution=8, block_count=4000*min(views, 2))
        self.counts = []

    def add(self, view, gripper):
        fx, fy, cx, cy = view.intrinsics
        K = o3c.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], o3c.float64)
        E = o3c.Tensor(np.linalg.inv(view.base_camera), o3c.float64)
        color = o3d.t.geometry.Image(o3c.Tensor(view.rgb.astype(np.float32)/255))
        count = 0
        for depth in view.depths:
            valid = view.mask & np.isfinite(depth) & (depth > 0) & ~gripper(depth)
            if not valid.any():
                continue
            image = o3d.t.geometry.Image(o3c.Tensor(np.where(valid, depth, 0).astype(np.float32)))
            blocks = self.grid.compute_unique_block_coordinates(image, K, E, depth_scale=1., depth_max=3.,
                                                                trunc_voxel_multiplier=5.)
            self.grid.integrate(blocks, image, color, K, E, depth_scale=1., depth_max=3., trunc_voxel_multiplier=5.)
            count += 1
        if count:
            self.counts.append(count)

    def cloud(self):
        if not self.counts:
            return o3d.geometry.PointCloud()
        result = self.grid.extract_point_cloud(weight_threshold=.5*min(self.counts)).to_legacy()
        points, colors = np.asarray(result.points), np.asarray(result.colors)
        order = np.lexsort(points.round(6).T)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[order]))
        cloud.colors = o3d.utility.Vector3dVector(colors[order])
        return cloud


def fuse(rgb, depths, mask, gripper, intrinsics, base_camera, voxel, views=()):
    fusion = Fusion(voxel, 1+len(views))
    for view in (View(rgb, depths, mask, mask, intrinsics, base_camera), *views):
        fusion.add(view, gripper)
    return fusion.cloud()


def measured(depths, gripper, intrinsics, base_camera, stride=2, region=None):
    """Base-frame points of every stride-th pixel (in region (H, W) when given) with a median depth over the frames
    under SCENE_DEPTH, minus the gripper: the surfaces the planning scene is built from (the stand, the wall and every
    object alike)."""
    depth = np.ma.median(np.ma.masked_equal(np.stack(depths), 0), axis=0).filled(0).astype(np.float32)
    keep = np.zeros(depth.shape, bool)
    keep[::stride, ::stride] = True
    if region is not None:
        keep &= region
    v, u = np.nonzero(keep & (depth > 0) & (depth < SCENE_DEPTH) & ~gripper(depth))
    return CameraGeometry.pixel_to_camera(u, v, depth[v, u], intrinsics) @ base_camera[:3, :3].T + base_camera[:3, 3]



def observation_quality(depths, mask, gripper, intrinsics):
    """Diagnostics only: distinguish missing depth, filtering, framing and subsequent fusion loss."""
    mask = np.asarray(mask, dtype=bool)
    stack = np.asarray(depths)
    depth = np.ma.median(np.ma.masked_where(~np.isfinite(stack) | (stack <= 0), stack), axis=0).filled(0)
    valid = mask & np.isfinite(depth) & (depth > 0)
    usable = valid & ~gripper(depth)
    v, u = np.nonzero(mask)
    count = int(mask.sum())
    center = None if not count else [(float(u.min())+float(u.max()))/2, (float(v.min())+float(v.max()))/2]
    percentiles = np.percentile(depth[valid]*1000, [10, 50, 90]).tolist() if valid.any() else None
    return dict(mask_pixels=count, valid_depth_pixels=int(valid.sum()), usable_depth_pixels=int(usable.sum()),
                valid_depth_ratio=float(valid.sum()/max(count, 1)), usable_depth_ratio=float(usable.sum()/max(count, 1)),
                depth_p10_p50_p90_mm=percentiles, mask_center_px=center,
                center_error_px=None if center is None else [center[0]-intrinsics[2], center[1]-intrinsics[3]],
                touches_image_edge=bool(count and (u.min() == 0 or v.min() == 0
                    or u.max() == mask.shape[1]-1 or v.max() == mask.shape[0]-1)))


class GripperMask:
    """Project the calibrated RG2 collision geometry over its full finger stroke."""
    def __init__(self, kinematics, intrinsics, shape, measured=None, minimum_depth=.2):
        model, data = kinematics.model, mujoco.MjData(kinematics.model)
        _, names, states, _, _ = fingers()
        addresses = [model.joint(name).qposadr[0] for name in names]
        root = model.body(GRIPPER_BASE).id
        geoms = [g for g in range(model.ngeom) if model.geom_group[g] == 3 and within(model, model.geom_bodyid[g], root)]
        camera = kinematics.base_camera(np.zeros(6))
        inverse = np.linalg.inv(camera)
        fx, fy, cx, cy = intrinsics
        region, far = np.zeros(shape, np.uint8), .2
        for q in states:
            data.qpos[addresses] = q
            mujoco.mj_kinematics(model, data)
            for geom in geoms:
                local = geom_points(model, data, geom) @ inverse[:3, :3].T + inverse[:3, 3]
                local = local[local[:, 2] > .01]
                if len(local) < 3:
                    continue
                far = max(far, float(local[:, 2].max()))
                uv = local[:, :2]/local[:, 2:]*[fx, fy]+[cx, cy]
                hull = cv2.convexHull(np.clip(uv, -1e6, 1e6).astype(np.int32))
                cv2.fillConvexPoly(region, hull, 1)
        self.region = cv2.dilate(region, np.ones((17, 17), np.uint8)) > 0
        if measured is not None:
            if measured.shape != shape:
                raise ValueError('Gripper mask resolution does not match the RGB-D stream')
            self.region = measured
        self.near = far+.03
        self.minimum_depth = minimum_depth

    def __call__(self, depth):
        return ((depth > 0) & (depth < self.minimum_depth)) | (self.region & (depth > 0) & (depth < self.near))


class GraspEngine:
    """Keep perception in calibrated base meters and expose controller poses only at the boundary."""
    def __init__(self, args, geometry):
        self.args, self.geometry = args, geometry
        self.tf = ModelKinematics(geometry)
        self.planner = GraspPlanner(self.tf, args.top_k, 'shelf', args.shelf_normal)
        self.pipeline, self.gripper, self.scene = None, None, None
        if getattr(args, 'grasp_backend', None) == 'foundationpose':
            self.pipeline = FoundationPosePipeline(getattr(args, 'mesh_grasp_config', None),
                                                   getattr(args, 'device', 'auto'))
        if getattr(args, 'grasp_backend', None) == 'mesh':  # vision_with_ur5e mesh library registration and scoring
            self.pipeline = MeshPipeline(getattr(args, 'mesh_grasp_config', None))
            self.planner = MeshGraspPlanner(self.tf, args.top_k, self.pipeline.config, args.shelf_normal)
        self.stats = {}
        self.diagnostics = {}
        self.proposals = {}
        self.predictions = {}
        self.orbit_diagnostics = []

    def orbit(self, center, depths, intrinsics, pose, joints):
        """Checked local-IK excursions, each with a checked reverse path to the anchor.

        No random IK restart can switch branches for these small view changes.
        A blocked or singular excursion is skipped rather than replaced by a long turn.
        """
        from vision_project.robot import orbit_views, eased
        camera = self.geometry.base_camera(pose)
        surfaces = self.surfaces(depths, intrinsics, pose)
        scene = PlanningScene([(surfaces, camera[:3, 3], COARSE, -1)], self.tf.tcp_camera)
        touching = scene.arm(joints, ARM_GAP)[1]
        self.orbit_diagnostics = []
        for name, cameras in orbit_views(center, camera):
            path, current = [np.asarray(joints).copy()], np.asarray(joints)
            diagnostic = dict(view=name, status='planned')
            for desired in cameras:
                solutions = self.tf.solve(desired, current, starts=1)
                if not solutions or abs(solutions[0]-current).max() > JUMP:
                    diagnostic.update(status='skipped', reason='local_ik_or_joint_jump')
                    break
                q = solutions[0]
                if not all(GraspPlanner.clear(scene, eased(current, q, s), ARM_GAP, touching)
                           for s in np.linspace(0, 1, PATH_SAMPLES)):
                    diagnostic.update(status='skipped', reason='arm_or_environment_collision')
                    break
                path.append(q)
                current = q
            if diagnostic['status'] == 'planned':
                samples = spline_samples(np.asarray(path))[0]
                if ((samples < self.tf.lo) | (samples > self.tf.hi)).any() or not all(
                        GraspPlanner.clear(scene, q, ARM_GAP, touching) for q in samples):
                    diagnostic.update(status='skipped', reason='spline_clearance_or_joint_limit')
            diagnostic['max_joint_change_deg'] = float(np.degrees(abs(current-joints).max()))
            self.orbit_diagnostics.append(diagnostic)
            if diagnostic['status'] == 'planned':
                yield name, np.asarray(path), diagnostic

    def configure(self, intrinsics, shape, perception):
        if self.gripper is None or self.gripper.region.shape != shape:
            self.gripper = GripperMask(self.tf, intrinsics, shape, perception.gripper_region, self.args.minimum_depth)
            perception.gripper_region = self.gripper.region
        perception.gripper_filter = self.gripper
        near = max(self.args.observation_min_distance, self.args.minimum_depth+.05, self.gripper.near+.05)
        self.planner.observation = intrinsics, shape, near, self.args.observation_fill

    def continuous_orbit(self, center, depths, intrinsics, pose, joints):
        """Plan one closed, locally connected path; try partial loops if the full orbit is unreachable."""
        from scipy.interpolate import CubicSpline
        from vision_project.robot import continuous_orbit_views
        camera = self.geometry.base_camera(pose)
        scene = PlanningScene([(self.surfaces(depths, intrinsics, pose), camera[:3, 3], COARSE, -1)],
                              self.tf.tcp_camera)
        touching = scene.arm(joints, ARM_GAP)[1]
        attempts = []
        routes = ('full', 'right_up', 'left_up', 'right_down', 'left_down')
        for scale, route in ((scale, route) for scale in (1., .75, .5) for route in routes):
            path, current = [np.asarray(joints).copy()], np.asarray(joints)
            reason = None
            for desired in list(continuous_orbit_views(center, camera, route, scale=scale))[1:-1]:
                solutions = self.tf.solve(desired, current, starts=1)
                if not solutions or abs(solutions[0]-current).max() > JUMP:
                    reason = 'local_ik_or_joint_jump'
                    break
                path.append(solutions[0])
                current = solutions[0]
            if reason is None and abs(current-joints).max() > JUMP:
                reason = 'loop_does_not_close_locally'
            if reason is None:
                path = np.asarray([*path, joints])
                knots = np.linspace(0, 1, len(path))
                times = np.linspace(0, 1, 4*(len(path)-1)+1)
                # Inspect both the waypoint chords and a smooth joint interpolant.
                # The controller owns its spline interpolation; measured motion is monitored too.
                curve = CubicSpline(knots, path, bc_type='clamped')
                samples = np.vstack([curve(times), np.column_stack([np.interp(times, knots, path[:, j])
                                                                   for j in range(6)])])
                if ((samples < self.tf.lo) | (samples > self.tf.hi)).any() or not all(
                        GraspPlanner.clear(scene, q, ARM_GAP, touching) for q in samples):
                    reason = 'interpolated_path_collision_or_joint_limit'
            attempts.append(dict(route=route, status='skipped' if reason else 'planned', reason=reason,
                                 reached_waypoints=len(path), angle_scale=scale))
            if reason is None:
                self.orbit_diagnostics = [dict(mode='continuous', route=route, attempts=attempts,
                    angle_scale=scale, waypoint_count=len(path), accepted_frames=0, rejected_frames=0)]
                return path, scene, touching
        self.orbit_diagnostics = [dict(mode='continuous', attempts=attempts)]
        raise ValueError('No collision-free locally connected continuous observation loop: '+json.dumps(attempts))

    def surfaces(self, depths, intrinsics, pose, stride=2):
        return measured(depths, self.gripper, intrinsics, self.geometry.base_camera(pose), stride=stride)

    def observation_validator(self, depths, intrinsics, pose, joints):
        margin = float(getattr(self.args, 'observation_arm_clearance', .003))
        if not np.isfinite(margin) or margin < 0:
            raise ValueError('Observation arm clearance must be finite and non-negative')
        surfaces = self.surfaces(depths, intrinsics, pose, stride=8)
        scene = PlanningScene([(surfaces, self.geometry.base_camera(pose)[:3, 3], COARSE, -1)], self.tf.tcp_camera)
        start = scene.arm(joints, margin)[1]
        from vision_project.robot import eased
        return lambda q: all(GraspPlanner.clear(scene, eased(joints, q, s), margin, start)
                             for s in np.linspace(1, 0, PATH_SAMPLES))

    def normal_plan(self, depth, result, intrinsics, pose, joints, observe_only=False, registration=None):
        """Frontal entry with pads 20 mm beyond the estimated object center.

        Use accepted registration, otherwise the visible masked 3D box center.
        Convert the requested pad center to TCP at the estimated contact width.

        Explicit --normal comparison mode: no completion, orbit scan, contact-fit
        scoring or scene collision rejection. IK and joint bounds remain enforced.
        Observation-only plans contain no executable grasp entry/extraction.
        """
        from vision_project.planning import GraspPose, UP, PRE, LIFT, STEPS, straight, pick_paths, fingers
        self.stats, self.diagnostics, self.proposals, self.predictions = {}, {}, {}, {}
        self.registrations = {}
        self.orbit_diagnostics = []
        index = max(range(len(result.masks)), key=lambda i: (result.scores[i], result.masks[i].sum()))
        mask, label = result.masks[index], result.labels[index]
        camera = self.geometry.base_camera(pose)
        valid = mask & np.isfinite(depth) & (depth > 0) & ~self.gripper(depth)
        v, u = np.nonzero(valid)
        if len(v) < 10:
            raise ValueError('Normal grasp needs at least 10 valid masked depth pixels')
        mv, mu = np.nonzero(mask)
        pixel = np.array([(mu.min()+mu.max())/2, (mv.min()+mv.max())/2])
        surface = main_surface(depth, valid)
        points = self.geometry.mask_to_base(depth, surface, intrinsics, pose)
        print(f'Grasp points: {int(surface.sum())} of {int(valid.sum())} masked depth pixels kept '
              '(edge 3 px, depth jumps > 15 mm, largest connected surface)', flush=True)
        registered = registration is not None and registration.fit.get('registration_accepted', False)
        # Axis-aligned frontal grasp: approach along the inward shelf normal (base -y by default), not the camera ray,
        # so the observation view and the pre-grasp sit straight in front of the item on that axis and the entry is
        # a straight move along it.
        direction = -np.array(self.planner.shelf_normal, float)
        direction[2] = 0.
        if np.linalg.norm(direction) < 1e-6:
            raise ValueError('Normal grasp needs a horizontal shelf normal')
        direction /= np.linalg.norm(direction)
        # Frontal grasp means the midpoint of the silhouette's width/height,
        # never a mass center or point-density average. Registered: the full mesh center depth and its complete
        # bounds. Otherwise: the cleaned visible points' box on the grasp axes (2-98 percentiles).
        if registered:
            bounds_points = np.concatenate([v for v, _ in registration.mesh_parts])
            depth_source = 'registered_full_mesh_center'
            center = frontal_center(bounds_points, registration.object_pose[:3, 3].copy(), direction)
            center_source = 'registered_frontal_bounds_midpoint'
            height_bounds = [float(bounds_points[:, 2].min()), float(bounds_points[:, 2].max())]
        else:
            center, height_bounds = axis_box(points, direction)
            center_source = depth_source = 'cleaned_mask_points_frontal_axis_box'
        face = float(np.percentile(points @ direction, 5))
        tcp = np.eye(4)
        tcp[:3, :3] = np.column_stack([UP, np.cross(direction, UP), direction])
        pad_center = center+.02*direction
        modeled = registration.model_points if registered else points
        width = float(np.ptp(np.percentile(modeled@tcp[:3, 1], (2, 98))))
        _, _, _, gaps, (_, low, high) = fingers()
        order = np.argsort(gaps)
        contact_width = float(np.clip(width, gaps.min(), gaps.max()))
        pad_offset = float((np.interp(contact_width, gaps[order], low[order])+
                            np.interp(contact_width, gaps[order], high[order]))/2)
        tcp[:3, 3] = pad_center-pad_offset*direction
        self.predictions[label] = registration if registered else SimpleNamespace(points=points, completed=None)
        self.proposals[label] = pad_center[None]
        self.scene = None
        gap = float(fingers()[3].max())
        if observe_only:
            from vision_project.robot import observation_view
            _, _, near, fill = self.planner.observation
            plans, attempts = [], []
            # 수평 시점을 먼저 유지하고, 불가능하면 관측만 내려다봅니다. 최종 정면 집기 방향은 그대로입니다.
            for tilt in np.radians((0., 15., 30., 45.)):
                view_direction = np.cos(tilt)*direction-np.sin(tilt)*UP
                for back in (0., .05, .10, .15, .20):
                    desired = observation_view(points, intrinsics, depth.shape, view_direction, near+back, fill)
                    solutions = self.tf.solve(desired, joints, starts=16)
                    attempts.append(dict(tilt_deg=float(np.degrees(tilt)), back_m=back, ik_solutions=len(solutions)))
                    if not solutions:
                        continue
                    q = solutions[0]
                    observation_tcp = desired @ np.linalg.inv(self.tf.tcp_camera)
                    terms = dict(backend='normal', mode='individual_frontal_observation', rank=1, label=label,
                                 owner=0, mask_index=index, pick_allowed=False, observation_only=True, heat=1., width_m=0.,
                                 joint=float(abs(q-joints).max()), collision_checks=False,
                                 observation_camera=desired.tolist(), observation_tilt_deg=float(np.degrees(tilt)),
                                 mask_center_pixel=pixel.tolist(), observed_center_base_m=center.tolist(),
                                 shape_source='single_mask_depth', requires_fresh_frontal_depth=True)
                    plans = [GraspPose(center, center, observation_tcp, gap, 0., q,
                                       np.empty((0, 6)), np.empty((0, 6)), 1., terms)]
                    print(f'Individual observation: tilt {np.degrees(tilt):g} deg, back {back*1000:g} mm; '
                          f'{len(attempts)} view candidates tested', flush=True)
                    break
                if plans:
                    break
            self.diagnostics[label] = dict(mode='normal_frontal_observation', measured_points=len(points),
                                          observation_attempts=attempts,
                                          failure=None if plans else 'normal_observation_ik')
            self.stats[label] = self.diagnostics[label]
            return plans
        pre = tcp.copy()
        pre[:3, 3] -= PRE*direction
        reach_offsets = np.linspace(-PRE, 0, STEPS+1)[1:, None]*direction
        leave_offsets = np.vstack([np.linspace(0, LIFT, STEPS+1)[1:, None]*UP,
                                   LIFT*UP-np.linspace(0, PRE, STEPS+1)[1:, None]*direction])
        solutions = self.tf.solve(pre @ self.tf.tcp_camera, joints)
        plans = []
        for q in solutions:
            reach = self.planner.chain(q, straight(tcp, reach_offsets))
            if reach is None:
                continue
            leave = self.planner.chain(reach[-1], straight(tcp, leave_offsets))
            if leave is None:
                continue
            paths = pick_paths(joints, q, reach, leave)
            samples = np.concatenate([spline_samples(path)[0] for path in paths.values()])
            if ((samples < self.tf.lo) | (samples > self.tf.hi)).any():
                continue
            terms = dict(backend='normal', mode='object_center_plus_20mm', rank=1, label=label, owner=0,
                         mask_index=index, pick_allowed=True, heat=1., width_m=gap, joint=float(abs(q-joints).max()),
                         collision_checks=False, insertion_mm=20., insertion_reference='object_center',
                         face_projection_m=face, mask_center_pixel=pixel.tolist(),
                         observed_center_base_m=center.tolist(),
                         center_source=center_source, pad_center_base_m=pad_center.tolist(),
                         depth_center_source=depth_source, grasp_frontal_center_base_m=center.tolist(),
                         height_bounds_base_m=list(height_bounds),
                         tcp_pad_offset_m=pad_offset, contact_width_m=contact_width,
                         # place 노드용: 손가락이 닫히는 방향(TCP +y)의 마스크 폭, 상품 바닥 높이
                         face_width_m=float(np.ptp(np.percentile(points @ tcp[:3, 1], (2, 98)))),
                         bottom_base_m=float(np.percentile(points[:, 2], 2)),
                         execution_motion='continuous_joint_splines',
                         execution_phases=['entry_through_pre_grasp', 'close', 'lift', 'retreat'])
            plans.append(GraspPose(center, pad_center, tcp, gap, 0., q, reach, leave, 1., terms))
            break
        self.diagnostics[label] = dict(mode='normal', measured_points=len(points),
                                      failure=None if plans else 'normal_ik_or_joint_limit')
        self.stats[label] = self.diagnostics[label]
        return plans

    def registered_plan(self, rgb, depths, result, intrinsics, pose, joints, observe_only=False):
        """Register once at the reached frontal view; fallback only for no geometric match."""
        if observe_only:
            plans = self.normal_plan(depths[0], result, intrinsics, pose, joints, observe_only=True)
            for plan in plans:
                plan.terms['backend'] = 'foundationpose'
            return plans
        index = max(range(len(result.masks)), key=lambda i:(result.scores[i], result.masks[i].sum()))
        depth = np.ma.median(np.ma.masked_equal(np.asarray(depths), 0), axis=0).filled(0).astype(np.float32)
        mask = result.masks[index] & np.isfinite(depth) & (depth > 0) & ~self.gripper(depth)
        camera = self.geometry.base_camera(pose)
        self.pipeline.view, self.pipeline.depths = (rgb, mask, intrinsics, camera), depths
        self.pipeline.processor.camera = camera[:3, 3]
        points = self.geometry.mask_to_base(depth, mask, intrinsics, pose)
        registration, error = None, None
        try:
            registration = self.pipeline(points)
        except ValueError as failure:
            error = str(failure)
        # File/dependency/checkpoint/device failures must propagate. A deployment
        # failure must not masquerade as a low-similarity fallback.
        plans = self.normal_plan(depth, result, intrinsics, pose, joints, registration=registration)
        # 거절된 정합도 진단에는 남기되 실제 집기·배치에 쓰는 predictions와 분리합니다.
        self.registrations = {result.labels[index]: registration} if registration is not None else {}
        diagnostic = dict(error=error, registration=registration.fit if registration is not None else None,
                          accepted=registration is not None and registration.fit['registration_accepted'])
        for plan in plans:
            plan.terms.update(backend='foundationpose', registration=diagnostic,
                              fallback=not diagnostic['accepted'])
        self.diagnostics[result.labels[index]]['registration'] = diagnostic
        return plans

    def plan(self, rgb, depths, result, intrinsics, pose, joints, region=None, far=None, observe_only=False,
             views=(), complete_primary=True):
        self.stats, self.diagnostics = {}, {}
        self.proposals = {}
        self.predictions = {}
        self.registrations = {}
        backend = self.args.grasp_backend
        if backend == 'foundationpose':
            return self.registered_plan(rgb, depths, result, intrinsics, pose, joints, observe_only)
        if not observe_only and self.pipeline is None and backend == 'obb':
            self.pipeline = ObbQueries()
        elif not observe_only and self.pipeline is None and backend == 'superquadric':
            self.pipeline = SuperquadricCompletion()
        elif not observe_only and self.pipeline is None and backend == 'geometric':
            self.pipeline = GeometricCompletion()
        elif not observe_only and self.pipeline is None and backend == 'octmae':
            self.pipeline = load_completion().CompletionPipeline(Namespace(device=self.args.device, camera=np.zeros(3)))
        elif not observe_only and self.pipeline is None:
            self.pipeline = load_affordance().AffordancePipeline(Namespace(
                device=self.args.device, voxel=.0055, camera=np.zeros(3), top_k=self.args.positions, spacing=.02))
        base_camera = self.geometry.base_camera(pose)
        camera = base_camera[:3, 3]
        if not observe_only:
            self.pipeline.processor.camera = camera
        objects = []
        for label, ownership in zip(result.labels, result.masks):
            diagnostic = self.diagnostics[label] = observation_quality(depths, ownership, self.gripper, intrinsics)
            diagnostic.update(stage='pre_grasp_observation' if observe_only else 'final_grasp', fused_points=0)
            mask = cv2.erode(ownership.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if region is not None:
                v, u = np.nonzero(mask & np.isfinite(depths[0]) & (depths[0] > 0))
                points = self.geometry.mask_to_base(depths[0], mask, intrinsics, pose)
                valid = ((points >= region[0]) & (points <= region[1])).all(1)
                mask[:] = False
                mask[v[valid], u[valid]] = True
            diagnostic['planning_mask_pixels'] = int(mask.sum())
            if not any((mask & np.isfinite(depth) & (depth > 0) & ~self.gripper(depth)).any() for depth in depths):
                diagnostic['failure'] = 'no_usable_depth'
                print('Observation quality: '+json.dumps({label: diagnostic}), flush=True)
                continue
            cloud = fuse(rgb, depths, mask, self.gripper, intrinsics, base_camera, .002, views)
            diagnostic['fused_points'] = len(cloud.points)
            if len(cloud.points) < 100:
                diagnostic['failure'] = 'insufficient_fused_points'
                print('Observation quality: '+json.dumps({label: diagnostic}), flush=True)
                continue
            print('Observation quality: '+json.dumps({label: diagnostic}), flush=True)
            if observe_only:
                objects.append((label, cloud, None, ownership))
                self.predictions[label] = SimpleNamespace(points=np.asarray(cloud.points), completed=None)
                self.proposals[label] = np.percentile(np.asarray(cloud.points), (2, 98), axis=0).mean(0)[None]
                continue
            self.pipeline.view = rgb, mask, intrinsics, base_camera
            if hasattr(self.pipeline, 'depths'):  # OctMAE: the still frames and the target's full mask
                self.pipeline.depths, self.pipeline.ownership = depths, ownership
                self.pipeline.views, self.pipeline.complete_primary = views, complete_primary
            try:
                prediction = self.pipeline(np.asarray(cloud.points))
            except ValueError as error:
                diagnostic.update(failure=backend, error=str(error))
                print('Observation quality: '+json.dumps({label: diagnostic}), flush=True)
                continue
            objects.append((label, cloud, prediction, ownership))
            self.predictions[label] = prediction
            diagnostic['completion'] = getattr(prediction, 'fit', None)
            self.proposals[label] = np.asarray(prediction.points)[prediction.grasps].copy()
        if not objects:
            self.stats['depth_quality'] = self.diagnostics
            return []
        surfaces = measured(depths, self.gripper, intrinsics, base_camera)
        own = [measured(depths, self.gripper, intrinsics, base_camera, region=mask) for *_, mask in objects]
        more = []
        for view in views:
            more.append((measured(view.depths, self.gripper, view.intrinsics, view.base_camera,
                                  region=~view.ownership), view.base_camera[:3, 3]))
            if len(own) == 1:
                own[0] = np.concatenate([own[0], measured(view.depths, self.gripper, view.intrinsics,
                                                         view.base_camera, region=view.ownership)])
        if backend == 'mesh' and not observe_only:  # registered complete meshes replace their measured targets
            self.scene = mesh_scene(surfaces, camera, objects, own, far, more, self.tf.tcp_camera)
        else:
            self.scene = PlanningScene(scene_clouds(surfaces, camera, [np.asarray(c.points) for _, c, *_ in objects],
                                                   far, own, round_ownership=True, views=more), self.tf.tcp_camera)
        plans = []
        self.stats = {}
        for owner, (label, cloud, prediction, ownership) in enumerate(objects):
            target = np.asarray(cloud.points)
            poses = (self.planner.observe_target(self.scene, target, joints) if observe_only else
                     self.planner(self.scene, prediction, owner, target, camera, joints))
            self.stats[label] = dict(self.planner.stats)
            diagnostic = self.diagnostics[label]
            diagnostic['queries'] = self.planner.queries
            if backend == 'mesh' and not observe_only:
                diagnostic['mesh_candidates'] = [dict(record, instance_id=label, asset=prediction.asset.key,
                                                      shape_class=prediction.asset.shape_class)
                                                 for record in self.planner.audit]
            diagnostic['failure'] = None if poses else 'no_feasible_pose'
            if backend in ('octmae', 'geometric', 'superquadric', 'obb'):  # rank 1 = the smallest joint change
                poses.sort(key=lambda grasp: grasp.terms['joint'])
            for rank, grasp in enumerate(poses, 1):
                grasp.terms.update(backend=backend, mode=grasp.terms.get('mode', 'body'), rank=rank, label=label,
                                   owner=owner, pick_allowed=not observe_only)
                if not observe_only:
                    grasp.terms.update(execution_motion='continuous_joint_splines',
                                       execution_phases=['entry_through_pre_grasp', 'close', 'lift', 'retreat'])
                plans.append(grasp)
        return plans

    @staticmethod
    def best(plans):
        def key(plan):
            if plan.terms.get('global_score'):  # mesh (vision_with_ur5e pick_key): front group, score, less travel
                return -plan.terms['profile_priority'], plan.score, -plan.terms['current_joint_travel']
            return -plan.terms['rank'], plan.score-plan.terms['heat']
        return max(plans, key=key, default=None)

    def payload(self, plans):
        rows = []
        for plan in plans:
            pre = plan.tcp.copy()
            pre[:3, 3] -= PRE*plan.tcp[:3, 2]
            if plan.terms.get('observation_only'):
                pre = self.tf.base_tcp(plan.pre)
            rows.append(dict(label=plan.terms['label'], rank=plan.terms['rank'], backend=plan.terms.get('backend', 'dino'),
                tcp_mm_zyz_deg=self.tf.controller_pose(plan.tcp), pre_mm_zyz_deg=self.tf.controller_pose(pre),
                center_mm=(plan.center*1000).tolist(), width_mm=plan.terms['width_m']*1000,
                opening_mm=plan.gap*1000, approach_base=plan.tcp[:3, 2].tolist(),
                lift_mm=LIFT*1000, retreat_mm=PRE*1000, pick_allowed=plan.terms['pick_allowed'],
                pre_joints_deg=np.degrees(plan.pre).tolist(), reach_joints_deg=np.degrees(plan.reach).tolist(),
                leave_joints_deg=np.degrees(plan.leave).tolist(), terms=plan.terms))
        return rows
