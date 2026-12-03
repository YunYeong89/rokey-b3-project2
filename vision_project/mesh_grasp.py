"""Mesh-library registration and JSON-driven grasp planning (port of vision_with_ur5e vision/mesh_grasp.py).

정합(MeshPipeline), 완성 메시 충돌 장면(mesh_scene), 후보 생성·점수화(MeshGraspPlanner)는 vision_with_ur5e와 같은
로직입니다. 차이: asset은 product_scan_3d 실측 PLY 메시(resource/mesh), 점수 기준 자세는 robot.SCAN_J,
실기 컨트롤러가 진입·들기·후퇴를 joint spline으로 실행하므로 그 보간 경로 충돌 검사를 추가했습니다.
또 후보 위치(anchor)는 TCP가 아니라 RG2 패드 중심이며, TCP는 접촉 폭에서의 패드 오프셋만큼 진입 방향으로 옮깁니다
(원본은 TCP를 메시 중심에 고정해 얇은 상자에서 패드가 물체 앞에 떴습니다).
The matcher consumes measured geometry only, never a detection label.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import permutations, product
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from vision_project.model_loader import package_resource
from vision_project.planning import (PATH_SAMPLES, UP, GraspPlanner, GraspPose, PlanningScene, pick_paths,
                                     voxelize)
from vision_project.robot import SCAN_J, eased


def transform_points(points, pose):
    return np.asarray(points) @ pose[:3, :3].T + pose[:3, 3]


def rigid(rotation, translation):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, translation
    return pose


def sample_parts(parts, count, seed=0):
    """Area-weighted deterministic sampling across all parts, with triangle normals."""
    triangles = np.concatenate([vertices[faces] for vertices, faces in parts])
    cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    area = np.linalg.norm(cross, axis=1)
    keep = area > 1e-15
    triangles, cross, area = triangles[keep], cross[keep], area[keep]
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(area), count, p=area/area.sum())
    uv = rng.random((count, 2))
    uv[:, 0] = np.sqrt(uv[:, 0])
    weights = np.column_stack((1-uv[:, 0], uv[:, 0]*(1-uv[:, 1]), uv[:, 0]*uv[:, 1]))
    return np.einsum('ni,nij->nj', weights, triangles[indices]), cross[indices]/area[indices, None]


@dataclass
class MeshAsset:
    key: str
    shape_class: str
    parts: list
    points: np.ndarray
    normals: np.ndarray
    front: np.ndarray
    mesh_to_object: np.ndarray


def load_assets(config):
    """Metric PLY meshes (outward faces) in their own frame -> canonical object frame, as in vision_with_ur5e."""
    assets = []
    count = config['registration']['sample_points']
    for key, entry in config['objects'].items():
        mesh = o3d.io.read_triangle_mesh(str(package_resource(entry['mesh'])))
        if not mesh.has_triangles():
            raise ValueError(f'Mesh asset {key} has no triangles: {entry["mesh"]}')
        raw = [(np.asarray(mesh.vertices, float), np.asarray(mesh.triangles, int))]
        vertices = np.concatenate([p for p, _ in raw])
        center = (vertices.min(0)+vertices.max(0))/2
        up, front = np.asarray(entry['up_mesh'], float), np.asarray(entry['front_mesh'], float)
        up /= np.linalg.norm(up)
        front -= up*(front@up)
        front /= np.linalg.norm(front)
        axes = np.column_stack((np.cross(front, up), front, up))  # mesh <- canonical
        parts = [((p-center)@axes, f) for p, f in raw]
        points, normals = sample_parts(parts, count)
        assets.append(MeshAsset(key, entry['shape_class'], parts, points, normals, np.array([0., 1., 0.]),
                                rigid(axes.T, -axes.T@center)))
    return assets


def pca_axes(points):
    axes = np.linalg.svd(points-points.mean(0), full_matrices=False)[2].T
    axes[:, -1] *= np.linalg.det(axes)
    return axes


def initial_rotations(asset, observed, yaw_step):
    """Upright/leaning starts plus proper PCA permutations for arbitrarily oriented instances."""
    rotations = []
    for yaw in np.arange(0, 360, yaw_step):
        for pitch in (-25, 0, 25):
            rotations.append(Rotation.from_euler('ZY', [yaw, pitch], degrees=True).as_matrix())
    source, target = pca_axes(asset.points), pca_axes(observed)
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            change = np.eye(3)[:, order]*np.asarray(signs)
            if np.linalg.det(change) > 0:
                rotations.append(target@change@source.T)
    unique = {}
    for rotation in rotations:
        unique.setdefault(tuple(np.round(rotation, 3).ravel()), rotation)
    return list(unique.values())


def front_surface(points, normals, camera):
    """Normal-facing samples, used only to initialize/refine; scoring also depth-tests visibility."""
    facing = np.einsum('ij,ij->i', normals, np.asarray(camera)-points) > 0
    return points[facing] if facing.sum() >= 12 else points


def align(asset, observed, camera, initial, iterations, gate, point_plane=False):
    """Symmetric partial-surface ICP. The reverse term prevents a large plane fitting every small object."""
    pose = initial.copy()
    model = asset.points[::max(1, len(asset.points)//1800)]
    normals = asset.normals[::max(1, len(asset.points)//1800)]
    target_tree = cKDTree(observed)
    for _ in range(iterations):
        world = transform_points(model, pose)
        world_normals = normals@pose[:3, :3].T
        visible = front_surface(world, world_normals, camera)
        tree = cKDTree(world)
        d, index = tree.query(observed)
        keep = d < gate
        dr, ir = target_tree.query(visible)
        kr = dr < gate
        if keep.sum() < 6 or kr.sum() < 6:
            break
        source = np.vstack((world[index[keep]], visible[kr]))
        target = np.vstack((observed[keep], observed[ir[kr]]))
        error = np.linalg.norm(source-target, axis=1)
        weights = 1/np.maximum(1., error/(gate/3))
        # Equal total influence for measured->mesh and visible mesh->measured correspondences.
        weights[:keep.sum()] /= keep.sum()
        weights[keep.sum():] /= kr.sum()
        if point_plane:
            _, ni = tree.query(source)
            n = world_normals[ni]
            origin = source.mean(0)
            A = np.column_stack((np.cross(source-origin, n), n))
            b = np.einsum('ij,ij->i', target-source, n)
            # A small point-to-point term constrains tangential sliding on a flat front.
            B = np.zeros((len(source), 3, 6))
            x, y, z = (source-origin).T
            B[:, 0, :3] = np.column_stack((np.zeros(len(x)), z, -y))
            B[:, 1, :3] = np.column_stack((-z, np.zeros(len(x)), x))
            B[:, 2, :3] = np.column_stack((y, -x, np.zeros(len(x))))
            B[:, :, 3:] = np.eye(3)
            w = np.sqrt(weights)
            lhs = np.vstack((A*w[:, None], .2*(B*w[:, None, None]).reshape(-1, 6)))
            rhs = np.r_[b*w, .2*((target-source)*w[:, None]).ravel()]
            step = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            rotation = Rotation.from_rotvec(step[:3]).as_matrix()
            translation = origin+step[3:]-rotation@origin
        else:
            weights /= weights.sum()
            a, b = weights@source, weights@target
            u, _, vt = np.linalg.svd((source-a).T@((target-b)*weights[:, None]))
            rotation = vt.T@np.diag([1., 1., np.linalg.det(vt.T@u.T)])@u.T
            translation = b-rotation@a
        pose = rigid(rotation, translation)@pose
        if np.linalg.norm(translation) < 1e-6 and np.linalg.norm(rotation-np.eye(3)) < 1e-5:
            break
    return pose


class MeshPipeline:
    """GraspEngine pipeline slot: set processor.camera, view=(rgb, mask, intrinsics, base_camera) and depths."""
    def __init__(self, path=None):
        self.config = json.loads(Path(path or package_resource('mesh_grasp.json')).read_text())
        self.assets = load_assets(self.config)
        self.processor = SimpleNamespace(camera=np.zeros(3))
        self.view, self.depths = None, None

    def visible(self, points, normals):
        camera = self.processor.camera
        points = front_surface(points, normals, camera)
        if self.view is None:
            return points
        _, mask, intrinsics, base_camera = self.view
        optical = transform_points(points, np.linalg.inv(base_camera))
        fx, fy, cx, cy = intrinsics
        positive = optical[:, 2] > 1e-6
        points, optical = points[positive], optical[positive]
        uv = np.rint(optical[:, :2]/optical[:, 2, None]*[fx, fy]+[cx, cy]).astype(int)
        h, w = mask.shape
        inside = (uv[:, 0] >= 0)&(uv[:, 0] < w)&(uv[:, 1] >= 0)&(uv[:, 1] < h)
        points, optical, uv = points[inside], optical[inside], uv[inside]
        # A coarse model z-buffer removes self-occluded surface samples.
        bins = (uv[:, 1]//4)*((w+3)//4)+uv[:, 0]//4
        zbuffer = np.full(((h+3)//4)*((w+3)//4), np.inf)
        np.minimum.at(zbuffer, bins, optical[:, 2])
        keep = optical[:, 2] <= zbuffer[bins]+.005
        if self.depths is not None:
            depth = np.ma.median(np.ma.masked_equal(np.asarray(self.depths), 0), axis=0).filled(0)
            measured = depth[uv[:, 1], uv[:, 0]]
            # Another instance in front is an occluder, not evidence against this model.
            occluded = (~mask[uv[:, 1], uv[:, 0]])&(measured > 0)&(measured < optical[:, 2]-.008)
            keep &= ~occluded
        return points[keep]

    def metrics(self, asset, pose, observed):
        world = transform_points(asset.points, pose)
        distance = cKDTree(world).query(observed)[0]
        visible = self.visible(world, asset.normals@pose[:3, :3].T)
        reverse = cKDTree(observed).query(visible)[0] if len(visible) else np.array([np.inf])
        tolerance = self.config['registration']['distance_scale_m']
        observed_fit = float(np.exp(-np.square(distance/tolerance)).mean())
        visible_fit = float(np.exp(-np.square(reverse/tolerance)).mean())
        score = .5*(observed_fit+visible_fit)
        return dict(similarity=score, measured_fit=observed_fit, visible_fit=visible_fit,
                    inlier_ratio=float((distance < tolerance).mean()),
                    rmse_m=float(np.sqrt(np.mean(np.minimum(distance, 3*tolerance)**2))),
                    rmse_unclipped_m=float(np.sqrt(np.mean(distance**2))),
                    median_error_m=float(np.median(distance)), p90_error_m=float(np.percentile(distance, 90)),
                    visible_model_points=len(visible))

    def __call__(self, input_points):
        start = time.perf_counter()
        observed = np.asarray(input_points, float)
        observed = voxelize(observed[np.isfinite(observed).all(1)], .003)
        if len(observed) < 12:
            raise ValueError('Mesh registration needs at least 12 distinct measured points')
        # Density filtering removes isolated depth outliers without shrinking the silhouette.
        density = cKDTree(observed).query(observed, k=min(8, len(observed)))[0][:, 1:].mean(1)
        median = np.median(density)
        observed = observed[density <= median+4.5*max(np.median(abs(density-median)), .001)]
        if len(observed) < 12:
            raise ValueError('Insufficient finite object support after depth filtering')
        sample = observed[::max(1, len(observed)//900)]
        camera = self.processor.camera
        ranking, winners = [], []
        cfg = self.config['registration']
        for asset in self.assets:
            hypotheses = []
            for rotation in initial_rotations(asset, sample, cfg['initial_yaw_step_deg']):
                moved = asset.points@rotation.T
                front = front_surface(moved, asset.normals@rotation.T, camera-sample.mean(0))
                initial = rigid(rotation, sample.mean(0)-front.mean(0))
                pose = align(asset, sample, camera, initial, cfg['coarse_iterations'], .035)
                # Fast all-facing score for coarse hypothesis ranking.
                world = transform_points(asset.points[::4], pose)
                vis = front_surface(world, asset.normals[::4]@pose[:3, :3].T, camera)
                d = cKDTree(world).query(sample)[0]
                rev = cKDTree(sample).query(vis)[0]
                quality = np.exp(-(d/.012)**2).mean()+np.exp(-(rev/.012)**2).mean()
                hypotheses.append((quality, pose))
            best = None
            for _, initial in sorted(hypotheses, key=lambda row: -row[0])[:cfg['refine_hypotheses']]:
                pose = align(asset, observed, camera, initial, cfg['refine_iterations'], .015, True)
                metrics = self.metrics(asset, pose, observed)
                if best is None or metrics['similarity'] > best[0]['similarity']:
                    best = metrics, pose
            metrics, pose = best
            ranking.append(dict(asset=asset.key, shape_class=asset.shape_class, **metrics,
                                T_base_object=pose.tolist()))
            winners.append((metrics['similarity'], asset, pose))
        ranking.sort(key=lambda row: -row['similarity'])
        _, asset, pose = max(winners, key=lambda row: row[0])
        return self.result(asset, pose, ranking, observed, start)

    def result(self, asset, pose, ranking, observed, start):
        camera = self.processor.camera
        model = transform_points(asset.points, pose)
        normals = asset.normals@pose[:3, :3].T
        fit = dict(shape=asset.shape_class, depth_prior=None, selection='mesh_score', asset=asset.key,
                   camera_base=camera.tolist(),
                   T_base_mesh=(pose@asset.mesh_to_object).tolist(),
                   T_base_object=pose.tolist(), ranking=ranking,
                   similarity=ranking[0]['similarity'], similarity_margin=ranking[0]['similarity']-ranking[1]['similarity']
                   if len(ranking) > 1 else None, measured_points=len(observed))
        latency = {'registration_ms': (time.perf_counter()-start)*1000}
        result = SimpleNamespace(points=observed.astype(np.float32), normals=np.zeros_like(observed),
                                 affordance=np.zeros(len(observed)), grasps=np.empty(0, dtype=int), regions=0,
                                 latency=latency, centroids=[], solid_points=model, model_points=model,
                                 model_normals=normals, fit=fit, completed=model, asset=asset, object_pose=pose,
                                 mesh_parts=[(transform_points(v, pose), f) for v, f in asset.parts])
        print(f'Mesh match: {asset.key}, similarity {fit["similarity"]:.3f}, '
              f'margin {fit["similarity_margin"] or 0.:.3f}, {latency["registration_ms"]/1000:.1f} s', flush=True)
        return result


def bounding_box_center(points):
    """Center of the visible masked 3D OBB, never the point-density mean.

    A planar/linear mask has no unique 3D OBB; use its measured AABB center.
    No product dimensions or assumed hidden depth enter this fallback.
    """
    points = np.asarray(points, float)
    points = points[np.isfinite(points).all(1)]
    if len(points) < 3:
        raise ValueError('Bounding-box center needs at least three finite points')
    if len(points) >= 4 and np.linalg.matrix_rank(points-points.mean(0), tol=1e-7) == 3:
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        box = cloud.get_oriented_bounding_box()
        return np.asarray(box.center), 'masked_pointcloud_obb_center'
    return (points.min(0)+points.max(0))/2, 'masked_pointcloud_aabb_center_degenerate'


class FoundationPosePipeline(MeshPipeline):
    """FoundationPose RGB-D initialization, measured-cloud ICP and quality gate."""
    def __init__(self, path=None, device='auto'):
        super().__init__(path)
        self.device, self.estimator = device, None

    def __call__(self, input_points):
        from vision_project.model_loader import load_foundationpose
        start = time.perf_counter()
        if self.view is None or self.depths is None or len(self.depths) == 0:
            raise ValueError('FoundationPose requires the current RGB-D/mask/camera view')
        if self.view[0] is None:
            raise ValueError('FoundationPose requires RGB; pointcloud-only replays must use --grasp-backend mesh')
        if self.estimator is None:
            self.estimator = load_foundationpose().FoundationPose(device=self.device, iterations=3)
        rgb, mask, intrinsics, camera = self.view
        observed = np.asarray(input_points, float)
        observed = voxelize(observed[np.isfinite(observed).all(1)], .003)
        if len(observed) < 12:
            raise ValueError('FoundationPose requires at least 12 measured cloud points')
        distance = cKDTree(observed).query(observed, k=min(8, len(observed)))[0][:, 1:].mean(1)
        median = np.median(distance)
        observed = observed[distance <= median+4.5*max(np.median(abs(distance-median)), .001)]
        depth = np.ma.median(np.ma.masked_equal(np.asarray(self.depths), 0), axis=0).filled(0).astype(np.float32)
        ranking, winners = [], []
        neural_timings = {}
        for asset in self.assets:
            optical, timing = self.estimator.register(asset, rgb, depth, intrinsics, mask, iterations=3)
            pose = align(asset, observed, camera[:3, 3], camera@optical, 12, .015, point_plane=True)
            metrics = self.metrics(asset, pose, observed)
            ranking.append(dict(asset=asset.key, shape_class=asset.shape_class, **metrics,
                                T_base_object=pose.tolist()))
            winners.append((metrics['similarity'], asset, pose))
            neural_timings[asset.key] = timing
        ranking.sort(key=lambda row: -row['similarity'])
        _, asset, pose = max(winners, key=lambda row: row[0])
        result = self.result(asset, pose, ranking, observed, start)
        thresholds = self.config['validation']
        best = ranking[0]
        checks = dict(similarity=best['similarity'] >= thresholds['min_similarity'],
                      inlier_ratio=best['inlier_ratio'] >= thresholds['min_inlier_ratio'],
                      rmse=best['rmse_m'] <= thresholds['max_rmse_m'],
                      margin=result.fit['similarity_margin'] is None or
                             result.fit['similarity_margin'] >= thresholds['min_similarity_margin'])
        result.fit.update(selection='foundationpose_pointcloud_icp', registration_accepted=all(checks.values()),
                          quality_checks=checks, thresholds=thresholds,
                          center_source='registered_full_mesh_center' if all(checks.values()) else 'bounding_box_fallback',
                          runtime='portable official networks; Open3D CPU renderer; not upstream CUDA-equivalent')
        result.latency['foundationpose'] = neural_timings
        return result


def mesh_scene(surfaces, camera, objects, ownership, far=None, views=(), tcp_camera=None):
    """Replace masked measured instances with their registered complete meshes; keep unknown surroundings."""
    masks = [cKDTree(points).query(surfaces)[0] < .004 for points in ownership if len(points)]
    environment = surfaces[~np.logical_or.reduce(masks)] if masks else surfaces
    modeled = np.concatenate([result.model_points for _, _, result, *_ in objects])
    tree = cKDTree(modeled)
    clouds = []
    for points, origin in [(environment, camera), *([] if far is None else [far]), *views]:
        if not len(points):
            continue
        # Remove old-view samples associated with measured target instances only, not hidden neighbors.
        if origin is not camera:
            own_tree = cKDTree(np.concatenate(ownership))
            points = points[own_tree.query(points)[0] >= .008]
        near = tree.query(points)[0] < .12
        clouds.extend((points[keep], origin, voxel, -1)
                      for keep, voxel in ((near, .005), (~near, .02)) if keep.any())
    meshes = [(i, result.mesh_parts, result.model_points, camera)
              for i, (_, _, result, *_) in enumerate(objects)]
    return PlanningScene(clouds, tcp_camera, meshes=meshes)


class MeshGraspPlanner(GraspPlanner):
    def __init__(self, tf, top_k, config, shelf_normal=None):
        super().__init__(tf, top_k, shelf_normal=shelf_normal)
        self.config = config
        self.scan_joints = np.radians(SCAN_J)
        self.audit, self.queries = [], []

    def profile_priority(self, name):
        groups = self.config['scoring']['profile_priority']
        for shape in ('rotational', 'non_rotational'):
            for profile in self.config['grasp_pose'][shape]['profiles']:
                if profile['name'] == name:
                    return groups.index(profile['selection_group'])
        return 0

    def poses(self, result):
        points = result.model_points
        bounds = np.array([points.min(0), points.max(0)])
        center = bounds.mean(0)
        group = self.config['grasp_pose'][result.asset.shape_class]
        if result.asset.shape_class == 'rotational':
            azimuths = np.arange(group['azimuth_start_deg'], group['azimuth_stop_exclusive_deg'],
                                 group['azimuth_step_deg'])
            zero = np.asarray(group['azimuth_zero_outward_base'], float)
        else:
            front = result.object_pose[:3, :3]@result.asset.front
            front[2] = 0
            if np.linalg.norm(front) < 1e-8:
                return
            zero, azimuths = front/np.linalg.norm(front), [0.]
            if self.config['grasp_pose']['non_rotational'].get('front_sign') == 'camera_facing_geometry':
                toward_camera = np.asarray(result.fit['camera_base'])-center
                if zero@toward_camera < 0:
                    zero = -zero
        for profile in group['profiles']:
            anchor = center.copy()
            if 'insertion_m' in profile:
                anchor[2] = bounds[1, 2]-profile['insertion_m']
                if anchor[2] <= bounds[0, 2]:
                    continue
                section = points[abs(points[:, 2]-anchor[2]) < .004]
                if len(section) < 4:
                    continue
                anchor[:2] = (section[:, :2].min(0)+section[:, :2].max(0))/2
            beta = np.radians(profile['approach_angle_from_down_deg'])
            for angle in azimuths:
                outward = Rotation.from_rotvec(UP*np.radians(angle)).apply(zero)
                z = -np.sin(beta)*outward-np.cos(beta)*UP
                y = np.cross(UP, outward)
                y /= np.linalg.norm(y)
                for roll in profile['roll_about_approach_deg']:
                    rotation = np.column_stack((np.cross(y, z), y, z))
                    rotation = rotation@Rotation.from_rotvec([0, 0, np.radians(roll)]).as_matrix()
                    yield profile['name'], float(angle), float(roll), rigid(rotation, anchor)

    def opening(self, points, normals, anchor):
        """Width at the pad band centered on the anchor; the TCP moves along the approach by the RG2 pad offset.

        The RG2 pads sit (low+high)/2 behind the TCP and retract further as the gripper opens, so a fixed TCP
        at the mesh center misses thin objects. Relative to the pad center the contact band is the pad length
        at every opening, so the width needs no iteration; the TCP follows from the measured contact width.
        """
        local = (points-anchor[:3, 3])@anchor[:3, :3]
        extra = self.config['feasibility']['opening_extra_m']
        region = (abs(local[:, 0]) <= self.half+.002)&(abs(local[:, 2]) <= self.length/2)
        if region.sum() < 8:
            return None, 'no_pad_support'
        across = local[region, 1]
        width = float(across.max()-across.min())
        required = width+extra
        if required > self.max_gap:
            return None, 'width_exceeds_max'
        # Both pads must have surface support at opposite sides, facing the closing direction.
        projection = normals[region]@anchor[:3, 1]
        left = (across < across.min()+.005)&(abs(projection) > .45)
        right = (across > across.max()-.005)&(abs(projection) > .45)
        if left.sum() < 2 or right.sum() < 2:
            return None, 'no_opposing_contacts'
        if abs((across.max()+across.min())/2) > extra/2:
            return None, 'off_center_contacts'
        low, high = self.region(width)
        shift = (low+high)/2  # pad center along the approach in the TCP frame at the contact width
        # The open pads, (open-contact) farther back, sweep forward onto the contact band while closing.
        open_low, open_high = self.region(required)
        sweep = (abs(local[:, 0]) <= self.half+.002)&(local[:, 2] >= min(low, open_low)-shift)&(
            local[:, 2] <= max(high, open_high)-shift)
        if sweep.any() and 2*abs(local[sweep, 1]).max() > required+.001:
            return None, 'finger_insertion_width'
        tcp = anchor.copy()
        tcp[:3, 3] -= shift*anchor[:3, 2]
        return (required, width, anchor[:3, 3].copy(), tcp), None

    def __call__(self, scene, result, owner, target, camera, joints, top=False, observe_only=False):
        self.stats, self.audit = Counter(), []
        # One summary query keeps the package recording/rejection format; audit holds every candidate.
        center = (result.model_points.min(0)+result.model_points.max(0))/2
        self.queries = [dict(mode='mesh_global_score', point_base_m=center.tolist(), rejections=[], geometry=[],
                             feasible=False, counters={})]
        settings, scoring = self.config['feasibility'], self.config['scoring']
        hand_gap, arm_gap = settings['hand_clearance_min_m'], settings['arm_transit_clearance_min_m']
        saturation = scoring['clearance_saturation_m']
        weights = scoring['weights_points']
        start = scene.arm(joints, hand_gap, ignore=owner)[1]
        found = []
        candidates = sorted(self.poses(result), key=lambda row: self.profile_priority(row[0]))
        for name, azimuth, roll, tcp in candidates:
            self.stats['candidates'] += 1
            priority = self.profile_priority(name)
            record = dict(profile=name, azimuth_deg=azimuth, roll_deg=roll, T_base_tcp=tcp.tolist(),
                          profile_priority=priority, evaluated=False, feasible=None, rejection_reasons=[])
            self.audit.append(record)
            # A lower tier is a fallback, irrespective of its hypothetical score.
            if found and priority > found[0].terms['profile_priority']:
                self.stats['skipped_lower_priority'] += 1
                record['skip_reason'] = 'front_grasp_feasible'
                continue
            record.update(evaluated=True, feasible=False)
            self.stats['evaluated'] += 1

            def reject(reason):
                self.stats[reason] += 1
                record['rejection_reasons'].append(reason)

            fitted, reason = self.opening(result.model_points, result.model_normals, tcp)
            if fitted is None:
                reject(reason)
                continue
            gap, width, center, tcp = fitted
            record.update(required_opening_m=gap, width_m=width, max_opening_m=float(self.max_gap),
                          T_base_tcp=tcp.tolist(), pad_center_base_m=center.tolist(),
                          tcp_shift_m=float((tcp[:3, 3]-center)@tcp[:3, 2]))
            scene.open(gap)
            reach, leave = self.moves(tcp)
            pre = tcp.copy()
            pre[:3, 3] -= self.config['feasibility']['pregrasp_offset_m']*tcp[:3, 2]
            motion = [pre] if observe_only else [pre, *reach, tcp]
            hand_clearance = saturation
            blocked = False
            for pose in motion:
                clearance = scene.hand(pose, saturation, ignore=owner).min()
                hand_clearance = min(hand_clearance, float(clearance))
                if clearance < hand_gap or not scene.target_clear(pose, owner):
                    blocked = True
                    break
            if blocked:
                reject('hand_approach_collision')
                continue
            if not observe_only:
                scene.open(width)
                inverse = np.linalg.inv(tcp)
                initial_contacts = scene.carried_contacts(owner, np.eye(4), saturation)
                supports = {g: d for g, d in initial_contacts.items() if d <= 0}
                released = set()
                for pose in leave:
                    clearance = scene.hand(pose, saturation, ignore=owner).min()
                    hand_clearance = min(hand_clearance, float(clearance))
                    contacts = scene.carried_contacts(owner, pose@inverse, saturation)
                    released.update(g for g in supports if contacts.get(g, saturation) > .001)
                    bad = any(d < (supports[g]-.001 if g in supports and g not in released else -.0001)
                              for g, d in contacts.items())
                    if clearance < hand_gap or bad:
                        blocked = True
                        break
                    carried = min(contacts.values(), default=saturation)
                    if carried > 0:
                        hand_clearance = min(hand_clearance, carried+hand_gap)
                if blocked:
                    reject('hand_or_carried_mesh_extraction_collision')
                    continue
                for closing_gap in np.linspace(gap, width, 5):
                    scene.open(closing_gap)
                    if scene.hand(tcp, hand_gap, ignore=owner).min() < hand_gap or not scene.target_clear(tcp, owner):
                        blocked = True
                        break
                if blocked:
                    reject('closure_collision')
                    continue
            solutions = self.tf.solve(pre@self.tf.tcp_camera, joints, starts=16)
            unique = {}
            for q in solutions:
                unique.setdefault(tuple(q.round(4)), q)
            best = None
            for q in unique.values():
                arm_clearance = saturation
                path_clearance = hand_clearance
                valid = True
                scene.open(gap)
                for s in np.linspace(0, 1, PATH_SAMPLES):
                    distances, pairs = scene.arm(eased(joints, q, s), saturation, ignore=owner)
                    arm_clearance = min(arm_clearance, float(distances.min()))
                    if distances.min() < arm_gap or not pairs <= start or not scene.arm_target_clear(
                            eased(joints, q, s), owner):
                        valid = False
                        break
                if not valid:
                    continue
                if observe_only:
                    reach_q = leave_q = np.empty((0, len(joints)))
                else:
                    reach_q = self.chain(q, reach)
                    if reach_q is None:
                        continue
                    scene.open(gap)
                    for v in reach_q:
                        distances, pairs = scene.arm(v, saturation, ignore=owner)
                        path_clearance = min(path_clearance, float(distances.min()))
                        if distances.min() < hand_gap or not pairs <= start or not scene.arm_target_clear(v, owner):
                            valid = False
                            break
                    if not valid:
                        continue
                    scene.open(width)
                    leave_q = self.chain(reach_q[-1], leave)
                    if leave_q is None:
                        continue
                    for v, carried_pose in zip(leave_q, leave):
                        distances, pairs = scene.arm(v, saturation, ignore=owner)
                        path_clearance = min(path_clearance, float(distances.min()))
                        if distances.min() < hand_gap or not pairs <= start:
                            valid = False
                            break
                        contacts = scene.carried_contacts(owner, carried_pose@inverse, saturation, with_arm=True)
                        if any(d < (supports[g]-.001 if g in supports else -.0001)
                               for g, d in contacts.items()):
                            valid = False
                            break
                    if not valid:
                        continue
                    # The controller runs entry, lift and retreat as joint splines (planning.pick_paths).
                    paths = pick_paths(joints, q, reach_q, leave_q)
                    scene.open(gap)
                    if not self.smooth_path(scene, paths['entry'], np.r_[np.full(PATH_SAMPLES, arm_gap),
                                            np.full(len(reach_q), hand_gap)], start, owner):
                        self.stats['spline_entry'] += 1
                        continue
                    scene.open(width)
                    if not all(self.smooth_path(scene, paths[phase], np.full(len(paths[phase]), hand_gap), start, owner)
                               for phase in ('lift', 'retreat')):
                        self.stats['spline_lift_or_retreat'] += 1
                        continue
                distance = float(np.mean(abs(q-self.scan_joints))/np.pi)
                terms = dict(scan_distance=1/(1+distance),
                             clearance=float(min(np.clip((path_clearance-hand_gap)/(saturation-hand_gap), 0, 1),
                                                 np.clip((arm_clearance-arm_gap)/(saturation-arm_gap), 0, 1))),
                             width_slack=float(np.clip((self.max_gap-gap)/scoring['width_slack_saturation_m'], 0, 1)))
                score = sum(weights[key]*value for key, value in terms.items())
                travel = float(np.mean(abs(q-joints)))
                if best is None or (score, -travel) > (best.score, -best.terms['current_joint_travel']):
                    legacy = dict(heat=0., offset=0., axis=1., joint=float(abs(q-joints).max()),
                                  clear=min(path_clearance, arm_clearance), width_m=width, backend='mesh',
                                  mode=name, profile=name, azimuth_deg=azimuth, roll_deg=roll,
                                  profile_priority=priority,
                                  selection_group=scoring['profile_priority'][priority],
                                  shelf_normal=self.shelf_normal.tolist(), score_terms=terms,
                                  asset=result.asset.key, mesh_similarity=result.fit['similarity'],
                                  shape_class=result.asset.shape_class, scan_joint_distance=distance,
                                  current_joint_travel=travel, global_score=True,
                                  observation_only=observe_only, pick_allowed=not observe_only)
                    best = GraspPose(tcp[:3, 3].copy(), center, tcp, gap, scene.open(gap), q, reach_q, leave_q,
                                     score, legacy)
            if best is None:
                reject('ik_or_arm_path')
                continue
            self.stats['feasible'] += 1
            record.update(feasible=True, total_score=best.score, score_terms=best.terms['score_terms'],
                          pregrasp_joints_rad=best.pre.tolist(), minimum_path_clearance_m=best.terms['clear'])
            found.append(best)
        found.sort(key=lambda pose: (-pose.score, pose.terms['current_joint_travel'],
                                     pose.terms['profile'], pose.terms['azimuth_deg']))
        self.queries[0].update(feasible=bool(found), counters=dict(self.stats))
        return found[:self.top_k]
