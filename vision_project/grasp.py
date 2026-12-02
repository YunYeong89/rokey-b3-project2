"""OctMAE completion (default) or DINOv3 heatmaps, RGB-D fusion and collision-checked M0609/RG2 grasp plans."""
from argparse import Namespace
from dataclasses import dataclass
import json

import cv2
import mujoco
import numpy as np
import open3d as o3d
import open3d.core as o3c

from vision_project.model_loader import load_affordance, load_completion
from vision_project.robot import CameraGeometry, ModelKinematics, GRIPPER_BASE
from vision_project.planning import (GraspPlanner, PlanningScene, scene_clouds, geom_points,
                                     fingers, within, PRE, LIFT, STEPS, COARSE, ARM_GAP, PATH_SAMPLES, JUMP)

SCENE_DEPTH = 1.5


@dataclass
class View:
    rgb: np.ndarray
    depths: list
    mask: np.ndarray
    ownership: np.ndarray
    intrinsics: tuple
    base_camera: np.ndarray
    name: str = 'view'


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


def fuse(rgb, depths, mask, gripper, intrinsics, base_camera, voxel, views=()):
    """TSDF-fuse the masked RGB-D frames (gripper pixels removed per frame) in a voxel block grid and return the
    colored isosurface points (base frame) seen in at least half of the frames, sorted by position rounded to
    1 um: the grid's output order (and sub-um float noise) changes between runs, and OrbitGrasp's normal
    orientation and FPS start depend on the order.
    The tensor VoxelBlockGrid is used because the legacy ScalableTSDFVolume of Open3D 0.20 extracts no points."""
    grid = o3d.t.geometry.VoxelBlockGrid(attr_names=('tsdf', 'weight', 'color'), attr_dtypes=(o3c.float32,) * 3,
                                         attr_channels=(1, 1, 3), voxel_size=voxel, block_resolution=8,
                                         block_count=4000*(1+len(views)))
    counts = []
    for view in (View(rgb, depths, mask, mask, intrinsics, base_camera), *views):
        fx, fy, cx, cy = view.intrinsics
        K = o3c.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], o3c.float64)
        E = o3c.Tensor(np.linalg.inv(view.base_camera), o3c.float64)
        color = o3d.t.geometry.Image(o3c.Tensor(view.rgb.astype(np.float32) / 255))
        integrated = 0
        for depth in view.depths:
            valid = view.mask & np.isfinite(depth) & (depth > 0) & ~gripper(depth)
            if not valid.any():
                continue
            image = o3d.t.geometry.Image(o3c.Tensor(np.where(valid, depth, 0).astype(np.float32)))
            blocks = grid.compute_unique_block_coordinates(image, K, E, depth_scale=1.0, depth_max=3.0,
                                                           trunc_voxel_multiplier=5.0)
            grid.integrate(blocks, image, color, K, E, depth_scale=1.0, depth_max=3.0, trunc_voxel_multiplier=5.0)
            integrated += 1
        if integrated:
            counts.append(integrated)
    if not counts:
        return o3d.geometry.PointCloud()
    cloud = grid.extract_point_cloud(weight_threshold=0.5 * min(counts)).to_legacy()
    points, colors = np.asarray(cloud.points), np.asarray(cloud.colors)
    order = np.lexsort(points.round(6).T)  # select_by_index would keep the original order
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[order]))
    cloud.colors = o3d.utility.Vector3dVector(colors[order])
    return cloud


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

    def surfaces(self, depths, intrinsics, pose, stride=2):
        return measured(depths, self.gripper, intrinsics, self.geometry.base_camera(pose), stride=stride)

    def observation_validator(self, depths, intrinsics, pose, joints):
        surfaces = self.surfaces(depths, intrinsics, pose, stride=8)
        scene = PlanningScene([(surfaces, self.geometry.base_camera(pose)[:3, 3], COARSE, -1)], self.tf.tcp_camera)
        start = scene.arm(joints, ARM_GAP)[1]
        from vision_project.robot import eased
        return lambda q: all(GraspPlanner.clear(scene, eased(joints, q, s), ARM_GAP, start)
                             for s in np.linspace(1, 0, PATH_SAMPLES))

    def plan(self, rgb, depths, result, intrinsics, pose, joints, region=None, far=None, observe_only=False,
             views=(), complete_primary=True):
        self.stats, self.diagnostics = {}, {}
        self.proposals = {}
        self.predictions = {}
        backend = self.args.grasp_backend
        if self.pipeline is None and backend == 'octmae':
            self.pipeline = load_completion().CompletionPipeline(Namespace(device=self.args.device, camera=np.zeros(3)))
        elif self.pipeline is None:
            self.pipeline = load_affordance().AffordancePipeline(Namespace(
                device=self.args.device, voxel=.0055, camera=np.zeros(3), top_k=self.args.positions, spacing=.02))
        base_camera = self.geometry.base_camera(pose)
        camera = base_camera[:3, 3]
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
        self.scene = PlanningScene(scene_clouds(surfaces, camera, [np.asarray(c.points) for _, c, *_ in objects],
                                               far, own, round_ownership=True, views=more), self.tf.tcp_camera)
        plans = []
        self.stats = {}
        for owner, (label, cloud, prediction, ownership) in enumerate(objects):
            target = np.asarray(cloud.points)
            poses = self.planner(self.scene, prediction, owner, target, camera, joints, observe_only=observe_only)
            self.stats[label] = dict(self.planner.stats)
            diagnostic = self.diagnostics[label]
            diagnostic['queries'] = self.planner.queries
            diagnostic['failure'] = None if poses else 'no_feasible_pose'
            if backend == 'octmae':  # rank 1 (picked) = the smallest joint change from the current pose
                poses.sort(key=lambda grasp: grasp.terms['joint'])
            for rank, grasp in enumerate(poses, 1):
                grasp.terms.update(backend=backend, mode=grasp.terms.get('mode', 'body'), rank=rank, label=label,
                                   owner=owner, pick_allowed=not observe_only)
                plans.append(grasp)
        return plans

    @staticmethod
    def best(plans):
        return max(plans, key=lambda plan: (-plan.terms['rank'], plan.score-plan.terms['heat']), default=None)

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
