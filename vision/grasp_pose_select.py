"""Top-k gripper poses of every object kind seen from a pose in configs/<robot>/pose.json (default scan_pose),
plus the two pieces of the live two-stage grasp search of vision/bridge.py (launch.sh --detect --grasp):
approach_view (stage 1: a closer, upright camera pose that keeps every target in view) and GraspSelector (stage 2:
per-object fused clouds, heatmap grasp points and gripper poses from segmentation masks).

The wrist camera is rendered with the arm at the pose the way the camera process does it (640x480 RGB, depth
aligned to color with the D435 noise model, a fresh noise draw per frame of the still scene), and MuJoCo
segmentation gives the object masks. Per object kind (body name without its _<n> suffix) the instance showing the
most pixels is used. Its masked RGB-D frames, minus the gripper (vision/gripper.py), are fused into a TSDF voxel
volume in the base frame (camera pose from vision/TF.py), which averages the depth noise into one colored surface.
The grasp backend only picks the top heatmap grasp points (at least 2 cm apart) on
that surface; vision/planning.py then chooses the gripper pose at them (approach, roll, depth, opening) in a planning
scene built from every surface the frames measured. pointcloud/<backend>/<kind>.ply holds the fused RGB-D cloud, the
searched heatmap points (small white spheres) and per pose its grasp point and the hand's collision geometry in its
rank color (rank 1 largest).

    python -m vision.grasp_pose_select --top_k 3                    # every visible kind (--robot m0609: M0609)
    python -m vision.grasp_pose_select --object coca_cola --show    # one kind, then view it from the camera
The default dino backend uses DINOv3 heatmaps and geometric grasp planning.
The optional dino_geal backend keeps both models' pose lists independent.
OrbitGrasp needs e3nn and open3d in the env (requirements.txt). --grasp-backend geal uses GEAL heatmaps instead,
dino zero-shot DINOv3 heatmaps, m2t2 M2T2 contact probabilities (model/m2t2, the object's partial cloud alone).
--grasp-backend octmae completes the target alone with OctMAE (model/octmae: its RGB, median depth and own mask) and
plans at the completed cloud's 3D center and top center over every orientation, keeping the collision-free pose
nearest the current joints (vision/planning.py); pointcloud/octmae/<kind>.ply adds the completion in light blue.
--grasp-backend mesh compares each measured instance with every configured mesh, registers the best match,
and ranks JSON-defined center/top poses using joint distance, collision clearance and gripper opening slack.
Its native registered meshes are also obstacles in planning; <label>.json records matching and candidate scores.
"""
import argparse
from argparse import Namespace
import json
from pathlib import Path
import re
import sys
import time
from typing import NamedTuple

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'model' / 'orbitgrasp')]  # also allow `python vision/grasp_pose_select.py`
import open3d as o3d  # noqa: E402
import open3d.core as o3c  # noqa: E402
from sim import robot as selected  # noqa: E402
from sim.camera import HEIGHT, WIDTH, RealSenseNoise, RgbdRenderer, focal_px  # noqa: E402
from sim.teleop import JOINTS, load_pose  # noqa: E402
from vision.TF import CAMERA, TF  # noqa: E402
from vision.gripper import GripperMask  # noqa: E402
from vision.planning import UP, GraspPlanner, PlanningScene, scene_clouds  # noqa: E402

# The scene of sim/simulation.py; that module is not imported because its MuJoCo viewer loads a GLFW
# that clashes with the one inside Open3D (--show).
SCENE = selected.SCENE
OUTPUT = ROOT / 'pointcloud'  # pointcloud/<backend>/<kind>.ply; the live grasp search: pointcloud/<backend>/grasp/
RANKS = (('magenta', (1, 0, 1)), ('cyan', (0, 1, 1)), ('yellow', (1, 1, 0)), ('lime', (0.5, 1, 0)),
         ('orange', (1, 0.5, 0)), ('blue', (0.2, 0.5, 1)))
FILL = 0.7   # stage 1: fraction of the half field of view the targets may fill after the approach
NEAR = 0.35  # m, stage 1: closest camera distance to the targets' middle (D435 minimum 0.2 m + gripper clearance)
MIN_POINTS = 100  # stage 2: fused points below which an object is skipped (mostly hidden)
POSITIONS = 30    # heatmap grasp points (best heat first) searched per object until top_k have a pose
SCENE_DEPTH = 1.5  # m, measured surfaces farther than this from the camera stay out of the planning scene
ORBIT_YAW, ORBIT_PITCH = np.radians(15), np.radians(10)  # extra target views: camera swing about the target center


class View(NamedTuple):
    """An extra still view of one target (orbit_views): RGB, depth frames (m, 0 = no data), the target's mask (its
    pixels in the target region) and full mask (ownership), intrinsics (fx, fy, cx, cy) and base <- optical."""
    rgb: np.ndarray
    depths: list
    mask: np.ndarray
    ownership: np.ndarray
    intrinsics: tuple
    base_camera: np.ndarray


class DualAffordancePipeline:
    """Keep DINOv3 and GEAL predictions separate, in the existing result envelope."""

    def __init__(self, positions, camera, **options):
        self.pipelines = {name: create_pipeline(positions, camera, name, **options) for name in ('dino', 'geal')}
        self.processor = self.pipelines['dino'].processor
        self.device = ', '.join(f'{name}={pipeline.device}' for name, pipeline in self.pipelines.items())
        self.view = None

    def __call__(self, points):
        outputs = {}
        for name, pipeline in self.pipelines.items():
            pipeline.processor.camera = self.processor.camera
            if hasattr(pipeline, 'view'):
                pipeline.view = self.view
            outputs[name] = pipeline(points)
        offset, indices = 0, []
        for result in outputs.values():
            indices.append(result.grasps + offset)
            offset += len(result.points)
        return type(outputs['dino'])(
            np.concatenate([r.points for r in outputs.values()]),
            np.concatenate([r.normals for r in outputs.values()]),
            np.concatenate([r.affordance for r in outputs.values()]), np.concatenate(indices),
            sum(r.regions for r in outputs.values()),
            {f'{name}/{stage}': ms for name, r in outputs.items() for stage, ms in r.latency.items()},
            backends=outputs)


def create_pipeline(positions, camera, backend='dino', **options):
    """Same XYZ-in/AffordanceResult-out contract for every backend: the top `positions` heatmap grasp points."""
    if backend == 'dino_geal':
        return DualAffordancePipeline(positions, camera, **options)
    args = Namespace(device='auto', voxel=0.0055, camera=camera, region_points=800,
                     orbit=36, top_k=positions, spacing=0.02, **options)
    if backend == 'geometric':
        from vision.geometric import GeometricPipeline
        return GeometricPipeline(args)
    if backend == 'mesh':
        from vision.mesh_grasp import MeshPipeline
        return MeshPipeline(args)
    if backend == 'geal':
        from model.geal.affordance import AffordancePipeline
        return AffordancePipeline(args)
    if backend == 'dino':  # needs pipeline.view, set by GraspSelector
        from model.DINOv3.affordance import AffordancePipeline
        return AffordancePipeline(args)
    if backend == 'm2t2':
        from model.m2t2.affordance import AffordancePipeline
        return AffordancePipeline(args)
    if backend == 'octmae':  # needs pipeline.view, depths and ownership, set by GraspSelector
        from model.octmae.completion import CompletionPipeline
        return CompletionPipeline(args)
    if backend != 'orbitgrasp':
        raise ValueError(f'Unknown grasp backend: {backend}')
    from model.orbitgrasp import affordance
    return affordance.AffordancePipeline(args)


def add_backend_arguments(parser):
    parser.add_argument('--grasp-backend', choices=('geometric', 'dino_geal', 'orbitgrasp', 'geal', 'dino', 'm2t2',
                                                    'octmae', 'mesh'), default='dino',
                        help='Heatmap backend that picks the grasp points (dino: zero-shot DINOv3 body x middle x side '
                             'of the target; m2t2: M2T2 contact probability; dino_geal: independent DINOv3 and GEAL '
                             'pose lists; geometric: model-free top/middle fitted centroids; octmae: OctMAE completion '
                             'of the target alone, 3D center and top center over all orientations, the collision-free '
                             'pose nearest the current joints); mesh: compare the full asset library, register '
                             'the most similar mesh and score JSON-defined center/top grasps.')
    parser.add_argument('--mesh-grasp-config', type=Path,
                        help='Mesh-library registration/grasp policy JSON (default configs/<robot>/grasp_pose.json).')
    parser.add_argument('--positions', type=int, default=POSITIONS,
                        help='Heatmap grasp points (2 cm apart, best heat first) searched per object until top-k '
                             'have a gripper pose with its grasp center there.')
    parser.add_argument('--approach-cone', choices=('shelf', 'view', 'normal'), default='shelf',
                        help='Approach directions within 45 deg of the camera ray to the grasp point (a line the '
                             'camera saw free), or of the surface -normal; shelf fixes horizontal entry along '
                             'the inward shelf-front normal and left/right jaws (default).')
    parser.add_argument('--shelf-normal', type=float, nargs=3, default=(0., 1., 0.), metavar=('X', 'Y', 'Z'),
                        help='Outward shelf-front normal in robot base coordinates; horizontal, default +Y.')
    # Keep optional learned-backend flags available without importing their inference modules.
    parser.add_argument('--grasp-query', default='Where should I grasp this object?', help='GEAL action query.')
    parser.add_argument('--geal-checkpoint', type=Path, help='GEAL 3D checkpoint (default: official PIAD seen).')
    parser.add_argument('--geal-config', type=Path, help='Matching GEAL model config YAML.')
    parser.add_argument('--geal-device', choices=('auto', 'cpu', 'cuda'), default='auto', help='GEAL inference device.')


def backend_options(args):
    return {key: getattr(args, key) for key in ('grasp_query', 'geal_checkpoint', 'geal_config', 'geal_device',
                                                'approach_cone', 'shelf_normal')} | {
                                                    'mesh_grasp_config': getattr(args, 'mesh_grasp_config', None)}


def scan(pose, frames, seed):
    """Render the wrist camera with the arm at `pose`: RGB, `frames` D435-noise depth images of the still scene
    (m, 0 = no data), object body id per pixel (-1 = not an object), intrinsics (fx, fy, cx, cy), arm joints (rad)
    and the scene model."""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    joints = load_pose(pose)
    for name, q in zip(JOINTS, joints):
        data.qpos[model.joint(name).qposadr[0]] = q
    mujoco.mj_forward(model, data)
    renderer = RgbdRenderer(model, noise=False)
    rgb, depth = renderer.render(data)
    renderer.close()
    noise = RealSenseNoise(focal_px(model, 'wrist_depth')[0], seed=seed)
    depths = [noise(depth) for _ in range(frames)]
    segmenter = mujoco.Renderer(model, HEIGHT, WIDTH)
    segmenter.enable_segmentation_rendering()
    segmenter.update_scene(data, CAMERA)
    ids = segmenter.render()
    segmenter.close()
    objects = [model.jnt_bodyid[j] for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    body = np.where(ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, model.geom_bodyid[ids[..., 0]], -1)
    body[~np.isin(body, objects)] = -1
    intrinsics = (*focal_px(model, CAMERA), (WIDTH - 1) / 2, (HEIGHT - 1) / 2)  # as in the camera process
    return rgb, depths, body, intrinsics, joints, model


def pick_objects(model, body):
    """{kind: (instance name, pixel mask)}: per object kind, the instance showing the most pixels."""
    best = {}
    for b in np.unique(body[body >= 0]):
        name = model.body(int(b)).name
        kind, mask = re.sub(r'_\d+$', '', name), body == b
        if kind not in best or mask.sum() > best[kind][1].sum():
            best[kind] = (name, mask)
    return dict(sorted(best.items()))


def fuse(rgb, depths, mask, gripper, intrinsics, base_camera, voxel, views=()):
    """TSDF-fuse the masked RGB-D frames (gripper pixels removed per frame) of the view and of the extra views (View)
    in one voxel block grid and return the colored isosurface points (base frame) seen in at least half of one view's
    frames, sorted by position rounded to 1 um: the grid's output order (and sub-um float noise) changes between
    runs, and OrbitGrasp's normal orientation and FPS start depend on the order.
    The tensor VoxelBlockGrid is used because the legacy ScalableTSDFVolume of Open3D 0.20 extracts no points."""
    grid = o3d.t.geometry.VoxelBlockGrid(attr_names=('tsdf', 'weight', 'color'), attr_dtypes=(o3c.float32,) * 3,
                                         attr_channels=(1, 1, 3), voxel_size=voxel, block_resolution=8,
                                         block_count=4000 * (1 + len(views)))
    views = (View(rgb, depths, mask, None, intrinsics, base_camera), *views)
    for view in views:
        fx, fy, cx, cy = view.intrinsics
        K = o3c.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], o3c.float64)
        E = o3c.Tensor(np.linalg.inv(view.base_camera), o3c.float64)  # extrinsic = camera <- base
        color = o3d.t.geometry.Image(o3c.Tensor(view.rgb.astype(np.float32) / 255))
        for depth in view.depths:
            image = o3d.t.geometry.Image(o3c.Tensor(np.where(view.mask & ~gripper(depth), depth, 0)
                                                    .astype(np.float32)))
            blocks = grid.compute_unique_block_coordinates(image, K, E, depth_scale=1.0, depth_max=3.0,
                                                           trunc_voxel_multiplier=5.0)
            grid.integrate(blocks, image, color, K, E, depth_scale=1.0, depth_max=3.0, trunc_voxel_multiplier=5.0)
    cloud = grid.extract_point_cloud(weight_threshold=0.5 * min(len(view.depths) for view in views)).to_legacy()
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
    return TF.pixel_to_camera(u, v, depth[v, u], intrinsics) @ base_camera[:3, :3].T + base_camera[:3, 3]


def mark(cloud, result, poses, outlines):
    """Add the searched heatmap points (small white spheres; M2T2: its contact pairs, joined by a white line), a
    completion backend's completed cloud (light blue), and per grasp pose a sphere at its grasp point plus the hand's
    collision geometry at the pose (outlines, points per pose), in its rank color (rank 1 largest)."""
    def sphere(center, radius, color, count):
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius).translate(np.asarray(center, dtype=np.float64))
        return mesh.sample_points_uniformly(count).paint_uniform_color(color)

    completed = getattr(result, 'completed', None)
    if completed is not None:
        cloud += o3d.geometry.PointCloud(o3d.utility.Vector3dVector(completed.astype(float))).paint_uniform_color(
            (0.55, 0.75, 1.0))

    for index in result.grasps if result.pairs is None else result.pairs.ravel():
        cloud += sphere(result.points[index], 0.003, (1, 1, 1), 150)
    for i, j in [] if result.pairs is None else result.pairs:  # contact pairs (M2T2): a white line between the two
        line = result.points[i] + np.linspace(0, 1, 30)[:, None] * (result.points[j] - result.points[i])
        cloud += o3d.geometry.PointCloud(o3d.utility.Vector3dVector(line.astype(float))).paint_uniform_color((1, 1, 1))
    for rank, (pose, outline) in enumerate(zip(poses, outlines)):
        color = RANKS[rank % len(RANKS)][1]
        cloud += sphere(pose.point, max(0.006 - 0.001 * rank, 0.003), color, 400)
        cloud += o3d.geometry.PointCloud(o3d.utility.Vector3dVector(outline)).paint_uniform_color(color)
    return cloud


def describe(result, poses):
    """One line per grasp pose (mean heat order): rank, marker color, the centroid's mean heat, grasp centroid,
    grasp center (middle of the closed pads: mm toward the camera, mm along the closing axis from the centroid), TCP
    (base, m), approach and closing axes, opening, closing across the major axis (1 = perpendicular), clearance to the
    other surfaces, largest joint move to the pre-grasp pose and orientation score."""
    if not poses:
        return ['  no reachable grasp pose at the grasp centroids']
    lines = []
    for rank, pose in enumerate(poses):
        (x, y, z), a, c, terms = pose.tcp[:3, 3], pose.tcp[:3, 2], pose.tcp[:3, 1], pose.terms
        (px, py, pz), shift = pose.point, (pose.center - pose.point) @ c * 1e3
        source = f'{terms.get("backend", "grasp")} #{terms.get("rank", rank + 1)} {terms.get("mode", "body")}'
        eligible = (' [pre-grasp observation only]' if terms.get('observation_only') else
                    '' if terms.get('pick_allowed', True) else ' [display only: wide-object policy]')
        lines.append(f'  {rank + 1} {RANKS[rank % len(RANKS)][0]:<7} {source}{eligible} '
                     f'heat {terms["heat"]:.3f} | centroid ({px:+.3f}, '
                     f'{py:+.3f}, {pz:+.3f}) m, center {terms["offset"] * 1e3:.0f} mm to camera {shift:+.0f} mm across '
                     f'| TCP ({x:+.3f}, {y:+.3f}, {z:+.3f}) m '
                     f'| approach ({a[0]:+.2f}, {a[1]:+.2f}, {a[2]:+.2f}) | closing ({c[0]:+.2f}, {c[1]:+.2f}, '
                     f'{c[2]:+.2f}) | open {pose.gap * 1e3:.0f} mm | across {terms["axis"]:.2f} '
                     f'| clear {terms["clear"] * 1e3:.0f} mm | joints {np.degrees(terms["joint"]):.0f} deg '
                     f'| score {pose.score:.3f}')
    return lines


def pick_key(pose):
    """Compare model-local rank first, then geometry; raw model heats are not calibrated against one another."""
    if pose.terms.get('global_score'):
        return -pose.terms['profile_priority'], pose.score, -pose.terms['current_joint_travel']
    return -pose.terms.get('rank', 1), pose.score - pose.terms['heat']


def look_at(position, center, base_camera):
    """Camera pose (4x4 base <- optical) at position with its optical axis on center, upright (image up = base +z on
    the image plane, so the camera mount stays above the gripper; base_camera's roll only when looking straight up or
    down)."""
    z = (center - position) / np.linalg.norm(center - position)
    y = (UP @ z) * z - UP  # image down = base -z on the image plane
    if np.linalg.norm(y) < 1e-3:
        y = base_camera[:3, 1] - (base_camera[:3, 1] @ z) * z
    y /= np.linalg.norm(y)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    pose[:3, 3] = position
    return pose


def approach_view(points, base_camera, intrinsics, fill=FILL, near=NEAR, fit_all=False):
    """Stage 1: camera pose (4x4 base <- optical) looking at the middle of the target points (base frame, m) from
    the current camera's side, upright (look_at), as close as every point still within `fill` of the half field of
    view allows, but not closer than `near` and not farther than now. Returns (pose, middle).
    A point r from the middle sits at (r.x, r.y, d + r.z) from a camera d away, so it fits when
    |r.x| <= fill * cx / fx * (d + r.z), and likewise for y. vision/bridge.py backs off from it when no IK solution
    has a clear path. fit_all preserves every supplied bound corner and permits a farther view when needed."""
    fx, fy, cx, cy = intrinsics
    low, high = (points.min(0), points.max(0)) if fit_all else np.percentile(points, (2, 98), axis=0)
    points = np.clip(points, low, high)
    center, camera = (low + high) / 2, base_camera[:3, 3]
    pose = look_at(camera, center, base_camera)
    x, y, z = pose[:3, :3].T
    r = points - center
    fit = max((np.abs(r @ x) * fx / (fill * cx) - r @ z).max(), (np.abs(r @ y) * fy / (fill * cy) - r @ z).max())
    distance = max(fit, near) if fit_all else min(max(fit, near), np.linalg.norm(center - camera))
    pose[:3, 3] = center - distance * z
    return pose, center


def orbit_views(center, base_camera, yaw=ORBIT_YAW, pitch=ORBIT_PITCH):
    """Extra views of an identified target: [(name, camera pose 4x4 base <- optical)] with the camera swung about the
    target center at its current distance (by yaw about base z, by pitch about the horizontal axis across the view,
    + = up), each looking at the center, upright, in visiting order around it (yaw+, pitch+, yaw-, pitch-)."""
    offset = base_camera[:3, 3] - center
    across = np.cross(offset, UP)
    across /= np.linalg.norm(across)
    views = []
    for name, axis, angle in (('yaw+', UP, yaw), ('pitch+', across, pitch), ('yaw-', UP, -yaw),
                              ('pitch-', across, -pitch)):
        if angle:  # Rodrigues rotation of the offset about the unit axis
            moved = (offset * np.cos(angle) + np.cross(axis, offset) * np.sin(angle)
                     + axis * (axis @ offset) * (1 - np.cos(angle)))
            views.append((f'{name[:-1]}{np.degrees(angle):+.0f}', look_at(center + moved, center, base_camera)))
    return views


class GraspSelector:
    """Stage 2 (and the offline run): per object mask, TSDF-fuse still RGB-D frames (gripper removed) into a base-frame
    cloud and take each backend's top `positions` heatmap grasp points; vision/planning.py then chooses up to top_k
    gripper poses per model among them in one planning scene of every surface the frames measured (plus `far`, an earlier wider
    view). Each cloud with its poses goes to <output>/<label>.ply (default pointcloud/<backend>/grasp/, cleared
    first)."""

    def __init__(self, top_k, positions=POSITIONS, voxel=0.002, backend='dino', approach_cone='shelf',
                 shelf_normal=None, **options):
        self.voxel, self.gripper, self.tf = voxel, GripperMask(), TF()
        self.backend = backend
        self.pipeline = create_pipeline(positions, np.zeros(3), backend, **options)
        self.planner = GraspPlanner(self.tf, top_k, approach_cone, shelf_normal)
        if backend == 'mesh':
            from vision.mesh_grasp import MeshGraspPlanner
            self.planner = MeshGraspPlanner(self.tf, top_k, self.pipeline.config, shelf_normal)
        self.live = OUTPUT / backend / 'grasp'

    def __call__(self, rgb, depths, masks, labels, intrinsics, joints, far=None, output=None, ownership_masks=None,
                 observe_only=False, views=None):
        """{label: (AffordanceResult, [GraspPose], planning s, candidate stats)} of the objects with enough fused
        points; far = (base-frame points, camera position) of an earlier view. ownership_masks optionally keeps the
        full predicted object masks before ROI erosion so target silhouettes are not background obstacles.
        observe_only checks the transit to pre-grasp; returned poses cannot be selected for picking. views optionally
        gives per object its extra views ([View], orbit_views): fused into its cloud, handed to a completion backend
        and added to the planning scene."""
        base_camera = self.tf.base_camera(joints)
        camera = base_camera[:3, 3]
        self.pipeline.processor.camera = camera  # normals face the camera
        if output is None:
            output = self.live
            output.mkdir(parents=True, exist_ok=True)
            for old in output.glob('*.ply'):
                old.unlink()
            if self.backend == 'mesh':
                for old in output.glob('*.json'):
                    old.unlink()
        output.mkdir(parents=True, exist_ok=True)
        objects = []
        ownership_masks = masks if ownership_masks is None else ownership_masks
        views = [()] * len(labels) if views is None else views
        for label, mask, ownership, extra in zip(labels, masks, ownership_masks, views):
            cloud = fuse(rgb, depths, mask, self.gripper, intrinsics, base_camera, self.voxel, extra)
            if len(cloud.points) < MIN_POINTS:
                continue
            if hasattr(self.pipeline, 'view'):  # image heatmaps and Contact-GraspNet's optical-frame conversion
                self.pipeline.view = rgb, mask, intrinsics, base_camera
            if hasattr(self.pipeline, 'depths'):  # RGB-D completion (octmae): the still frames, the target's full mask
                self.pipeline.depths, self.pipeline.ownership, self.pipeline.views = depths, ownership, extra
            try:
                objects.append((label, cloud, self.pipeline(np.asarray(cloud.points)), ownership, extra))
            except ValueError as error:  # nothing left after the outlier removal
                if self.backend == 'mesh':
                    print(f'{label}: mesh registration skipped: {error}', flush=True)
                continue
        if not objects:
            return {}
        surfaces = measured(depths, self.gripper, intrinsics, base_camera)
        own = [np.concatenate([measured(depths, self.gripper, intrinsics, base_camera, region=mask)]
                              + [measured(v.depths, self.gripper, v.intrinsics, v.base_camera, region=v.ownership)
                                 for v in extra]) for *_, mask, extra in objects]
        others = [(measured(v.depths, self.gripper, v.intrinsics, v.base_camera, region=~v.ownership),
                   v.base_camera[:3, 3]) for *_, extra in objects for v in extra]
        if self.backend == 'mesh':
            from vision.mesh_grasp import mesh_scene
            scene = mesh_scene(surfaces, camera, objects, own, far, others)
        else:
            scene = PlanningScene(scene_clouds(surfaces, camera, [np.asarray(c.points) for _, c, *_ in objects], far, own,
                                              round_ownership=self.planner.cone == 'shelf', views=others))
        results = {}
        for owner, (label, cloud, result, *_) in enumerate(objects):
            clock = time.perf_counter()
            target = np.asarray(cloud.points)
            outputs = result.backends or {self.backend: result}
            width = self.planner.central_width(target, camera)
            wide = width is not None and width > self.planner.usable_gap
            geal_top = wide and 'geal' in outputs
            poses, stats = [], dict(central_width_m=width, usable_gap_m=float(self.planner.usable_gap),
                                    fused_points=len(target), heatmap_points=len(result.points),
                                    policy='geal_top' if geal_top else 'body',
                                    collision_policy='other_objects_and_measured_environment')
            if self.backend == 'geometric':
                stats.update(policy='geometric_top_middle', geometric_fit=result.fit,
                             centroid_points={c.mode: c.point.tolist() for c in result.centroids})
            if self.backend == 'octmae':
                stats.update(policy='octmae_center_top_nearest_joints', completion=result.fit,
                             centroid_points={c.mode: c.point.tolist() for c in result.centroids})
            if self.backend == 'mesh':
                stats.update(policy='mesh_library_registration_global_score', registration=result.fit,
                             collision_policy='registered_meshes_and_unassigned_measured_environment')
            for name, prediction in outputs.items():
                top = wide and name == 'geal'
                planned = self.planner(scene, prediction, owner, target, camera, joints, top=top, observe_only=observe_only)
                if name == 'mesh':
                    stats['candidates'] = self.planner.audit
                    for record in self.planner.audit:
                        record.update(instance_id=label, asset=prediction.asset.key,
                                      shape_class=prediction.asset.shape_class)
                    record = dict(label=label, registration=result.fit, candidates=self.planner.audit)
                    (output / f'{label}.json').write_text(json.dumps(record, indent=2))
                    o3d.io.write_point_cloud(str(output / f'{label}_registered.ply'),
                                            o3d.geometry.PointCloud(o3d.utility.Vector3dVector(result.model_points)))
                if name == 'geometric':
                    planned.sort(key=lambda pose: pose.score, reverse=True)
                if name == 'octmae':  # rank 1 (picked) = the smallest joint change from the current pose
                    planned.sort(key=lambda pose: pose.terms['joint'])
                for rank, pose in enumerate(planned, 1):
                    pose.terms.update(backend=name, rank=rank, mode=pose.terms.get('centroid_mode', 'top_seam' if top else 'body'),
                                      pick_allowed=not observe_only and (not geal_top or name == 'geal'), central_width_m=width)
                poses.extend(planned)
                stats.update({f'{name}/{key}': value for key, value in self.planner.stats.items()})
                stats[f'{name}/returned'] = len(planned)
            if result.backends:
                offset, indices = 0, []
                for prediction in outputs.values():
                    indices.append(prediction.grasps + offset)
                    offset += len(prediction.points)
                result.grasps = np.concatenate(indices)
            seconds = time.perf_counter() - clock
            outlines = []
            for pose in poses:
                scene.open(pose.gap)
                outlines.append(scene.outline(pose.tcp))
            o3d.io.write_point_cloud(str(output / f'{label}.ply'), mark(cloud, result, poses, outlines))
            width_text = 'unknown' if width is None else f'{width * 1e3:.0f} mm'
            counts = ', '.join(f'{name} {stats[f"{name}/returned"]}/{self.planner.top_k}' for name in outputs)
            print(f'{label}: center width {width_text}, usable opening {self.planner.usable_gap * 1e3:.0f} mm, '
                  f'policy {stats["policy"]}; {counts}', flush=True)
            results[label] = (result, poses, seconds, stats)
        return results


def create_parser():
    parser = argparse.ArgumentParser(
        description='Top-k gripper poses per object kind seen from a pose in configs/<robot>/pose.json, saved as '
                    'pointcloud/<backend>/<kind>.ply (TSDF-fused RGB-D object cloud + poses in rank colors).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    selected.add_argument(parser)
    parser.add_argument('--top_k', '--top-k', type=int, default=3, help='Gripper poses per model per object (default: DINOv3 3).')
    add_backend_arguments(parser)
    parser.add_argument('--pose', default='scan_pose', help='Arm pose name in configs/<robot>/pose.json.')
    parser.add_argument('--object', nargs='+', help='Object kinds to run, e.g. coca_cola pepero (default: all visible).')
    parser.add_argument('--frames', type=int, default=10, help='RGB-D frames of the still scene fused per object.')
    parser.add_argument('--voxel', type=float, default=0.002,
                        help='TSDF voxel (m) of the fused cloud (the backends then downsample to 5.5 mm).')
    parser.add_argument('--seed', type=int, default=0, help='Depth noise seed.')
    parser.add_argument('--show', action='store_true', help='Open each saved cloud in Open3D from the camera view.')
    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()
    if args.top_k < 1 or args.positions < 1 or args.frames < 1 or args.voxel <= 0:
        parser.error('--top_k, --positions and --frames must be at least 1, --voxel positive.')
    rgb, depths, body, intrinsics, joints, model = scan(args.pose, args.frames, args.seed)
    objects = pick_objects(model, body)
    if args.object:
        missing = sorted(set(args.object) - set(objects))
        if missing:
            parser.error(f'not visible from {args.pose}: {", ".join(missing)} (visible: {", ".join(objects)})')
        objects = {kind: objects[kind] for kind in args.object}
    selector = GraspSelector(args.top_k, args.positions, args.voxel, args.grasp_backend, **backend_options(args))
    base_camera, output = TF().base_camera(joints), OUTPUT / args.grasp_backend
    print(f'Pose {args.pose}: camera (base) {base_camera[:3, 3].round(3).tolist()} m | {len(objects)} object kinds '
          f'| {args.frames} frames | backend {args.grasp_backend} | device {selector.pipeline.device}', flush=True)
    results = selector(rgb, depths, [mask for _, mask in objects.values()], list(objects), intrinsics, joints,
                       output=output)
    for kind, (name, mask) in objects.items():
        if kind not in results:
            print(f'{kind} ({name}): skipped, too few fused points', flush=True)
            continue
        result, poses, seconds, stats = results[kind]
        path = output / f'{kind}.ply'
        print(f'{kind} ({name}): {int(mask.sum())} px -> {len(result.points)} points, {result.regions} region(s), '
              f'heatmap {sum(result.latency.values()) / 1e3:.1f} s, poses {seconds:.1f} s -> {path.relative_to(ROOT)}',
              flush=True)
        print('\n'.join(describe(result, poses)), flush=True)
        if not poses:
            print(f'  candidates: {stats}', flush=True)
        if args.show:
            cloud = o3d.io.read_point_cloud(str(path))
            o3d.visualization.draw_geometries([cloud], window_name=f'{kind} grasp poses', lookat=cloud.get_center(),
                                              front=-base_camera[:3, 2], up=-base_camera[:3, 1], zoom=0.6)


if __name__ == '__main__':
    main()
