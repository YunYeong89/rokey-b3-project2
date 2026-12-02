"""OctMAE (Iwase et al., ECCV 2024; TRI-ML/OctMAE): zero-shot completion of a masked object's full geometry,
hidden back included, from one RGB-D image, and the grasp backend built on it (grasp.py --grasp-backend octmae).

Port for CPU / CUDA / MPS without CUDA extensions (octmae/nets, octmae/vot.py; details in vision_with_ur5e LOG
2026-12-01). ocnn 2.2.2 (pure PyTorch octree ops, MIT) is vendored in ./ocnn, so the image needs no new package.
Input as the authors' evaluation loader: 640 x 480 RGB normalized with CLIP mean / std, depth in mm, the object's
mask restricted to depth > 10 mm, and the intrinsics; a 32^3 grid of 40 mm cells in front of the nearest point,
refined to 2.5 mm leaves. Weights: checkpoints/octmae.ckpt (authors' release, CC BY-NC 4.0: non-commercial use),
downloaded from CHECKPOINT_URL on first use when missing.

CompletionPipeline: only the target's own mask goes in; the completed cloud (robot base frame) gives two query
points, its 3D center (middle of its 1-99 percentile box) and its top center (middle of the top TOP_BAND, at the
top height). planning.py places the RG2 collision geometry at each over all orientations of an approach cone
against the completed surface and keeps the collision-free reachable pose nearest the current joints.
"""
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import urllib.request

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import Delaunay, QhullError, cKDTree  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))  # vendored `ocnn` and the upstream package `octmae`
from ocnn.octree import Points  # noqa: E402
from octmae.nets.model import OctMAE  # noqa: E402
from octmae.nets.utils import get_xyz_from_octree  # noqa: E402
from octmae.utils.misc import get_camera_rays, normalize_pts, unnormalize_pts  # noqa: E402

CONFIG = HERE / 'config.yaml'
CHECKPOINT = HERE / 'checkpoints' / 'octmae.ckpt'
CHECKPOINT_URL = 'https://s3.amazonaws.com/tri-ml-public.s3.amazonaws.com/github/octmae/octmae.ckpt'
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)  # training transform (CLIP statistics)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
MIN_DEPTH = 10.0       # mm, the loader's mask & (depth > 10)
BOX = (1, 99)          # percentiles of the completed cloud taken as its box (a few stray leaves)
TOP_BAND = 0.005       # m below the box top whose points give the top center
SURFACE_VOXEL = 0.003  # m, completed surface handed to the planner as contact geometry
SOLID_VOXEL = 0.004    # m, grid of the completed volume (the target's solid between the pads)
CARVE = .01           # m: observed free-space tolerance
CARVE_PX = 3          # px: depth minimum-filter radius at silhouettes
MERGE_VOXEL = .0025   # m: one contribution per completion leaf
VOTE = .005           # m: support by another completion or measured surface
MIN_COMPLETED = 50     # completed points below which the target is skipped
UP = np.array([0., 0., 1.])


def select_device(device='auto'):
    if device != 'auto':
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def intrinsic_matrix(fx, fy, cx, cy):
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]], np.float32)


class Completion:
    """OctMAE with the released weights: (RGB, depth m, object mask, K) -> completed surface in the camera frame."""

    def __init__(self, device='auto', checkpoint=CHECKPOINT):
        checkpoint = Path(checkpoint)
        if not checkpoint.exists():
            print(f'OctMAE checkpoint missing; downloading {CHECKPOINT_URL} -> {checkpoint}', flush=True)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(CHECKPOINT_URL, checkpoint.with_suffix('.part'))
            checkpoint.with_suffix('.part').rename(checkpoint)
        self.config = SimpleNamespace(**yaml.safe_load(CONFIG.read_text()))
        self.device = select_device(device)
        self.model = OctMAE(self.config)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = {k.removeprefix('model.'): v for k, v in state.get('state_dict', state).items()}
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.size = (self.config.img_height, self.config.img_width)

    def batch(self, rgb, depth, mask, K):
        """The model's input tuple (rgb, mask, depth, [points], [None], K, z_min, [name]) for one image."""
        if rgb.shape[:2] != self.size or depth.shape != self.size or mask.shape != self.size:
            raise ValueError(f'OctMAE takes {self.size[1]}x{self.size[0]} RGB, depth and mask images')
        grid, res = self.config.grid_size, 1 << self.config.min_lod
        depth = np.nan_to_num(np.asarray(depth, np.float32) * 1000.0).astype(np.float32)  # m -> mm
        mask = np.asarray(mask, bool) & (depth > MIN_DEPTH)
        if not mask.any():
            raise ValueError('No masked pixel with depth')
        K = np.asarray(K, np.float32)
        points = torch.from_numpy((get_camera_rays(K, self.size) * depth[:, :, None])[mask].astype(np.float32))
        z_min = (torch.min(points[:, 2]) // grid) * grid - 5 * grid
        points_in = Points(normalize_pts(points.reshape(-1, 3), z_min, grid, res))
        points_in.clip()
        image = (np.asarray(rgb, np.float32)[..., :3] / 255.0 - MEAN) / STD
        d = self.device
        return (torch.from_numpy(image).permute(2, 0, 1)[None].to(d), torch.from_numpy(mask)[None].to(d),
                torch.from_numpy(depth)[None].to(d), [points_in.to(d)], [None], torch.from_numpy(K)[None].to(d),
                z_min[None].to(d), ['input'])

    @torch.no_grad()
    def __call__(self, rgb, depth, mask, K):
        """rgb (480, 640, 3) uint8, depth (480, 640) m (0 = no data), mask (480, 640) bool, K (3, 3) ->
        dict(points (N, 3) m and normals (N, 3) of the completed surface, camera frame; seconds)."""
        start = time.perf_counter()
        batch = self.batch(rgb, depth, mask, K)
        octree = self.model(batch)['octrees_out']
        lod, grid, res = self.config.max_lod, self.config.grid_size, 1 << self.config.min_lod
        xyz = unnormalize_pts(get_xyz_from_octree(octree, lod, True), batch[6][0], grid, res)
        normals = octree.normals[lod]
        surface = xyz - normals * octree.features[lod][:, :1]
        return dict(points=surface.float().cpu().numpy() / 1000.0, normals=normals.float().cpu().numpy(),
                    seconds=time.perf_counter() - start)


@dataclass
class Centroid:
    """A query point for planning.py: 'center' (side entry) or 'top' (entry from above with top insertion)."""
    point: np.ndarray
    mode: str
    size: float     # m, smaller horizontal extent of the completed box
    height: float   # m, completed height
    shape: str = 'completed'
    heat: float = 0.5
    axis: np.ndarray = field(default_factory=lambda: UP.copy())


@dataclass
class CompletionResult:
    points: np.ndarray        # measured points + the two query points (grasps index those)
    normals: np.ndarray
    affordance: np.ndarray
    grasps: np.ndarray
    regions: int
    latency: dict
    centroids: list
    solid_points: np.ndarray  # completed volume: the target between the pads
    model_points: np.ndarray  # completed surface + measured points: contact geometry
    model_normals: np.ndarray
    fit: dict
    completed: np.ndarray = None


def voxel_mean(points, size):
    _, index, counts = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_inverse=True,
                                 return_counts=True)
    index = index.reshape(-1)
    return np.column_stack([np.bincount(index, points[:, i]) / counts for i in range(points.shape[1])])


def measured_surface(points, camera, voxel=.0015):
    """Measured points: 1.5 mm voxel means without density outliers, with local normals facing the camera."""
    points = voxel_mean(np.asarray(points, float)[np.isfinite(points).all(1)], voxel)
    if len(points) < 12:
        raise ValueError('Too few measured target points')
    distances, _ = cKDTree(points).query(points, k=min(12, len(points)))
    density = distances[:, 1:].mean(1)
    median = np.median(density)
    points = points[density <= median + 4.5 * max(1.4826 * np.median(abs(density - median)), voxel / 2)]
    _, indices = cKDTree(points).query(points, k=min(20, len(points)))
    near = points[indices] - points[indices].mean(1, keepdims=True)
    normals = np.linalg.eigh(np.einsum('nki,nkj->nij', near, near) / near.shape[1])[1][:, :, 0]
    return points, normals * np.where(((np.asarray(camera) - points) * normals).sum(1) >= 0, 1., -1.)[:, None]


def median_depth(depths):
    """Per-pixel median of the still depth frames (m), 0 where no frame has data."""
    stack = np.asarray(depths, np.float32)
    return np.ma.median(np.ma.masked_where(~np.isfinite(stack) | (stack <= 0), stack), axis=0).filled(0).astype(np.float32)


def carve(points, views):
    """Mask of the points (base frame) no view saw through: a point projecting into a view in front of its measured
    depth (minimum over CARVE_PX, no-data pixels excluded) by more than CARVE lies in space that view saw free.
    views: [(depth (H, W) m, intrinsics (fx, fy, cx, cy), base <- optical)]."""
    keep = np.ones(len(points), bool)
    kernel = np.ones((2 * CARVE_PX + 1, 2 * CARVE_PX + 1), np.uint8)
    for depth, (fx, fy, cx, cy), base_camera in views:
        nearest = cv2.erode(np.where(depth > 0, depth, np.inf).astype(np.float32), kernel)
        camera = (points - base_camera[:3, 3]) @ base_camera[:3, :3]
        z = camera[:, 2]
        front = z > 0.05
        u = np.full(len(points), -1)
        v = np.full(len(points), -1)
        u[front] = np.round(camera[front, 0] / z[front] * fx + cx)
        v[front] = np.round(camera[front, 1] / z[front] * fy + cy)
        inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        seen = nearest[v[inside], u[inside]]
        free = np.zeros(len(points), bool)
        free[inside] = np.isfinite(seen) & (z[inside] < seen - CARVE)
        keep &= ~free
    return keep


def agreed(clouds, measured):
    """Per point of the views' completions (concatenated): whether another view's completion or the measured cloud
    lies within VOTE. A part only one view completed and no view measured is that view's guess alone (e.g. a bulge
    into the hidden space behind a neighbor); a part one view newly measured keeps its completion."""
    trees = [cKDTree(cloud) for cloud in clouds]
    seen = cKDTree(measured)
    near = []
    for i, cloud in enumerate(clouds):
        support = seen.query(cloud, distance_upper_bound=VOTE)[0] < VOTE
        for j, tree in enumerate(trees):
            if j != i:
                support |= tree.query(cloud, distance_upper_bound=VOTE)[0] < VOTE
        near.append(support)
    return np.concatenate(near)


def outward_normals(points, center, k=16):
    """Unit normals (smallest local principal axis of k neighbors) pointing away from the center."""
    _, index = cKDTree(points).query(points, k=min(k, len(points)))
    near = points[index] - points[index].mean(1, keepdims=True)
    normals = np.linalg.eigh(np.einsum('nki,nkj->nij', near, near))[1][:, :, 0]
    return normals * np.where(((points - center) * normals).sum(1) >= 0, 1., -1.)[:, None]


def solid(points, step=SOLID_VOXEL):
    """Grid points inside the convex hull of a cloud; the cloud itself when it is flat (no volume)."""
    low, high = points.min(0), points.max(0)
    axes = [np.arange(lo + step / 2, hi, step) for lo, hi in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    try:
        inside = grid[Delaunay(points).find_simplex(grid) >= 0]
    except QhullError:
        return points
    return np.vstack([inside, points]) if len(inside) else points


class CompletionPipeline:
    """Grasp backend. GraspEngine sets view = (RGB, planning mask, intrinsics, base <- camera), depths (the still
    frames) and ownership (the target's full mask) before each call with the target's TSDF-fused cloud."""

    def __init__(self, args):
        self.processor = SimpleNamespace(camera=np.asarray(args.camera, float))
        self.completion = Completion(getattr(args, 'device', 'auto'))
        self.device = f'{self.completion.device} (OctMAE)'
        self.view = self.depths = self.ownership = None
        self.views = ()
        self.complete_primary = True

    def complete(self, views, measured, observations=()):
        clouds, observed, seconds = [], list(observations), 0.
        for rgb, depths, mask, intrinsics, base_camera in views:
            depth = median_depth(depths)
            out = self.completion(rgb, depth, mask, intrinsic_matrix(*intrinsics))
            clouds.append(out['points'] @ base_camera[:3, :3].T + base_camera[:3, 3])
            observed.append((depth, intrinsics, base_camera))
            seconds += out['seconds']
        completed = np.concatenate(clouds)
        if len(views) == 1 and not observations:
            return completed, seconds, 0
        keep = carve(completed, observed)
        if len(clouds) > 1:
            keep &= agreed(clouds, measured)
        return voxel_mean(completed[keep], MERGE_VOXEL), seconds, int((~keep).sum())

    def __call__(self, input_points):
        start = time.perf_counter()
        rgb, mask, intrinsics, base_camera = self.view
        mask = mask if self.ownership is None else self.ownership
        primary = (rgb, self.depths, mask, intrinsics, base_camera)
        views = [(v.rgb, v.depths, v.ownership, v.intrinsics, v.base_camera) for v in self.views]
        observations = []
        if self.complete_primary or not views:
            views.insert(0, primary)
        else:
            # Close pre-grasp depth contributes measurements/free-space evidence,
            # never another correlated completion extending into the rear object.
            observations.append((median_depth(self.depths), intrinsics, base_camera))
        completed, seconds, removed = self.complete(views, np.asarray(input_points), observations)
        if len(completed) < MIN_COMPLETED:
            raise ValueError('OctMAE completed too few points')
        low, high = np.percentile(completed, BOX, axis=0)
        center = (low + high) / 2
        band = completed[completed[:, 2] >= high[2] - TOP_BAND, :2]
        top = np.r_[(np.percentile(band, BOX[0], axis=0) + np.percentile(band, BOX[1], axis=0)) / 2, high[2]]
        points, normals = measured_surface(input_points, self.processor.camera)
        surface = voxel_mean(completed, SURFACE_VOXEL)
        size = high - low
        width, height = float(min(size[0], size[1])), float(size[2])
        fit = dict(shape='completed', depth_prior=None, selection='nearest', center=center.tolist(),
                   top=top.tolist(), size_m=size.tolist(), completed_points=len(completed),
                   measured_points=len(points), views=len(views), removed_points=removed,
                   primary_completed=bool(self.complete_primary or not self.views))
        return CompletionResult(
            np.vstack([points, center, top]).astype(np.float32), np.vstack([normals, -UP, UP]).astype(np.float32),
            np.zeros(len(points) + 2), np.array([len(points), len(points) + 1]), 0,
            {'completion_ms': seconds * 1000, 'geometry_ms': (time.perf_counter() - start - seconds) * 1000},
            [Centroid(center, 'center', width, height), Centroid(top, 'top', width, height)], solid(surface),
            np.vstack([surface, points]), np.vstack([outward_normals(surface, center), normals]), fit, completed)
