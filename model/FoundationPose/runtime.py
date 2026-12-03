"""FoundationPose official networks on CUDA/MPS/CPU, with Open3D CPU ray rendering.

The upstream network definitions and checkpoints are unchanged. CUDA rasterization,
depth filtering and crop preprocessing are replaced with CPU implementations.
This portable runtime is not a bit-identical upstream CUDA runtime.
No nvdiffrast, kaolin, NVCC or custom CUDA extension is required.
"""
import ast
import math
from pathlib import Path
import time

import cv2
import numpy as np
import open3d as o3d
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent


def load_networks(root, weights, device):
    """Load only architecture definitions, bypassing upstream CUDA utility imports."""
    scope = dict(torch=torch, nn=nn, F=F, np=np, math=math)
    for name in ('network_modules.py', 'refine_network.py', 'score_network.py'):
        path = root/'learning/models'/name
        tree = ast.parse(path.read_text(), filename=str(path))
        definitions = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), scope)
    models = []
    for folder, name in (('2023-10-28-18-33-37', 'RefineNet'), ('2024-01-11-20-02-45', 'ScoreNetMultiPair')):
        config = OmegaConf.load(weights/folder/'config.yml')
        network = scope[name](cfg=config, c_in=config.c_in)
        checkpoint = torch.load(weights/folder/'model_best.pth', map_location='cpu', weights_only=True)
        network.load_state_dict(checkpoint.get('model', checkpoint), strict=True)
        network.to(device).eval()
        models.append((network, config))
    return models


def rotation_grid():
    """Upstream 42 icosphere views x six rolls, with CPU angular deduplication."""
    views = np.load(ROOT/'rotation_views.npy', allow_pickle=False)
    rotations = []
    for position in views:
        z = -position/np.linalg.norm(position)
        x = np.cross([0, 0, 1], z)
        x = x/np.linalg.norm(x) if np.linalg.norm(x) > 1e-8 else np.array([1., 0, 0])
        y = np.cross(z, x)
        camera = np.column_stack((x, y, z))
        for roll in range(0, 360, 60):
            rotation = (camera@Rotation.from_euler('z', roll, degrees=True).as_matrix()).T
            if all(Rotation.from_matrix(previous.T@rotation).magnitude() >= np.radians(30)-1e-6
                   for previous in rotations):
                rotations.append(rotation)
    return np.array(rotations)


class MeshRenderer:
    """Render centered canonical metric triangles, preserving optical-camera XYZ."""
    def __init__(self, parts):
        mesh = o3d.geometry.TriangleMesh()
        for vertices, faces in parts:
            mesh += o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                             o3d.utility.Vector3iVector(faces))
        mesh.compute_vertex_normals()
        self.vertices = np.asarray(mesh.vertices)
        self.faces = np.asarray(mesh.triangles)
        self.normals = np.asarray(mesh.vertex_normals)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        subset = self.vertices[::max(1, len(self.vertices)//1500)]
        self.diameter = float(pdist(subset).max())

    def render(self, poses, intrinsics, height, width, transforms=None):
        fx, fy, cx, cy = np.asarray(intrinsics)
        v, u = np.mgrid[:height, :width]
        rays, directions = [], []
        for index, pose in enumerate(poses):
            tf = np.eye(3) if transforms is None else transforms[index]
            # Pixel-center rays in the original calibrated optical camera.
            pixels = np.stack((u, v, np.ones_like(u)), -1)@np.linalg.inv(tf).T
            direction = np.stack(((pixels[..., 0]-cx)/fx, (pixels[..., 1]-cy)/fy, np.ones_like(u)), -1)
            origin = -pose[:3, 3]@pose[:3, :3]
            rays.append(np.concatenate((np.broadcast_to(origin, direction.shape), direction@pose[:3, :3]), -1))
            directions.append(direction)
        hits = self.scene.cast_rays(o3d.core.Tensor(np.asarray(rays, np.float32)))
        depth = hits['t_hit'].numpy()
        valid = np.isfinite(depth)&(depth > .001)
        depth[~valid] = 0
        xyz = np.asarray(directions, np.float32)*depth[..., None]
        triangle = hits['primitive_ids'].numpy().astype(np.int64)
        triangle[~valid] = 0
        uv = hits['primitive_uvs'].numpy()
        normals = self.normals[self.faces[triangle]]
        weights = np.stack((1-uv[..., 0]-uv[..., 1], uv[..., 0], uv[..., 1]), -1)
        normals = (normals*weights[..., None]).sum(-2)
        normals = np.einsum('bhwj,bkj->bhwk', normals, np.asarray(poses)[:, :3, :3])
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
        intensity = .5*(.8+.5*np.maximum(-normals[..., 2], 0))
        rgb = np.repeat(intensity[..., None], 3, axis=-1)*valid[..., None]
        return rgb.astype(np.float32), depth, xyz.astype(np.float32)


class FoundationPose:
    def __init__(self, root=ROOT, weights=None, batch_size=16, iterations=3, device='auto'):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.root, self.device = Path(root), torch.device(device)
        weights = Path(weights) if weights else self.root/'weights'
        if not (weights/'2023-10-28-18-33-37').is_dir():
            weights = weights/'no_diffusion'
        missing = [weights/folder/'model_best.pth' for folder in ('2023-10-28-18-33-37', '2024-01-11-20-02-45')
                   if not (weights/folder/'model_best.pth').is_file()]
        if missing:
            raise FileNotFoundError('FoundationPose weights missing: '+', '.join(map(str, missing))+
                                    '. Run model/FoundationPose/download_weights.py on the mounted host source.')
        start = time.perf_counter()
        (self.refiner, self.refine_cfg), (self.scorer, self.score_cfg) = load_networks(self.root, weights, self.device)
        self.synchronize()
        self.initialization_ms = (time.perf_counter()-start)*1000
        self.rotations = rotation_grid()
        self.batch_size, self.iterations = batch_size, iterations
        self.renderers = {}
        print(f'FoundationPose: official networks on {self.device}, CPU renderer, {len(self.rotations)} starts', flush=True)

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elif self.device.type == 'mps':
            torch.mps.synchronize()

    def batches(self, renderer, poses, rgb, depth, intrinsics, cfg, score=False):
        height, width = map(int, cfg.input_resize)
        fx, fy, cx, cy = intrinsics
        radius = renderer.diameter*float(cfg.crop_ratio)/2
        transformations = []
        for pose in poses:
            x, y, z = pose[:3, 3]
            u, v = x/z*fx+cx, y/z*fy+cy
            half = max(fx, fy)*radius/z
            left, right, top, bottom = np.round([u-half, u+half, v-half, v+half])
            transformations.append([[width/max(right-left, 1), 0, -left*width/max(right-left, 1)],
                                    [0, height/max(bottom-top, 1), -top*height/max(bottom-top, 1)], [0, 0, 1]])
        transformations = np.asarray(transformations)
        rendered, _, xyz_a = renderer.render(poses, intrinsics, height, width, transformations)
        v, u = np.mgrid[:depth.shape[0], :depth.shape[1]]
        xyz = np.stack(((u-cx)*depth/fx, (v-cy)*depth/fy, depth), -1).astype(np.float32)
        rgb_b = np.array([cv2.warpPerspective(rgb, tf, (width, height), flags=cv2.INTER_LINEAR)
                          for tf in transformations], np.float32)/255
        xyz_b = np.array([cv2.warpPerspective(xyz, tf, (width, height), flags=cv2.INTER_NEAREST)
                          for tf in transformations], np.float32)
        for array in (xyz_a, xyz_b):
            invalid = array[..., 2] < (.1 if score else .001)
            array -= poses[:, None, None, :3, 3]
            if cfg.normalize_xyz:
                array /= renderer.diameter/2
                array[invalid[..., None] | (abs(array) >= 2)] = 0
        a = np.concatenate((rendered, xyz_a), -1).transpose(0, 3, 1, 2).copy()
        b = np.concatenate((rgb_b, xyz_b), -1).transpose(0, 3, 1, 2).copy()
        return torch.from_numpy(a).to(self.device), torch.from_numpy(b).to(self.device)

    @torch.inference_mode()
    def register(self, asset, rgb, depth, intrinsics, mask, initial_pose=None, iterations=None):
        """Global registration, or local tracking from a previous camera-frame estimate."""
        start = time.perf_counter()
        renderer = self.renderers.setdefault(asset.key, MeshRenderer(asset.parts)) if asset.key not in self.renderers \
            else self.renderers[asset.key]
        depth = np.asarray(depth, np.float32).copy()
        valid = np.isfinite(depth)&(depth > .001)
        depth[~valid] = 0
        # CPU approximation of the upstream erosion/bilateral depth preprocessing.
        near = cv2.erode(np.where(valid, depth, np.float32(1e6)), np.ones((5, 5), np.uint8))
        depth[(depth-near) > .03] = 0
        depth = cv2.bilateralFilter(depth, 5, .01, 2)
        visible = mask.astype(bool)&(depth > .001)
        if visible.sum() < 12:
            raise ValueError('FoundationPose needs at least 12 valid masked depth pixels')
        v, u = np.nonzero(mask)
        fx, fy, cx, cy = intrinsics
        z = float(np.median(depth[visible]))
        center = np.array([((u.min()+u.max())/2-cx)/fx*z, ((v.min()+v.max())/2-cy)/fy*z, z])
        if initial_pose is None:
            poses = np.tile(np.eye(4), (len(self.rotations), 1, 1)).astype(np.float32)
            poses[:, :3, :3], poses[:, :3, 3] = self.rotations, center
        else:
            poses = np.array(initial_pose, np.float32, copy=True).reshape(1, 4, 4)
        count = self.iterations if iterations is None else iterations
        preprocessing_end = time.perf_counter()
        for iteration in range(count):
            for first in range(0, len(poses), self.batch_size):
                chunk = poses[first:first+self.batch_size]
                a, b = self.batches(renderer, chunk, rgb, depth, intrinsics, self.refine_cfg)
                output = self.refiner(a, b)
                translation = output['trans'].float().cpu().numpy()
                if self.refine_cfg.normalize_xyz:
                    translation *= renderer.diameter/2
                else:
                    translation = np.tanh(translation)*np.array(self.refine_cfg.trans_normalizer)
                rotation = np.tanh(output['rot'].float().cpu().numpy())*float(self.refine_cfg.rot_normalizer)
                # Upstream transposes PyTorch3D's SO(3) exponential before left multiplication.
                chunk[:, :3, :3] = Rotation.from_rotvec(-rotation).as_matrix()@chunk[:, :3, :3]
                chunk[:, :3, 3] += translation
            print(f'FoundationPose {asset.key}: refinement {iteration+1}/{count}', flush=True)
        refinement_end = time.perf_counter()
        # Preserve the scorer's global cross-hypothesis attention while batching its image encoder.
        features = []
        for first in range(0, len(poses), self.batch_size):
            a, b = self.batches(renderer, poses[first:first+self.batch_size], rgb, depth,
                                intrinsics, self.score_cfg, score=True)
            features.append(self.scorer.extract_feat(a, b))
        feature = torch.cat(features, 0)[None]
        ranked, _ = self.scorer.att_cross(feature, feature, feature)
        scores = self.scorer.linear(ranked).reshape(-1).float().cpu().numpy()
        self.synchronize()
        best = int(scores.argmax())
        return poses[best].astype(float), dict(registration_ms=(time.perf_counter()-start)*1000,
            preprocessing_ms=(preprocessing_end-start)*1000,
            refinement_ms=(refinement_end-preprocessing_end)*1000,
            scoring_ms=(time.perf_counter()-refinement_end)*1000,
            hypotheses=len(poses), iterations=count, neural_score=float(scores[best]),
            mode='global_registration' if initial_pose is None else 'local_tracking_from_previous_estimate',
            device=str(self.device), renderer='open3d_cpu', depth_preprocessing='opencv_cpu_approximation',
            upstream_cuda_equivalent=False)
