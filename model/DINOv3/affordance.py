"""DINOv3 grasp heat: body similarity x height-middle prior x side-facing prior.

Set pipeline.view = (RGB, predicted mask, intrinsics, base<-camera) before passing
its fused base-frame cloud. Returns points, normals, logits and spaced candidates;
vision_project.planning turns their sections into geometric gripper poses. The
checkpoint stays under this model's checkpoints directory and is not downloaded
or imported through OrbitGrasp.
"""
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

DINO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DINO_DIR))
from dinov3.hub.backbones import dinov3_vits16  # noqa: E402
from vision_project.grasp import AffordanceResult, PointCloudProcessor  # noqa: E402


CHECKPOINT = DINO_DIR / 'checkpoints' / 'dinov3_vits16_pretrain_lvd1689m-08c60483.pth'
SIZE = 448                  # px of the square crop: 28 x 28 patches of 16 px
PARTS = 3                   # feature clusters (parts) of the object
SIGMA = 0.25                # middle prior width, share of the major-axis extent
GRAY = (124, 116, 104)      # ImageNet mean color outside the mask


class DinoFeatures:
    """DINOv3 ViT-S/16 patch features of a masked target crop, sampled at pixels."""

    def __init__(self, device):
        self.device = device
        self.model = dinov3_vits16(pretrained=False).eval().to(device)
        self.model.load_state_dict(torch.load(CHECKPOINT, map_location='cpu', weights_only=True))
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, rgb, mask, pixels):
        """RGB (H, W, 3), target mask (H, W), pixels (N, 2) as (u, v) -> L2-normalized features (N, 384)."""
        rows, cols = np.nonzero(mask)
        side = max(np.ptp(cols), np.ptp(rows)) * 1.1 + 16
        x0, y0 = (cols.min() + cols.max() - side) / 2, (rows.min() + rows.max() - side) / 2
        scale = SIZE / side
        warp = np.float32([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
        image = np.where(mask[..., None], rgb, np.array(GRAY, np.uint8)).astype(np.uint8)
        crop = cv2.warpAffine(image, warp, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=GRAY)
        x = torch.from_numpy(crop).to(self.device).permute(2, 0, 1)[None].float() / 255
        tokens = self.model.forward_features((x - self.mean) / self.std)['x_norm_patchtokens'][0]
        grid = tokens.reshape(SIZE // 16, SIZE // 16, -1).permute(2, 0, 1)[None]  # (1, C, rows, cols)
        uv = (np.asarray(pixels) - (x0, y0)) * scale / SIZE * 2 - 1           # crop coordinates in -1..1
        at = torch.from_numpy(uv.astype(np.float32)).to(self.device).view(1, 1, -1, 2)
        features = F.grid_sample(grid, at, mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0].T
        return F.normalize(features, dim=1).cpu().numpy()


def body(features, parts=PARTS, iters=20):
    """0..1 similarity of each feature to the largest of `parts` spherical k-means clusters."""
    centers = [features[0]]
    for _ in range(1, parts):  # farthest-point start
        centers.append(features[np.argmin(np.max(features @ np.array(centers).T, axis=1))])
    centers = np.array(centers)
    for _ in range(iters):
        labels = np.argmax(features @ centers.T, axis=1)
        centers = np.array([features[labels == k].mean(0) if (labels == k).any() else centers[k] for k in range(parts)])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    similarity = features @ centers[np.bincount(labels, minlength=parts).argmax()]
    return (similarity - similarity.min()) / max(np.ptp(similarity), 1e-9)


def middle(points, sigma=SIGMA):
    """Gaussian along the major axis around the middle of the points' extent."""
    centered = points - points.mean(0)
    h = centered @ np.linalg.svd(centered, full_matrices=False)[2][0]
    extent = max(np.ptp(h), 1e-6)
    return np.exp(-0.5 * ((h - (h.max() + h.min()) / 2) / (sigma * extent)) ** 2)


def side(points, camera, k=12):
    """1 - |normal . camera ray| with normals from the k nearest points (local: a 4 cm fit rounds silhouettes)."""
    _, index = cKDTree(points).query(points, k)
    near = points[index] - points[index].mean(1, keepdims=True)
    normals = np.linalg.eigh(np.einsum('nki,nkj->nij', near, near))[1][:, :, 0]
    rays = (points - camera) / np.linalg.norm(points - camera, axis=1, keepdims=True)
    return 1 - np.abs((normals * rays).sum(1))


class AffordancePipeline:
    """Shared preprocessing -> DINOv3 heat (body x middle x side) -> spaced top-k (OrbitGrasp's selection)."""

    def __init__(self, args):
        device = args.device
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.args, self.device = args, device
        self.processor = PointCloudProcessor(args.voxel, args.camera)
        self.model = DinoFeatures(device)
        self.view = None  # (rgb, mask, intrinsics, base <- camera) the cloud was fused from

    def __call__(self, points):
        """(N, 3) m (base frame of `view`) -> AffordanceResult."""
        if self.view is None:
            raise RuntimeError('the DINOv3 heatmap needs pipeline.view = (rgb, mask, intrinsics, base_camera)')
        clock = [time.perf_counter()]
        points, normals = self.processor(points)
        if not len(points):
            raise ValueError('No points left after outlier removal; check that the input is in meters.')
        rgb, mask, intrinsics, base_camera = self.view
        camera_base = np.linalg.inv(base_camera)
        local = points @ camera_base[:3, :3].T + camera_base[:3, 3]
        fx, fy, cx, cy = intrinsics
        pixels = local[:, :2] / local[:, 2:] * (fx, fy) + (cx, cy)
        clock.append(time.perf_counter())
        features = self.model(rgb, mask, pixels)
        clock.append(time.perf_counter())
        heat = body(features) * middle(points) * side(points.astype(float), base_camera[:3, 3])
        heat = np.clip(heat, 1e-3, 1 - 1e-3)
        logits = np.log(heat / (1 - heat)).astype(np.float32)
        grasps = self.select(points, logits, self.args.top_k, self.args.spacing)
        clock.append(time.perf_counter())
        latency = {name: (end - start) * 1e3 for name, start, end
                   in zip(('preprocess', 'inference', 'scoring'), clock, clock[1:])}
        return AffordanceResult(points, normals, logits, grasps, 1, latency)

    @staticmethod
    def select(points, affordance, k, spacing):
        chosen = []
        for index in np.argsort(-affordance):
            if np.isfinite(affordance[index]) and all(np.linalg.norm(points[index]-points[c]) >= spacing for c in chosen):
                chosen.append(index)
                if len(chosen) == k:
                    break
        return np.asarray(chosen, dtype=int)
