"""Conservative background-mask rejection from measured RGB-D geometry only.

Fit finite, connected structural plane patches in a downsampled point cloud.
Score original-resolution mask interiors, preserving depth-unknown masks and
foreground silhouettes. No simulator geometry, object labels, or RGB colors.
"""
import cv2
import numpy as np
import open3d as o3d


def backproject(depth, intrinsics, base_camera, exclude=None):
    valid = np.isfinite(depth) & (depth > 0)
    if exclude is not None:
        valid &= ~exclude
    v, u = np.nonzero(valid)
    fx, fy, cx, cy = intrinsics
    z = depth[v, u]
    points = np.stack(((u-cx)*z/fx, (v-cy)*z/fy, z), axis=1)
    return points @ base_camera[:3, :3].T + base_camera[:3, 3], u, v


class BackgroundFilter:
    def __init__(self, voxel=0.006, distance=0.008, ratio=0.9, span_ratio=0.4):
        self.voxel, self.distance, self.ratio, self.span_ratio = voxel, distance, ratio, span_ratio
        self.planes = []
        self.labels = None  # 0 = unknown depth, 1 = non-background, 2 = structural background
        self.stats = {}
        self._patches = []
        self._pose = None
        self._age = 0
        self.fit_count = 0

    def fit(self, depth, intrinsics, base_camera, exclude=None):
        points, u, v = backproject(depth, intrinsics, base_camera, exclude)
        self.planes = []
        self._patches = []
        self._pose = np.array(base_camera, copy=True)
        self._age = 0
        self.fit_count += 1
        if len(points) < 100:
            self._classify(points, u, v, depth.shape)
            return
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(self.voxel)
        sample = np.asarray(cloud.points)
        scale = np.ptp(np.percentile(sample, (2, 98), axis=0), axis=0).max()
        remaining = cloud
        # Fixed seed makes plane proposals reproducible, independent of SAM output.
        o3d.utility.random.seed(17)
        for _ in range(16):
            if len(remaining.points) < 100:
                break
            coefficients, inliers = remaining.segment_plane(self.distance, 3, 300, probability=.999)
            if len(inliers) < max(100, .005 * len(sample)):
                break
            patch = np.asarray(remaining.points)[inliers]
            remaining = remaining.select_by_index(inliers, invert=True)
            normal = np.asarray(coefficients[:3])
            # Furniture-like horizontal/vertical structure, relative to gravity.
            if .25 < abs(normal[2]) < .96:
                continue
            center = np.median(patch, axis=0)
            _, _, axes = np.linalg.svd(patch - center, full_matrices=False)
            axes = axes[:2]
            uv = (patch - center) @ axes.T
            low = uv.min(0)
            cell = self.voxel * 2
            ij = np.floor((uv - low) / cell).astype(int)
            grid = np.zeros((ij[:, 1].max()+1, ij[:, 0].max()+1), np.uint8)
            grid[ij[:, 1], ij[:, 0]] = 1
            _, components, sizes, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
            accepted = np.zeros(grid.shape, bool)
            for component in range(1, len(sizes)):
                occupied = components == component
                y, x = np.nonzero(occupied)
                spans = np.array([np.ptp(x)+1, np.ptp(y)+1]) * cell
                # A product-sized isolated planar face is not structural background.
                if spans.max() < self.span_ratio * scale or occupied.sum() < 40:
                    continue
                accepted |= occupied
            support = accepted[ij[:, 1], ij[:, 0]]
            if support.sum() < 100:
                continue
            supported = patch[support]
            origin = supported.mean(0)
            _, _, fitted = np.linalg.svd(supported-origin, full_matrices=False)
            normal = fitted[-1]
            offset = -normal @ origin
            residual = np.abs(supported @ normal + offset)
            mad = np.median(np.abs(residual - np.median(residual)))
            tolerance = np.clip(3 * 1.4826 * mad, self.distance / 2, self.distance)
            self._patches.append((center, axes, low, cell, accepted, normal, offset, tolerance))
            self.planes.append(dict(normal=normal.tolist(), offset=float(offset), support_points=int(support.sum()),
                                    tolerance_m=float(tolerance), cell_m=cell))
        self._classify(points, u, v, depth.shape)

    def _classify(self, points, u, v, shape):
        self.labels = np.zeros(shape, np.uint8)
        self.labels[v, u] = 1
        for center, axes, low, cell, accepted, normal, offset, tolerance in self._patches:
            near = np.flatnonzero(np.abs(points @ normal + offset) <= tolerance)
            query = np.floor(((points[near]-center) @ axes.T - low) / cell).astype(int)
            inside = ((query >= 0) & (query < np.array(accepted.shape[::-1]))).all(1)
            near, query = near[inside], query[inside]
            hits = near[accepted[query[:, 1], query[:, 0]]]
            self.labels[v[hits], u[hits]] = 2

    def select(self, masks):
        keep, scores = [], []
        valid = self.labels > 0
        background = self.labels == 2
        for i, mask in enumerate(masks):
            core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            samples = core & valid
            count = int(samples.sum())
            enough = count >= max(20, .25 * core.sum())
            fraction = float((samples & background).sum() / count) if count else None
            rejected = bool(enough and fraction >= self.ratio)
            if not rejected:
                keep.append(i)
            scores.append(dict(mask=i, valid_points=count, background_fraction=fraction,
                               decision='background' if rejected else ('keep' if enough else 'unknown')))
        self.stats = dict(planes=len(self.planes), fit_count=self.fit_count, total_masks=len(masks),
                          rejected=len(masks)-len(keep), masks=scores)
        return np.asarray(keep, dtype=int)

    def __call__(self, depth, masks, boxes, intrinsics, base_camera, exclude=None):
        moved = self._pose is None
        if self._pose is not None:
            rotation = self._pose[:3, :3].T @ base_camera[:3, :3]
            angle = np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1))
            moved = np.linalg.norm(base_camera[:3, 3]-self._pose[:3, 3]) > .05 or angle > np.radians(10)
        # Refit after substantial viewpoint changes or periodically; candidates
        # are geometric structures, never a history of stationary object masks.
        refresh = moved or self._age >= 30
        if refresh:
            self.fit(depth, intrinsics, base_camera, exclude)
        else:
            points, u, v = backproject(depth, intrinsics, base_camera, exclude)
            self._classify(points, u, v, depth.shape)
        self._age += 1
        keep = self.select(masks)
        self.stats['refitted'] = bool(refresh)
        return masks[keep], boxes[keep], keep
