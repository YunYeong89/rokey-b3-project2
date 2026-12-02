# Pure PyTorch replacement of the CUDA kernel of TRI-ML/voxel_occlusion_tester (MIT License; Copyright (c) 2017
# Hiroharu Kato, (c) 2018 Nikos Kolotouros, (c) 2020 Shun Iwase), which OctMAE uses to pick its query voxels.
#
# The kernel rasterizes the 12 triangles of every voxel cube (projected with K, pixel centers at u = xi + 0.5)
# and flags the voxel when, at some covered pixel inside the mask, the perspective-correct depth zp of a face
# satisfies zp >= 0 and zp >= depth - MARGIN. A pixel center is covered by a convex cube exactly when its ray
# passes through the cube, entering and leaving through two faces at depths z_in <= z_out, so the test is
# "the ray of a masked pixel meets the cube somewhere at depth >= max(depth - MARGIN, 0)". That is computed here
# by walking each masked pixel's ray through the axis-aligned voxel grid (all plane crossings, sorted), without
# a rasterizer. Agent_util/check_octmae.py compares it with a direct transcription of the kernel.
import torch as th
import torch.nn as nn

MARGIN = 20.0  # the kernel's zp_diff >= -20.0 (depth units: mm)


class VoxelOcclusionTester(nn.Module):
    def __init__(self, image_height=256, image_width=256, grid_size=20.0):
        super(VoxelOcclusionTester, self).__init__()
        self.image_height = image_height
        self.image_width = image_width
        self.grid_size = grid_size
        # Kept as in the original module (they are in the OctMAE checkpoint): the cube corners and triangles.
        grid_offset = grid_size * (th.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
                 [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]) - 0.5)
        face_offset = th.tensor(
                [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [0, 4, 5], [0, 5, 1],
                 [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [4, 0, 3], [4, 3, 7]])
        self.register_buffer('grid_offset', grid_offset)
        self.register_buffer('face_offset', face_offset)

    def forward(self, all_voxel_centers, mask, depth_map, K):
        '''
        args:
            all_voxel_centers: (B, N, 3) centers of a regular axis-aligned grid (camera frame)
            mask: (B, H, W)
            depth_map: (B, H, W)
            K: (B, 3, 3)
        returns: (B, N) bool occlusion flags
        '''
        # float64 on the CPU (MPS has no float64; the traversal takes tens of ms), flags back on the input device
        cpu = [t.detach().cpu() for t in (all_voxel_centers, mask, depth_map, K)]
        flags = th.stack([self._single(c, m, d, k) for c, m, d, k in zip(*cpu)])
        return flags.to(all_voxel_centers.device)

    def _single(self, centers, mask, depth, K):
        g = float(self.grid_size)
        device = centers.device
        centers64 = centers.double()
        low = centers64.min(0).values - g / 2                      # grid corner
        count = th.round((centers64.max(0).values - centers64.min(0).values) / g).long() + 1
        cell = th.round((centers64 - low) / g - 0.5).long()        # (N, 3) integer cell of each center
        table = th.full(tuple(count.tolist()), -1, dtype=th.long, device=device)
        table[cell[:, 0], cell[:, 1], cell[:, 2]] = th.arange(len(centers), device=device)
        flags = th.zeros(len(centers), dtype=th.bool, device=device)

        v, u = th.nonzero(mask, as_tuple=True)
        if len(v) == 0:
            return flags
        K = K.double()
        # ray direction with unit z: pixel center (u + 0.5, v + 0.5) in the kernel's convention
        a = (u.double() + 0.5 - K[0, 2] - K[0, 1] * ((v.double() + 0.5 - K[1, 2]) / K[1, 1])) / K[0, 0]
        b = (v.double() + 0.5 - K[1, 2]) / K[1, 1]
        start = th.clamp(depth[v, u].double() - MARGIN, min=0.0)
        high = low + count.double() * g
        start = th.maximum(start, low[2].clamp(min=0.0).expand_as(start))
        end = high[2].expand_as(start)

        planes = [low[i] + g * th.arange(count[i] + 1, device=device, dtype=th.float64) for i in range(3)]
        cross_x = planes[0][None] / a[:, None]  # depth where the ray crosses each x plane (inf/nan: parallel)
        cross_y = planes[1][None] / b[:, None]
        cross_z = planes[2][None].expand(len(a), -1)
        z = th.cat([start[:, None], end[:, None], cross_x, cross_y, cross_z], 1)
        z = th.where(th.isfinite(z) & (z >= start[:, None]) & (z <= end[:, None]), z, th.inf)
        z = th.sort(z, 1).values
        middle = (z[:, :-1] + z[:, 1:]) / 2
        keep = th.isfinite(middle) & (z[:, 1:] > z[:, :-1])  # one sample inside every traversed cell
        zm = middle[keep]
        rays = keep.nonzero(as_tuple=True)[0]
        points = th.stack([a[rays] * zm, b[rays] * zm, zm], 1)
        index = th.floor((points - low) / g).long()
        inside = ((index >= 0) & (index < count)).all(1)
        index = index[inside]
        hit = table[index[:, 0], index[:, 1], index[:, 2]]
        flags[hit[hit >= 0]] = True
        return flags
