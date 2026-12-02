# The geometry helpers of TRI-ML/OctMAE octmae/utils/misc.py (CC BY-NC 4.0, commit 98bbd21), unchanged; the
# webdataset / BOP loading code is not ported.
import numpy as np


def get_camera_rays(K, img_size, inv_scale=1):
    u, v = np.meshgrid(np.arange(0, img_size[1], inv_scale), np.arange(0, img_size[0], inv_scale))

    # Convert to homogeneous coordinates
    u = u.reshape(-1)
    v = v.reshape(-1)
    ones = np.ones(u.shape[0])
    uv1 = np.stack((u, v, ones), axis=-1)  # shape (H*W, 3)

    K_inv = np.linalg.inv(K)
    pts = np.dot(uv1, K_inv.T)  # shape (H*W, 3)
    pts = pts.reshape((img_size[0] // inv_scale, img_size[1] // inv_scale, 3))

    return pts


def normalize_pts(pts, z_min, grid_size, grid_res):
    pts[:, :2] = pts[:, :2] / (grid_res * grid_size // 2)    # (-1, 1)
    pts[:, 2] = (((pts[:, 2] - z_min) / (grid_res * grid_size)) - 0.5) * 2.0    # (-1, 1)
    return pts


def unnormalize_pts(pts, z_min, grid_size, grid_res):
    pts[:, :2] = (grid_res * grid_size // 2) * pts[:, :2]
    pts[:, 2] = (0.5 * pts[:, 2] + 0.5) * grid_res * grid_size + z_min
    return pts


def project_to_image_plane(pts_3d, K, img_size):
    pts_2d_homogeneous = pts_3d @ K.T  # shape (N, 3)
    pts_2d = pts_2d_homogeneous[:, :2] / (pts_2d_homogeneous[:, 2:3] + 1e-4)
    pts_2d[:, 0] /= img_size[1]
    pts_2d[:, 1] /= img_size[0]
    pts_2d = (pts_2d - 0.5) * 2.0 # (-1, 1)
    return pts_2d
