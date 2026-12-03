"""Synthetic RGB-D scenes with known shape, independent color/depth cameras and labels."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

cv2 = pytest.importorskip('cv2')
cv2.setNumThreads(2)

from product_scan.rgbd import (RgbdSettings, decode_image, depth_points, project, unproject,
                               read_payload, payload_arrays, paired_messages)
from product_scan.session import open_session, save_view, read_views
from product_scan.catalog import Product, apply_product
from product_scan.settings import load_settings
from product_scan.cli import main
from product_scan.image_fusion import segment, colorize, appearance_yaw
from product_scan.product_model import build_reference, fit_reference


CONFIG = Path(__file__).parents[1] / 'config/scan.example.toml'


def intrinsics(w=160, h=120, focal=200):
    return dict(width=w, height=h, k=[[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1]],
                d=[0.] * 5, model='plumb_bob')


def basic_payload(stamp=1):
    info = intrinsics()
    meta = dict(format=1, depth_stamp_ns=stamp, color_stamp_ns=stamp,
                depth_frame='depth', color_frame='rgb', color_info=info, depth_info=info,
                color_from_depth=np.eye(4).tolist(), base_from_color=np.eye(4).tolist(),
                capture_settings=asdict(RgbdSettings()))
    return dict(meta=meta, rgb=np.full((120, 160, 3), 120, np.uint8), depth=np.full((120, 160), 1000, np.uint16))


def test_decode_padding_endianness_and_depth_units():
    raw = np.array([[1000, 2000, 12345], [1500, 0, 12345]], dtype='>u2')
    message = SimpleNamespace(encoding='16UC1', is_bigendian=True, width=2, height=2, step=6, data=raw.tobytes())
    depth = decode_image(message, depth=True)
    assert depth.dtype == np.uint16 and depth.tolist() == [[1000, 2000], [1500, 0]]
    info = intrinsics(2, 2)
    points = depth_points(depth, info, RgbdSettings())
    assert points[:, 2].tolist() == [1., 2., 1.5]
    assert np.allclose(depth_points(depth.astype(np.float32) / 1000, info, RgbdSettings()), points)
    color = SimpleNamespace(encoding='bgr8', is_bigendian=False, width=1, height=1, step=4, data=bytes([1, 2, 3, 99]))
    assert decode_image(color).tolist() == [[[3, 2, 1]]]
    with pytest.raises(ValueError, match='step'):
        decode_image(SimpleNamespace(**{**vars(message), 'step': 3}), depth=True)


def test_distorted_projection_roundtrip_and_separate_sensor_geometry():
    info = intrinsics(); info['d'] = [.12, -.05, .003, -.002, .01]
    uv = np.array([[20., 30.], [70., 80.], [100., 50.]])
    points = unproject(uv, np.array([.3, .4, .5]), info)
    actual, valid = project(points, info)
    assert valid.all() and np.allclose(actual, uv, atol=1e-5)
    shifted, _ = project(points + [.02, 0, 0], info)
    assert np.min(shifted[:, 0] - uv[:, 0]) > 7
    behind, valid = project(np.array([[0., 0., -1.]]), info)
    assert not valid.any() and np.isfinite(behind).all()


def test_sync_rejects_stale_color_and_out_of_tolerance():
    assert paired_messages([100], [80], 90, 30, lambda x: x) is None
    assert paired_messages([100], [130], 90, 20, lambda x: x) is None
    assert paired_messages([100, 120], [101, 119], 90, 20, lambda x: x) == (120, 119)


@pytest.mark.parametrize('change', ['time', 'frame', 'intrinsics', 'transform', 'rgb_shape'])
def test_bad_rgbd_payload_is_rejected(change):
    p = basic_payload()
    if change == 'time': p['meta']['color_stamp_ns'] += 100_000_000
    if change == 'frame': p['meta']['depth_frame'] = 'another'
    if change == 'intrinsics': p['meta']['color_info']['k'][0][0] = 0
    if change == 'transform': p['meta']['color_from_depth'][0][0] = 2
    if change == 'rgb_shape': p['rgb'] = p['rgb'][:, :-1]
    with pytest.raises(ValueError): payload_arrays(p, 1, 'depth')


def test_segmentation_removes_color_background_spur_without_moving_points():
    p = basic_payload()
    p['rgb'][:] = [30, 90, 40]
    p['rgb'][20:100, 50:110] = [200, 40, 30]
    yy, xx = np.mgrid[20:100, 50:110]
    uv = np.c_[xx.ravel(), yy.ravel()]
    uv = np.vstack([uv, np.c_[np.arange(110, 130), np.full(20, 50)]])
    points = unproject(uv, np.ones(len(uv)), p['meta']['depth_info'])
    original = points.copy()
    cleaned, image = segment(points, p, np.eye(4), 'view', .002)
    assert image.report['removed_points'] >= 15
    assert len(cleaned) >= 4700 and np.array_equal(points, original)
    colors, valid = colorize(cleaned, [image])
    assert valid.all() and np.mean(colors[:, 0]) > 190


def render(pose, info, object_rotation):
    """Analytic cylinder and table; optical ray parameter is depth Z, not range."""
    h, w = info['height'], info['width']; radius, height = .053 / 2, .134
    yy, xx = np.mgrid[:h, :w]
    rays = unproject(np.c_[xx.ravel(), yy.ravel()], np.ones(w * h), info) @ pose[:3, :3].T
    centre = np.array([.45, 0, height / 2])
    origin = (pose[:3, 3] - centre) @ object_rotation
    direction = rays @ object_rotation
    a = np.sum(direction[:, :2] ** 2, axis=1)
    b = 2 * (direction[:, :2] @ origin[:2])
    c = origin[:2] @ origin[:2] - radius ** 2
    disc = b * b - 4 * a * c
    candidates = []
    for sign in (-1, 1):
        t = (-b + sign * np.sqrt(np.maximum(disc, 0))) / np.maximum(2 * a, 1e-12)
        z = origin[2] + t * direction[:, 2]
        candidates.append(np.where((disc >= 0) & (t > 0) & (np.abs(z) <= height / 2), t, np.inf))
    for z in (-height / 2, height / 2):
        t = (z - origin[2]) / np.where(np.abs(direction[:, 2]) > 1e-12, direction[:, 2], 1e-12)
        xy = origin[:2] + t[:, None] * direction[:, :2]
        candidates.append(np.where((t > 0) & (np.sum(xy * xy, axis=1) <= radius ** 2), t, np.inf))
    object_t = np.min(candidates, axis=0)
    table_t = -pose[2, 3] / np.where(np.abs(rays[:, 2]) > 1e-12, rays[:, 2], 1e-12)
    table_t[(table_t <= 0) | (table_t > 2.)] = np.inf
    t = np.minimum(object_t, table_t)
    hit = np.isfinite(object_t) & (object_t <= table_t + 1e-6)
    rgb = np.tile([90, 110, 90], (w * h, 1)).astype(np.uint8)
    local = origin + np.where(np.isfinite(object_t), object_t, 0)[:, None] * direction
    angle = (np.arctan2(local[:, 1], local[:, 0]) * 180 / np.pi) % 360
    row = np.clip(((local[:, 2] / height + .5) * 8).astype(int), 0, 7)
    col = (angle // 10).astype(int) % 36
    palette = np.random.default_rng(14).integers(40, 241, (8, 36, 3), dtype=np.uint8)
    rgb[hit] = palette[row[hit], col[hit]]
    rgb[~np.isfinite(t)] = [20, 20, 20]
    depth = np.where(np.isfinite(t) & (t < 2.), np.rint(np.minimum(t, 2.) * 1000), 0).astype(np.uint16)
    return rgb.reshape(h, w, 3), depth.reshape(h, w)


def make_rgbd_scan(folder, inverted=False, yaw=0., views=6):
    product = Product('test_can', 'synthetic can', 'can', dict(diameter=53., height=134.), {})
    scan, _ = load_settings(CONFIG, product); scan = apply_product(scan, product)
    cfg = RgbdSettings(grabcut_iterations=3)
    folder = open_session(folder, scan, product, rgbd=cfg)
    obj_r = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
    if inverted: obj_r = obj_r @ np.diag([1., -1., -1.])
    for i in range(views):
        azimuth = np.deg2rad(i * 360 / views)
        elevation = np.deg2rad(25 if i % 2 == 0 else 40)
        centre = np.array([.45, 0, .067])
        position = centre + .32 * np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
        forward = (centre - position) / np.linalg.norm(centre - position)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        pose = np.eye(4); pose[:3, :3] = np.c_[right, down, forward]; pose[:3, 3] = position
        depth_from_color = np.eye(4); depth_from_color[:3, 3] = [.015, 0, 0]
        depth_from_color[:3, :3] = Rotation.from_euler('y', 1, degrees=True).as_matrix()
        color_pose = pose @ depth_from_color
        d_info, c_info = intrinsics(), intrinsics(200, 150, 250)
        _, depth = render(pose, d_info, obj_r)
        rgb, _ = render(color_pose, c_info, obj_r)
        stamp = (i + 1) * 1_000_000_000
        payload = dict(rgb=rgb, depth=depth, meta=dict(
            format=1, depth_stamp_ns=stamp, color_stamp_ns=stamp + 5_000_000,
            depth_frame='depth', color_frame='rgb', color_info=c_info, depth_info=d_info,
            color_from_depth=np.linalg.inv(depth_from_color).tolist(), base_from_color=color_pose.tolist(),
            capture_settings=asdict(cfg)))
        points = depth_points(depth, d_info, cfg)
        save_view(folder, points, pose, stamp, 'depth', scan, rgbd_payload=payload)
    return folder, scan, product


def test_rgbd_session_is_backward_compatible_and_capture_modes_cannot_mix(tmp_path):
    folder, scan, product = make_rgbd_scan(tmp_path / 'scan')
    frames, poses = read_views(folder, scan)
    assert len(frames) == 6
    with pytest.raises(ValueError, match='mixing'):
        open_session(folder, scan, product)
    open_session(folder, scan, product, rgbd=RgbdSettings(grabcut_iterations=3))
    file = next(folder.glob('view-*.npz'))
    with np.load(file, allow_pickle=False) as view:
        payload = read_payload(view)
        assert np.array_equal(depth_points(payload['depth'], payload['meta']['depth_info'], RgbdSettings()), view['points_camera_m'])


def test_image_model_cli_exports_photographs_masks_colored_cloud_and_uv_mesh(tmp_path):
    folder, scan, product = make_rgbd_scan(tmp_path / 'up')
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
    output = tmp_path / 'output'
    assert main(['preview', '--config', str(CONFIG), '--session', str(folder), '--use-images', '--output', str(output)]) == 0
    quality = json.loads((output / 'quality.json').read_text())
    assert quality['images_used'] and quality['model_size_m'] == [.053, .053, .134]
    assert quality['status'] == 'reference_consistent'
    assert quality['sessions'][0]['silhouette']['p90_px'] < 3
    assert quality['appearance']['textured_faces'] > 100
    assert quality['appearance']['observed_color_fraction'] > .8
    assert 'property uchar red' in (output / 'observed_cloud.ply').read_text()
    assert 'vt ' in (output / 'model_textured.obj').read_text()
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(output / 'model_textured.obj'))
    assert mesh.has_triangle_uvs() and len(mesh.textures) > 0
    mesh.remove_duplicated_vertices()  # OBJ readers split positions at UV/material seams.
    assert mesh.is_watertight()
    assert list((output / 'images').glob('*_mask.png'))
    assert all(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest for name, digest in before.items())
    with pytest.raises(SystemExit):
        main(['preview', '--config', str(CONFIG), '--session', str(folder), '--use-images', '--output', str(output)])
    from product_scan.database import fetch
    db = tmp_path / 'models.sqlite3'
    assert main(['register', '--config', str(CONFIG), '--session', str(folder), '--use-images',
                 '--db', str(db), '--sku', 'RGBD', '--version', '1']) == 0
    metadata, _, cloud, mesh = fetch(db, 'RGBD', '1')
    assert b'property uchar red' in cloud and b'property uchar red' in mesh
    assert metadata['reference_quality']['appearance']['projected_color_fraction'] > .8


def test_labels_resolve_can_yaw_and_blank_labels_remain_ambiguous(tmp_path):
    up, scan, product = make_rgbd_scan(tmp_path / 'up', yaw=0.)
    down, _, _ = make_rgbd_scan(tmp_path / 'down', inverted=True, yaw=70.)
    result = build_reference([up, down], [scan, scan], product, use_images=True)
    alignment = result[4]['appearance_alignment']
    assert alignment['status'] == 'aligned', alignment
    assert abs(((alignment['yaw_deg'] - 70 + 180) % 360) - 180) <= 5
    assert len(result[0].image_views) >= 10
    for image in result[0].image_views:
        image.payload['rgb'][:] = [180, 180, 180]
    # Profiles without angular variation must not invent a relative yaw.
    from product_scan.image_fusion import appearance_yaw
    fit = result[0]
    _, report = appearance_yaw(fit, fit, fit.image_views, fit.image_views)
    assert report['status'] == 'unresolved'


def test_legacy_capture_does_not_silently_run_image_mode(tmp_path):
    from test_surface_merge import make_scans
    folder, scan = make_scans(tmp_path / 'legacy')
    product = Product('box', 'box', 'box', dict(width=80., depth=55., height=120.), {})
    with pytest.raises(ValueError, match='No RGB-D'):
        build_reference([folder], [scan], product, use_images=True)


def test_image_outline_constrains_geometry_instead_of_only_adding_color(tmp_path):
    from product_scan.surface_merge import load_observed
    folder, scan, product = make_rgbd_scan(tmp_path / 'up')
    observation = load_observed(folder, scan, use_images=True)
    biased = observation.points + [.004, 0, 0]
    depth_only = fit_reference(biased, product, 0., .002)
    hybrid = fit_reference(biased, product, 0., .002, image_views=observation.image_views)
    depth_error = abs(depth_only.base_from_model[0, 3] - .45)
    hybrid_error = abs(hybrid.base_from_model[0, 3] - .45)
    assert hybrid_error < .95 * depth_error, (hybrid_error, depth_error)
    assert hybrid.dimensions.tolist() == [.053, .134]


def test_rgbd_camera_pairs_native_images_and_checks_exposure_motion(monkeypatch):
    import sys, threading
    from collections import deque
    from product_scan.rgbd_capture import RgbdCamera
    from product_scan.rgbd import camera_info
    # No ROS node, socket or device is opened by this test.
    monkeypatch.setitem(sys.modules, 'rclpy.time', SimpleNamespace(Time=lambda **kw: SimpleNamespace(**kw)))
    info = intrinsics()
    def msg_info(frame):
        return SimpleNamespace(header=SimpleNamespace(frame_id=frame), width=160, height=120,
                               k=np.array(info['k']).ravel(), p=np.c_[info['k'], np.zeros(3)].ravel(),
                               r=np.eye(3).ravel(), d=[0.] * 5, distortion_model='plumb_bob',
                               binning_x=0, binning_y=0, roi=SimpleNamespace(width=0, height=0))
    def image(array, frame, nanosec, encoding):
        return SimpleNamespace(header=SimpleNamespace(frame_id=frame, stamp=SimpleNamespace(sec=1, nanosec=nanosec)),
                               width=160, height=120, step=array.strides[0], data=array.tobytes(),
                               is_bigendian=False, encoding=encoding)
    camera = RgbdCamera.__new__(RgbdCamera)
    camera.settings = SimpleNamespace(camera_frame='', base_frame='base')
    camera.rgbd_settings = RgbdSettings()
    camera.condition = threading.Condition()
    camera.depth_info, camera.color_info = msg_info('depth'), msg_info('rgb')
    camera.depths = deque([image(np.full((120, 160), 400, np.uint16), 'depth', 0, '16UC1')])
    camera.colors = deque([image(np.full((120, 160, 3), 150, np.uint8), 'rgb', 5_000_000, 'rgb8')])
    camera.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(clock_type='mock'))
    pose = np.eye(4); pose[:3, 3] = [.45, 0, .5]
    camera._lookup = lambda frame, stamp: pose.copy()
    points, matrix, stamp, frame = camera.sample_after(0)
    assert np.allclose(points[:, 2], .4) and stamp == 1_000_000_000 and frame == 'depth'
    assert camera.payload_for(stamp)['meta']['color_stamp_ns'] == 1_005_000_000
    assert camera.payload_for(stamp)['meta']['depth_info']['rectified']
    assert len(camera.payload_for(stamp)['meta']['depth_info']['original_camera_info']['p']) == 12
    def moving(frame, time):
        result = pose.copy()
        if time.nanoseconds > 1_000_000_000: result[0, 3] += .01
        return result
    camera._lookup = moving
    with pytest.raises(ValueError, match='moved'):
        camera.sample_after(0)


@pytest.mark.parametrize('family', ['box', 'cup', 'bag'])
def test_each_family_can_use_image_silhouette_constraints(family):
    from test_catalog_model import reference, sample_model
    from product_scan.product_model import geometry
    from product_scan.image_fusion import ImageView
    product = reference(family)
    points, rotation, centre = sample_model(product)
    vertices = geometry(family, product.dimensions_m)[0] @ rotation.T + centre
    images = []
    for azimuth in (0., 120., 240.):
        phi = np.deg2rad(azimuth)
        position = centre + .4 * np.array([np.cos(phi), np.sin(phi), .6])
        forward = (centre - position) / np.linalg.norm(centre - position)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        pose = np.eye(4); pose[:3, :3] = np.c_[right, np.cross(forward, right), forward]; pose[:3, 3] = position
        payload = basic_payload(); payload['meta']['base_from_color'] = pose.tolist()
        uv, valid = project((vertices - position) @ pose[:3, :3], payload['meta']['color_info'])
        assert valid.all()
        mask = np.zeros((120, 160), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
        distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        distance -= cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        image = ImageView(payload, pose, mask.astype(bool), np.full((120, 160), .4), family,
                          dict(mask_touches_image_edge=False), distance)
        images.append(image)
    fit = fit_reference(points, product, 0., .002, image_views=images)
    assert fit.quality['status'] == 'reference_consistent', fit.quality
    assert fit.quality['silhouette']['p90_px'] < 3
    assert np.allclose(fit.dimensions, product.dimensions_m, atol=.002)


@pytest.mark.parametrize('family', ['box', 'bag'])
def test_flipped_symmetric_products_restore_the_declared_top_bottom_axis(family):
    from test_catalog_model import reference, sample_model
    product = reference(family)
    points, _, _ = sample_model(product, inverted=True)
    fit = fit_reference(points, product, 0., .002, inverted=True)
    assert fit.base_from_model[2, 2] < -.99
