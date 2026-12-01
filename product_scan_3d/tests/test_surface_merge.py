import json
from dataclasses import asdict, replace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

pytest.importorskip('open3d')

from product_scan.surface_merge import (
    Observed, _surface_coverage, align_observed, load_observed,
    merge_surface_sessions, reconstruct_surface,
)
from product_scan.session import read_views
from round_scan import SCAN, cameras


def box_surface(seed=13, count=1400, size=(.08, .055, .12)):
    rng = np.random.default_rng(seed)
    size = np.array(size)
    points, normals = [], []
    for axis in range(3):
        for sign in (-1, 1):
            p = rng.uniform(-size / 2, size / 2, (count, 3))
            p[:, axis] = sign * size[axis] / 2
            p[:, 2] += size[2] / 2
            n = np.zeros_like(p); n[:, axis] = sign
            points.append(p); normals.append(n)
    return np.concatenate(points), np.concatenate(normals), float(size[2])


def concave_surface(seed=15, count=1400):
    """Extruded L with a 40x30 mm notch; its convex hull is the wrong shape."""
    rng = np.random.default_rng(seed)
    polygon = np.array([[-.04, -.03], [.04, -.03], [.04, 0], [0, 0], [0, .03], [-.04, .03]])
    points, normals = [], []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        d = b - a
        xy = a + rng.random((count, 1)) * d
        points.append(np.c_[xy, rng.uniform(0, .12, count)])
        n = np.r_[d[1], -d[0], 0.] / np.linalg.norm(d)
        normals.append(np.tile(n, (count, 1)))
    for sign in (-1, 1):
        xy = rng.uniform([-.04, -.03], [.04, .03], (count * 3, 2))
        xy = xy[(xy[:, 0] < 0) | (xy[:, 1] < 0)][:count * 2]
        points.append(np.c_[xy, np.full(len(xy), .12 if sign == 1 else 0)])
        normals.append(np.tile([0, 0, sign], (len(xy), 1)))
    return np.concatenate(points), np.concatenate(normals), .12


def observed(points, normal, height):
    return Observed(points, normal, height, {}, np.empty((0, 3)))


@pytest.mark.parametrize('shape', [box_surface, concave_surface])
def test_rigid_registration_preserves_box_and_concave_shape(shape):
    p, n, height = shape()
    rotation = Rotation.from_euler('z', 37, degrees=True).as_matrix() @ np.diag([1., -1., -1.])
    translation = np.array([.08, -.03, height])
    q, qn = p @ rotation.T + translation, n @ rotation.T
    tf, metrics = align_observed(observed(p, n, height), observed(q, qn, height), .002)
    aligned = q @ tf[:3, :3].T + tf[:3, 3]
    assert np.quantile(cKDTree(p).query(aligned)[0], .95) < .001
    assert np.linalg.det(tf[:3, :3]) == pytest.approx(1, abs=1e-8)
    assert metrics['source_overlap'] > .8 and metrics['target_overlap'] > .8


@pytest.mark.parametrize('shape', [box_surface, concave_surface])
def test_poisson_preserves_observed_shape_instead_of_revolving_or_convexifying(shape):
    import open3d as o3d
    p, n, _ = shape()
    v, f, volume, quality = reconstruct_surface(p, n, .002)
    assert np.allclose(np.ptp(v, axis=0), np.ptp(p, axis=0), atol=.004)
    assert quality['cloud_to_mesh_p90_mm'] < 1
    if quality['watertight']:
        expected = .08 * .055 * .12 if shape == box_surface else (.08 * .06 - .04 * .03) * .12
        assert volume == pytest.approx(expected, rel=.06)
    else:
        assert volume is None
    if shape == concave_surface:
        centroid = v[f].mean(axis=1)
        fake_wall = ((centroid[:, 0] > .01) & (centroid[:, 1] > .01)
                     & (centroid[:, 2] > .02) & (centroid[:, 2] < .1))
        assert not fake_wall.any()


def make_scans(folder, shape=box_surface, *, flipped=False, seed=21, bad=False, noise=.00035):
    folder.mkdir()
    settings = replace(SCAN, voxel_m=.002)
    (folder / 'session.json').write_text(json.dumps({'format': 1, 'scan': asdict(settings)}))
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(.26, .65, .006), np.arange(-.2, .2, .006))
    table = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    rotation = (Rotation.from_euler('z', 37, degrees=True).as_matrix()
                @ np.diag([1., -1., -1.])) if flipped else np.eye(3)
    for i, camera_offset in enumerate(cameras(count=8)):
        p, n, height = shape(seed=seed + i, count=700)
        origin = np.array([.45, .01 if flipped else 0, height if flipped else 0])
        p, n = p @ rotation.T + origin, n @ rotation.T
        camera = np.array([.45, origin[1], height / 2]) + camera_offset
        ray = camera - p; ray /= np.linalg.norm(ray, axis=1)[:, None]
        good = np.einsum('ni,ni->n', ray, n) > .15
        p = p[good] + rng.normal(0, noise, (good.sum(), 3))
        outliers = rng.uniform([.31, -.14, .005], [.59, .14, .2], (80, 3))
        base = np.vstack([p, table + rng.normal(0, .00015, table.shape), outliers])
        pose = np.eye(4); pose[:3, 3] = camera
        np.savez_compressed(folder / f'view-{seed:04d}{i:016d}.npz',
                            points_camera_m=base - camera, base_from_camera=pose,
                            stamp_ns=seed * 1000 + i, camera_frame='optical')
    if bad:
        # Dense isolated wrong surface, unlike sporadic random flying pixels.
        base = np.vstack([table, rng.uniform([.55, .10, .04], [.58, .13, .09], (1000, 3))])
        np.savez_compressed(folder / f'view-{seed:04d}9999999999999999.npz',
                            points_camera_m=base, base_from_camera=np.eye(4),
                            stamp_ns=seed * 1000 + 999, camera_frame='optical')
    return folder, settings


def test_session_denoising_excludes_bad_capture_without_modifying_raw_data(tmp_path):
    folder, settings = make_scans(tmp_path / 'up', bad=True)
    original = {p.name: p.read_bytes() for p in folder.glob('*.npz')}
    data = load_observed(folder, settings)
    assert data.points[:, 0].max() < .50 and data.points[:, 1].max() < .04
    assert len(data.rejected) > 1000
    assert any(v['status'] == 'excluded' for v in data.report['views'])
    assert original == {p.name: p.read_bytes() for p in folder.glob('*.npz')}


@pytest.mark.parametrize('shape', [box_surface, concave_surface])
def test_upright_flipped_full_pipeline_recovers_shape_with_noise_and_outliers(tmp_path, shape):
    up, settings = make_scans(tmp_path / 'up', shape, seed=31, bad=True)
    down, _ = make_scans(tmp_path / 'down', shape, flipped=True, seed=32)
    model = merge_surface_sessions(up, down, settings)
    expected, _, _ = shape()
    assert model.quality['method'] == 'surface'
    assert np.allclose(np.ptp(model.points, axis=0), np.ptp(expected, axis=0), atol=.004)
    assert model.quality['registration']['source_overlap'] > .8
    assert model.quality['surface']['cloud_to_mesh_p90_mm'] < 2
    if shape == concave_surface:
        centre = model.vertices[model.faces].mean(axis=1) - [.45, 0, 0]
        assert not ((centre[:, 0] > .012) & (centre[:, 1] > .012)
                    & (centre[:, 2] > .02) & (centre[:, 2] < .1)).any()


@pytest.mark.parametrize('yaw_free', [False, True])
def test_incompatible_products_and_unobserved_sides_are_rejected(yaw_free):
    p, n, h = box_surface()
    with pytest.raises(ValueError, match='heights disagree'):
        align_observed(observed(p, n, h), observed(p, n, h * 1.3), .002, yaw_free=yaw_free)
    with pytest.raises(ValueError, match='unobserved'):
        _surface_coverage(p[(p[:, 0] > .035) & (p[:, 2] > 0) & (p[:, 2] < h)])


def test_yaw_ambiguity_in_unshared_asymmetric_details_requires_a_hint():
    rng = np.random.default_rng(91)
    angle = rng.uniform(0, 2 * np.pi, 8000)
    body = np.c_[.03 * np.cos(angle), .03 * np.sin(angle), rng.uniform(.005, .115, len(angle))]
    normal = np.c_[np.cos(angle), np.sin(angle), np.zeros(len(angle))]
    # Features exist only at end faces, outside the shared side registration band.
    feature = rng.uniform([.03, -.006, .119], [.055, .006, .12], (1400, 3))
    p = np.vstack([body, feature]); n = np.vstack([normal, np.tile([0., 0., 1.], (len(feature), 1))])
    up = observed(p, n, .12)
    rotation = np.diag([1., -1., -1.])
    q = p @ rotation + [0, 0, .12]
    down = observed(q, n @ rotation, .12)
    with pytest.raises(ValueError, match='ambiguous'):
        align_observed(up, down, .002)
    tf, quality = align_observed(up, down, .002, yaw_free=True)
    assert quality['ambiguous_yaw'] and quality['yaw_status'] == 'undetermined_accepted'
    assert quality['yaw_free_requested']
    # Accept an unobservable angle without projecting/revolving any points.
    moved = q @ tf[:3, :3].T + tf[:3, 3]
    assert np.allclose(np.linalg.norm(moved[1:] - moved[:-1], axis=1),
                       np.linalg.norm(q[1:] - q[:-1], axis=1))
    with pytest.raises(ValueError, match='either'):
        align_observed(up, down, .002, down_yaw_deg=0., yaw_free=True)
    _, quality = align_observed(up, down, .002, down_yaw_deg=0.)
    assert quality['down_yaw_hint_deg'] == 0


def test_skipping_bad_observations_is_opt_in_and_does_not_hide_configuration_errors(tmp_path):
    folder, settings = make_scans(tmp_path / 'up')
    path = sorted(folder.glob('view-*.npz'))[-1]
    with np.load(path, allow_pickle=False) as v:
        values = dict(v)
    values['points_camera_m'] = np.array([[0, 0, 1.]])
    np.savez_compressed(path, **values)
    with pytest.raises(ValueError):
        read_views(folder, settings, remove_table=True)
    report = []
    frames, _ = read_views(folder, settings, remove_table=True, skip_bad_views=True, view_report=report)
    assert len(frames) == len(list(folder.glob('view-*.npz'))) - 1
    assert report[-1]['status'] == 'excluded'
    with pytest.raises(ValueError, match='기존 촬영'):
        read_views(folder, settings, remove_robot=True, skip_bad_views=True)


def test_default_merge_cli_supports_robot_removal_and_distinct_session_configs(tmp_path):
    from product_scan.cli import main
    from test_robot_filter import inject_robot, model as robot_model, write_config

    up, settings = make_scans(tmp_path / 'up', seed=51)
    down, _ = make_scans(tmp_path / 'down', flipped=True, seed=52)
    changed = replace(settings, roi_min_m=[.29, -.15, .002], roi_max_m=[.61, .15, .35])
    (down / 'session.json').write_text(json.dumps({'format': 1, 'scan': asdict(changed)}))
    robot = robot_model(tmp_path)
    inject_robot(up, robot); inject_robot(down, robot)
    config = write_config(tmp_path / 'scan.toml', settings)
    config_down = write_config(tmp_path / 'down.toml', changed)
    output = tmp_path / 'merged'
    args = ['merge', '--config', str(config), '--config-down', str(config_down),
            '--up', str(up), '--down', str(down), '--remove-robot', '--yaw-free', '--output', str(output)]
    assert main(args) == 0
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['method'] == 'surface' and summary['robot_removed'] is True
    assert summary['registration']['yaw_free_requested'] is True
    for name in ('mesh.ply', 'cloud.ply', 'rejected.ply', 'alignment.json', 'cleaning.json',
                 'cloud_up.ply', 'cloud_down_aligned.ply'):
        assert (output / name).exists()
    assert not (output / 'profile.csv').exists()
    transform = np.array(json.loads((output / 'alignment.json').read_text())['down_to_up'])
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1, abs=1e-8)
    before = (output / 'mesh.ply').read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    assert (output / 'mesh.ply').read_bytes() == before
    with pytest.raises(SystemExit):
        main([*args[:-1], str(tmp_path / 'forced'), '--allow-mismatch'])
    assert not (tmp_path / 'forced').exists()


def test_missing_face_is_not_reported_as_a_valid_closed_volume():
    p, n, _ = box_surface()
    keep = n[:, 0] != -1
    _, _, volume, quality = reconstruct_surface(p[keep], n[keep], .002)
    assert not quality['watertight'] and volume is None
    assert quality['unsupported_vertices_removed'] > 0


def test_can_with_different_concentric_recesses_does_not_need_yaw_and_keeps_both_depths():
    rng = np.random.default_rng(120)
    radius, height = .03, .12
    angle = rng.uniform(0, 2 * np.pi, 7000)
    p = np.c_[radius * np.cos(angle), radius * np.sin(angle), rng.uniform(0, height, len(angle))]
    n = np.c_[np.cos(angle), np.sin(angle), np.zeros(len(angle))]
    pieces, normals = [p], [n]
    for top, depth in ((False, .004), (True, .009)):
        r = radius * np.sqrt(rng.random(2500)); a = rng.uniform(0, 2 * np.pi, len(r))
        x, y = r * np.cos(a), r * np.sin(a)
        recess = depth * (1 - (r / radius) ** 2)
        pieces.append(np.c_[x, y, height - recess if top else recess])
        normal = np.c_[-2 * depth * x / radius**2, -2 * depth * y / radius**2,
                       np.full(len(r), 1 if top else -1)]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        normals.append(normal)
    p, n = np.vstack(pieces), np.vstack(normals)
    rotation = Rotation.from_euler('z', 73, degrees=True).as_matrix() @ np.diag([1., -1., -1.])
    down = observed(p @ rotation.T + [.02, -.01, height], n @ rotation.T, height)
    tf, quality = align_observed(observed(p, n, height), down, .002)
    assert quality['yaw_status'] == 'geometry_consistent'
    vertices, _, _, _ = reconstruct_surface(p, n, .002)
    centre = np.linalg.norm(vertices[:, :2], axis=1) < .006
    top = vertices[centre & (vertices[:, 2] > height / 2), 2]
    bottom = vertices[centre & (vertices[:, 2] < height / 2), 2]
    assert height - np.median(top) == pytest.approx(.009, abs=.002)
    assert np.median(bottom) == pytest.approx(.004, abs=.002)


def test_supported_small_mesh_patch_is_retained_and_unobserved_fragment_is_removed():
    import open3d as o3d
    from product_scan.surface_merge import _supported_mesh_components

    main = o3d.geometry.TriangleMesh.create_sphere(radius=.04, resolution=20)
    feature = o3d.geometry.TriangleMesh.create_box(.004, .008, .006).translate([.075, 0, .04])
    speck = o3d.geometry.TriangleMesh.create_box(.003, .003, .003).translate([-.15, 0, .04])
    observed_feature = np.asarray(feature.vertices)[np.asarray(feature.triangles)].mean(axis=1)
    points = np.vstack([np.asarray(main.vertices), np.asarray(feature.vertices), observed_feature])
    original = points.copy()
    mesh = main + feature + speck
    quality = _supported_mesh_components(mesh, points, .002)
    assert quality['components_before'] == 3 and quality['components_retained'] == 2
    assert quality['unsupported_components_removed'] == 1 and not quality['connected']
    assert len(mesh.triangles) == len(main.triangles) + len(feature.triangles)
    assert np.asarray(mesh.vertices)[:, 0].min() > -.1
    assert np.array_equal(points, original)
    other = o3d.geometry.TriangleMesh(main).translate([.12, 0, 0])
    with pytest.raises(ValueError, match='substantial disconnected'):
        _supported_mesh_components(main + other, points, .002)


@pytest.mark.parametrize('degree', [65, 80])
def test_corrupted_normals_recover_surface_without_moving_points_or_relaxing_coverage(degree):
    points, correct, _ = box_surface()
    rotation = Rotation.from_rotvec(np.array([1., 2., 3.]) / np.sqrt(14) * np.deg2rad(degree)).as_matrix()
    bad = correct @ rotation.T
    original_points, original_normals = points.copy(), bad.copy()
    vertices, _, volume, quality = reconstruct_surface(points, bad, .002)
    assert quality['cloud_points_within_2_voxels'] >= .98
    assert quality['cloud_to_mesh_p90_mm'] < 4
    assert volume == pytest.approx(.08 * .055 * .12, rel=.03)
    assert np.allclose(np.ptp(vertices, axis=0), [.08, .055, .12], atol=.004)
    assert np.array_equal(points, original_points) and np.array_equal(bad, original_normals)
