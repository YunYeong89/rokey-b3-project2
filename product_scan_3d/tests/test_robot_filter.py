import json
import struct
from dataclasses import asdict

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from product_scan import calibration
from product_scan.robot_filter import RobotModel, keep_mask, read_snapshot
from product_scan.session import open_session, read_views, save_view
from product_scan.viewer import main as view_main
from test_correction import SCAN, make_session


def model(tmp_path, geometry='<sphere radius="0.02"/>', origin="", padding=0.005):
    path = tmp_path / "robot.urdf"
    path.write_text(f'<robot name="test"><link name="arm"><collision>{origin}'
                    f'<geometry>{geometry}</geometry></collision></link></robot>')
    return RobotModel(path, padding)


def snapshot(robot, pose=None, stamp=1):
    return robot.snapshot("base_link", stamp, lambda _: np.eye(4) if pose is None else pose)


@pytest.mark.parametrize("geometry, inside, outside", [
    ('<box size="0.1 0.06 0.08"/>', [0.054, 0, 0], [0.054, 0.034, 0]),
    ('<sphere radius="0.02"/>', [0.024, 0, 0], [0.026, 0, 0]),
    ('<cylinder radius="0.02" length="0.1"/>', [0.024, 0, 0.05], [0.024, 0, 0.054]),
])
def test_padding_uses_shape_distance_and_rotated_collision_origin(tmp_path, geometry, inside, outside):
    robot = model(tmp_path, geometry, '<origin xyz="0.1 0.2 0.3" rpy="0 0 1.5707963267948966"/>')
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", 35, degrees=True).as_matrix()
    pose[:3, 3] = [0.3, -0.1, 0.2]
    snap = snapshot(robot, pose)
    tf = np.asarray(snap['shapes'][0]['base_from_shape'])
    local = np.array([[0, 0, 0], inside, outside, [1, 1, 1]])
    base = local @ tf[:3, :3].T + tf[:3, 3]
    assert keep_mask(base, snap).tolist() == [False, False, True, True]
    assert keep_mask(base, snap, padding_m=0)[1]


def test_ascii_and_binary_stl_hulls_are_scaled(tmp_path):
    tetra = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [0, 0, 100]], dtype=float)
    triangles = tetra[[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
    for binary in (False, True):
        path = tmp_path / "tetra.stl"
        if binary:
            data = bytes(80) + struct.pack('<I', 4)
            for triangle in triangles:
                data += struct.pack('<12fH', *np.r_[np.zeros(3), triangle.ravel()], 0)
            path.write_bytes(data)
        else:
            path.write_text('solid tetra\n' + '\n'.join(
                'vertex ' + ' '.join(map(str, p)) for p in triangles.reshape(-1, 3)) + '\nendsolid')
        robot = model(tmp_path, '<mesh filename="tetra.stl" scale="0.001 0.001 0.001"/>', padding=0)
        assert keep_mask(np.array([[.01, .01, .01], [.06, .06, .06]]), snapshot(robot)).tolist() == [False, True]


def test_collada_scene_transform_is_applied_before_urdf_scale(tmp_path):
    (tmp_path / 'tetra.dae').write_text('''
    <COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">
      <asset><unit meter="1"/><up_axis>Z_UP</up_axis></asset>
      <library_geometries><geometry id="g"><mesh>
        <source id="s"><float_array id="a">0 0 0 100 0 0 0 100 0 0 0 100</float_array>
          <technique_common><accessor source="#a" count="4" stride="3"/></technique_common>
        </source><vertices id="v"><input semantic="POSITION" source="#s"/></vertices>
      </mesh></geometry></library_geometries>
      <library_visual_scenes><visual_scene id="scene"><node><translate>100 0 0</translate>
        <node><matrix>1 0 0 0 0 1 0 200 0 0 1 0 0 0 0 1</matrix>
          <instance_geometry url="#g"/></node>
      </node></visual_scene></library_visual_scenes>
      <scene><instance_visual_scene url="#scene"/></scene>
    </COLLADA>''')
    robot = model(tmp_path, '<mesh filename="tetra.dae" scale="0.001 0.001 0.001"/>', padding=0)
    snap = snapshot(robot)
    assert np.allclose(snap['shapes'][0]['geometry']['bounds'], [[.1, .2, 0], [.2, .3, .1]])
    assert keep_mask(np.array([[.11, .21, .01], [.01, .01, .01]]), snap).tolist() == [False, True]


def test_missing_tf_is_not_replaced_with_identity(tmp_path):
    robot = model(tmp_path)
    def missing(link):
        raise RuntimeError('TF unavailable')
    with pytest.raises(RuntimeError, match='TF unavailable'):
        robot.snapshot('base_link', 1234, missing)


def test_snapshot_frame_and_timestamp_must_match(tmp_path):
    snap = snapshot(model(tmp_path))
    data = {'robot_snapshot_json': np.array(json.dumps(snap))}
    assert read_snapshot(data, 'base_link', 1)['stamp_ns'] == 1
    for frame, stamp in [('world', 1), ('base_link', 2)]:
        with pytest.raises(ValueError, match='frame/timestamp'):
            read_snapshot(data, frame, stamp)
    with pytest.raises(ValueError, match='기존 촬영'):
        read_snapshot({}, 'base_link', 1)


def test_save_keeps_raw_points_but_counts_only_non_robot_roi(tmp_path):
    robot = model(tmp_path)
    pose = np.eye(4); pose[:3, 3] = [.54, .08, .08]
    snap = snapshot(robot, pose)
    rng = np.random.default_rng(4)
    product = rng.uniform([.43, -.02, .03], [.47, .02, .1], (50, 3))
    arm = rng.uniform([.535, .075, .075], [.545, .085, .085], (100, 3))
    raw = np.vstack([product, arm])
    folder = open_session(tmp_path / 'session', SCAN)
    path, count = save_view(folder, raw, np.eye(4), 1, 'optical', SCAN, robot_snapshot=snap)
    assert count == len(product)
    with np.load(path, allow_pickle=False) as data:
        assert np.array_equal(data['points_camera_m'], raw)
        assert read_snapshot(data, 'base_link', 1)['shapes']
    with pytest.raises(ValueError, match='ROI points'):
        save_view(folder, arm, np.eye(4), 1, 'optical', SCAN, robot_snapshot=snap)


def inject_robot(folder, robot, error=np.eye(4)):
    """A moving arm inside the ROI; link poses are independent of camera TF error."""
    for i, path in enumerate(sorted(folder.glob('view-*.npz'))):
        with np.load(path, allow_pickle=False) as data:
            values = dict(data)
        pose = np.eye(4); pose[:3, 3] = [.54 + i * .001, .08, .08]
        rng = np.random.default_rng(i)
        arm = rng.normal(0, .004, (500, 3)) + pose[:3, 3]
        true_camera = values['base_from_camera'] @ error
        camera = (arm - true_camera[:3, 3]) @ true_camera[:3, :3]
        values['points_camera_m'] = np.vstack([values['points_camera_m'], camera])
        values['robot_snapshot_json'] = json.dumps(snapshot(robot, pose, int(values['stamp_ns'])))
        np.savez_compressed(path, **values)


def test_robot_and_table_filters_preserve_product_and_raw_capture(tmp_path):
    folder = make_session(tmp_path / 'session', error=np.eye(4), count=5)
    original, poses = read_views(folder, SCAN, remove_table=True)
    original_planes = calibration.read_planes(folder)[0]
    inject_robot(folder, model(tmp_path))
    before = {p.name: p.read_bytes() for p in folder.glob('view-*.npz')}
    filtered, filtered_poses = read_views(folder, SCAN, remove_table=True, remove_robot=True)
    assert all(np.array_equal(a, b) for a, b in zip(original, filtered))
    assert np.array_equal(poses, filtered_poses)
    planes = calibration.read_planes(folder, remove_robot=True)[0]
    assert all(np.allclose(a, b) for p, q in zip(original_planes, planes) for a, b in zip(p, q))
    assert before == {p.name: p.read_bytes() for p in folder.glob('view-*.npz')}
    assert view_main(['--session', str(folder), '--all', '--remove-robot', '--remove-table',
                      '--align-table', '--compare', '--info', '--output', str(tmp_path / 'out.ply')]) == 0
    ply = (tmp_path / 'out.ply').read_text()
    assert 'comment robot_removed true' in ply
    assert 'element vertex ' in ply


def test_robot_mask_uses_corrected_base_pose_before_table_alignment(tmp_path):
    error = np.eye(4); error[:3, 3] = [.04, -.02, 0]
    folder = make_session(tmp_path / 'session', error=error, count=5)
    class Correction:
        def apply(self, pose, *_): return pose @ error
    original, _ = read_views(folder, SCAN, Correction(), remove_table=True)
    inject_robot(folder, model(tmp_path), error)
    filtered, _ = read_views(folder, SCAN, Correction(), remove_table=True, remove_robot=True)
    assert all(np.allclose(a, b) for a, b in zip(original, filtered))


def test_legacy_session_remains_readable_but_explicit_robot_filter_fails(tmp_path):
    folder = make_session(tmp_path / 'session', error=np.eye(4), count=5)
    assert len(read_views(folder, SCAN)[0]) == 5
    with pytest.raises(ValueError, match='기존 촬영'):
        read_views(folder, SCAN, remove_robot=True)
    assert view_main(['--session', str(folder), '--remove-robot', '--info']) == 1
    with pytest.raises(ValueError, match='기존 촬영'):
        calibration.read_planes(folder, remove_robot=True)


@pytest.mark.parametrize('padding', [-.001, .051, float('nan'), float('inf')])
def test_invalid_padding_is_rejected(tmp_path, padding):
    with pytest.raises(ValueError, match='padding'):
        model(tmp_path, padding=padding)


def test_unexpanded_xacro_is_rejected(tmp_path):
    p = tmp_path / 'robot.xacro'
    p.write_text('<robot xmlns:xacro="http://ros.org/wiki/xacro"><xacro:include filename="arm"/></robot>')
    with pytest.raises(ValueError, match='xacro first'):
        RobotModel(p)


def write_config(path, scan):
    from pathlib import Path
    from product_scan.settings import load_settings
    _, gripper = load_settings(Path(__file__).parents[1] / 'config/scan.example.toml')
    path.write_text('\n'.join(
        [f'[{section}]\n' + '\n'.join(f'{k} = {json.dumps(v)}' for k, v in asdict(value).items())
         for section, value in [('scan', scan), ('gripper', gripper)]]))
    return path


def test_preview_cli_combines_robot_and_table_filters(tmp_path):
    from test_registration import make_session as box_session
    from product_scan.cli import main
    from product_scan.reconstruction import build_model

    folder, scan, _ = box_session(tmp_path)
    x, y = np.meshgrid(np.arange(.26, .64, .005), np.arange(-.19, .19, .005))
    table = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    for path in folder.glob('view-*.npz'):
        with np.load(path, allow_pickle=False) as data:
            values = dict(data)
        pose = values['base_from_camera']
        values['points_camera_m'] = np.vstack([
            values['points_camera_m'], (table - pose[:3, 3]) @ pose[:3, :3]])
        np.savez_compressed(path, **values)
    baseline = build_model(folder, scan, remove_table=True)
    inject_robot(folder, model(tmp_path))
    config = write_config(tmp_path / 'scan.toml', scan)
    output = tmp_path / 'preview'
    assert main(['preview', '--config', str(config), '--session', str(folder),
                 '--remove-robot', '--remove-table', '--output', str(output)]) == 0
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['robot_removed'] is True and summary['table_removed'] is True
    assert np.allclose(summary['size_m'], baseline.size_m)
    assert summary['volume_m3'] == pytest.approx(baseline.volume_m3, abs=1e-10)


def test_merge_cli_uses_each_capture_robot_pose_and_preserves_round_shape(tmp_path):
    from product_scan.cli import main
    from round_scan import SCAN as ROUND_SCAN, CONE, make_session as round_session
    from product_scan.merge import merge_sessions

    up = round_session(tmp_path / 'up', CONE, seed=71, pose_error=(0, 0))
    down = round_session(tmp_path / 'down', CONE, flipped=True, seed=72, pose_error=(0, 0))
    baseline = merge_sessions(up, down, ROUND_SCAN)
    robot = model(tmp_path)
    inject_robot(up, robot); inject_robot(down, robot)
    config = write_config(tmp_path / 'scan.toml', ROUND_SCAN)
    output = tmp_path / 'merged'
    assert main(['merge', '--method', 'round', '--config', str(config), '--up', str(up), '--down', str(down),
                 '--remove-robot', '--output', str(output)]) == 0
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['robot_removed'] is True and summary['problems'] == []
    assert summary['height_m'] == pytest.approx(baseline.quality['height_m'], abs=1e-10)
    assert summary['volume_m3'] == pytest.approx(baseline.volume_m3, abs=1e-10)
