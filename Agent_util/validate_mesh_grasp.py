"""Mesh backend port (vision_with_ur5e vision/mesh_grasp.py): unit checks and real product_scan_3d views.

python Agent_util/validate_mesh_grasp.py [--reference-root /path/to/vision_with_ur5e] [--stride 4]
  1. unit checks (ported from vision_with_ur5e Agent_util/test_mesh_grasp.py, plus package table/CLI wiring)
  2. with --reference-root: registration bit-identical to the reference MeshPipeline on a real view
  3. real D435i product_scan_3d views (--scan-root, the rokey-b3-project2 feature/product-scan-3d clone)
Session poses are evaluation only, never registration input.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'Agent_util')]
from vision_project.grasp import GraspEngine
from vision_project.mesh_grasp import MeshGraspPlanner, MeshPipeline, mesh_scene, rigid, transform_points
from vision_project.perception import create_parser
from vision_project.planning import ARM_GAP, UP, PlanningScene, hand_cores
from vision_project.robot import HOME_J, SCAN_J, CameraGeometry, ModelKinematics

INTRINSICS = (383., 383., 320., 240.)  # nominal D435 640x480 depth pinhole for the scan-view re-projection
SHAPE = (480, 640)
SESSIONS = (('coke_bc_20261203', 'coke_bc_up', 'camera_correction_coke_bc.json', 'coke_bc'),
            ('coke_bc_20261203', 'coke_bc_down', 'camera_correction_coke_bc.json', 'coke_bc'),
            ('shin_ramen_sc_20261202', 'shin_ramen_sc_up', 'camera_correction_shin_ramen_sc.json', 'cup'),
            ('shin_ramen_sc_20261202', 'shin_ramen_sc_down', 'camera_correction_shin_ramen_sc.json', 'cup'),
            ('pepero_20261202', 'pepero_up', 'camera_correction_pepero.json', 'pepero'),
            ('pepero_20261202', 'pepero_down', 'camera_correction_pepero.json', 'pepero'))


class MeshGraspTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = MeshPipeline()
        cls.pipeline.processor.camera = np.array([0., .2, .6])
        cls.planner = MeshGraspPlanner(ModelKinematics(CameraGeometry()), 3, cls.pipeline.config)

    def result(self, key, translation=(0., -.65, .6), yaw=180):
        asset = next(a for a in self.pipeline.assets if a.key == key)
        pose = rigid(Rotation.from_euler('z', yaw, degrees=True).as_matrix(), translation)
        return SimpleNamespace(asset=asset, object_pose=pose, model_points=transform_points(asset.points, pose),
                               model_normals=asset.normals@pose[:3, :3].T,
                               mesh_parts=[(transform_points(p, pose), f) for p, f in asset.parts],
                               fit={'camera_base': self.pipeline.processor.camera.tolist(), 'similarity': 1.})

    def test_01_library_frames_and_outward_normals(self):
        self.assertEqual([a.key for a in self.pipeline.assets], ['cup', 'pepero', 'coke_bc'])
        sizes = {a.key: np.ptp(np.concatenate([v for v, _ in a.parts]), 0) for a in self.pipeline.assets}
        np.testing.assert_allclose(sizes['pepero'], [.088, .024, .163], atol=1e-5)
        np.testing.assert_allclose(sizes['coke_bc'], [.067516, .067516, .124282], atol=1e-3)
        for asset in self.pipeline.assets:
            self.assertTrue(np.allclose(np.linalg.norm(asset.normals, axis=1), 1))
            self.assertGreater(np.einsum('ij,ij->i', asset.normals, asset.points).min(), -1e-9)

    def test_02_noisy_partial_identifies_mesh_without_label(self):
        camera = self.pipeline.processor.camera
        for key, yaw in (('pepero', 147), ('coke_bc', 30), ('cup', 75)):
            expected = self.result(key, yaw=yaw)
            facing = np.einsum('ij,ij->i', expected.model_normals, camera-expected.model_points) > 0
            measured = expected.model_points[facing]+np.random.default_rng(3).normal(0, .0007, (facing.sum(), 3))
            result = self.pipeline(measured)
            self.assertEqual(result.fit['asset'], key)
            self.assertEqual(len(result.fit['ranking']), 3)
            self.assertLess(np.linalg.norm(result.object_pose[:3, 3]-expected.object_pose[:3, 3]), .006)
            self.assertGreater(result.fit['similarity'], .8)
            self.assertGreater(result.fit['similarity_margin'], .1)

    def test_03_candidate_counts_and_tilts(self):
        candidates = list(self.planner.poses(self.result('coke_bc')))
        self.assertEqual(len(candidates), 72)
        for profile, angle, roll, tcp in candidates:
            self.assertEqual(angle % 10, 0)
            self.assertTrue(np.allclose(tcp[:3, :3].T@tcp[:3, :3], np.eye(3)))
            self.assertAlmostEqual(np.linalg.det(tcp[:3, :3]), 1)
            beta = 90 if profile == 'center_side' else 45
            self.assertAlmostEqual(tcp[:3, 2]@(-UP), np.cos(np.radians(beta)))
            self.assertGreater(tcp[:3, 0]@UP, 0)  # camera side up, as the package's frontal grasps
        model = self.result('coke_bc').model_points
        top = [tcp for name, _, _, tcp in candidates if name == 'top_45']
        self.assertAlmostEqual(top[0][2, 3], model[:, 2].max()-.03)
        self.assertEqual(len(list(self.planner.poses(self.result('pepero')))), 2)

    def test_04_empty_depth_rejected_and_oversize_not_clamped(self):
        with self.assertRaises(ValueError):
            self.pipeline(np.empty((0, 3)))
        result = self.result('coke_bc')
        _, _, _, tcp = next(self.planner.poses(result))
        local = (result.model_points-tcp[:3, 3])@tcp[:3, :3]
        local[:, 1] *= 3
        local[:, 2] *= 3
        fitted, reason = self.planner.opening(local@tcp[:3, :3].T+tcp[:3, 3], result.model_normals, tcp)
        self.assertIsNone(fitted)
        self.assertEqual(reason, 'width_exceeds_max')

    def test_05_native_mesh_ownership_and_carried_collision(self):
        a = self.result('pepero', translation=(0, 0, .7), yaw=0)
        b = self.result('pepero', translation=(.15, 0, .7), yaw=0)
        scene = PlanningScene([], table=False, meshes=[(i, r.mesh_parts, r.model_points, np.array([0., 1., 1.]))
                                                      for i, r in enumerate((a, b))])
        self.assertEqual(set(scene.targets), {0, 1})
        self.assertEqual(set(scene.carried), {0, 1})
        self.assertAlmostEqual(scene.carried_clearance(0, np.eye(4)), .02)
        clearance = scene.carried_clearance(0, rigid(np.eye(3), [.05, 0, 0]))
        self.assertGreater(clearance, .005)
        self.assertLess(clearance, .02)
        delta = rigid(np.eye(3), [.15, 0, 0])
        self.assertLess(scene.carried_clearance(0, delta), 0)
        contacts = scene.carried_contacts(0, delta)
        self.assertTrue(any(scene.owner[g] == 1 and distance < 0 for g, distance in contacts.items()))
        self.assertEqual(len(scene.samples), len(a.model_points)+len(b.model_points))  # no hidden-depth extrusion
        tcp = rigid(np.eye(3), a.model_points.mean(0)-hand_cores()[0][0])
        scene.open(.05)
        self.assertLess(scene.hand(tcp, margin=.02)[1], 0)
        self.assertFalse(scene.target_clear(tcp, 0))

    def test_06_mesh_scene_keeps_table_obstacle_and_mount_exclusion(self):
        far = self.result('pepero', translation=(2., 0, .5))
        plain = PlanningScene([])
        meshed = PlanningScene([], meshes=[(0, far.mesh_parts, far.model_points, np.zeros(3))])
        for q in np.radians([HOME_J, SCAN_J]):
            (d0, p0), (d1, p1) = plain.arm(q, ARM_GAP), meshed.arm(q, ARM_GAP)
            self.assertEqual(p0, p1)
            self.assertGreaterEqual(min(d0[0], d1[0]), ARM_GAP)  # the bolted base is not a table collision
        below = rigid(np.diag([1., -1., -1.]), [.5, 0., -.1])  # open pads (44 mm behind the TCP) inside the table
        self.assertLess(plain.hand(below)[0], 0)
        self.assertLess(meshed.hand(below)[0], 0)

    def test_07_mesh_scene_preserves_unassigned_obstacles(self):
        result = self.result('pepero')
        measured = result.model_points[::4]
        obstacle = np.array([[.3, -.65, .6], [.31, -.65, .6]])
        scene = mesh_scene(np.vstack((measured, obstacle)), self.pipeline.processor.camera,
                           [('arbitrary_name', None, result)], [measured])
        self.assertTrue((scene.sample_owners == -1).any())
        self.assertEqual((scene.sample_owners == 0).sum(), len(result.model_points))

    def rank_scenario(self, profiles=('first', 'later'), front_fails=False, front_ik_fails=False):
        planner = copy.copy(self.planner)
        planner.top_k = 1
        first, second = rigid(np.eye(3), [0, 0, .5]), rigid(np.eye(3), [1, 0, .5])
        planner.poses = lambda result: iter([(profiles[0], 0., 0., first), (profiles[1], 10., 0., second)])
        planner.opening = lambda points, normals, tcp: ((None, 'width_exceeds_max')
            if front_fails and tcp[0, 3] < .5 else ((.08, .07, tcp[:3, 3].copy(), tcp), None))  # (gap, width, pad center, TCP)

        def solve(pose, joints, starts):
            if front_ik_fails and pose[0, 3] < .5:
                return []
            q = planner.scan_joints+(1. if pose[0, 3] < .5 else .1)
            return [q, q.copy()]  # duplicate IK branches must not change the winning score

        planner.tf = SimpleNamespace(tcp_camera=np.eye(4), solve=solve)
        scene = SimpleNamespace(arm=lambda *a, **kw: (np.array([.02]), set()), open=lambda gap: 0.,
                                hand=lambda *a, **kw: np.array([.02]), target_clear=lambda *a: True,
                                arm_target_clear=lambda *a: True)
        result = self.result('coke_bc')
        return planner, planner(scene, result, 0, result.model_points, np.zeros(3), np.zeros(6), observe_only=True)

    def test_08_global_score_checks_later_candidate_with_top_k_one(self):
        planner, found = self.rank_scenario()
        self.assertEqual((planner.stats['candidates'], planner.stats['feasible'], len(found)), (2, 2, 1))
        self.assertEqual(found[0].terms['profile'], 'later')
        self.assertGreater(planner.audit[1]['total_score'], planner.audit[0]['total_score'])
        self.assertFalse(found[0].terms['pick_allowed'])
        self.assertTrue(planner.queries[0]['feasible'])

    def test_09_front_feasible_skips_higher_scoring_top(self):
        planner, found = self.rank_scenario(('front_center', 'front_top_45'))
        self.assertEqual(found[0].terms['profile'], 'front_center')
        self.assertEqual((planner.stats['evaluated'], planner.stats['skipped_lower_priority']), (1, 1))
        self.assertIsNone(planner.audit[1]['feasible'])

    def test_10_top_is_fallback_only_when_front_fails(self):
        planner, found = self.rank_scenario(('front_center', 'front_top_45'), front_fails=True)
        self.assertEqual((found[0].terms['profile'], found[0].terms['profile_priority']), ('front_top_45', 1))
        self.assertEqual(planner.stats['evaluated'], 2)

    def test_11_cross_instance_front_beats_top_with_higher_raw_score(self):
        front = SimpleNamespace(score=10., terms=dict(global_score=True, profile_priority=0, current_joint_travel=1.))
        top = SimpleNamespace(score=99., terms=dict(global_score=True, profile_priority=1, current_joint_travel=.1))
        self.assertIs(GraspEngine.best([top, front]), front)

    def test_12_front_geometry_alone_does_not_disable_top(self):
        planner, found = self.rank_scenario(('front_center', 'front_top_45'), front_ik_fails=True)
        self.assertEqual(found[0].terms['profile'], 'front_top_45')
        self.assertEqual((planner.stats['ik_or_arm_path'], planner.stats['evaluated']), (1, 2))

    def test_13_cli_selects_mesh_engine(self):
        engine = GraspEngine(create_parser().parse_args(['--grasp-backend', 'mesh']), CameraGeometry())
        self.assertIsInstance(engine.pipeline, MeshPipeline)
        self.assertIsInstance(engine.planner, MeshGraspPlanner)
        np.testing.assert_allclose(engine.planner.scan_joints, np.radians(SCAN_J))


def load_view(path, correction, roi):
    data = np.load(path)
    camera_points = data['points_camera_m'][np.isfinite(data['points_camera_m']).all(1)]
    base_camera = data['base_from_camera']@correction
    points = transform_points(camera_points, base_camera)
    inside = ((points >= roi[0]) & (points <= roi[1])).all(1)
    # Instance-mask stand-in: the largest 6 mm-connected cluster removes table residue and robot parts.
    index = np.flatnonzero(inside)
    graph = cKDTree(points[index]).sparse_distance_matrix(cKDTree(points[index]), .006, output_type='coo_matrix')
    labels = connected_components(graph, directed=False)[1]
    inside[index[labels != np.bincount(labels).argmax()]] = False
    fx, fy, cx, cy = INTRINSICS
    z = camera_points[:, 2]
    uv = np.rint(camera_points[:, :2]/z[:, None]*[fx, fy]+[cx, cy]).astype(int)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < SHAPE[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < SHAPE[0])
    depth = np.full(SHAPE, np.inf)
    np.minimum.at(depth, (uv[ok, 1], uv[ok, 0]), z[ok])
    front = ok & inside & (z <= depth[uv[:, 1].clip(0, SHAPE[0]-1), uv[:, 0].clip(0, SHAPE[1]-1)])
    mask = np.zeros(SHAPE, bool)
    mask[uv[front, 1], uv[front, 0]] = True
    depth[~np.isfinite(depth)] = 0
    return points[inside], base_camera, mask, depth.astype(np.float32)


def register(pipeline, points, base_camera, mask, depth):
    pipeline.processor.camera = base_camera[:3, 3]
    pipeline.view = None, mask, INTRINSICS, base_camera
    pipeline.depths = [depth]
    return pipeline(points)


def check_identical(pipeline, reference_root, sample):
    """The reference MeshPipeline, fed the same assets and inputs, must give the same registration."""
    sys.path.insert(0, str(reference_root))
    from vision import mesh_grasp as reference
    original = object.__new__(reference.MeshPipeline)
    original.config, original.assets = pipeline.config, pipeline.assets
    original.processor, original.view, original.depths = SimpleNamespace(camera=None), None, None
    ours, theirs = register(pipeline, *sample), register(original, *sample)
    for a, b in zip(ours.fit['ranking'], theirs.fit['ranking']):
        assert a['asset'] == b['asset'] and a['similarity'] == b['similarity'], (a, b)
        np.testing.assert_array_equal(a['T_base_object'], b['T_base_object'])
    np.testing.assert_array_equal(ours.model_points, theirs.model_points)
    return ours.fit['asset']


def truth(name, files, correction, roi, pipeline):
    """Evaluation-only object center (and rotation for the pepero reference box)."""
    asset = next(a for a in pipeline.assets if a.key == name)
    height = float(np.ptp(np.concatenate([v for v, _ in asset.parts]), 0)[2])
    if name in ('coke_bc', 'cup'):
        fused = np.concatenate([load_view(f, correction, roi)[0] for f in files])
        x, y = fused[(fused[:, 2] > .03) & (fused[:, 2] < .10)][:, :2].T
        a, b, _ = np.linalg.lstsq(np.column_stack((x, y, np.ones(len(x)))), x*x+y*y, rcond=None)[0]
        return np.array([a/2, b/2, height/2]), None
    pose = np.linalg.inv(asset.mesh_to_object)  # the reference box was saved in the pepero_up scan base frame
    return pose[:3, 3], pose[:3, :3]


def scan_report(pipeline, scan_root, stride, reference_root):
    rows, sessions = [], {}
    for result_dir, session, correction_name, expected in SESSIONS:
        folder = scan_root/'results'/result_dir/'raw'/session
        settings = json.loads((folder/'session.json').read_text())['scan']
        roi = np.array([settings['roi_min_m'], settings['roi_max_m']])
        roi[0, 2] = .01  # the table plane is not part of an instance mask
        correction = np.array(json.loads((scan_root/'config'/correction_name).read_text())['matrix'])
        files = sorted(folder.glob('view-*.npz'))
        if session == 'coke_bc_up' and reference_root:
            print(f'Identical to reference MeshPipeline: '
                  f'{check_identical(pipeline, reference_root, load_view(files[0], correction, roi))}', flush=True)
        center, rotation = (truth(expected, files, correction, roi, pipeline) if session not in ('pepero_down', 'shin_ramen_sc_up', 'shin_ramen_sc_down')
                            else (None, None))
        for path in files[::stride]:
            points, base_camera, mask, depth = load_view(path, correction, roi)
            result = register(pipeline, points, base_camera, mask, depth)
            pose = result.object_pose
            row = dict(session=session, view=path.name, expected=expected, selected=result.fit['asset'],
                       correct=result.fit['asset'] == expected, points=len(points),
                       similarity=result.fit['similarity'], margin=result.fit['similarity_margin'],
                       ranking=[(r['asset'], r['similarity'], r['rmse_m'], r['inlier_ratio'])
                                for r in result.fit['ranking']],
                       center_m=pose[:3, 3].tolist(), up_tilt_deg=float(np.degrees(np.arccos(min(1., abs(pose[2, 2]))))),
                       seconds=result.latency['registration_ms']/1000)
            if center is not None and row['correct']:
                row['center_error_mm'] = float(np.linalg.norm(pose[:3, 3]-center)*1000)
                row['center_error_xyz_mm'] = ((pose[:3, 3]-center)*1000).tolist()
            if rotation is not None and row['correct']:
                # A box is unchanged by 180 deg turns about its own axes.
                flips = [np.diag(s) for s in ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1))]
                row['rotation_error_deg'] = float(min(
                    Rotation.from_matrix(rotation.T@pose[:3, :3]@f).magnitude() for f in flips)*180/np.pi)
            rows.append(row)
        done = [r for r in rows if r['session'] == session]
        sessions[session] = dict(views=len(done), correct=sum(r['correct'] for r in done),
                                 truth_center_m=None if center is None else center.tolist(),
                                 **{key: float(np.median([r[key] for r in done if key in r])) for key in
                                    ('center_error_mm', 'rotation_error_deg', 'similarity', 'margin', 'seconds')
                                    if any(key in r for r in done)})
        print(f'Real scan {session}: {json.dumps(sessions[session])}', flush=True)
    return dict(intrinsics=INTRINSICS, sessions=sessions, rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-root', type=Path)
    parser.add_argument('--scan-root', type=Path, default=ROOT/'rokey-b3-project2/product_scan_3d')
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--output', type=Path, default=ROOT/'Agent_util/artifacts/mesh_grasp')
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MeshGraspTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.scan_root.is_dir():
        args.output.mkdir(parents=True, exist_ok=True)
        report = scan_report(MeshPipeline(), args.scan_root, args.stride, args.reference_root)
        (args.output/'real_scans.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
