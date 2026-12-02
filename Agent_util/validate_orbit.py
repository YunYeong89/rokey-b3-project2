"""Hardware-free orbit/merge regressions and optional recorded-SAM + MuJoCo camera replay.

python Agent_util/validate_orbit.py --reference-root /path/to/vision_with_ur5e
No controller or gripper connection is made. GT is used only for reporting tracking IoU.
"""
import argparse
import ast
from dataclasses import replace
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'Agent_util')]
from vision_project.grasp import GraspEngine, View, fuse, measured
from vision_project.model_loader import load_completion, load_grasp_clustering
from vision_project.perception import DetectionPipeline, DetectionResult, create_parser, empty_payload
from vision_project.planning import GraspPlanner, JUMP
from vision_project.robot import CameraGeometry, ModelKinematics, HOME_J, SCAN_J, orbit_views, task_pose
from validate_grasp import identity


def detector_class():
    """Load actual state methods without ROS import/startup; devices are supplied by tests."""
    scope = dict(json=json, sys=sys, Empty=Empty, SimpleQueue=SimpleQueue, time=time, cv2=cv2, np=np,
                 HOME_J=HOME_J, SCAN_J=SCAN_J, empty_payload=empty_payload, replace=replace,
                 ObjectDetector=object)
    tree = ast.parse((ROOT/'vision_project/detection.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GraspDetector']
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'detection.py', 'exec'), scope)
    return scope['GraspDetector']


class OrbitTests(unittest.TestCase):
    def test_optical_excursions_preserve_radius_and_center_target(self):
        center = np.array([.05, -.7, .4])
        camera = np.eye(4)
        camera[:3, :3] = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        camera[:3, 3] = center+[0, .4, 0]
        paths = list(orbit_views(center, camera))
        self.assertEqual(len(paths), 4)
        for _, poses in paths:
            for pose in poses:
                self.assertAlmostEqual(np.linalg.norm(pose[:3, 3]-center), .4)
                np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-12)
            np.testing.assert_allclose(poses[-1][:3, 2], (center-poses[-1][:3, 3])/.4, atol=1e-12)

    def test_close_primary_never_contributes_completion_when_extra_views_exist(self):
        module = load_completion()
        backend = module.CompletionPipeline.__new__(module.CompletionPipeline)
        backend.processor = SimpleNamespace(camera=np.array([0., 0., 0.]))
        rgb, depth, mask = np.zeros((8, 8, 3), np.uint8), np.full((8, 8), .4), np.ones((8, 8), bool)
        K, camera = (100., 100., 3.5, 3.5), np.eye(4)
        backend.view, backend.depths, backend.ownership = (rgb+1, mask, K, camera), [depth], mask
        backend.views = [View(rgb+2, [depth], mask, mask, K, camera)]
        backend.complete_primary = False
        seen = []
        cloud = np.random.default_rng(2).uniform([-.03, -.03, .4], [.03, .03, .48], (400, 3))
        def complete(views, measured, observations):
            seen.extend(views)
            self.assertEqual(len(observations), 1)
            return cloud, .1, 0
        backend.complete = complete
        result = backend(cloud)
        self.assertEqual(len(seen), 1)
        self.assertEqual(int(seen[0][0][0, 0, 0]), 2)
        self.assertFalse(result.fit['primary_completed'])
        self.assertEqual(result.fit['views'], 1)

    def test_multiview_fusion_keeps_new_measured_surface(self):
        rgb = np.zeros((32, 32, 3), np.uint8)
        depth = np.full((32, 32), .401, np.float32)
        mask = np.ones(depth.shape, bool)
        K = (100., 100., 15.5, 15.5)
        other = np.eye(4)
        other[0, 3] = .15
        reject = lambda frame: np.zeros(frame.shape, bool)
        cloud = fuse(rgb, [depth]*3, mask, reject, K, np.eye(4), .002,
                     [View(rgb, [depth]*3, mask, mask, K, other)])
        points = np.asarray(cloud.points)
        self.assertLess(points[:, 0].min(), -.05)
        self.assertGreater(points[:, 0].max(), .20)

    def test_orbit_rejects_remote_ik_branch_and_skips_collision(self):
        engine = GraspEngine.__new__(GraspEngine)
        engine.geometry = CameraGeometry()
        engine.tf = SimpleNamespace(tcp_camera=np.eye(4), solve=lambda *a, **kw: [np.ones(6)])
        engine.surfaces = lambda *a: np.zeros((0, 3))
        scene = SimpleNamespace(arm=lambda *a: (np.ones(1), set()))
        with patch('vision_project.grasp.PlanningScene', return_value=scene):
            self.assertEqual(list(engine.orbit([0., 0., .4], [np.ones((4, 4))], (1, 1, 1, 1), None, np.zeros(6))), [])
            self.assertTrue(all(d['reason'] == 'local_ik_or_joint_jump' for d in engine.orbit_diagnostics))
            engine.tf.solve = lambda *a, **kw: [np.full(6, .01)]
            with patch.object(GraspPlanner, 'clear', return_value=False):
                self.assertEqual(list(engine.orbit([0., 0., .4], [np.ones((4, 4))], (1, 1, 1, 1), None, np.zeros(6))), [])
                self.assertTrue(all(d['reason'] == 'arm_or_environment_collision' for d in engine.orbit_diagnostics))

    def test_tracker_refuses_neighbor_without_depth_support(self):
        pipeline = DetectionPipeline.__new__(DetectionPipeline)
        pipeline.args = SimpleNamespace(model='sam2')
        support = np.zeros((20, 20), bool)
        support[2:8, 2:8] = True
        pipeline.project_support = lambda *a: support
        wrong = np.zeros_like(support)
        wrong[12:18, 12:18] = True
        pipeline.guided = lambda *a: wrong[None]
        pipeline.filter = lambda masks, *a: (masks, None, None)
        with self.assertRaisesRegex(ValueError, 'could not be matched'):
            pipeline.track_target(None, None, None, None, None)

    def test_capture_failure_returns_checked_path_and_keeps_only_anchor(self):
        cls = detector_class()
        detector = cls.__new__(cls)
        depth, mask = np.full((20, 20), .4), np.ones((20, 20), bool)
        K = (100., 100., 9.5, 9.5)
        path = np.vstack([np.zeros(6), np.ones(6)*.01, np.ones(6)*.02])
        q, moves = np.zeros(6), []
        def move(rows):
            moves.append(rows.copy())
            q[:] = rows[-1]
        detector.robot = SimpleNamespace(move_path=move, validate_plan=lambda *a: None,
            joints=lambda: np.degrees(q), pose=lambda: None, validate_model=lambda *a: None)
        detector.engine = SimpleNamespace(tf=None, gripper=lambda d: np.zeros_like(d, bool),
            orbit=lambda *a: iter([('yaw+15', path, {})]), orbit_diagnostics=[])
        detector.pipeline = SimpleNamespace(geometry=CameraGeometry(),
            track_target=lambda *a: (_ for _ in ()).throw(ValueError('no matching mask')))
        detector.source = SimpleNamespace(stamp_ns=10, read=lambda **kw: (11, 11, (np.zeros((20, 20, 3), np.uint8), depth)))
        detector.args = SimpleNamespace(motion_timeout=1)
        detector.publish = lambda *a: None
        detector.settle_after_motion = lambda state: setattr(detector, 'fresh_after_ns', 0)
        detector.camera_intrinsics = lambda: K
        detector.still_depths = lambda *a: [depth]
        detector.observe_orbit(np.zeros((20, 20, 3), np.uint8), [depth], mask, K, None, np.zeros(6))
        self.assertEqual(len(detector.target_views), 1)
        np.testing.assert_allclose(moves[-1], path[-2::-1])
        np.testing.assert_allclose(q, 0)

    def test_state_flow_passes_anchor_to_final_plan_without_completing_close_view(self):
        cls = detector_class()
        scope = dict(GraspDetector=cls, SimpleNamespace=SimpleNamespace, np=np, SimpleQueue=SimpleQueue,
                     Event=Event, time=time, empty_payload=empty_payload)
        tree = ast.parse((ROOT/'Agent_util/validate_ros.py').read_text())
        nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                 and n.name in ('Source', 'fake_node', 'drive')]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'validate_ros.py', 'exec'), scope)
        detector, events, _ = scope['fake_node']()
        detector.camera_intrinsics = lambda: (100., 100., 9.5, 9.5)
        detector.args.orbit = True
        mask = np.ones((20, 20), bool)
        result = DetectionResult(mask[None], np.zeros((1, 4)), np.zeros(1, int), ['spam-0'],
                                 np.ones(1), np.ones(1), 'fine')
        detector.pipeline.fine = lambda *a: result
        detector.pipeline.track_target = lambda *a: (mask, {})
        captured = []
        original = detector.engine.plan
        def plan(*a, **kw):
            captured.append(kw)
            return original(*a, **kw)
        detector.engine.plan = plan
        detector.view_points = lambda view: np.ones((30, 3))
        def observe(rgb, depths, mask, K, pose, joints):
            events.append(('detailed_orbit', None))
            detector.target_views = [View(rgb, depths, mask, mask, K, np.eye(4), name)
                                     for name in ('individual_anchor', 'moving_001')]
        detector.observe_orbit = observe
        scope['drive'](detector)
        self.assertEqual(detector.state, 'grasp_ready')
        self.assertEqual(len(captured), 2)
        self.assertTrue(captured[0]['observe_only'])
        self.assertFalse(captured[1]['complete_primary'])
        self.assertEqual(captured[1]['views'][0].name, 'moving_001')
        names = [e[0] for e in events]
        self.assertLess(names.index('path'), names.index('detailed_orbit'))
        self.assertLess(names.index('detailed_orbit'), max(i for i, n in enumerate(names) if n == 'plan'))


def replay(reference, names, continuous=False):
    import torch
    torch.set_num_threads(4)
    from validate_grasp import ModelKinematics
    raw = json.loads((reference/'configs/m0609/calibration.json').read_text())
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = raw['rotation'], raw['translation']
    transform = np.linalg.inv(ModelKinematics(CameraGeometry()).pinch_controller) @ transform
    transform[:3, 3] *= 1000
    geometry = CameraGeometry(transform)
    options = create_parser().parse_args([])
    engine = GraspEngine(options, geometry)
    load_grasp_clustering()
    from instruction import Sam2Segmenter
    pipeline = DetectionPipeline.__new__(DetectionPipeline)
    pipeline.args, pipeline.geometry = options, geometry
    pipeline.segmenter, pipeline.predictor = Sam2Segmenter('sam2.1_small', 'mps'), None
    pipeline.background, pipeline.gripper_region, pipeline.gripper_filter = None, None, None
    sys.path[:0] = [str(reference), str(reference/'Agent_util')]
    import mujoco
    from check_centroids import render
    model = mujoco.MjModel.from_xml_path(str(reference/'assets/scene/scene_m0609.mjcf'))
    rows = []
    for name in names:
        folder = reference/'Agent_util/octmae_grasp_20261202'/name
        if not (folder/'pre_grasp_perception.npz').exists():
            folder = reference/'Agent_util/octmae_orbit_grasp_test'/name
        scan, final = np.load(folder/'perception.npz'), np.load(folder/'pre_grasp_perception.npz')
        index, q = identity(scan), scan['joints']
        pose, K = task_pose(engine.tf.base_tcp(q) @ engine.tf.pinch_controller), scan['intrinsics']
        pipeline.gripper_region = cv2.imread(str(reference/'configs/m0609/gripper_mask.png'), 0) > 0
        engine.configure(K, scan['depths'][0].shape, pipeline)
        mask = scan['ownership_masks'][index]
        core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        anchor = View(scan['rgb'], scan['depths'], core, mask, K, geometry.base_camera(pose), 'scan2')
        points = measured(anchor.depths, engine.gripper, K, anchor.base_camera, stride=1, region=core)
        if continuous:
            selected = DetectionResult(mask[None], np.zeros((1, 4)), np.zeros(1, int), [name],
                                       np.ones(1), np.ones(1), 'fine')
            observation = engine.plan(scan['rgb'], scan['depths'], selected, K, pose, q, observe_only=True)
            if not observation:
                raise AssertionError(f'{name}: individual observation unavailable: {engine.stats}')
            q = observation[0].pre
            color, frames, ids, _ = render(model, q, 5)
            pose = task_pose(engine.tf.base_tcp(q) @ engine.tf.pinch_controller)
            mask, _ = pipeline.track_target(color, frames[0], K, pose, points)
            core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            anchor = View(color, frames, core, mask, K, geometry.base_camera(pose), 'individual_anchor')
            points = measured(frames, engine.gripper, K, anchor.base_camera, stride=1, region=core)
            final = dict(rgb=color, depths=np.array(frames), joints=q, ownership_masks=mask[None],
                         truth=ids == model.body(name).id)
        views = [anchor]
        center = np.percentile(points, (2, 98), axis=0).mean(0)
        if continuous:
            path, _, _ = engine.continuous_orbit(center, anchor.depths, K, pose, q)
            planned = [(f'moving_{i:03d}', path[:i+1], {}) for i in range(4, len(path)-1, 4)]
        else:
            planned = engine.orbit(center, anchor.depths, K, pose, q)
        for label, path, diagnostic in planned:
            rgb, depths, ids, _ = render(model, path[-1], 1 if continuous else 5)
            view_pose = task_pose(engine.tf.base_tcp(path[-1]) @ engine.tf.pinch_controller)
            try:
                target, tracking = pipeline.track_target(rgb, depths[0], K, view_pose, points)
            except ValueError as error:
                diagnostic.update(status='unmatched', reason=str(error))
                continue
            truth = ids == model.body(name).id
            diagnostic.update(status='captured', iou=float((target & truth).sum()/max((target | truth).sum(), 1)),
                              **tracking)
            views.append(View(rgb, depths, cv2.erode(target.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool),
                              target, K, geometry.base_camera(view_pose), label))
        index, q = identity(final), final['joints']
        pose = task_pose(engine.tf.base_tcp(q) @ engine.tf.pinch_controller)
        result = DetectionResult(final['ownership_masks'][[index]], np.zeros((1, 4)), np.zeros(1, int),
                                 [name], np.ones(1), np.ones(1), 'fine')
        plans = engine.plan(final['rgb'], final['depths'], result, K, pose, q,
                            views=views[1:] if continuous else views, complete_primary=continuous)
        row = dict(target=name, views=len(views), poses=len(plans), orbit=engine.orbit_diagnostics,
                   quality=engine.diagnostics, stats=engine.stats)
        rows.append(row)
        print(f'{name}: {len(views)} views, {len(plans)} plans, completion={engine.diagnostics[name].get("completion")}', flush=True)
        from vision_project.grasp_recording import GraspRecorder
        GraspRecorder(options, geometry, ROOT/'Agent_util/artifacts/orbit').save(
            bgr=cv2.cvtColor(final['rgb'], cv2.COLOR_RGB2BGR), depth=final['depths'][0], depths=final['depths'],
            result=result, intrinsics=K, pose=pose, joints=q, plans=plans, selected=engine.best(plans), engine=engine,
            stage='final_grasp', stamp_ns=0, views=views[1:] if continuous else views,
            orbit_diagnostics=engine.orbit_diagnostics)
    output = ROOT/'Agent_util/artifacts/orbit/report.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-root', type=Path)
    parser.add_argument('--target', nargs='+', default=['sprite_1', 'pepero_1', 'spam_2'])
    parser.add_argument('--continuous', action='store_true')
    args = parser.parse_args()
    outcome = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(OrbitTests))
    if not outcome.wasSuccessful():
        raise SystemExit(1)
    if args.reference_root:
        replay(args.reference_root.resolve(), args.target, args.continuous)
