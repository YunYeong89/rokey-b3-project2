"""Offline ROS-package geometry checks and optional recorded-SAM/independent MuJoCo replay.

Usage: python Agent_util/validate_grasp.py --reference-root /path/to/vision_with_ur5e
Ground truth selects/scorers instances in the replay; masks/geometry supplied to the planner are predicted RGB-D.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not os.environ.get('VISION_TEST_INSTALLED'):
    sys.path.insert(0, str(ROOT))
from vision_project import calibration
from vision_project.environment import table_bounds
from vision_project.grasp import GraspEngine
from vision_project.perception import create_parser, DetectionResult, tracked_objects
from vision_project.planning import (Centroid, GraspPlanner, PlanningScene, PRE, LIFT, STEPS, UP,
                                     grasp_centroids, scene_clouds)
from vision_project.robot import CameraGeometry, ModelKinematics, HOME_J, task_pose, matrix


class GeometryTests(unittest.TestCase):
    def test_fixed_table_geometry_uses_confirmed_base_frame_bounds(self):
        np.testing.assert_allclose(table_bounds(), [[-.275, -.325, -.5], [.925, .325, 0.]])
        scene = PlanningScene([])
        table = scene.table_geom
        np.testing.assert_allclose(scene.model.geom_pos[table], [.325, 0., -.25])
        np.testing.assert_allclose(scene.model.geom_size[table], [.6, .325, .25])
        self.assertEqual(scene.owner[table], -1)

    def test_table_blocks_hand_even_when_target_is_ignored(self):
        scene = PlanningScene([(np.array([[3., 3., 3.]]), np.zeros(3), .02, 0)])
        tcp = np.eye(4)
        for ignore in (None, 0):
            tcp[:3, 3] = [.3, 0., -.1]
            self.assertLess(scene.hand(tcp, ignore=ignore)[0], 0.)
            tcp[:3, 3] = [.3, 0., .5]
            self.assertGreaterEqual(scene.hand(tcp, ignore=ignore)[0], .003)

    def test_table_blocks_moving_arm_without_rejecting_mounted_home(self):
        scene = PlanningScene([])
        self.assertGreaterEqual(scene.arm(np.radians(HOME_J), .003)[0][0], .003)
        penetrating = np.radians([0., 40., 90., 0., 90., 90.])
        self.assertLess(scene.arm(penetrating, .003)[0][0], 0.)
        geoms, _ = scene.collide('arm', .003)
        mounting = (geoms == scene.table_geom).any(1) & np.isin(geoms, scene.table_mount_geoms).any(1)
        self.assertFalse(mounting.any())
        self.assertTrue((geoms == scene.table_geom).any())

    def test_calibrated_camera_and_controller_frame(self):
        geometry = CameraGeometry(calibration.load())
        k = ModelKinematics(geometry)
        for q in (np.zeros(6), np.radians([-90, -55, 85, 0, 90, 90])):
            tcp = k.base_tcp(q)
            pose = k.controller_pose(tcp)
            np.testing.assert_allclose(geometry.base_camera(pose), k.base_camera(q), atol=1e-9)
            optical = k.model.body('wrist_camera_color_optical_frame').id
            np.testing.assert_allclose(matrix(k.data.xmat[optical], k.data.xpos[optical]), k.base_camera(q), atol=1e-9)
        scene = PlanningScene([(np.array([[3., 3., 3.]]), np.zeros(3), .02, -1)], k.tcp_camera)
        mujoco.mj_kinematics(scene.model, scene.data)
        for prefix in ('arm_', 'hand_'):
            optical = scene.model.body(prefix+'wrist_camera_color_optical_frame').id
            pinch = scene.model.site(prefix+'rg2_pinch').id
            world = matrix(scene.data.site_xmat[pinch], scene.data.site_xpos[pinch]) @ k.tcp_camera
            np.testing.assert_allclose(matrix(scene.data.xmat[optical], scene.data.xpos[optical]), world, atol=1e-9)

    def test_thin_middle_and_target_only_ownership(self):
        angles, heights = np.linspace(-np.pi/2, np.pi/2, 60), np.linspace(.3, .334, 20)
        target = np.array([[.04*np.sin(a), -.76+.04*np.cos(a), z] for a in angles for z in heights])
        camera = np.array([0., -.4, .35])
        sections = grasp_centroids(target, camera, target, np.ones(len(target)), axis=UP)
        self.assertEqual(len(sections), 1)
        self.assertAlmostEqual(sections[0].point[2], .317)
        samples = np.array([[-.0399, -.755, .316], [-.0399, -.755, .28], [.15, -.75, .316]])
        clouds = scene_clouds(samples, camera, [target], round_ownership=True)
        owned = np.concatenate([p for p, _, _, owner in clouds if owner == 0])
        other = np.concatenate([p for p, _, _, owner in clouds if owner == -1])
        self.assertLess(np.linalg.norm(owned-samples[0], axis=1).min(), 1e-8)
        for point in samples[1:]:
            self.assertLess(np.linalg.norm(other-point, axis=1).min(), 1e-8)

    def test_opening_and_extraction(self):
        p = GraspPlanner(ModelKinematics(CameraGeometry(calibration.load())), 3)
        center = np.array([0., -.75, .35])
        for diameter in (.08, .1):
            a, z = np.meshgrid(np.linspace(-np.pi/2, np.pi/2, 80), np.linspace(-.06, .06, 31))
            normal = np.column_stack([np.sin(a.ravel()), np.cos(a.ravel()), np.zeros(a.size)])
            target = center + normal*diameter/2 + z.ravel()[:, None]*UP
            p.section = Centroid(center, UP, .8, 'round', diameter)
            rows = p.candidates(center, np.array([0., -1., 0.]), target, (target, normal), UP)
            if diameter+.01 > p.max_gap:
                self.assertFalse(rows)
                continue
            self.assertTrue(rows)
            for tcp, gap, width, *_ in rows:
                self.assertAlmostEqual(gap-width, .01)
                self.assertAlmostEqual(width, diameter)
                reach, leave = p.moves(tcp)
                np.testing.assert_allclose(reach[-1], tcp)
                np.testing.assert_allclose(leave[STEPS-1, :3, 3], tcp[:3, 3]+LIFT*UP)
                np.testing.assert_allclose(leave[-1, :3, 3], tcp[:3, 3]-PRE*tcp[:3, 2]+LIFT*UP)
                np.testing.assert_allclose(leave[STEPS-1:, 2, 3], tcp[2, 3]+.01)

    def test_instance_tracking_and_defaults(self):
        upper, lower = np.zeros((40, 40), bool), np.zeros((40, 40), bool)
        upper[5:20, 5:35], lower[20:35, 5:35] = True, True
        result = tracked_objects(np.array([upper | lower, lower]), upper[None], lambda mask: True)
        self.assertTrue(any(np.array_equal(m, upper) for m in result))
        self.assertTrue(any(np.array_equal(m, lower) for m in result))
        self.assertFalse(any(np.array_equal(m, upper | lower) for m in result))
        args = create_parser().parse_args([])
        self.assertFalse(args.background_filter)
        self.assertEqual(args.merge_step, 0.)
        self.assertEqual(args.grasp_backend, 'dino')

    def test_depth_compensation_is_ten_mm_along_the_approach(self):
        planner = GraspPlanner(ModelKinematics(CameraGeometry(calibration.load())), 3)
        a, z = np.meshgrid(np.linspace(-np.pi/2, np.pi/2, 80), np.linspace(-.06, .06, 31))
        normal = np.column_stack([np.sin(a.ravel()), np.cos(a.ravel()), np.zeros(a.size)])
        center = np.array([0., -.75, .35])
        target = center + normal*.04 + z.ravel()[:, None]*UP
        for angle in (0., np.pi/2):
            with self.subTest(angle=angle):
                c, s = np.cos(angle), np.sin(angle)
                rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                point, direction = rotation @ center, rotation @ np.array([0., -1., 0.])
                cloud, normals = target @ rotation.T, normal @ rotation.T
                planner.section = Centroid(point, UP, .8, 'round', .08)
                with patch('vision_project.planning.GRASP_DEPTH', 0.):
                    baseline = planner.candidates(point, direction, cloud, (cloud, normals), UP)
                deeper = planner.candidates(point, direction, cloud, (cloud, normals), UP)
                self.assertTrue(baseline)
                self.assertEqual(len(deeper), len(baseline))
                for old, new in zip(baseline, deeper):
                    np.testing.assert_allclose(new[0][:3, 3]-old[0][:3, 3], .010*direction, atol=1e-12)
                    np.testing.assert_allclose(new[0][:3, :3], old[0][:3, :3], atol=1e-12)
                    np.testing.assert_allclose(new[4]-old[4], .010*direction, atol=1e-12)
                    self.assertEqual(new[1:4], old[1:4])
                    reach, leave = planner.moves(new[0])
                    np.testing.assert_allclose(reach[-1], new[0])
                    np.testing.assert_allclose(leave[-1, :3, 3], new[0][:3, 3]-PRE*direction+LIFT*UP)


def identity(record):
    masks, truth = record['ownership_masks'], record['truth']
    intersection = (masks & truth).sum((1, 2))
    return int((intersection/np.maximum(masks.sum((1, 2))+truth.sum()-intersection, 1)).argmax())


def recorded_replay(reference, physics=True):
    import torch
    torch.set_num_threads(4)
    raw = json.loads((reference/'configs/m0609/calibration.json').read_text())
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = raw['rotation'], raw['translation']
    k = ModelKinematics(CameraGeometry())
    transform = np.linalg.inv(k.pinch_controller) @ transform
    transform[:3, 3] *= 1000
    geometry = CameraGeometry(transform)
    args = create_parser().parse_args([])
    engine = GraspEngine(args, geometry)
    output = Path(os.environ.get('VISION_VALIDATION_OUTPUT', ROOT/'Agent_util/artifacts'))/'physics'
    output.mkdir(parents=True, exist_ok=True)
    if physics:
        sys.path[:0] = [str(reference), str(reference/'Agent_util')]
        from test_sam2_grasp import Run, execute
        from vision.TF import TF
    rows = []
    for name in ('spam_2', 'dongwon_tuna_2', 'pepero_1'):
        folder = reference/'Agent_util/m0609_no_background_final_20261201'/name
        scan, final = np.load(folder/'perception.npz'), np.load(folder/'pre_grasp_perception.npz')
        index = identity(scan)
        pose = task_pose(engine.tf.base_tcp(scan['joints']) @ engine.tf.pinch_controller)
        mask = cv2.erode(scan['masks'][index].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        points = geometry.mask_to_base(scan['depths'][0], mask, scan['intrinsics'], pose)
        low, high = np.percentile(points, (2, 98), axis=0)
        region = low-.03+np.array([0., -.05, 0.]), high+.03
        index = identity(final)
        q = final['joints']
        pose = task_pose(engine.tf.base_tcp(q) @ engine.tf.pinch_controller)
        engine.configure(final['intrinsics'], final['depths'][0].shape,
                         SimpleNamespace(gripper_region=cv2.imread(str(reference/'configs/m0609/gripper_mask.png'), 0)>0,
                                         args=args))
        result = DetectionResult(final['ownership_masks'][[index]], np.zeros((1, 4)), np.zeros(1, int),
                                 [name], np.ones(1), np.ones(1), 'fine')
        plans = engine.plan(final['rgb'], final['depths'], result, final['intrinsics'], pose, q, region=region)
        if not plans:
            raise AssertionError(f'{name}: no ROS-package grasp: {engine.stats}')
        json.dumps(engine.payload(plans))
        row = dict(target=name, poses=len(plans), stats=engine.stats, attempts=[])
        if physics:
            run = Run(0)
            try:
                state = np.load(folder/'pose_0.npz')['initial_state']
                for number, plan in enumerate(plans):
                    plan.terms.setdefault('mode', 'body')
                    record = execute(run, name, plan, state, TF(), output, len(rows)*3+number)
                    row['attempts'].append(record)
                    if not record['success']:
                        raise AssertionError(f'{name}: physical replay failed: {record}')
            finally:
                run.close()
        rows.append(row)
        print(f'ROS port {name}: {len(plans)} plans; physics: {"all passed" if physics else "not run"}', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-root', type=Path)
    parser.add_argument('--no-physics', action='store_true')
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GeometryTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.reference_root:
        rows = recorded_replay(args.reference_root.resolve(), not args.no_physics)
        path = Path(os.environ.get('VISION_VALIDATION_OUTPUT', ROOT/'Agent_util/artifacts'))/'ros_grasp_replay.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
