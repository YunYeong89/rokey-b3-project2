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

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not os.environ.get('VISION_TEST_INSTALLED'):
    sys.path.insert(0, str(ROOT))
from vision_project import calibration
from vision_project.environment import table_bounds
from vision_project.grasp import GraspEngine, GripperMask, fuse, observation_quality
from vision_project.perception import create_parser, DetectionResult, tracked_objects
from vision_project.planning import (Centroid, GraspPlanner, PlanningScene, PRE, LIFT, STEPS, UP, HAND_GAP, ARM_GAP,
                                     grasp_centroids, scene_clouds)
from vision_project.robot import CameraGeometry, ModelKinematics, HOME_J, SCAN_J, task_pose, matrix, observation_view, eased


class GeometryTests(unittest.TestCase):
    def test_individual_object_observation_centers_and_fits_visible_bounds(self):
        intrinsics, shape = (610., 600., 318., 242.), (480, 640)
        for size in ((.08, .03, .03), (.10, .06, .10), (.05, .04, .24)):
            with self.subTest(size=size):
                target = np.array(np.meshgrid(*[[-v/2, v/2] for v in size])).reshape(3, -1).T
                target += [.2, -.6, .25]
                for direction in (np.array([0., -1., 0.]), np.array([0., -1., -.3])):
                    camera = observation_view(target, intrinsics, shape, direction)
                    local = (target-camera[:3, 3]) @ camera[:3, :3]
                    center = (target.min(0)+target.max(0))/2
                    np.testing.assert_allclose((center-camera[:3, 3]) @ camera[:3, :2], 0., atol=1e-12)
                    self.assertGreaterEqual(local[:, 2].min(), .35-1e-12)
                    pixels = local[:, :2]/local[:, 2:]*intrinsics[:2]+intrinsics[2:]
                    border = np.array([min(intrinsics[2], shape[1]-1-intrinsics[2]),
                                       min(intrinsics[3], shape[0]-1-intrinsics[3])])*.7
                    self.assertTrue((abs(pixels-intrinsics[2:]) <= border+1e-9).all())

    def test_gripper_cutoff_does_not_remove_near_object_outside_gripper(self):
        mask = GripperMask.__new__(GripperMask)
        mask.region = np.array([[False, True, False, False]])
        mask.minimum_depth, mask.near = .2, .262
        np.testing.assert_array_equal(mask(np.array([[.24, .24, .19, .4]])), [[False, True, True, False]])

    def test_configure_keeps_sensor_minimum_separate_from_gripper_depth(self):
        args = create_parser().parse_args([])
        engine = GraspEngine(args, CameraGeometry(calibration.load()))
        perception = SimpleNamespace(gripper_region=None, args=args)
        engine.configure((600., 600., 320., 240.), (480, 640), perception)
        self.assertEqual(args.minimum_depth, .2)
        self.assertIs(perception.gripper_filter, engine.gripper)
        self.assertGreaterEqual(engine.planner.observation[2], .35)

    def test_frontal_grasp_is_axis_aligned_with_the_shelf_normal(self):
        """Seen obliquely from SCAN_J, the observation view and the grasp still approach along base -y (inward shelf
        normal) on the axis through the mask center, not along the camera ray."""
        args = create_parser().parse_args([])
        engine = GraspEngine(args, CameraGeometry(calibration.load()))
        intrinsics, shape = (610., 610., 319.5, 239.5), (480, 640)
        engine.configure(intrinsics, shape, SimpleNamespace(gripper_region=None, args=args))
        joints = np.radians(SCAN_J)
        pose = engine.tf.controller_pose(engine.tf.base_tcp(joints))
        camera = engine.geometry.base_camera(pose)
        ray = camera[:3, 2]/np.linalg.norm(camera[:3, 2][:2])
        center = camera[:3, 3]+.45*np.r_[ray[:2], 0.]+[.12, 0., 0.]  # off the camera axis
        center[2] = camera[2, 3]-.12
        front_y = center[1]+.03
        v, u = np.mgrid[:shape[0], :shape[1]]
        rays = np.stack([(u-intrinsics[2])/intrinsics[0], (v-intrinsics[3])/intrinsics[1], np.ones(shape)], -1) @ camera[:3, :3].T
        depth = (front_y-camera[1, 3])/rays[..., 1]
        hit = camera[:3, 3]+depth[..., None]*rays
        mask = (depth > 0) & (abs(hit[..., 0]-center[0]) < .03) & (abs(hit[..., 2]-center[2]) < .05)
        depth = np.where(mask, depth, 0.).astype(np.float32)
        self.assertGreater(mask.sum(), 200)
        self.assertGreater(abs((center-camera[:3, 3])[0]), .05)  # the camera ray to the item is not along -y
        result = SimpleNamespace(masks=[mask], scores=[.9], labels=['item'])
        observe = engine.normal_plan(depth, result, intrinsics, pose, joints, observe_only=True)
        self.assertTrue(observe, engine.diagnostics)
        view = np.array(observe[0].terms['observation_camera'])
        np.testing.assert_allclose(view[:3, 2], [0., -1., 0.], atol=1e-6)
        self.assertAlmostEqual(view[0, 3], center[0], delta=.005)
        grasps = engine.normal_plan(depth, result, intrinsics, pose, joints)
        for plan in grasps:
            np.testing.assert_allclose(plan.tcp[:3, 2], [0., -1., 0.], atol=1e-9)
            self.assertAlmostEqual(plan.tcp[0, 3], center[0], delta=.005)

    def test_quality_distinguishes_missing_depth_from_filtering(self):
        depth = np.array([[.24, .24, 0., .4]])
        gripper = GripperMask.__new__(GripperMask)
        gripper.region = np.array([[False, True, False, False]])
        gripper.minimum_depth, gripper.near = .2, .262
        quality = observation_quality([depth], np.ones_like(depth, bool), gripper, (1., 1., 1.5, 0.))
        self.assertEqual(quality['valid_depth_ratio'], .75)
        self.assertEqual(quality['usable_depth_ratio'], .5)
        self.assertEqual(quality['center_error_px'], [0., 0.])
        self.assertEqual(quality['depth_p10_p50_p90_mm'][1], 240.)

    def test_tsdf_ignores_fully_missing_frames_without_losing_valid_surface(self):
        # Avoid placing the entire synthetic surface exactly on a TSDF voxel boundary.
        depth = np.full((32, 32), .401, np.float32)
        rgb = np.full((32, 32, 3), 128, np.uint8)
        mask = np.ones(depth.shape, bool)
        reject = lambda frame: np.zeros(frame.shape, bool)
        cloud = fuse(rgb, [depth]+[np.zeros_like(depth)]*4, mask, reject,
                     (100., 100., 15.5, 15.5), np.eye(4), .002)
        self.assertGreater(len(cloud.points), 100)
        np.testing.assert_allclose(np.asarray(cloud.points)[:, 2], .401, atol=.004)

    def test_centered_observation_ik_and_transit_are_checked_before_final_grasp(self):
        tf = ModelKinematics(CameraGeometry(calibration.load()))
        planner = GraspPlanner(tf, 1)
        planner.observe_only = True
        planner.observation = (600., 600., 320., 240.), (480, 640), .35, .7
        center = np.array([0., -.65, .35])
        a, z = np.meshgrid(np.linspace(-np.pi/2, np.pi/2, 40), np.linspace(-.05, .05, 15))
        normals = np.column_stack([np.sin(a.ravel()), np.cos(a.ravel()), np.zeros(a.size)])
        target = center+normals*.04+z.ravel()[:, None]*UP
        joints = np.radians(SCAN_J)
        scene = PlanningScene([(target, tf.base_camera(joints)[:3, 3], .005, 0)], tf.tcp_camera)
        planner.section = Centroid(center, UP, .8, 'round', .08)
        start = scene.arm(joints, HAND_GAP)[1]
        plan = planner.best(scene, 0, target, (target, normals), center, np.array([0., -1., 0.]), .8, UP, joints, start)
        self.assertIsNotNone(plan)
        self.assertTrue(plan.terms['observation_only'])
        self.assertFalse(len(plan.reach) or len(plan.leave))
        np.testing.assert_allclose(plan.tcp[:3, 2], [0., -1., 0.])
        actual = tf.base_camera(plan.pre)
        desired = np.asarray(plan.terms['observation_camera'])
        np.testing.assert_allclose(actual[:3, 3], desired[:3, 3], atol=.0003)
        np.testing.assert_allclose(actual[:3, :3], desired[:3, :3], atol=.002)
        self.assertTrue(all(planner.clear(scene, eased(joints, plan.pre, t), ARM_GAP, start)
                            for t in np.linspace(0, 1, 30)))
        plan.terms.update(label='unit', rank=1, pick_allowed=False)
        engine = GraspEngine.__new__(GraspEngine)
        engine.tf = tf
        np.testing.assert_allclose(engine.payload([plan])[0]['pre_mm_zyz_deg'], tf.controller_pose(tf.base_tcp(plan.pre)))

    def test_top_query_point_observation_looks_from_the_front(self):
        # OctMAE's top query point has a straight-down cone axis; its centered observation must stay horizontal.
        tf = ModelKinematics(CameraGeometry(calibration.load()))
        planner = GraspPlanner(tf, 1)
        planner.observe_only, planner.nearest, planner.top_pinch = True, True, True
        planner.observation = (600., 600., 320., 240.), (480, 640), .35, .7
        center = np.array([0., -.65, .30])
        a, z = np.meshgrid(np.linspace(-np.pi, np.pi, 60), np.linspace(-.02, .02, 9))
        normals = np.column_stack([np.cos(a.ravel()), np.sin(a.ravel()), np.zeros(a.size)])
        target = center+normals*.033+z.ravel()[:, None]*UP
        joints = np.radians(SCAN_J)
        planner.current = tf.base_tcp(joints)
        planner.explicit = SimpleNamespace(height=.04, size=.066)
        planner.section = Centroid(center, UP, .5, 'completed', .066)
        scene = PlanningScene([(target, tf.base_camera(joints)[:3, 3], .005, 0)], tf.tcp_camera)
        top = center+.02*UP
        plan = planner.best(scene, 0, target, (target, normals), top, -UP, .5, UP, joints, scene.arm(joints, HAND_GAP)[1])
        self.assertIsNotNone(plan, planner.stats)
        np.testing.assert_allclose(np.asarray(plan.terms['observation_camera'])[:3, 2] @ UP, 0., atol=np.sin(np.radians(31)))
        self.assertAlmostEqual(float(plan.tcp[:3, 2] @ UP), -1., delta=1-np.cos(np.radians(46)))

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
        self.assertEqual(args.grasp_backend, 'foundationpose')

    def test_reach_ends_at_the_planned_grasp_and_leave_lifts_then_retreats(self):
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
                candidates = planner.candidates(point, direction, cloud, (cloud, normals), UP)
                self.assertTrue(candidates)
                for new in candidates:
                    reach, leave = planner.moves(new[0])
                    np.testing.assert_allclose(reach[-1], new[0])
                    np.testing.assert_allclose(leave[-1, :3, 3], new[0][:3, 3]-PRE*direction+LIFT*UP)


def identity(record):
    masks, truth = record['ownership_masks'], record['truth']
    intersection = (masks & truth).sum((1, 2))
    return int((intersection/np.maximum(masks.sum((1, 2))+truth.sum()-intersection, 1)).argmax())


def recorded_replay(reference, physics=True, backend='dino'):
    import torch
    torch.set_num_threads(4)
    raw = json.loads((reference/'configs/m0609/calibration.json').read_text())
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = raw['rotation'], raw['translation']
    k = ModelKinematics(CameraGeometry())
    transform = np.linalg.inv(k.pinch_controller) @ transform
    transform[:3, 3] *= 1000
    geometry = CameraGeometry(transform)
    args = create_parser().parse_args(['--grasp-backend', backend])
    engine = GraspEngine(args, geometry)
    output = Path(os.environ.get('VISION_VALIDATION_OUTPUT', ROOT/'Agent_util/artifacts'))/'physics'/backend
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
        gripper = SimpleNamespace(gripper_region=cv2.imread(str(reference/'configs/m0609/gripper_mask.png'), 0)>0,
                                  args=args)
        # Stage 2 (the category view): the centered pre-grasp observation pose, as pick plans it first.
        engine.configure(scan['intrinsics'], scan['depths'][0].shape, gripper)
        observation = engine.plan(scan['rgb'], scan['depths'], DetectionResult(
            scan['ownership_masks'][[index]], np.zeros((1, 4)), np.zeros(1, int), [name], np.ones(1), np.ones(1),
            'fine'), scan['intrinsics'], pose, scan['joints'], region=region, observe_only=True)
        if not observation:
            raise AssertionError(f'{name}: no ROS-package pre-grasp observation pose: {engine.stats}')
        index = identity(final)
        q = final['joints']
        pose = task_pose(engine.tf.base_tcp(q) @ engine.tf.pinch_controller)
        engine.configure(final['intrinsics'], final['depths'][0].shape, gripper)
        result = DetectionResult(final['ownership_masks'][[index]], np.zeros((1, 4)), np.zeros(1, int),
                                 [name], np.ones(1), np.ones(1), 'fine')
        plans = engine.plan(final['rgb'], final['depths'], result, final['intrinsics'], pose, q, region=region)
        if not plans and backend == 'octmae':  # recorded close frontal views; executed plans must still succeed
            rows.append(dict(target=name, backend=backend, poses=0, stats=engine.stats, attempts=[]))
            print(f'ROS port {backend} {name}: no plan: {engine.stats}', flush=True)
            continue
        if not plans:
            raise AssertionError(f'{name}: no ROS-package grasp: {engine.stats}')
        json.dumps(engine.payload(plans))
        row = dict(target=name, backend=backend, poses=len(plans), stats=engine.stats, attempts=[])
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
        print(f'ROS port {backend} {name}: {len(plans)} plans; physics: {"all passed" if physics else "not run"}',
              flush=True)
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
        rows = [row for backend in ('dino', 'octmae')
                for row in recorded_replay(args.reference_root.resolve(), not args.no_physics, backend)]
        path = Path(os.environ.get('VISION_VALIDATION_OUTPUT', ROOT/'Agent_util/artifacts'))/'ros_grasp_replay.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
