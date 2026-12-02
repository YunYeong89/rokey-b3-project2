"""No hardware: exposure-time joint interpolation, continuous capture, and measured-only geometry."""
from pathlib import Path
import ast
from collections import deque
from threading import Condition
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'Agent_util')]
from vision_project.grasp import GeometricCompletion, GraspEngine
from vision_project.planning import GraspPlanner, pick_paths, spline_samples, STEPS, PATH_SAMPLES
from vision_project.robot import CameraGeometry, JointHistory, continuous_orbit_views
from vision_project.perception import create_parser, DetectionResult
from validate_orbit import detector_class


class ContinuousTests(unittest.TestCase):
    def test_pick_paths_join_pre_grasp_and_reach_but_preserve_lift_before_retreat(self):
        joints, pre = np.zeros(6), np.full(6, .2)
        reach = np.linspace(pre, np.full(6, .3), STEPS+1)[1:]
        leave = np.vstack([np.linspace(reach[-1], np.full(6, .31), STEPS+1)[1:],
                           np.linspace(np.full(6, .31), np.full(6, .4), STEPS+1)[1:]])
        paths = pick_paths(joints, pre, reach, leave)
        np.testing.assert_allclose(paths['entry'][PATH_SAMPLES-1], pre)
        np.testing.assert_allclose(paths['entry'][-1], reach[-1])
        np.testing.assert_allclose(paths['lift'][-1], leave[STEPS-1])
        np.testing.assert_allclose(paths['retreat'][0], paths['lift'][-1])
        np.testing.assert_allclose(paths['retreat'][-1], leave[-1])

    def test_spline_collision_check_sees_obstacles_between_clear_waypoints(self):
        path = np.array([[0.]*6, [0.]*6, [1.]*6])
        samples, _, _, _ = spline_samples(path)
        self.assertTrue(np.isfinite(samples).all())
        np.testing.assert_allclose(samples[0], path[0])
        np.testing.assert_allclose(samples[-1], path[-1])
        planner = GraspPlanner(SimpleNamespace(lo=np.full(6, -2.), hi=np.full(6, 2.)), 1)
        planner.queries = []
        with patch.object(GraspPlanner, 'clear', side_effect=lambda scene, q, *a: abs(q[0]-.5) > .05):
            self.assertFalse(planner.smooth_path(None, path, np.full(3, .003), set(), 0))

    def test_individual_view_looks_down_at_center_without_requiring_a_completed_shape(self):
        cameras = []
        tf = SimpleNamespace(tcp_camera=np.eye(4), solve=lambda camera, *a, **kw:
                             cameras.append(camera.copy()) or [np.zeros(6)])
        planner = GraspPlanner(tf, 1)
        planner.observation = (600., 600., 320., 240.), (480, 640), .35, .7
        scene = SimpleNamespace(open=lambda gap: 0., hand=lambda *a: np.ones(1),
                                arm=lambda *a, **kw: (np.ones(1), set()))
        x, z = np.meshgrid(np.linspace(-.04, .04, 10), np.linspace(.3, .45, 10))
        plane = np.column_stack([x.ravel(), np.full(x.size, -.7), z.ravel()])
        plans = planner.observe_target(scene, plane, np.zeros(6))
        self.assertEqual(len(plans), 1)
        camera = cameras[0]
        center = np.percentile(plane, (2, 98), axis=0).mean(0)
        self.assertGreater(camera[2, 3], center[2])
        self.assertAlmostEqual(camera[2, 2], -np.sin(np.radians(15)))
        np.testing.assert_allclose((center-camera[:3, 3]) @ camera[:3, :2], 0., atol=1e-12)
        self.assertEqual(plans[0].terms['shape_source'], 'measured_target_only')
        self.assertFalse(len(plans[0].reach))

    def test_provisional_observation_does_not_load_any_grasp_completion_backend(self):
        options = create_parser().parse_args([])
        engine = GraspEngine(options, CameraGeometry())
        engine.gripper = lambda depth: np.zeros(depth.shape, bool)
        engine.planner = SimpleNamespace(observe_target=lambda *a: [], stats={}, queries=[])
        depth = np.full((32, 32), .401, np.float32)
        mask = np.ones((1, 32, 32), bool)
        result = DetectionResult(mask, np.zeros((1, 4)), np.zeros(1, int), ['target'], np.ones(1), np.ones(1), 'fine')
        with patch('vision_project.grasp.load_completion', side_effect=AssertionError('model loaded')), \
             patch('vision_project.grasp.load_affordance', side_effect=AssertionError('model loaded')), \
             patch('vision_project.grasp.GeometricCompletion', side_effect=AssertionError('premature reconstruction')):
            engine.plan(np.zeros((32, 32, 3), np.uint8), [depth], result, (100., 100., 15.5, 15.5),
                        None, np.zeros(6), observe_only=True)
        self.assertIsNone(engine.pipeline)

    def test_moving_rgbd_waits_for_matching_depth_instead_of_consuming_previous_frame(self):
        scope = dict(Node=object, Condition=Condition, Thread=object, deque=deque, np=np)
        tree = ast.parse((ROOT/'vision_project/realsense.py').read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'realsense.py', 'exec'), scope)
        node = scope['ImgNode'].__new__(scope['ImgNode'])
        rgb, depth = np.zeros((4, 4, 3), np.uint8), np.ones((4, 4), np.float32)
        node.colors, node.depths = deque([(1_000_000_000, rgb)]), deque([(967_000_000, depth)])
        node.max_skew_ns, node.latest, node.condition = 10_000_000, None, Condition()
        node.intrinsics = dict(fx=1., fy=1., ppx=2., ppy=2.)
        with node.condition:
            node.pair()
            self.assertIsNone(node.latest)
            node.depths.append((1_001_000_000, depth))
            node.pair()
        source = scope['RosCamera'].__new__(scope['RosCamera'])
        source.node, source.closed, source.last = node, False, 0
        _, stamp, _ = source.read(timeout=0)
        self.assertEqual(stamp, 1_000_000_000)
        self.assertEqual(source.depth_stamp_ns, 1_001_000_000)

    def test_joint_history_interpolates_actual_header_times_and_never_extrapolates(self):
        history = JointHistory()
        history.add(1_000_000_000, np.zeros(6))
        history.add(1_020_000_000, np.ones(6)*.02)
        q, gap = history.at(1_005_000_000, timeout=0)
        np.testing.assert_allclose(q, .005)
        self.assertEqual(gap, 20_000_000)
        for stamp in (999_000_000, 1_030_000_000):
            with self.assertRaises(ValueError):
                history.at(stamp, timeout=0)
        history.add(1_200_000_000, np.ones(6)*.2)
        with self.assertRaises(ValueError):
            history.at(1_100_000_000, timeout=0)

    def test_joint_state_name_order_units_and_clock_reset(self):
        history = JointHistory()
        message = SimpleNamespace(name=[f'joint_{i}' for i in range(6, 0, -1)], position=[.6, .5, .4, .3, .2, .1],
            header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)))
        history.callback(message)
        np.testing.assert_allclose(history.at(1_000_000_000)[0], np.arange(1, 7)*.1)
        history.add(500_000_000, np.zeros(6))
        self.assertEqual(len(history.samples), 1)

    def test_continuous_optical_loop_closes_and_keeps_target_at_same_pixel(self):
        camera = np.eye(4)
        center = np.array([.03, .02, .4])
        for route in ('full', 'right_up'):
            path = list(continuous_orbit_views(center, camera, route))
            np.testing.assert_allclose(path[0], path[-1], atol=1e-12)
            target = (center-camera[:3, 3]) @ camera[:3, :3]
            for pose in path:
                np.testing.assert_allclose((center-pose[:3, 3]) @ pose[:3, :3], target, atol=1e-12)

    def test_round_back_from_supported_arc_without_model_or_depth_prior(self):
        angle, z = np.meshgrid(np.linspace(-1.3, 1.3, 60), np.linspace(.3, .42, 40))
        points = np.column_stack([.033*np.sin(angle).ravel(), .033*np.cos(angle).ravel(), z.ravel()])
        backend = GeometricCompletion()
        backend.processor.camera = np.array([0., .4, .4])
        with patch('vision_project.grasp.load_completion', side_effect=AssertionError('model loaded')):
            result = backend(points)
        self.assertEqual(result.fit['method'], 'supported_round_sections')
        np.testing.assert_allclose(result.fit['size_m'], [.066, .066, .12], atol=.002)
        self.assertLess(result.completed[:, 1].min(), -.03)

    def test_box_closure_preserves_measured_thickness_and_refuses_unseen_depth(self):
        x, z = np.meshgrid(np.linspace(-.044, .044, 40), np.linspace(.3, .465, 50))
        front = np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])
        y, z = np.meshgrid(np.linspace(-.022, 0, 15), np.linspace(.3, .465, 50))
        side = np.column_stack([np.full(y.size, .044), y.ravel(), z.ravel()])
        backend = GeometricCompletion()
        backend.processor.camera = np.array([0., .4, .4])
        result = backend(np.vstack([front, side]))
        self.assertEqual(result.fit['method'], 'measured_convex_hull')
        np.testing.assert_allclose(result.fit['size_m'], [.088, .022, .165], atol=.002)
        with self.assertRaisesRegex(ValueError, 'No observed target thickness'):
            backend(front)

    def test_tracking_separates_a_rear_surface_merged_into_the_same_sam_mask(self):
        from vision_project.perception import DetectionPipeline
        pipeline = DetectionPipeline.__new__(DetectionPipeline)
        pipeline.args = SimpleNamespace(model='sam2')
        depth = np.zeros((40, 64), np.float32)
        depth[5:35, 5:30], depth[5:35, 30:55] = .4, .53
        support = np.zeros(depth.shape, bool)
        support[7:33, 7:28] = True
        pipeline.project_support = lambda *a: support
        pipeline.guided = lambda *a: (depth > 0)[None]
        pipeline.filter = lambda masks, *a: (masks, None, None)
        mask, _ = pipeline.track_target(None, depth, None, None, None)
        self.assertFalse(mask[:, 31:].any())
        self.assertGreater((mask & support).sum()/support.sum(), .9)

    def continuous_detector(self, fail=False):
        cls = detector_class()
        detector = cls.__new__(cls)
        mask, depth = np.ones((32, 32), bool), np.full((32, 32), .401, np.float32)
        K = (100., 100., 15.5, 15.5)
        reads, events = [0], []
        source = SimpleNamespace(stamp_ns=1_000_000_000, depth_stamp_ns=1_000_000_000)
        def read(**kwargs):
            reads[0] += 1
            source.stamp_ns = 1_000_000_000+reads[0]*100_000_000
            source.depth_stamp_ns = source.stamp_ns-(20_000_000 if reads[0] == 1 else 0)
            return source.stamp_ns, source.stamp_ns, (np.zeros((32, 32, 3), np.uint8), depth)
        source.read = read
        detector.source = source
        detector.joint_history = SimpleNamespace(at=lambda stamp, **kw: (np.array([
            (stamp-1_000_000_000)/1e9, 0, 0, 0, 0, 0]), 10_000_000))
        def transform(q):
            T = np.eye(4)
            T[0, 3] = q[0]*.2
            return T
        tf = SimpleNamespace(base_camera=transform, base_tcp=transform,
                             controller_pose=lambda T: (T[:3, 3]*1000).tolist()+[0., 0., 0.])
        detector.engine = SimpleNamespace(tf=tf, gripper=lambda d: np.zeros(d.shape, bool),
            continuous_orbit=lambda *a: (np.zeros((4, 6)), object(), set()), orbit_diagnostics=[{}])
        motion = SimpleNamespace(done=lambda: reads[0] >= 4)
        detector.robot = SimpleNamespace(validate_plan=lambda *a: None,
            start_spline=lambda path: events.append('one spline') or motion,
            finish_spline=lambda f: events.append('finished'), joints=lambda: np.zeros(6),
            stop_motion=lambda: events.append('stopped'))
        def track(*args):
            events.append(('mask', args[3][:3]))
            if fail:
                raise RuntimeError('model worker failed')
            return mask, {}
        detector.pipeline = SimpleNamespace(geometry=CameraGeometry(), track_target=track)
        detector.args = SimpleNamespace(motion_timeout=2.)
        detector.camera_intrinsics = lambda: K
        detector.settle_after_motion = lambda *a: None
        detector.publish = lambda *a: events.append('integrated')
        return detector, events, mask, depth, K

    def test_motion_and_tsdf_continue_with_each_frames_own_pose(self):
        detector, events, mask, depth, K = self.continuous_detector()
        with patch.object(GraspPlanner, 'clear', return_value=True):
            detector.observe_orbit_continuous(np.zeros((32, 32, 3), np.uint8), [depth], mask, K, None, np.zeros(6))
        self.assertEqual(events.count('one spline'), 1)
        self.assertEqual(events.count('finished'), 1)
        self.assertNotIn('stopped', events)
        self.assertGreaterEqual(len(detector.target_views), 3)
        self.assertEqual(detector.engine.orbit_diagnostics[0]['rejected_frames'], 1)
        for view in detector.target_views[1:]:
            self.assertEqual(len(view.depths), 1)
            self.assertEqual(view.stamp_ns, view.depth_stamp_ns)
            self.assertAlmostEqual(view.base_camera[0, 3], view.joints[0]*.2)

    def test_capture_processing_failure_stops_outstanding_motion(self):
        detector, events, mask, depth, K = self.continuous_detector(fail=True)
        with patch.object(GraspPlanner, 'clear', return_value=True), self.assertRaisesRegex(RuntimeError, 'worker failed'):
            detector.observe_orbit_continuous(np.zeros((32, 32, 3), np.uint8), [depth], mask, K, None, np.zeros(6))
        self.assertIn('stopped', events)


if __name__ == '__main__':
    unittest.main(verbosity=2)
