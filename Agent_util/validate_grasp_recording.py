"""Offline file/projection checks for failed and feasible RGB grasp recordings."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision_project.grasp_recording import GraspRecorder, project, json_value
from vision_project.robot import CameraGeometry


def fixtures():
    bgr = np.full((64, 96, 3), 80, np.uint8)
    mask = np.zeros((64, 96), bool)
    mask[20:40, 35:60] = True
    def forward(q):
        tcp = np.eye(4)
        tcp[:3, 3] = np.asarray(q)[:3]
        return tcp
    tcp = np.eye(4)
    tcp[:3, 3] = [0., 0., .5]
    plan = SimpleNamespace(pre=np.array([0., 0., .4, 0., 0., 0.]),
        reach=np.array([[0., 0., .45, 0., 0., 0.], [0., 0., .5, 0., 0., 0.]]),
        leave=np.array([[0., 0., .51, 0., 0., 0.], [0., 0., .4, 0., 0., 0.]]),
        tcp=tcp, center=tcp[:3, 3].copy(), gap=.08, terms=dict(label='unit', rank=1, pick_allowed=True))
    engine = SimpleNamespace(tf=SimpleNamespace(base_tcp=forward), stats={'unit': {'arm: reach IK': 2}},
        diagnostics={'unit': {'usable_depth_ratio': 1.}}, proposals={'unit': np.array([[0., 0., .5]])})
    args = SimpleNamespace(model='sam2', variant=None, grasp_backend='dino')
    context = dict(bgr=bgr, depth=np.full((64, 96), .5), result=SimpleNamespace(masks=mask[None]),
        intrinsics=(100., 100., 48., 32.), pose=None, joints=plan.pre, engine=engine,
        stage='final_grasp', stamp_ns=123456, instruction='Spam can')
    return args, plan, context


class RecordingTests(unittest.TestCase):
    def test_default_directory_uses_mounted_package_source(self):
        args, _, _ = fixtures()
        with TemporaryDirectory() as root, patch.dict(os.environ, {'VISION_MODEL_DIR': str(Path(root)/'model')}):
            (Path(root)/'package.xml').write_text('<package/>')
            self.assertEqual(GraspRecorder(args, CameraGeometry()).directory, Path(root).resolve()/'images'/'grasp')

    def test_external_weight_directory_does_not_change_package_image_directory(self):
        args, _, _ = fixtures()
        with TemporaryDirectory() as root, patch.dict(os.environ, {'VISION_MODEL_DIR': str(Path(root)/'weights')}):
            expected = Path(__file__).resolve().parents[1]/'images'/'grasp'
            self.assertEqual(GraspRecorder(args, CameraGeometry()).directory, expected)

    def test_feasible_record_has_rgb_overlay_models_and_projected_paths(self):
        args, plan, context = fixtures()
        original = context['bgr'].copy()
        with TemporaryDirectory() as root:
            files = GraspRecorder(args, CameraGeometry(), root).save(**context, plans=[plan], selected=plan)
            data = json.loads(Path(files['metadata']).read_text())
            self.assertEqual(data['feasible_grasp_count'], 1)
            self.assertEqual(data['models']['grasp'], 'DINOv3')
            self.assertEqual(data['models']['segmentation_variant'], 'sam2.1_small')
            self.assertEqual(data['models']['robot'], 'm0609')
            self.assertIn('MuJoCo', data['models']['planner'])
            self.assertEqual(data['instruction'], 'Spam can')
            self.assertEqual(data['plans'][0]['path_rgb_px']['reach'], [[48., 32.], [48., 32.]])
            np.testing.assert_array_equal(cv2.imread(files['rgb']), original)
            overlay = cv2.imread(files['overlay'])
            self.assertGreater(overlay.shape[0], original.shape[0])
            self.assertTrue((overlay[data['image_panel_height_px']:, :96] != original).any())
            np.testing.assert_array_equal(context['bgr'], original)

    def test_zero_feasible_record_keeps_stats_and_never_overwrites(self):
        args, _, context = fixtures()
        with TemporaryDirectory() as root:
            recorder = GraspRecorder(args, CameraGeometry(), root)
            first = recorder.save(**context, plans=[], selected=None, error='No feasible grasp pose')
            second = recorder.save(**context, plans=[], selected=None, error='No feasible grasp pose')
            self.assertNotEqual(first['overlay'], second['overlay'])
            for files in (first, second):
                self.assertTrue(all(Path(path).is_file() for path in files.values()))
                data = json.loads(Path(files['metadata']).read_text())
                self.assertEqual(data['status'], 'no_feasible')
                self.assertEqual(data['feasible_grasp_count'], 0)
                self.assertEqual(data['planner_stats']['unit']['arm: reach IK'], 2)
                self.assertEqual(len(data['dino_proposals_base_m']['unit']), 1)

    def test_projection_and_json_handle_points_behind_camera(self):
        points = project([[0., 0., -1.], [0., 0., .5]], np.eye(4), (100., 100., 48., 32.))
        self.assertTrue(np.isnan(points[0]).all())
        self.assertEqual(json.loads(json.dumps(json_value(points), allow_nan=False)), [[None, None], [48., 32.]])

    def test_failure_before_planning_does_not_record_stale_proposals(self):
        args, _, context = fixtures()
        context.update(result=None, planning_attempted=False)
        with TemporaryDirectory() as root:
            files = GraspRecorder(args, CameraGeometry(), root).save(**context, plans=[], selected=None,
                                                                    error='Requested object not segmented')
            data = json.loads(Path(files['metadata']).read_text())
            self.assertEqual(data['planner_stats'], {})
            self.assertEqual(data['dino_proposals_base_m'], {})
            self.assertFalse(data['planning_attempted'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
