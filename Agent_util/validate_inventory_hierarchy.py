"""Offline coarse/fine separation and inventory category visits. No model weights, ROS or robot are used."""
import json
from contextlib import contextmanager
import argparse
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision_project.hierarchy import DinoClipHierarchy, UNKNOWN
from vision_project.inventory_check import InventoryCheck, InventoryObjects
from vision_project.perception import DetectionPipeline, DetectionResult, boxes_of, create_parser, same_mask, unique_masks
from vision_project.robot import CameraGeometry, SCAN_J


@contextmanager
def stub_modules(stubs):
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in stubs}
    sys.modules.update(stubs)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


class CategoryTests(unittest.TestCase):
    def classifier(self, images):
        hierarchy = DinoClipHierarchy.__new__(DinoClipHierarchy)
        hierarchy.catalog = {'categories': [dict(id=2, label='drinks', language_prompts=['beverages']),
                                             dict(id=3, label='canned_food', language_prompts=['canned food'])],
                             'minimum_similarity': .5}
        hierarchy.minimum, hierarchy.margin, hierarchy._category_texts = .2, .025, None
        hierarchy.selector = Mock()
        hierarchy.selector.encode_texts.side_effect = lambda prompts: np.array([[1., 0.]]) if prompts == ['beverages'] else np.array([[0., 1.]])
        hierarchy.selector.embed.return_value = np.array(images, float)
        return hierarchy

    def test_mixed_dino_cluster_splits_when_clip_evidence_disagrees(self):
        hierarchy = self.classifier([[1., 0.], [0., 1.]])
        parents, groups, scores = hierarchy.classify(None, np.ones((2, 5, 5), bool), np.zeros((2, 4)), np.array([0, 0]))
        np.testing.assert_array_equal(parents, [2, 3])
        self.assertNotEqual(groups[0], groups[1])
        self.assertEqual(hierarchy.metadata['dino_groups'], [0, 0])
        self.assertGreater(scores.min(), .2)

    def test_low_clip_score_stays_unknown_and_empty_scan_skips_image_encoder(self):
        hierarchy = self.classifier([[-1., -1.]])
        parents, _, _ = hierarchy.classify(None, np.ones((1, 5, 5), bool), np.zeros((1, 4)), np.array([7]))
        self.assertEqual(parents[0], UNKNOWN+7)
        hierarchy.selector.embed.reset_mock()
        parents, groups, scores = hierarchy.classify(None, np.zeros((0, 5, 5), bool), np.zeros((0, 4)), np.empty(0, int))
        self.assertEqual(len(parents)+len(groups)+len(scores), 0)
        hierarchy.selector.embed.assert_not_called()

    def test_sam3_scan_lazily_routes_to_coarse_pipeline(self):
        pipeline = DetectionPipeline.__new__(DetectionPipeline)
        pipeline.args = create_parser().parse_args(['--device', 'cpu', '--coarse-backend', 'dino-clip'])
        pipeline.instruction, pipeline.coarse_pipeline = 'Coca-Cola can', None
        pipeline.geometry, pipeline.gripper_filter = CameraGeometry(), None
        pipeline.segmenter = Mock()
        coarse = Mock()
        coarse.tracks = [np.ones((4, 3))]
        with patch('vision_project.perception.DetectionPipeline', return_value=coarse) as factory, \
             patch('vision_project.perception.DinoClipHierarchy') as hierarchy:
            result = pipeline.scan(np.zeros((10, 10, 3)), np.ones((10, 10)), (1, 1, 5, 5), [0]*6)
            self.assertIs(result, coarse.scan.return_value)
            self.assertIs(pipeline.hierarchy, hierarchy.return_value)
            self.assertEqual(factory.call_args.args[0].model, 'sam2')
            self.assertEqual(factory.call_args.args[0].instruction, 'Coca-Cola can')
            self.assertTrue(pipeline.map_recorded)
            pipeline.segmenter.detect.assert_not_called()
            pipeline.scan(np.zeros((10, 10, 3)), np.ones((10, 10)), (1, 1, 5, 5), [0]*6)
            factory.assert_called_once()

    def test_fine_detection_uses_only_sam3_and_measured_region(self):
        pipeline = DetectionPipeline.__new__(DetectionPipeline)
        pipeline.args = SimpleNamespace(model='sam3')
        pipeline.parent, pipeline.region = 2, (np.array([-.1, -.1, .9]), np.array([.1, .1, 1.1]))
        pipeline.geometry, pipeline.instruction, pipeline.tracks = CameraGeometry(), 'Coca-Cola can', []
        pipeline.segmenter = Mock()
        pipeline.segmenter.detect.return_value = SimpleNamespace(masks=np.ones((1, 10, 10), bool), scores=np.array([.9]))
        pipeline.filter = lambda masks, depth, intrinsics, pose, foreground: (masks, boxes_of(masks), np.arange(len(masks)))
        pipeline.within = lambda *args: True
        pipeline.features = Mock(side_effect=AssertionError('DINO must not run in fine detection'))
        pipeline.selector = Mock(side_effect=AssertionError('CLIP must not run in fine detection'))
        pipeline.result = lambda masks, boxes, groups, depth, stage, scores: SimpleNamespace(masks=masks, scores=scores)
        result = pipeline.fine(np.zeros((10, 10, 3), np.uint8), np.ones((10, 10)), (10, 10, 5, 5), [0]*6)
        self.assertEqual(len(result.masks), 1)
        self.assertEqual(pipeline.segmenter.detect.call_args.args[1], ['Coca-Cola can'])
        pipeline.features.assert_not_called()
        pipeline.selector.assert_not_called()

    def test_detection_scans_selects_and_approaches_before_sam3_fine(self):
        import importlib
        pipeline = Mock()
        pipeline.geometry, pipeline.instruction = CameraGeometry(), 'Coca-Cola can'
        result = SimpleNamespace(masks=np.ones((1, 20, 20), bool))
        pipeline.scan.return_value = pipeline.fine.return_value = result
        pipeline.payload.return_value = {'clusters': 1}
        pipeline.select_category.return_value = np.ones((3, 3)), np.ones((8, 3)), {2: .8}
        pipeline.render.side_effect = lambda bgr, result: bgr
        class Base:
            def __init__(self, args, geometry):
                self.args, self.pipeline, self.node, self.callback_group = args, pipeline, Mock(), object()
        def module(name, **attrs):
            value = ModuleType(name)
            value.__dict__.update(attrs)
            return value
        stubs = {'rclpy': module('rclpy'),
                 'rclpy.utilities': module('rclpy.utilities', remove_ros_args=lambda argv: argv),
                 'std_srvs': module('std_srvs'), 'std_srvs.srv': module('std_srvs.srv', Trigger=object),
                 'vision_project.detect_obj': module('vision_project.detect_obj', ObjectDetector=Base)}
        with stub_modules(stubs):
            detection = importlib.import_module('vision_project.detection')
            args = create_parser().parse_args(['--scan', '--device', 'cpu'])
            with patch.object(detection, 'ObservationRobot'):
                detector = detection.GraspDetector(args)
            detector.robot.pose.return_value = [0]*6
            detector.robot.approach.return_value = .4
            self.assertFalse(detector.direct)
            detector.source = SimpleNamespace(stamp_ns=100)
            detector.publish = Mock()
            detector.settle_after_motion = lambda state: setattr(detector, 'state', state)
            detector.camera_intrinsics = lambda: (10, 10, 10, 10)
            frame = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
            for _ in range(4):
                detector.process(frame)
            pipeline.scan.assert_called_once()
            pipeline.select_category.assert_called_once()
            detector.robot.approach.assert_called_once()
            pipeline.fine.assert_called_once()
            pipeline.single.assert_not_called()
            self.assertEqual(detector.state, 'fine')
            args.coarse_backend = 'direct'
            with patch.object(detection, 'ObservationRobot'):
                self.assertTrue(detection.GraspDetector(args).direct)

    def test_saved_category_map_records_clip_assignment_and_split_groups(self):
        hierarchy = self.classifier([[1., 0.], [0., 1.]])
        hierarchy.path, hierarchy.category_path = Path(tempfile.mkdtemp())/'categories.json', ROOT/'resource/upper_categories.json'
        hierarchy.grouper = SimpleNamespace(threshold=.5)
        hierarchy.selector.model_name = 'test'
        for category in hierarchy.catalog['categories']:
            category['label_ko'] = category['label']
        masks = np.zeros((2, 20, 20), bool)
        masks[0, 2:8, 2:8], masks[1, 10:16, 10:16] = True, True
        rgb, depth = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        parents, groups, scores = hierarchy.classify(rgb, masks, boxes_of(masks), np.array([0, 0]))
        hierarchy.record(rgb, masks, boxes_of(masks), np.eye(2), groups, depth, (10, 10, 10, 10), [0]*6,
                         CameraGeometry(), parents=parents, metadata=hierarchy.metadata, scores=scores)
        saved = json.loads(hierarchy.path.read_text())
        self.assertEqual(saved['coarse_backend'], 'dino-clip')
        self.assertIn('CLIP category text', saved['category_assignment'])
        self.assertTrue(all(row['observed'] for row in saved['categories']))


class InventoryTests(unittest.TestCase):
    def make_inventory(self, unknown=False, unreachable=False):
        inventory = InventoryCheck()
        inventory.args = SimpleNamespace(model='sam3', coarse_backend='dino-clip',
                                         category_map=Path(tempfile.mkdtemp())/'categories.json')
        inventory.products = {
            'cola': dict(category='drinks', sam3_prompts=['cola']),
            'cider': dict(category='drinks', sam3_prompts=['cider']),
            'tuna': dict(category='canned_food', sam3_prompts=['tuna']),
        }
        categories = [dict(id=2, label='drinks', observed=True), dict(id=3, label='canned_food', observed=False)]
        inventory.args.category_map.write_text(json.dumps(dict(categories=categories,
            clusters=[dict(category_id=UNKNOWN)] if unknown else [dict(category_id=2)])))
        inventory.robot = Mock()
        inventory.robot.pose.return_value = [0]*6
        inventory.robot.approach.return_value = .4
        if unreachable:
            inventory.robot.approach.side_effect = RuntimeError('No controller IK solution frames all category instances')
        pipeline = inventory.pipeline = Mock()
        pipeline.instruction = 'previous instruction'
        pipeline.geometry = CameraGeometry()
        pipeline.hierarchy.path = inventory.args.category_map
        pipeline.hierarchy.location.return_value = np.array([[-.1, -.1, .7], [.1, .1, .85]])
        pipeline.render.side_effect = lambda bgr, result: bgr
        pipeline.segmenter.detect.side_effect = AssertionError('Whole-frame detection must not count hierarchical inventory')
        masks = np.zeros((2, 20, 20), bool)
        masks[0, 2:8, 2:8], masks[1, 10:16, 10:16] = True, True
        def fine(*args):
            if pipeline.instruction == 'cola':
                chosen, scores = masks, np.array([.9, .8])
            else:
                chosen, scores = masks[:1], np.array([.7])
            return SimpleNamespace(masks=chosen, scores=scores)
        pipeline.fine.side_effect = fine
        inventory.source, inventory.fresh_after_ns = SimpleNamespace(stamp_ns=100), 0
        inventory.camera_intrinsics = lambda: (10, 10, 10, 10)
        inventory.publish = Mock()
        inventory.settle_after_motion = lambda state: setattr(inventory, 'state', state)
        return inventory

    def test_coarse_approach_fine_count_dedup_and_scan_return(self):
        inventory = self.make_inventory()
        frame = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        inventory.start_inventory([])
        for _ in range(8):
            if inventory.state == 'inventory_done':
                break
            inventory.inventory_step(frame)
        self.assertEqual(inventory.state, 'inventory_done')
        self.assertEqual(inventory.counts, dict(cola=2, cider=0, tuna=0))
        self.assertEqual(inventory.robot.move.call_count, 2)
        inventory.robot.move.assert_called_with(SCAN_J)
        inventory.robot.approach.assert_called_once()
        inventory.pipeline.scan.assert_called_once()
        inventory.pipeline.segmenter.detect.assert_not_called()
        self.assertEqual(inventory.pipeline.instruction, 'previous instruction')
        report = json.loads(inventory.args.category_map.with_name('inventory.json').read_text())
        self.assertEqual(report['fine_backend'], 'sam3')
        self.assertEqual(report['visits'][0]['status'], 'counted')

    def test_unknown_and_unreachable_are_unmeasured_not_zero(self):
        inventory = self.make_inventory(unknown=True, unreachable=True)
        frame = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        inventory.start_inventory([])
        for _ in range(7):
            if inventory.state == 'inventory_done':
                break
            inventory.inventory_step(frame)
        self.assertEqual(inventory.counts, dict(cola=None, cider=None, tuna=None))
        inventory.pipeline.fine.assert_not_called()

    def test_multiple_categories_each_get_a_close_view_via_scan_pose(self):
        inventory = self.make_inventory()
        inventory.robot.pose.side_effect = lambda: [2000., 0., 0., 0., 0., 0.] if inventory.robot.approach.call_count > 1 else [0]*6
        saved = json.loads(inventory.args.category_map.read_text())
        saved['categories'][1]['observed'] = True
        inventory.args.category_map.write_text(json.dumps(saved))
        frame = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        inventory.start_inventory([])
        for _ in range(12):
            if inventory.state == 'inventory_done':
                break
            inventory.inventory_step(frame)
        self.assertEqual(inventory.robot.approach.call_count, 2)
        self.assertEqual(inventory.robot.move.call_count, 3)
        self.assertEqual([visit['status'] for visit in inventory.visits], ['counted', 'counted'])
        self.assertEqual(inventory.counts, dict(cola=2, cider=0, tuna=1))

    def duplicate_inventory(self, with_new_spam=False):
        inventory = self.make_inventory()
        inventory.products = dict(pepsi=dict(category='drinks', sam3_prompts=['Pepsi can']),
                                  spam=dict(category='canned_food', sam3_prompts=['spam caned meat']))
        saved = json.loads(inventory.args.category_map.read_text())
        saved['categories'][1]['observed'] = True
        inventory.args.category_map.write_text(json.dumps(saved))
        masks = np.zeros((2, 60, 80), bool)
        masks[0, 18:40, 20:32], masks[1, 18:40, 48:60] = True, True
        coarse = np.array([masks[0], masks[0]]+([masks[1]] if with_new_spam else []))
        inventory.pipeline.scan.return_value = DetectionResult(coarse, boxes_of(coarse),
            np.array([-3, -4]+([-4] if with_new_spam else [])), ['scan']*len(coarse),
            np.ones(len(coarse)), np.ones(len(coarse)), 'scan')
        inventory.camera_intrinsics = lambda: (200., 200., 40., 30.)
        def location(category, fit=False):
            selected = masks[0] if category == 2 or not with_new_spam else np.any(masks, axis=0)
            points = inventory.pipeline.geometry.mask_to_base(np.ones((60, 80)), selected,
                inventory.camera_intrinsics(), [0]*6)
            low, high = points.min(0), points.max(0)
            return np.array(np.meshgrid(*zip(low, high))).reshape(3, -1).T if fit else points
        inventory.pipeline.hierarchy.location.side_effect = location
        def fine(*args):
            if inventory.pipeline.instruction == 'Pepsi can':
                return SimpleNamespace(masks=masks[:1], scores=np.array([.9]))
            if inventory.pipeline.parent == 2:
                return SimpleNamespace(masks=masks[:1], scores=np.array([.7]))
            if not with_new_spam:
                raise AssertionError('No second detection/approach for a fully counted category')
            return SimpleNamespace(masks=masks, scores=np.array([.7, .95]))
        inventory.pipeline.fine.side_effect = fine
        return inventory, (np.zeros((60, 80, 3), np.uint8), np.ones((60, 80)))

    def test_same_pepsi_in_spam_category_skips_repeated_approach(self):
        inventory, frame = self.duplicate_inventory()
        inventory.start_inventory([])
        for _ in range(10):
            if inventory.state == 'inventory_done':
                break
            inventory.inventory_step(frame)
        inventory.robot.approach.assert_called_once()
        self.assertEqual(inventory.pipeline.fine.call_count, 2)
        self.assertEqual(inventory.counts, dict(pepsi=1, spam=0))
        self.assertEqual(inventory.visits[1]['status'], 'duplicate_skipped')
        self.assertEqual(inventory.visits[0]['object_ids'], inventory.visits[1]['object_ids'])
        self.assertEqual(len(inventory.instances), 1)

    def test_conflicting_coarse_categories_compete_before_skipping_revisit(self):
        inventory, frame = self.duplicate_inventory()
        mask = inventory.pipeline.scan.return_value.masks[:1]
        inventory.pipeline.fine.side_effect = lambda *args: SimpleNamespace(
            masks=mask, scores=np.array([.95 if inventory.pipeline.instruction == 'spam caned meat' else .8]))
        inventory.start_inventory([])
        for _ in range(10):
            if inventory.state == 'inventory_done':
                break
            inventory.inventory_step(frame)
        inventory.robot.approach.assert_called_once()
        self.assertEqual(inventory.counts, dict(pepsi=0, spam=1))
        self.assertEqual(len(inventory.instances), 1)

    def test_new_inventory_run_resets_physical_identity_history(self):
        inventory, frame = self.duplicate_inventory()
        for _ in range(2):
            inventory.start_inventory([])
            for _ in range(10):
                if inventory.state == 'inventory_done':
                    break
                inventory.inventory_step(frame)
            self.assertEqual(inventory.counts, dict(pepsi=1, spam=0))
            self.assertEqual(len(inventory.instances), 1)
        self.assertEqual(inventory.robot.approach.call_count, 2)

    def test_direct_baseline_preserves_separate_objects_in_one_query(self):
        inventory = self.make_inventory()
        inventory.args.coarse_backend = 'direct'
        masks = np.zeros((3, 20, 20), bool)
        masks[0, 1:5, 1:5], masks[1, 7:11, 1:5], masks[2, 13:17, 13:17] = True, True, True
        raw = SimpleNamespace(masks=masks, scores=np.array([.9, .8, .7]), prompts=np.array([0, 0, 1]))
        inventory.pipeline.segmenter.detect.side_effect = None
        inventory.pipeline.segmenter.detect.return_value = raw
        inventory.pipeline.foreground.side_effect = lambda result, *args: result
        frame = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        inventory.start_inventory([])
        inventory.inventory_step(frame)
        inventory.inventory_step(frame)
        self.assertEqual(inventory.counts, dict(cola=2, cider=1, tuna=0))
        inventory.pipeline.segmenter.detect.assert_called_once()
        inventory.pipeline.scan.assert_not_called()
        inventory.pipeline.fine.assert_not_called()

    def test_category_with_new_spam_still_visited_and_pepsi_is_not_counted_twice(self):
        inventory, frame = self.duplicate_inventory(with_new_spam=True)
        inventory.start_inventory([])
        for _ in range(12):
            if inventory.state == 'inventory_done':
                break
            inventory.inventory_step(frame)
        self.assertEqual(inventory.robot.approach.call_count, 2)
        self.assertEqual(inventory.counts, dict(pepsi=1, spam=1))
        self.assertEqual(len(inventory.instances), 2)
        # The second approach frames the uncounted spam, rather than centering again on the pepsi.
        corners = inventory.robot.approach.call_args.args[0]
        self.assertGreater(corners[:, 0].min(), 0.)
        self.assertTrue(any(row['duplicate'] for row in inventory.visits[1]['instances']))

    def test_fresh_frame_required_after_category_motion(self):
        inventory = self.make_inventory()
        frame = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        inventory.start_inventory([])
        for _ in range(3):
            inventory.inventory_step(frame)
        self.assertEqual(inventory.state, 'inventory_count')
        inventory.fresh_after_ns = 101
        inventory.inventory_step(frame)
        inventory.pipeline.fine.assert_not_called()

    def test_controller_motion_error_propagates(self):
        inventory = self.make_inventory()
        inventory.robot.approach.side_effect = RuntimeError('Controller rejected motion/move_joint')
        frame = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        inventory.start_inventory([])
        inventory.inventory_step(frame)
        inventory.inventory_step(frame)
        with self.assertRaisesRegex(RuntimeError, 'Controller rejected'):
            inventory.inventory_step(frame)

    def test_unrequested_sibling_competes_without_inflating_requested_count(self):
        inventory = self.make_inventory()
        inventory.pipeline.fine.side_effect = lambda *args: SimpleNamespace(
            masks=np.ones((1, 20, 20), bool), scores=np.array([.8 if inventory.pipeline.instruction == 'cider' else .7]))
        frame = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        inventory.start_inventory(['cola'])
        for _ in range(7):
            if inventory.state == 'inventory_done':
                break
            inventory.inventory_step(frame)
        self.assertEqual(inventory.counts, dict(cola=0))
        self.assertEqual(inventory.instances[0]['item'], 'cider')
        self.assertFalse(inventory.instances[0]['counted'])


class IdentityTests(unittest.TestCase):
    def cloud(self, shift=(0., 0., 0.)):
        x, z = np.meshgrid(np.arange(-.03, .031, .004), np.arange(0., .12, .004))
        return np.c_[x.ravel(), np.zeros(x.size), z.ravel()]+shift

    def test_identity_matches_changed_camera_and_label_without_adding_a_count(self):
        geometry, objects = CameraGeometry(), InventoryObjects()
        masks = np.zeros((2, 60, 80), bool)
        masks[0, 18:40, 20:32], masks[1, 18:40, 12:24] = True, True
        depth, k = np.ones((60, 80)), (200., 200., 40., 30.)
        a = geometry.mask_to_base(depth, masks[0], k, [0]*6)
        b = geometry.mask_to_base(depth, masks[1], k, [40., 0., 0., 0., 0., 0.])
        original, duplicate = objects.observe(a, dict(item='pepsi', category='drinks', score=.9))
        again, duplicate = objects.observe(b, dict(item='spam', category='canned_food', score=.8))
        self.assertTrue(duplicate)
        self.assertEqual(original, again)
        self.assertEqual(len(objects.winners()), 1)
        self.assertEqual(objects.winners()[0]['item'], 'pepsi')

    def test_adjacent_stacked_and_rear_objects_keep_separate_identities(self):
        objects = InventoryObjects()
        ids = [objects.seed(self.cloud(shift), 'drinks') for shift in
               ((0., 0., 0.), (.066, 0., 0.), (0., 0., .125), (0., .06, 0.))]
        self.assertEqual(len(set(ids)), 4)

    def test_stronger_later_label_replaces_winner_instead_of_counting_twice(self):
        objects = InventoryObjects()
        objects.observe(self.cloud(), dict(item='pepsi', category='drinks', score=.7))
        _, duplicate = objects.observe(self.cloud((.002, 0., 0.)), dict(item='spam', category='canned_food', score=.9))
        self.assertTrue(duplicate)
        self.assertEqual([row['item'] for row in objects.winners()], ['spam'])

    def test_duplicate_masks_are_class_agnostic_and_distinct_instances_survive(self):
        masks = np.zeros((3, 40, 80), bool)
        masks[0, 5:30, 5:25], masks[1, 6:29, 6:24], masks[2, 5:30, 27:47] = True, True, True
        self.assertTrue(same_mask(masks[0], masks[1]))
        np.testing.assert_array_equal(unique_masks(masks, [.8, .9, .85]), [1, 2])
        self.assertFalse(same_mask(masks[0], masks[2]))


def replay(root, output):
    """Evaluate category naming on cached proposals/features; GT is used only after inference for scoring."""
    from vision_project.model_loader import load_grasp_clustering
    load_grasp_clustering()
    from instruction import ClipSelector
    hierarchy = DinoClipHierarchy(ClipSelector('ViT-B/32', 'cpu'), .5, None, ROOT/'resource/upper_categories.json')
    ids = {row['label']: row['id'] for row in hierarchy.catalog['categories']}
    views = []
    for path in sorted(root.glob('scan[0-9]_default.npz')):
        data = np.load(path)
        groups = hierarchy.coarse(data['features'])
        before = hierarchy.parent_ids(data['features'], groups)
        after, _, scores = hierarchy.classify(data['rgb'], data['masks'], data['boxes'], groups)
        objects, truth = json.loads(str(data['objects_json'])), {}
        for name, body in objects.items():
            label = ('cup_noodles' if name.startswith('nongshim') else 'bagged_snacks' if name.startswith('calbee')
                     else 'boxed_snacks' if name.startswith('pepero') else 'drinks' if name.startswith(('coca', 'sprite'))
                     else 'canned_food')
            truth[body] = ids[label]
        rows, background = [], []
        for k, mask in enumerate(data['masks']):
            overlap = {body: int(((data['body'] == body) & mask).sum()) for body in truth}
            best = max(overlap, key=overlap.get)
            purity = overlap[best]/max(int(mask.sum()), 1)
            row = dict(mask=k, purity=round(purity, 3), dino_reference=int(before[k]), dino_clip=int(after[k]),
                       clip_score=round(float(scores[k]), 4))
            if purity < .5:
                background.append(row)
                continue
            rows.append(dict(row, object=next(name for name, body in objects.items() if body == best), truth=truth[best]))
        result = dict(view=int(path.stem[4]), mask_count=len(data['masks']), object_masks=len(rows),
            dino_reference_correct=sum(row['dino_reference'] == row['truth'] for row in rows),
            dino_clip_correct=sum(row['dino_clip'] == row['truth'] for row in rows),
            non_object_masks=len(background), classified_non_object_masks=sum(row['dino_clip'] in ids.values() for row in background),
            rows=rows, non_object_rows=background)
        views.append(result)
        print({k: value for k, value in result.items() if k not in ('rows', 'non_object_rows')}, flush=True)
    output.write_text(json.dumps(dict(source=str(root), coarse_threshold=.5, clip_minimum=.2,
        reused_proposals_and_dino_features=True, ground_truth_inference_input=False,
        fine_sam3_not_run=True, views=views), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay-root', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'Agent_util/inventory_hierarchy_replay.json')
    args, remaining = parser.parse_known_args()
    if args.replay_root:
        replay(args.replay_root, args.output)
    else:
        unittest.main(argv=[sys.argv[0]]+remaining, verbosity=2)
