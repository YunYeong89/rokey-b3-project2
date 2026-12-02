"""SAM3.1 native text grounding, sharing RGB-D filtering and robot motion with bridge.py.

--grasp / --classify use no upper categories: the instruction itself is the SAM3 text prompt. At scan_pose its
detections (gripper / background / area filtered) are the targets; their measured 3D points are stored in
pointcloud/<robot>/sam3/targets.json and framed by the same approach as the SAM2 path, then stage 2 re-detects the
instruction in the projected 3D region. An instruction naming a configs/inventory.json item (its key, or one of its
prompts) is grounded with that item's sam3_prompts: SAM3 misses bare product names such as "tuna" or "pepero".
--inventory keeps its upper-category visits (vision/inventory.py) with the categories' sam3_prompts.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from model.sam3.runtime import Detection, Sam3Detector
from sim import robot
from sim.teleop import load_pose
from vision.bridge import SimGraspStream, ROOT, create_search
from vision.background import BackgroundFilter
from vision.gripper import GripperMask
from vision.hierarchy import Hierarchy, STRIDE, UNKNOWN, labels as category_labels
from vision.TF import TF
from grasp_clustering import DepthRanker

TARGET = UNKNOWN  # group id of the instruction's detections (labelled 'target')


def area_keep(masks):
    area = masks.mean((1, 2))
    return np.flatnonzero((area > .001) & (area < .8))


def normalized(text):
    return ' '.join(text.lower().replace('_', ' ').replace('-', ' ').split())


def instruction_prompts(text, inventory):
    """SAM3 prompts of an instruction: the sam3_prompts of the inventory item it names (key or prompt), else itself."""
    if inventory is not None and Path(inventory).exists():
        for key, item in json.loads(Path(inventory).read_text()).items():
            names = [key, *item.get('prompts', []), *item.get('sam3_prompts', [])]
            if normalized(text) in map(normalized, names):
                return list(item.get('sam3_prompts', item.get('prompts', [text])))
    return [text]


class Sam3Prompts(Sam3Detector):
    """Sam3Detector whose call (the stage-2 ROI segmenter of bridge.GraspSearch.observe) grounds every SAM3 prompt of
    the running instruction."""
    prompts = ()

    def __call__(self, rgb):
        result = self.detect(rgb, self.prompts) if self.prompts else None
        return ((result.masks, result.boxes) if result is not None
                else (np.empty((0, *rgb.shape[:2]), bool), np.empty((0, 4), np.float32)))


class Sam3Targets(Hierarchy):
    """The instruction's SAM3 detections at scan_pose as one stored group (Hierarchy JSON without a catalog)."""
    match_metric = 'SAM3 native text grounding at scan_pose'

    def __init__(self, path):
        # Reuse only the geometry/JSON methods, without the DINO grouper or CLIP selector.
        self.path, self.category_path, self.catalog = Path(path), None, None
        self.selector = self._reference = self._clip = None
        self.prompts, self.scores = [], np.empty(0)

    def record_targets(self, rgb, result, depth, intrinsics, joints, tf, prompts, confidence):
        groups = np.full(len(result.masks), TARGET)
        self.record(rgb, result.masks, result.boxes, None, groups, depth, intrinsics, joints, tf, parents=groups,
                    scores=result.scores, metadata=dict(model='sam3.1_multiplex', prompts=list(prompts),
                    algorithm='SAM3 native text grounding of the instruction', confidence_threshold=confidence))
        self.prompts, self.scores = list(prompts), result.scores

    def match(self):
        found = self.path.exists() and json.loads(self.path.read_text())['clusters']
        return (TARGET, {'sam3_prompts': self.prompts, 'scores': np.round(self.scores, 2).tolist()}) if found \
            else (None, {'sam3_prompts': self.prompts})

    def name(self, group):
        return f'SAM3 target {self.prompts}'


class Sam3Hierarchy(Hierarchy):
    """--inventory only: SAM3 category prompts recorded as the upper-category map its visits are planned from."""

    def __init__(self, detector, path, categories):
        self.detector, self.path, self.category_path = detector, Path(path), Path(categories)
        self.catalog = json.loads(self.category_path.read_text())
        self.selector = self._reference = self._clip = None

    def record_scan(self, rgb, result, depth, intrinsics, joints, tf):
        self.record(rgb, result.masks, result.boxes, None, result.prompts, depth, intrinsics, joints, tf,
                    parents=result.prompts, scores=result.scores,
                    metadata=dict(model='sam3.1_multiplex', algorithm='SAM3 native text-prompt segmentation',
                                  confidence_threshold=self.detector.confidence))


class Sam3GraspStream(SimGraspStream):
    def __init__(self, args):
        if args.variant not in (None, 'sam3', 'sam3.1', 'sam3.1_multiplex'):
            raise ValueError('--model sam3 uses SAM3.1 multiplex; choose its weights with --sam3-checkpoint.')
        if not 0 <= args.sam3_confidence <= 1:
            raise ValueError('--sam3-confidence must be between 0 and 1.')
        self.initialize_stream(args)
        self.name, self.prompt_backend = 'SAM3.1 + RGB-D', 'SAM3 native text grounding'
        self.selector = None
        self.segmenter = Sam3Prompts(args.sam3_checkpoint, self.device, args.sam3_confidence)
        self.search = create_search(args)
        self.inventory = self.search is not None and not self.search.TEXT_TARGET
        if args.category_map is None:
            args.category_map = ROOT / 'pointcloud' / robot.NAME / 'sam3' / (
                'categories.json' if self.inventory else 'targets.json')
        self.category_tf = self.search.tf if self.search else TF()
        self.background_tf = self.category_tf
        self.gripper = GripperMask()
        self.background = BackgroundFilter() if args.background_filter else None
        self.hierarchy = (Sam3Hierarchy(self.segmenter, args.category_map, args.categories) if self.inventory
                          else Sam3Targets(args.category_map))
        self.ranker = DepthRanker(args.depth_percentile)
        self.merger = None; self.merged = self.background_removed = 0
        self.map_recorded = False; self.ranked = None
        self.queue, self.current, self.prompts = [], None, []

    def target(self, text):
        """The next instruction of the submitted line: its SAM3 prompts, a fresh scan and a restarted search."""
        self.current = text
        self.prompts = instruction_prompts(text, self.args.inventory_file) if text else []
        self.segmenter.prompts = self.prompts  # the stage-2 ROI queries
        if text:
            print(f'SAM3 prompts for "{text}": {self.prompts}', flush=True)
        self.map_recorded = False
        if self.search and text:
            self.search.start()

    def foreground(self, result, depth, intrinsics, joints):
        masks, boxes, keep = self.gripper.filter(depth, result.masks, result.boxes, return_indices=True)
        scores, prompts = result.scores[keep], result.prompts[keep]
        self.background_removed = 0
        if self.background is not None:
            before = len(masks)
            masks, boxes, keep = self.background(depth, masks, boxes, intrinsics,
                self.category_tf.base_camera(joints), self.gripper(depth))
            scores, prompts = scores[keep], prompts[keep]
            self.background_removed = before - len(masks)
        keep = area_keep(masks)
        return Detection(masks[keep], boxes[keep], scores[keep], prompts[keep])

    def settled_at_scan(self):
        """(arm at scan_pose, the search's move there is over) of the newest frame."""
        at_scan = np.abs(self.source.joints - load_pose(self.args.scan_pose)).max() < .01
        settled = self.search is None or (self.search.state == 'scan' and self.source.stamp >= self.search.ready)
        return at_scan, settled

    def rank(self, frame):
        """Stage 1: the instruction's SAM3 detections, nearest first (no upper categories). At a settled scan_pose
        they are stored as the targets the search approaches."""
        if self.inventory:
            return self.rank_categories(frame)
        bgr, depth = frame
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.prompts:
            result = self.segmenter.detect(rgb, self.prompts)
        else:
            result = Detection(np.zeros((0, *depth.shape), bool), np.zeros((0, 4), np.float32), np.zeros(0),
                               np.zeros(0, int))
        if self.source is not None:
            result = self.foreground(result, depth, self.source.intrinsics, self.source.joints)
            if self.search is not None:
                at_scan, settled = self.settled_at_scan()
                if at_scan and settled and not self.map_recorded:
                    if self.prompts:
                        self.hierarchy.record_targets(rgb, result, depth, self.source.intrinsics, self.source.joints,
                                                      self.category_tf, self.prompts, self.segmenter.confidence)
                        print(f'SAM3 scan of "{self.current}": {len(result.masks)} target(s) '
                              f'{np.round(result.scores, 2).tolist()} -> {self.hierarchy.path}', flush=True)
                    self.map_recorded = True
                elif not at_scan:
                    self.map_recorded = False
        masks, boxes = result.masks, result.boxes
        groups = np.full(len(masks), -TARGET - 1)
        order, z = self.ranker(depth, masks)
        self.ranked = masks[order], groups[order]
        return masks[order], boxes[order], groups[order], z, len(masks)

    def rank_categories(self, frame):
        """--inventory: every upper category's sam3_prompts, recorded once per settled scan_pose visit."""
        bgr, depth = frame
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prompts, categories = [], []
        for category in self.hierarchy.catalog['categories']:
            for prompt in category['sam3_prompts']:
                prompts.append(prompt); categories.append(category['id'])
        result = self.segmenter.detect(rgb, prompts)
        result.prompts = np.asarray(categories, int)[result.prompts]
        if self.source is not None:
            result = self.foreground(result, depth, self.source.intrinsics, self.source.joints)
            at_scan, settled = self.settled_at_scan()
            if at_scan and settled and not self.map_recorded:
                self.hierarchy.record_scan(rgb, result, depth, self.source.intrinsics, self.source.joints,
                                           self.category_tf)
                self.map_recorded = True
                print(f'SAM3 upper-category scan saved: {self.hierarchy.path}', flush=True)
            elif not at_scan:
                self.map_recorded = False
        masks, boxes, groups = result.masks, result.boxes, -result.prompts - 1
        order, z = self.ranker(depth, masks)
        self.ranked = masks[order], groups[order]
        return masks[order], boxes[order], groups[order], z, len(masks)

    def fine(self, rgb, masks, boxes, parent, parent_only=True):
        # These masks already match the user's SAM3 text prompt; preserve separate physical instances.
        keep = area_keep(masks)
        self.fine_scores = {}
        return masks[keep], boxes[keep], np.full(len(keep), int(parent) * STRIDE, int)

    @staticmethod
    def labels(groups):
        slots, names = category_labels(groups)
        return slots, [name.replace('C0', 'target') if (int(group) == -UNKNOWN-1 or int(group)//STRIDE == UNKNOWN)
                       else name for name, group in zip(names, groups)]
