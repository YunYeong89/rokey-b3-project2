"""RGB-D detection, category selection and tracked re-observation for the ROS grasp node."""
import argparse
from dataclasses import dataclass
from itertools import product
import os
from pathlib import Path

import cv2
import numpy as np

from vision_project.hierarchy import DinoClipHierarchy, Hierarchy, Sam3Hierarchy, UNKNOWN, labels as category_labels
from vision_project.model_loader import MODEL_DIR, load_grasp_clustering, load_sam3, package_resource
from vision_project.robot import CameraGeometry


def category_region(corners, away, margin=.06, rear=.30):
    """재고 확인과 집기가 공유하는 상위 범주 ROI: 옆 여유와 매대 뒤쪽 물체까지 포함합니다."""
    away = np.asarray(away, float)*[1., 1., 0.]
    away /= max(np.linalg.norm(away), 1e-9)
    return (np.min(corners, axis=0)-margin+np.minimum(away*rear, 0),
            np.max(corners, axis=0)+margin+np.maximum(away*rear, 0))


def boxes_of(masks):
    boxes = []
    for mask in masks:
        v, u = np.nonzero(mask)
        boxes.append([u.min(), v.min(), u.max(), v.max()])
    return np.asarray(boxes, np.float32).reshape(-1, 4)


CONTAINED = .8


def same_mask(a, b, threshold=.5):
    """Class-agnostic duplicate test; also catches a slightly clipped copy inside the same mask."""
    area_a, area_b = int(a.sum()), int(b.sum())
    if min(area_a, area_b) == 0:
        return False
    intersection = int((a & b).sum())
    return (intersection/max(area_a+area_b-intersection, 1) >= threshold
            or (intersection/min(area_a, area_b) >= .9 and min(area_a, area_b)/max(area_a, area_b) > .6))


def unique_masks(masks, scores=None, threshold=.65):
    """Proposal indices after class-agnostic suppression, before semantic grouping."""
    order = (np.argsort(-np.asarray(scores), kind='stable') if scores is not None
             else sorted(range(len(masks)), key=lambda k: -int(masks[k].sum())))
    kept = []
    for index in order:
        if all(not same_mask(masks[index], masks[other], threshold) for other in kept):
            kept.append(int(index))
    return np.asarray(kept, int)


def single_objects(masks, within):
    """Masks (N, H, W) -> the ones within(mask) holds for, minus those lying CONTAINED or more inside a larger one
    (parts of it); largest first."""
    objects = []
    for mask in sorted((m for m in masks if m.any() and within(m)), key=lambda m: -m.sum()):
        if all((mask & kept).sum() < CONTAINED * mask.sum() for kept in objects):
            objects.append(mask)
    return np.array(objects, dtype=bool).reshape(-1, *masks.shape[1:])


def tracked_objects(masks, guided, within):
    """Keep a measured tracked instance ahead of an automatic mask spanning its neighbors."""
    tracked = single_objects(guided, within)
    for i, track in enumerate(tracked):
        # Recover an automatically observed rim/side missed by the box prompt,
        # while refusing larger proposals that join multiple stacked instances.
        compatible = [mask for mask in masks if within(mask)
                      and CONTAINED*track.sum() <= mask.sum() <= track.sum()/CONTAINED
                      and (mask & track).sum() >= CONTAINED*track.sum()]
        if compatible:
            tracked[i] = track | max(compatible, key=lambda mask: mask.sum())
    extra = [mask for mask in masks if all((mask & track).sum() < CONTAINED * min(mask.sum(), track.sum())
                                         for track in tracked)]
    extra = np.array(extra, bool).reshape(-1, *masks.shape[1:])
    return np.concatenate([tracked, single_objects(extra, within)])


def empty_payload(state='waiting', frame='robot_base'):
    return dict(clusters=0, labels=[], targets={}, target_points=[], obstacles=[], state=state,
                ready=False, frame=frame, units='mm', detection_only=True)


@dataclass
class DetectionResult:
    masks: np.ndarray
    boxes: np.ndarray
    groups: np.ndarray
    labels: list
    depths: np.ndarray
    scores: np.ndarray
    stage: str


class DetectionPipeline:
    """SAM2/FastSAM -> DINO hierarchy/CLIP, or native SAM3; no grasp model or simulator imports."""
    def __init__(self, args, geometry=None):
        import torch
        self.args = args
        self.device = args.device
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available (container needs --gpus all and the NVIDIA runtime)')
        self.geometry = geometry or CameraGeometry()
        self.instruction, self.parent, self.region = args.instruction, None, None
        self.map_recorded = False
        self.tracks = []
        self.predictor = None
        self.coarse_pipeline = None
        if args.category_map is None:
            args.category_map = Path(os.environ.get('ROS_HOME', str(Path.home()/'.ros'))) / 'vision_project' / args.model / 'categories.json'
        self.background = None
        if args.background_filter:
            from vision_project.background import BackgroundFilter
            self.background = BackgroundFilter()
        self.gripper_region = None
        self.gripper_filter = None
        if args.gripper_mask:
            self.gripper_region = cv2.imread(str(args.gripper_mask), cv2.IMREAD_GRAYSCALE)
            if self.gripper_region is None:
                raise FileNotFoundError(f'Gripper mask not found: {args.gripper_mask}')
            self.gripper_region = self.gripper_region > 0
        common = load_grasp_clustering()
        self.ranker = common.DepthRanker(args.depth_percentile)
        self.merger = None
        if args.model == 'sam3':
            runtime = load_sam3()
            self.segmenter = runtime.Sam3Detector(args.sam3_checkpoint, self.device, args.sam3_confidence)
            self.selector = self.embedder = self.grouper = None
            self.hierarchy = Sam3Hierarchy(self.segmenter, args.category_map, args.categories, self.foreground)
        else:
            from group import DinoEmbedder, InstanceGrouper
            from instruction import ClipSelector, FastSamSegmenter, Sam2Segmenter
            variant = args.variant or ('sam2.1_small' if args.model == 'sam2' else 'FastSAM-s')
            self.segmenter = (Sam2Segmenter if args.model == 'sam2' else FastSamSegmenter)(variant, self.device)
            self.selector = ClipSelector(args.clip_model, self.device)
            self.embedder = DinoEmbedder(args.dino_size, self.device)
            self.grouper = InstanceGrouper(args.group_sim)
            self.hierarchy = Hierarchy(self.selector, args.coarse_sim, args.category_map, args.categories)
            if args.merge_step > 0:
                self.merger = common.DepthMerger(args.merge_step, args.merge_span)
        self.set_instruction(args.instruction)

    def set_instruction(self, text):
        self.instruction = text
        if self.args.model == 'sam3':
            self.segmenter.instruction = text
            if getattr(self, 'coarse_pipeline', None) is not None:
                self.coarse_pipeline.set_instruction(text)
        elif text:
            self.selector.set_text(text)
        else:
            self.selector.text = None

    def filter(self, masks, depth, intrinsics, pose, foreground=None):
        near = (depth > 0) & (depth < self.args.minimum_depth)
        if self.gripper_filter is not None:
            near |= self.gripper_filter(depth)
        if self.gripper_region is not None:
            if self.gripper_region.shape != depth.shape:
                raise ValueError('Gripper mask resolution does not match the RGB-D stream')
            near |= self.gripper_region & (depth < self.args.minimum_depth)
        masks = masks & ~near
        area = masks.mean((1, 2))
        keep = np.flatnonzero((area > .001) & (area < .8))
        masks, boxes = masks[keep], boxes_of(masks[keep])
        if self.background is not None and pose is not None:
            masks, boxes, selected = self.background(depth, masks, boxes, intrinsics,
                                                     self.geometry.base_camera(pose), near if foreground is None else near | foreground)
            keep = keep[selected]
        return masks, boxes, keep

    def foreground(self, result, depth, intrinsics, pose):
        masks, boxes, keep = self.filter(result.masks, depth, intrinsics, pose)
        return type(result)(masks, boxes, result.scores[keep], result.prompts[keep])

    def features(self, rgb, masks, boxes):
        if not len(masks):
            return np.empty((0, 384), np.float32)
        return np.concatenate([self.embedder(rgb, masks[s:s+16], boxes[s:s+16]) for s in range(0, len(masks), 16)])

    def result(self, masks, boxes, groups, depth, stage, scores=None, named=True):
        order, distances = self.ranker(depth, masks)
        groups = np.asarray(groups, int)[order]
        labels = category_labels(groups)[1] if named else load_grasp_clustering().GraspStream.labels(groups)[1]
        if self.args.model == 'sam3' and self.parent == UNKNOWN:
            labels = [label.replace('C0', 'target') for label in labels]
        scores = np.zeros(len(masks)) if scores is None else np.asarray(scores)
        return DetectionResult(masks[order], boxes[order], groups, labels, distances, scores[order], stage)

    def category_detection(self, rgb, depth, intrinsics, pose):
        prompts, categories = [], []
        for category in self.hierarchy.catalog['categories']:
            for prompt in category['sam3_prompts']:
                prompts.append(prompt)
                categories.append(category['id'])
        result = self.segmenter.detect(rgb, prompts)
        result.prompts = np.asarray(categories, int)[result.prompts]
        result = self.foreground(result, depth, intrinsics, pose)
        kept = unique_masks(result.masks, result.scores)
        return type(result)(result.masks[kept], result.boxes[kept], result.scores[kept], result.prompts[kept])

    def scan(self, rgb, depth, intrinsics, pose):
        if pose is None:
            raise ValueError('A calibrated robot TCP pose is required to record a base-frame category map')
        if self.args.model == 'sam3':
            if getattr(self.args, 'coarse_backend', 'sam3') in ('dino-clip', 'dino-reference'):
                if self.coarse_pipeline is None:
                    options = argparse.Namespace(**vars(self.args))
                    options.model, options.variant = 'sam2', self.args.coarse_variant
                    options.instruction = self.instruction
                    self.coarse_pipeline = DetectionPipeline(options, self.geometry)
                    coarse = self.coarse_pipeline
                    if self.args.coarse_backend == 'dino-clip':
                        coarse.hierarchy = DinoClipHierarchy(coarse.selector, options.coarse_sim,
                            options.category_map, options.categories, options.coarse_min_score, options.margin)
                self.coarse_pipeline.gripper_filter = self.gripper_filter
                result = self.coarse_pipeline.scan(rgb, depth, intrinsics, pose)
                self.hierarchy, self.tracks = self.coarse_pipeline.hierarchy, self.coarse_pipeline.tracks
                self.map_recorded = True
                return result
            raw = self.category_detection(rgb, depth, intrinsics, pose)
            self.hierarchy.record_scan(rgb, raw, depth, intrinsics, np.asarray(pose), self.geometry)
            result = self.result(raw.masks, raw.boxes, -raw.prompts-1, depth, 'scan', raw.scores)
        else:
            masks, _ = self.segmenter(rgb)
            quality = getattr(self.segmenter, 'last_scores', None)
            masks, boxes, selected = self.filter(masks, depth, intrinsics, pose)
            quality = np.asarray(quality)[selected] if quality is not None else None
            if self.merger is not None:
                masks, boxes, _ = self.merger(depth, masks, boxes)
                quality = None
            proposed = len(masks)
            kept = unique_masks(masks, quality)
            masks, boxes = masks[kept], boxes[kept]
            features = self.features(rgb, masks, boxes)
            groups = self.hierarchy.coarse(features)
            confidence, metadata = None, None
            if isinstance(self.hierarchy, DinoClipHierarchy):
                parents, groups, confidence = self.hierarchy.classify(rgb, masks, boxes, groups)
                metadata = self.hierarchy.metadata
            else:
                parents = self.hierarchy.parent_ids(features, groups)
            metadata = dict(metadata or {}, proposal_masks=proposed, suppressed_duplicate_masks=proposed-len(kept))
            self.hierarchy.record(rgb, masks, boxes, features, groups, depth, intrinsics, pose, self.geometry,
                                  parents=parents, metadata=metadata, scores=confidence)
            result = self.result(masks, boxes, -parents-1, depth, 'scan', confidence)
        self.tracks = [self.geometry.mask_to_base(depth, cv2.erode(mask.astype(np.uint8),
                       np.ones((5, 5), np.uint8)).astype(bool), intrinsics, pose) for mask in result.masks]
        self.map_recorded = True
        return result

    def select_category(self, category=None):
        if category is None:
            self.parent, scores = self.hierarchy.match()
        else:
            import json
            saved = json.loads(self.hierarchy.path.read_text())
            row = next((row for row in saved['categories'] if row['label'] == category and row['observed']), None)
            if row is None:
                raise ValueError(f'Ordered product category {category} is not observed in this scan')
            self.parent, scores = row['id'], {'category': category}
        if self.parent is None:
            raise ValueError('Instruction did not match an observed category or target')
        points = self.hierarchy.location(self.parent)
        corners = self.hierarchy.location(self.parent, fit=True)
        if not len(points) or not len(corners):
            raise ValueError('Selected category is not observed in this scan')
        if category is not None:
            self.tracks = [points]
        return points, corners, scores

    def set_region(self, points, base_camera, rear=None, direction=None):
        low, high = np.percentile(points, (2, 98), axis=0)
        direction = (base_camera[:3, 2] if direction is None else np.asarray(direction))* (self.args.region_rear if rear is None else rear)
        self.region = low-.03+np.minimum(direction, 0), high+.03+np.maximum(direction, 0)

    def project_support(self, points, depth, intrinsics, pose, consistent=True):
        inverse = np.linalg.inv(self.geometry.base_camera(pose))
        local = points @ inverse[:3, :3].T+inverse[:3, 3]
        local = local[local[:, 2] > .05]
        uv = np.round(local[:, :2]/local[:, 2:]*intrinsics[:2]+intrinsics[2:]).astype(int)
        inside = ((uv >= 0) & (uv < depth.shape[::-1])).all(1)
        uv, local = uv[inside], local[inside]
        u, v = uv.T
        seen = (depth[v, u] > 0) & (abs(depth[v, u]-local[:, 2]) < .03) if consistent else np.ones(len(u), bool)
        support = np.zeros(depth.shape, np.uint8)
        support[v[seen], u[seen]] = 1
        return cv2.dilate(support, np.ones((7, 7), np.uint8)) > 0

    def reproject(self, points, depth, intrinsics, pose):
        """Earlier-view mask points in this view without a new detection: depth-consistent pixels, else all projected."""
        support = self.project_support(points, depth, intrinsics, pose)
        return support if support.sum() >= 20 else self.project_support(points, depth, intrinsics, pose, consistent=False)

    def focus(self, mask, depth, intrinsics, pose):
        core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        points = self.geometry.mask_to_base(depth, core, intrinsics, pose)
        if not len(points):
            raise ValueError('Selected object has no measured depth at scan 2')
        self.tracks = [points]
        self.set_region(points, self.geometry.base_camera(pose), rear=.05, direction=-np.asarray(self.args.shelf_normal))

    def guided(self, rgb, supports):
        """Box prompts from reprojected measured masks, without product labels or simulator geometry."""
        supports = [support for support in supports if support.sum() >= 20]
        if not supports:
            return np.zeros((0, *rgb.shape[:2]), bool)
        if self.predictor is None:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            self.predictor = SAM2ImagePredictor(self.segmenter.evaluator.model)
        self.predictor.set_image(rgb)
        masks = []
        for support in supports:
            y, x = np.nonzero(support)
            low = np.maximum([x.min()-6, y.min()-6], 0)
            high = np.minimum([x.max()+6, y.max()+6], np.array(rgb.shape[1::-1])-1)
            predictions, _, _ = self.predictor.predict(box=np.r_[low, high].astype(float), multimask_output=True)
            predictions = predictions.astype(bool)
            overlap = (predictions & support).sum((1, 2))
            dice = 2 * overlap / np.maximum(predictions.sum((1, 2)) + support.sum(), 1)
            best = int(dice.argmax())
            if overlap[best] >= .5 * support.sum():
                masks.append(predictions[best])
        return np.array(masks, bool).reshape(-1, *rgb.shape[:2])

    def track_target(self, rgb, depth, intrinsics, pose, points):
        """Track one measured instance through a small view change, without reclassifying its side."""
        support = self.project_support(points, depth, intrinsics, pose)
        if support.sum() < 20:
            raise ValueError('Orbit target has insufficient reprojected depth support')
        if self.args.model == 'sam2':
            masks = self.guided(rgb, [support])
        elif self.args.model == 'sam3':
            masks = self.segmenter.detect(rgb, [self.instruction]).masks
        else:
            masks, _ = self.segmenter(rgb)
        masks, _, _ = self.filter(masks, depth, intrinsics, pose, support)
        overlap = (masks & support).sum((1, 2))
        if not len(masks) or overlap.max() < .5*support.sum():
            raise ValueError('Orbit target could not be matched to its measured 3D support')
        # Dice penalizes a proposal that includes the identical object behind it.
        scores = 2*overlap/np.maximum(masks.sum((1, 2))+support.sum(), 1)
        index = int(scores.argmax())
        mask = masks[index]
        # A SAM box can include the identical package behind the tracked instance.
        # Keep its depth-connected surface seeded by the reprojected instance.
        valid = mask & np.isfinite(depth) & (depth > 0)
        edges = np.zeros(depth.shape, bool)
        jump = valid[:, 1:] & valid[:, :-1] & (abs(depth[:, 1:]-depth[:, :-1]) > .015)
        edges[:, 1:] |= jump
        edges[:, :-1] |= jump
        jump = valid[1:] & valid[:-1] & (abs(depth[1:]-depth[:-1]) > .015)
        edges[1:] |= jump
        edges[:-1] |= jump
        _, components = cv2.connectedComponents((valid & ~edges).astype(np.uint8), connectivity=4)
        votes = np.bincount(components[support & valid].ravel())
        if len(votes) > 1:
            votes[0] = 0
            chosen = int(votes.argmax())
            connected = components == chosen
            if votes[chosen] >= .5*support.sum():
                mask = cv2.morphologyEx(connected.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & mask
        return mask, dict(support_pixels=int(support.sum()), overlap_pixels=int((mask & support).sum()),
                                  support_dice=float(scores[index]))


    def within(self, mask, depth, intrinsics, pose):
        core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        points = self.geometry.mask_to_base(depth, core, intrinsics, pose)
        if not len(points):
            return False
        low, high = self.region
        return np.all((points >= low) & (points <= high), axis=1).mean() >= .5

    def fine(self, rgb, depth, intrinsics, pose, confidence=None):
        """confidence: SAM3 점수 기준을 이번 한 번만 바꿈 (기본 --sam3-confidence)"""
        threshold = confidence  # 아래 confidence는 검출 점수 배열로 다시 쓰임
        if self.region is None:
            raise ValueError('Select and approach a scanned category before stage 2')
        corners = np.array(list(product(*zip(*self.region))))
        camera = np.linalg.inv(self.geometry.base_camera(pose))
        local = corners @ camera[:3, :3].T+camera[:3, 3]
        if (local[:, 2] <= .05).any():
            low, high = np.array([0, 0]), np.array(rgb.shape[1::-1])
        else:
            uv = local[:, :2]/local[:, 2:] * intrinsics[:2]+intrinsics[2:]
            low = np.maximum(0, np.floor(uv.min(0)-4)).astype(int)
            high = np.minimum(rgb.shape[1::-1], np.ceil(uv.max(0)+5)).astype(int)
        masks = np.zeros((0, *depth.shape), bool)
        confidence = np.empty(0)
        if (high > low).all():
            crop = rgb[low[1]:high[1], low[0]:high[0]]
            if self.args.model == 'sam3':
                raw = self.segmenter.detect(crop, [self.instruction], threshold)
                cut, confidence = raw.masks, raw.scores
            else:
                cut, _ = self.segmenter(crop)
                confidence = np.zeros(len(cut))
            masks = np.zeros((len(cut), *depth.shape), bool)
            masks[:, low[1]:high[1], low[0]:high[0]] = cut
        supports = [self.project_support(points, depth, intrinsics, pose) for points in self.tracks]
        if self.args.model == 'sam2' and supports:
            masks = tracked_objects(masks, self.guided(rgb, supports),
                                    lambda mask: self.within(mask, depth, intrinsics, pose))
            confidence = np.zeros(len(masks))
        kept, scores = [], []
        for index in sorted(range(len(masks)), key=lambda i: -int(masks[i].sum())):
            mask = masks[index]
            if mask.any() and self.within(mask, depth, intrinsics, pose) and all(
                    (mask & other).sum() < .8*mask.sum() for other in kept):
                kept.append(mask)
                scores.append(confidence[index])
        masks = np.array(kept, bool).reshape(-1, *depth.shape)
        foreground = np.any(supports, axis=0) if supports else None
        masks, boxes, keep = self.filter(masks, depth, intrinsics, pose, foreground)
        if self.args.model == 'sam3':
            groups = np.full(len(masks), self.parent*10000, int)
            return self.result(masks, boxes, groups, depth, 'fine', np.asarray(scores)[keep])
        return self.dino_selection(rgb, masks, boxes, depth, 'fine', parent=self.parent)

    def dino_selection(self, rgb, masks, boxes, depth, stage, parent=None):
        features = self.features(rgb, masks, boxes)
        groups = (self.hierarchy.cluster(features, parent, self.grouper) if parent is not None else
                  self.grouper(features) if len(features) else np.empty(0, int))
        scores = np.zeros(len(masks))
        if self.instruction and len(masks):
            images = self.selector.embed(rgb, masks, boxes)
            for group in np.unique(groups):
                members = groups == group
                center = images[members].mean(0)
                scores[members] = center@self.selector.text/np.linalg.norm(center)
            keep = (scores >= self.args.min_score) & (scores >= scores.max()-self.args.margin)
            masks, boxes, groups, scores = masks[keep], boxes[keep], groups[keep], scores[keep]
        return self.result(masks, boxes, groups, depth, stage, scores, named=parent is not None)

    def single(self, rgb, depth, intrinsics, pose=None):
        if self.args.model == 'sam3':
            if not self.instruction:
                raw = self.category_detection(rgb, depth, intrinsics, pose)
                return self.result(raw.masks, raw.boxes, -raw.prompts-1, depth, 'single', raw.scores)
            raw = self.foreground(self.segmenter.detect(rgb, [self.instruction]), depth, intrinsics, pose)
            return self.result(raw.masks, raw.boxes, np.zeros(len(raw.masks), int), depth, 'single', raw.scores, named=False)
        masks, _ = self.segmenter(rgb)
        masks, boxes, _ = self.filter(masks, depth, intrinsics, pose)
        if self.merger is not None:
            masks, boxes, _ = self.merger(depth, masks, boxes)
        return self.dino_selection(rgb, masks, boxes, depth, 'single')

    def payload(self, result, depth, intrinsics, pose):
        payload = empty_payload(result.stage, 'robot_base' if pose is not None else 'camera_optical')
        clouds, positions = [], []
        for mask in result.masks:
            sampled = np.zeros_like(mask)
            sampled[::2, ::2] = mask[::2, ::2]
            points = self.geometry.mask_to_base(depth, sampled, intrinsics, pose)
            clouds.append(points)
            v, u = np.argwhere(mask).mean(0).round().astype(int)
            z = depth[v, u] if depth[v, u] > 0 else np.median(depth[mask & (depth > 0)])
            camera = self.geometry.pixel_to_camera(u, v, z, intrinsics)
            base = self.geometry.base_camera(pose)
            positions.append(camera@base[:3, :3].T+base[:3, 3])
        sampled = np.zeros(depth.shape, bool)
        sampled[::4, ::4] = True
        if len(result.masks):
            sampled &= ~cv2.dilate(result.masks[0].astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        sampled &= (depth > self.args.minimum_depth) & (depth < 1.5)
        obstacles = self.geometry.mask_to_base(depth, sampled, intrinsics, pose)
        payload.update(clusters=len(np.unique(result.groups)), labels=result.labels,
                       targets={str(i): np.round(p*1000, 1).tolist() for i, p in enumerate(positions)},
                       target_points=(np.unique(np.round(clouds[0]/.005), axis=0)*5).astype(int).tolist() if clouds else [],
                       obstacles=(np.unique(np.round(obstacles/.015), axis=0)*15).astype(int).tolist(),
                       ready=True, model=self.args.model, instruction=self.instruction,
                       category_id=None if self.parent is None else int(self.parent),
                       depths_m=result.depths.tolist(), scores=result.scores.tolist())
        return payload

    @staticmethod
    def render(bgr, result):
        image = bgr.copy()
        colors = np.random.default_rng(0).integers(60, 256, size=(32, 3))
        for i, (mask, box, group, name, distance) in enumerate(zip(
                result.masks, result.boxes, result.groups, result.labels, result.depths)):
            color = colors[group % len(colors)]
            image[mask] = (image[mask]*.5+color*.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, color.tolist(), 2)
            cv2.putText(image, f'{name} {distance:.2f}m', (int(box[0]), max(16, int(box[1])-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, color.tolist(), 1, cv2.LINE_AA)
        return image


def create_parser():
    parser = argparse.ArgumentParser(description='Calibrated ROS detection, continuous RGB-D fusion and measured-only geometric grasps for M0609/RG2.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model', choices=('sam2', 'fastsam', 'sam3'), default='sam3',
                        help='Fine detection model. sam3 uses --coarse-backend for category scan/approach; '
                             'sam2/fastsam retain their DINO/CLIP hierarchy.')
    parser.add_argument('--variant', help='Default: sam2.1_small or FastSAM-s.')
    parser.add_argument('--coarse-backend', choices=('dino-reference', 'dino-clip', 'sam3', 'direct'),
                        default='dino-reference',
                        help='SAM3 robot detection/inventory: frozen DINO categories plus CLIP instruction routing '
                             '(default), experimental DINO groups with CLIP image/text labeling, native SAM3 '
                             'categories, or direct whole-frame SAM3. Fine SAM3 detection stays unchanged.')
    parser.add_argument('--coarse-variant', default='sam2.1_small', help='SAM2 proposal model for DINOv3/CLIP scan.')
    parser.add_argument('--coarse-min-score', type=float, default=.20,
                        help='Minimum CLIP upper-category image/text cosine; otherwise retain an unknown group.')
    parser.add_argument('--instruction', '--object', dest='instruction')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda',
                        help='The package runs on CUDA (Ubuntu); cpu only for offline debugging.')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--display-hz', type=float, default=30)
    parser.add_argument('--clip-model', default='ViT-B/32')
    parser.add_argument('--dino-size', type=int, default=224)
    parser.add_argument('--group-sim', type=float, default=.78)
    parser.add_argument('--coarse-sim', type=float, default=.50)
    parser.add_argument('--min-score', type=float, default=.25)
    parser.add_argument('--margin', type=float, default=.025)
    parser.add_argument('--merge-step', type=float, default=0.)
    parser.add_argument('--merge-span', type=float, default=.10)
    parser.add_argument('--depth-percentile', type=float, default=50)
    parser.add_argument('--minimum-depth', type=float, default=.2)
    parser.add_argument('--gripper-mask', type=Path, help='Optional measured real-camera gripper mask PNG.')
    parser.add_argument('--no-background-filter', dest='background_filter', action='store_false')
    parser.add_argument('--background-filter', action='store_true', help='Opt in to structural-plane mask rejection.')
    parser.set_defaults(background_filter=False)
    parser.add_argument('--categories', type=Path, default=package_resource('upper_categories.json'))
    parser.add_argument('--category-map', type=Path)
    parser.add_argument('--region-rear', type=float, default=.15)
    parser.add_argument('--sam3-checkpoint', type=Path, default=MODEL_DIR/'sam3/checkpoints/sam3.1_multiplex.pt')
    parser.add_argument('--sam3-confidence', type=float, default=.5)
    parser.add_argument('--pick-detect-frames', type=int, default=5,
                        help='Ordered pick: fresh frames tried at the category view and at the frontal view before '
                             'the product counts as not segmented (the inventory check is unchanged).')
    parser.add_argument('--pick-detect-interval', type=float, default=.3,
                        help='Ordered pick: seconds between those detection frames.')
    parser.add_argument('--pick-retry-confidence', type=float, default=.3,
                        help='Ordered pick: SAM3 score threshold of the one retry after the last category-view frame '
                             'without the product (other product prompts compete like the inventory check).')
    parser.add_argument('--scan', '--classify', dest='scan', action='store_true',
                        help='Robot detection node: home -> local scan pose -> category approach -> stage 2.')
    parser.add_argument('--robot-namespace', default='/dsr01/dsr_controller2/')
    parser.add_argument('--motion-timeout', type=float, default=120)
    parser.add_argument('--emergency', action='store_true', help='Use the hand-monitor motion gate and pause-aware waits.')
    parser.add_argument('--observe-speed', type=float, default=3.,
                        help='time scale of the move to the frontal observation pose (vel x s, acc x s^2)')
    parser.add_argument('--grip-squeeze', type=float, default=20.,
                        help='mm the RG2 closes past the frontal mask width across the jaws (grasp width = mask - squeeze)')
    parser.add_argument('--settle', type=float, default=.5)
    parser.add_argument('--grasp', action='store_true', help='Scan -> scan 2 -> centered pre-grasp RGB-D -> final grasp plans.')
    parser.add_argument('--pick', action='store_true', help='Execute the final grasp, lift 10 mm and retreat 150 mm; implies --grasp/--scan.')
    parser.add_argument('--normal', action=argparse.BooleanOptionalAction, default=False,
                        help='Heuristic frontal pick: move to the individual frontal view, remeasure the mask/depth '
                             'bounding-box center, then put the RG2 pad center 20 mm farther inward; '
                             'skip orbit/completion and grasp collision checks.')
    parser.add_argument('--grasp-backend', choices=('foundationpose', 'superquadric', 'obb', 'geometric', 'octmae', 'dino', 'mesh'),
                        default='foundationpose',
                        help='foundationpose (default): official RGB-D networks + measured pointcloud ICP; '
                             'low-quality matches use the masked 3D bounding-box center; pads enter center +20 mm. '
                             'mesh: register the most similar product_scan_3d mesh (resource/mesh_grasp.json) and '
                             'score its JSON center/top grasps (vision_with_ur5e logic); '
                             'superquadric: nonlearned robust superellipsoid fit; obb: measured 3D OBB center and '
                             'the same XY at maximum measured Z; geometric: supported circles or convex closure; octmae: OctMAE completion of the target alone, 3D center and top center over all '
                             'orientations, the collision-free pose nearest the current joints; dino: DINOv3 '
                             'heatmap sections with frontal entry.')
    parser.add_argument('--mesh-grasp-config', type=Path,
                        help='Mesh registration/grasp policy JSON (default resource/mesh_grasp.json).')
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--positions', type=int, default=30)
    parser.add_argument('--grasp-frames', type=int, default=5)
    parser.add_argument('--orbit', action=argparse.BooleanOptionalAction, default=True,
                        help='Completion backends: collect target-centered yaw +/-20 and pitch +/-15 degree RGB-D views '
                             'before pre-grasp; skip unreachable/colliding views using local IK.')
    parser.add_argument('--orbit-mode', choices=('continuous', 'stopped'), default='continuous',
                        help='continuous: one joint spline with timestamped moving RGB-D fusion; '
                             'stopped: stop at separate observation poses.')
    parser.add_argument('--joint-state-topic', help='Stamped actual JointState topic; default <robot namespace>/joint_states.')
    parser.add_argument('--observation-min-distance', type=float, default=.35,
                        help='Minimum depth in meters of the selected object during centered pre-grasp observation.')
    parser.add_argument('--observation-arm-clearance', type=float, default=.003,
                        help='Arm clearance from measured surfaces during category approach, in meters (formerly 0.01).')
    parser.add_argument('--observation-fill', type=float, default=.7,
                        help='Fraction of the image available to the selected object during centered observation.')
    parser.add_argument('--shelf-normal', type=float, nargs=3, default=(0., 1., 0.), metavar=('X', 'Y', 'Z'))
    parser.add_argument('--gripper-ip', default='192.168.1.1')
    parser.add_argument('--gripper-port', type=int, default=502)
    return parser
