"""Inventory check (--inventory): count every item of configs/inventory.json on the shelf.

configs/inventory.json maps each item's English name (key) to its upper category (a label of
configs/upper_categories.json), English prompts and the last count; each check rewrites `count` (null: the category had
no reachable view). The stream records the upper categories at scan_pose as for --grasp. Every observed category with
listed items then gets a view planned from scan_pose with the same collision-checked approach as --classify / --grasp,
and the arm visits them in turn through scan_pose (each leg is a planned path). At each view the category's 3D region is
re-detected as in stage 2 (GraspSearch.observe), then every item of the category is an instruction and its count is the
number of objects that instruction selects, as the --classify / --grasp stage 2 selects them: on the SAM2/FastSAM path
DINO fine groups, the CLIP cosine of each group's mean image embedding with the item's `prompts` (mean text embedding)
and stream.chosen (--min-score, --margin); on the SAM3 path the native detections of the item's `sam3_prompts`
(`prompts` when it has none). An object two instructions select counts for the higher-scoring one. Only the visited
category's items are instructions there, so each object is counted in its own category's visit.
Rear copies: the counting region is wider than --grasp's (MARGIN on every side, REAR horizontally toward the shelf back),
and on the SAM2 path depth in the region that no stage-2 mask, the gripper or a structural plane explains is split into
blobs that become box prompts (rear_proposals), since automatic ROI masks miss objects the scan view never showed.
Per-instance results go to inventory.json next to the category map (pointcloud/<robot>/).

    ./launch/launch.sh --inventory [--model sam3]      (teleop key i + Enter re-runs the check)
"""
from collections import Counter
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from sim import robot
from vision.background import BackgroundFilter
from vision.bridge import (CONTAINED, ROOT, GraspSearch, approach, in_view, inner, mask_boxes, target_region,
                           within_region)
from vision.grasp_pose_select import measured

HOLD = 2.0  # s of simulation time each counted view stays on screen before the next move
MARGIN = 0.06      # m the counting region grows by on every side (--grasp: 0.03); laterally offset rear copies
REAR = 0.30        # m the counting region extends horizontally away from the scan camera, toward the shelf back
MIN_BLOB = 300     # px of unexplained depth that make a rear proposal
DEPTH_EDGE = 0.02  # m depth step that separates unexplained blobs (front/rear surfaces touching in the image)
COLORS = ((245, 135, 66), (120, 200, 80), (35, 166, 245), (200, 80, 220), (230, 200, 60), (80, 90, 240),
          (250, 120, 160), (60, 220, 190))  # BGR per item, in file order


def load_items(path, catalog):
    """Items of the inventory file; each must name an upper category of the catalog."""
    items = json.loads(Path(path).read_text())
    labels = [category['label'] for category in catalog['categories']]
    unknown = {name: item.get('category') for name, item in items.items() if item.get('category') not in labels}
    if unknown:
        raise ValueError(f'{path}: unknown upper category {unknown}; use one of {labels}.')
    return items


def write_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


class InventorySearch(GraspSearch):
    """start -> scan (categories saved, views planned) -> approach -> hold (counted view shown) -> ... -> done."""
    MOVING = ('scan', 'approach')
    STAGE2 = ('approach', 'hold')
    TEXT_TARGET = False

    def __init__(self, args, evaluator=None):
        super().__init__(args, evaluator)
        self.path = Path(args.inventory_file)
        self.catalog = json.loads(Path(args.categories).read_text())
        self.items = load_items(self.path, self.catalog)
        self.parent_only = True  # stage 2 keeps every instance; items are assigned afterward
        self.note = 'inventory: starting scan'
        self.visits, self.plans, self.view, self.text_centers = [], [], None, {}
        self.structure = BackgroundFilter()  # structural planes only: pixels left out of rear proposals

    def start(self):
        super().start()
        self.visits, self.plans, self.view = [], [], None

    def step(self, stream, frame, masks, labels):
        source = stream.source
        if self.state == 'start':
            change = np.degrees(np.abs(self.scan - source.joints).max())
            self.move(self.scan, source)
            self.state, self.note = 'scan', f'inventory: moving to {self.pose_name}'
            print(f'Inventory: moving to {self.pose_name}; largest joint move {change:.1f} deg', flush=True)
        elif self.state in ('scan', 'approach', 'hold') and source.stamp >= self.ready:
            if self.state == 'scan':
                if not stream.map_recorded:
                    return 'inventory: waiting for a settled scan frame'
                self.prepare(stream, frame, masks)
                self.next_view(source)
            elif self.state == 'approach':
                self.count(stream, frame)
            else:
                self.next_view(source)
        return self.note

    def prepare(self, stream, frame, masks):
        """Plan a view of every observed category with listed items from the scan frame (masks: its stage-1 objects)."""
        depth, source = frame[1], stream.source
        self.items, self.text_centers = load_items(self.path, self.catalog), {}  # edits between checks apply
        self.report = stream.hierarchy.path.with_name('inventory.json')
        base_camera = self.tf.base_camera(source.joints)
        surfaces = measured([depth], stream.gripper, source.intrinsics, base_camera, stride=8)
        self.far = surfaces, base_camera[:3, 3]
        saved = json.loads(stream.hierarchy.path.read_text())
        away = base_camera[:3, 2] * (1, 1, 0)  # rear copies stand behind at the same height
        away = away / np.linalg.norm(away) if np.linalg.norm(away) > 1e-3 else base_camera[:3, 2]
        for row in saved['categories']:
            names = [name for name, item in self.items.items() if item['category'] == row['label']]
            if not names:
                continue
            visit = dict(category=row['label'], id=row['id'], items=names, status='not observed', instances=[])
            self.visits.append(visit)
            if not row['observed']:
                print(f'Inventory: {row["label"]} not observed at {self.pose_name}; '
                      f'{", ".join(names)} counted 0', flush=True)
                continue
            fit = stream.hierarchy.location(row['id'], fit=True)
            q, distance, _, _ = approach(self.tf, fit, surfaces, source.intrinsics, source.joints, fit_all=True)
            if not in_view(fit, self.tf.base_camera(q), source.intrinsics):
                visit['status'] = 'unreachable'
                print(f'Inventory: no reachable view frames every observed {row["label"]}; '
                      f'{", ".join(names)} left uncounted', flush=True)
                continue
            region = target_region([stream.hierarchy.location(row['id'])], away, REAR, MARGIN)
            tracks = []
            for mask in masks:
                cut, belongs = within_region(mask, depth, region, None, self.tf, source.intrinsics, source.joints)
                if belongs:
                    tracks.append(self.tf.mask_to_base(depth, cut, source.intrinsics, source.joints))
            visit.update(status='planned', distance_m=float(distance), joints_rad=q.tolist())
            self.plans.append((visit, q, region, tracks))
        print(f'Inventory: {len(self.plans)} category view(s) planned: '
              + ', '.join(f'{visit["category"]} {visit["distance_m"]:.2f} m' for visit, *_ in self.plans), flush=True)

    def next_view(self, source):
        """Move to the next planned view through scan_pose; after the last, back to scan_pose and write the counts."""
        self.view = None
        if not self.plans:
            if self.state != 'scan':
                self.move(self.scan, source)  # the last approach, reversed
            return self.finish(self.write())
        self.visit, q, self.region, self.tracks = self.plans.pop(0)
        self.parent = self.visit['id']
        self.move(q if self.state == 'scan' else np.stack([self.scan, q]), source)
        self.state, self.note = 'approach', f'inventory: approaching {self.visit["category"]}'
        print(f'Inventory: approaching {self.visit["category"]} ({self.visit["distance_m"]:.2f} m) for '
              f'{", ".join(self.visit["items"])}', flush=True)

    def count(self, stream, frame):
        """Stage 2 in the visited category's region, then every item of the category as an instruction: its count is
        the number of objects it selects (an object two instructions select goes to the higher score)."""
        visit, depth, source = self.visit, frame[1], stream.source
        names = visit['items']  # the instructions at this view
        segmenter = None
        if stream.args.model == 'sam3':
            prompts = [prompt for name in names for prompt in self.sam3_prompts(name)]

            def segmenter(crop):
                found = stream.segmenter.detect(crop, prompts)
                return found.masks, found.boxes
        rgb, masks, boxes, _, keep, _ = self.observe(stream, frame, segmenter)
        self.objects = None  # drawn with item names instead (draw)
        rear = self.rear_proposals(stream, rgb, depth, masks, source.intrinsics, source.joints)
        masks = np.concatenate([masks[keep], rear])
        boxes = np.concatenate([boxes[keep], mask_boxes(rear)])
        proposed = np.arange(len(masks)) >= len(keep)
        if segmenter is None:
            scores, picked, groups = self.instruction_scores(stream, rgb, masks, boxes, names)
        else:
            scores = self.sam3_scores(stream.segmenter, rgb, masks, names)
            picked, groups = scores > 0, np.full(len(masks), -1)
        best = np.where(picked, scores, -np.inf).argmax(1) if len(masks) else np.empty(0, int)
        labels, colors = [], []
        for k, mask in enumerate(masks):
            name = names[best[k]] if picked[k].any() else None
            points = self.tf.mask_to_base(depth, inner(mask), source.intrinsics, source.joints)
            if not len(points):
                points = self.tf.mask_to_base(depth, mask, source.intrinsics, source.joints)
            visit['instances'].append(dict(
                item=name, counted=name is not None, score=None if name is None else float(scores[k, best[k]]),
                selected_by=[n for n, hit in zip(names, picked[k]) if hit], group=int(groups[k]),
                scores=dict(zip(names, np.round(scores[k], 4).tolist())), rear_proposal=bool(proposed[k]),
                position_base_m=np.median(points, axis=0).round(4).tolist() if len(points) else None))
            label = None if name is None else f'{name} {scores[k, best[k]]:.2f}'
            labels.append(label + ' *' if label and proposed[k] else label)  # * found from unexplained depth
            colors.append(None if name is None else COLORS[list(self.items).index(name) % len(COLORS)])
        counted = Counter(row['item'] for row in visit['instances'] if row['counted'])
        visit.update(status='counted', counts={name: counted[name] for name in names})
        summary = ', '.join(f'{name} {counted[name]}' for name in names)
        print(f'Inventory {visit["category"]}: ' + ', '.join(f'"{name}" -> {counted[name]}' for name in names)
              + f' ({len(masks)} object(s) in the region, {int(proposed.sum())} from unexplained depth, '
              f'{len(masks) - sum(counted.values())} selected by no instruction)', flush=True)
        source.read(timeout=1.0)  # hold from the newest frame: the detection took a while
        self.view = (masks, labels, colors, source.joints.copy())
        self.ready, self.state = source.stamp + HOLD, 'hold'
        self.note = f'inventory: {visit["category"]} {summary}'

    def rear_proposals(self, stream, rgb, depth, masks, intrinsics, joints):
        """Masks (M, H, W) of objects stage 2 left unexplained, typically rear copies the scan view never showed (so
        no box prompt) that automatic ROI masks miss. Depth inside the region not covered by stage-2 masks (all of
        them, dilated), the gripper or a structural plane (shelf board/back/sides, BackgroundFilter) is cut at depth
        steps into blobs of MIN_BLOB px or more; each blob is a SAM2 box prompt (InstanceSegmenter.guided). A proposal
        that is mostly an existing mask is dropped, the rest of it trimmed off; it must lie in the region like any
        stage-2 object. None on the SAM3/FastSAM stage 2, which has no box-prompt predictor."""
        empty = np.zeros((0, *depth.shape), bool)
        if self.segmenter is None:
            return empty
        base_camera = self.tf.base_camera(joints)
        gripper = stream.gripper(depth)
        self.structure.fit(depth, intrinsics, base_camera, gripper)
        v, u = np.nonzero(depth > 0)
        points = self.tf.camera_to_base(self.tf.pixel_to_camera(u, v, depth[v, u], intrinsics), joints)
        low, high = self.region[0]
        inside = np.zeros(depth.shape, bool)
        inside[v, u] = np.all((points >= low) & (points <= high), axis=1)
        seen = np.any(masks, axis=0) if len(masks) else np.zeros(depth.shape, bool)
        explained = cv2.dilate(seen.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        steps = cv2.morphologyEx(depth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > DEPTH_EDGE
        residual = inside & ~explained & ~gripper & (self.structure.labels != 2) & ~steps
        residual = cv2.morphologyEx(residual.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, blobs, stats, _ = cv2.connectedComponentsWithStats(residual, connectivity=4)
        blobs = [blobs == k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= MIN_BLOB]
        if not blobs:
            return empty
        kept = []
        for mask in sorted(self.segmenter.guided(rgb, blobs), key=lambda mask: -mask.sum()):
            mask = mask & ~gripper
            if not mask.any() or (mask & seen).sum() >= CONTAINED * mask.sum():
                continue
            mask &= ~seen
            if any((mask & other).sum() >= CONTAINED * min(mask.sum(), other.sum()) for other in kept):
                continue
            if within_region(mask, depth, self.region, None, self.tf, intrinsics, joints)[1]:
                kept.append(mask)
        print(f'Inventory {self.visit["category"]}: {len(blobs)} unexplained depth blob(s) -> '
              f'{len(kept)} rear proposal(s)', flush=True)
        return np.array(kept, bool).reshape(-1, *depth.shape)

    def instruction_scores(self, stream, rgb, masks, boxes, names):
        """Every item as an instruction, the way the --classify / --grasp stage 2 selects (SimGraspStream.fine): DINO
        fine groups of the objects, the CLIP cosine of each group's mean image embedding with the item's mean prompt
        embedding (stream.group_scores), then stream.chosen (--min-score, --margin) per instruction.
        Returns (scores (N, items), selected (N, items) bool, DINO groups (N,))."""
        if not len(masks):
            return np.empty((0, len(names))), np.empty((0, len(names)), bool), np.empty(0, int)
        groups = stream.hierarchy.cluster(stream.embedder(rgb, masks, boxes), self.visit['id'], stream.grouper)
        images = stream.selector.embed(rgb, masks, boxes)
        scores = np.stack([stream.group_scores(images, groups, self.instruction(stream.selector, name))
                           for name in names], axis=1)
        return scores, np.stack([stream.chosen(scores[:, k]) for k in range(len(names))], axis=1), groups

    def instruction(self, selector, name):
        """CLIP text embedding of an item's instruction: the normalized mean over its prompts."""
        if name not in self.text_centers:
            center = selector.encode_texts(self.items[name]['prompts']).mean(0)
            self.text_centers[name] = center / np.linalg.norm(center)
        return self.text_centers[name]

    def sam3_prompts(self, name):
        item = self.items[name]
        return item.get('sam3_prompts', item['prompts'])

    def sam3_scores(self, detector, rgb, masks, names):
        """(N, items): per item, the best native score among its prompts' detections overlapping the instance by
        IoU >= .5 (0: none). Each prompt's raw prediction on the stage-2 ROI crop is cached, so this re-runs nothing."""
        scores = np.zeros((len(masks), len(names)))
        if not len(masks):
            return scores
        x1, y1, x2, y2 = self.roi
        for k, name in enumerate(names):
            found = detector.detect(rgb[y1:y2, x1:x2], self.sam3_prompts(name))
            if not len(found.masks):
                continue
            full = np.zeros((len(found.masks), *rgb.shape[:2]), bool)
            full[:, y1:y2, x1:x2] = found.masks
            iou = (masks[:, None] & full[None]).sum((2, 3)) / np.maximum((masks[:, None] | full[None]).sum((2, 3)), 1)
            scores[:, k] = np.where(iou >= 0.5, found.scores[None], 0).max(1)
        return scores

    def write(self):
        """Rewrite the items' counts in the inventory file and the per-instance report; returns the summary."""
        counts = {name: 0 for name in self.items}
        for visit in self.visits:
            for name in visit['items']:
                counts[name] = None if visit['status'] == 'unreachable' else visit.get('counts', {}).get(name, 0)
        items = json.loads(self.path.read_text())  # keeps edits made during the check
        for name, item in items.items():
            item['count'] = counts.get(name)
        write_json(self.path, items)
        write_json(self.report, dict(stamp_unix=time.time(), robot=robot.NAME, model=self.args.model,
                                     items_file=str(self.path), scan_pose=self.pose_name, counts=counts,
                                     visits=self.visits))
        width = max(map(len, counts), default=0)
        print(f'Inventory counts -> {os.path.relpath(self.path, ROOT)} '
              f'(details {os.path.relpath(self.report, ROOT)}):\n'
              + '\n'.join(f'  {name:<{width}}  {"-" if count is None else count}' for name, count in counts.items()),
              flush=True)
        return ', '.join(f'{name} {"-" if count is None else count}' for name, count in counts.items())

    def finish(self, note):
        self.state, self.note = 'done', f'inventory: {note}'
        print(f'Inventory: {note}', flush=True)

    def draw(self, overlay, source):
        """The objects the instructions selected, in their item colors with item name and score, while the arm stays
        there."""
        if self.view is None:
            return
        masks, labels, colors, joints = self.view
        if np.abs(source.joints - joints).max() >= 0.01:
            return
        for mask, label, color in zip(masks, labels, colors):
            if label is None:  # selected by no instruction
                continue
            overlay[mask] = (overlay[mask] * 0.5 + np.array(color) * 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 2)
            rows, cols = np.nonzero(mask)
            (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            x, y = int(cols.mean()) - w // 2, max(int(rows.min()) - 6, h + 4)
            cv2.rectangle(overlay, (x - 3, y - h - 3), (x + w + 3, y + base), color, -1)
            cv2.putText(overlay, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
