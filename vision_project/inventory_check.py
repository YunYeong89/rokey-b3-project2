"""Inventory: upper-category scan -> category approach -> SAM3-only product counts.

The worker's ordered picks remain direct SAM3. DINOv3/CLIP (or native SAM3) finds category regions at SCAN_J;
only SAM3 product prompts are used in each reached region. --coarse-backend direct retains the whole-frame baseline.
Unmeasured counts are None in the report and -1 in the action result.
"""
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np

from vision_project.perception import DetectionResult, boxes_of, empty_payload
from vision_project.robot import SCAN_J

SAME = .5
MARGIN, REAR = .06, .30  # m: include side-offset/rear copies in the measured category region


def iou(a, b):
    return (a & b).sum()/max((a | b).sum(), 1)


class InventoryCheck:
    """Worker mixin; only the inference thread owns scan/approach/count motion."""

    def start_inventory(self, product_ids):
        self.items = {pid: row for pid, row in self.products.items() if not product_ids or pid in product_ids}
        self.counts = {pid: None for pid in self.items}
        self.visits, self.views, self.instances, self.visit = [], [], [], None
        self.visited = False
        self.inventory_backend = getattr(self.args, 'coarse_backend', 'direct')
        self.state = 'inventory_start'

    def inventory_step(self, frame):
        bgr, depth = frame
        if self.state == 'inventory_start':
            self.publish(bgr, empty_payload('moving_scan'))
            self.robot.move(SCAN_J)
            self.pipeline.parent, self.pipeline.region, self.pipeline.tracks = None, None, []
            self.settle_after_motion('inventory_count' if self.inventory_backend == 'direct' else 'inventory_scan')
            return bgr, 'Inventory: moving to the scan pose'
        if self.state == 'inventory_visit':
            return self.next_inventory_view(bgr)
        if self.source.stamp_ns < self.fresh_after_ns:
            return bgr, 'Waiting for a fresh settled RGB-D frame'
        pose, intrinsics = self.robot.pose(), self.camera_intrinsics()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.state == 'inventory_scan':
            result = self.pipeline.scan(rgb, depth, intrinsics, pose)
            self.prepare_inventory(pose)
            self.publish(self.pipeline.render(bgr, result), dict(empty_payload('inventory_scan'),
                         coarse_backend=self.inventory_backend, categories=[v['category'] for v in self.visits]))
            self.state = 'inventory_visit'
            return bgr, f'Inventory: {len(self.views)} observed category view(s) to visit'
        return self.count_inventory(bgr, rgb, depth, intrinsics, pose)

    def prepare_inventory(self, pose):
        hierarchy = self.pipeline.hierarchy
        saved = json.loads(hierarchy.path.read_text())
        catalog = {row['label'] for row in saved['categories']}
        missing = {row['category'] for row in self.items.values()}-catalog
        if missing:
            raise ValueError(f'Inventory products have unknown upper categories: {sorted(missing)}')
        known_ids = {row['id'] for row in saved['categories']}
        unknown = any(row.get('category_id') not in known_ids for row in saved['clusters'])
        camera = self.pipeline.geometry.base_camera(pose)
        away = camera[:3, 2]*[1., 1., 0.]
        away = away/max(np.linalg.norm(away), 1e-9)
        for row in saved['categories']:
            names = [name for name, item in self.items.items() if item['category'] == row['label']]
            if not names:
                continue
            visit = dict(category=row['label'], id=row['id'], items=names, status='not_observed', instances=[])
            self.visits.append(visit)
            if not row['observed']:
                # Unnamed groups can contain this category; absence is then unmeasured, not zero.
                visit['status'] = 'unresolved' if unknown else 'not_observed'
                self.counts.update({name: None if unknown else 0 for name in names})
                continue
            corners = hierarchy.location(row['id'], fit=True)
            low, high = corners.min(0), corners.max(0)
            region = low-MARGIN+np.minimum(away*REAR, 0), high+MARGIN+np.maximum(away*REAR, 0)
            self.views.append((visit, corners, region))

    def next_inventory_view(self, bgr):
        if self.visited:
            self.robot.move(SCAN_J)
            self.visited = False
        if not self.views:
            return self.finish_inventory(bgr)
        self.visit, corners, self.pipeline.region = self.views.pop(0)
        self.pipeline.parent = self.visit['id']
        self.publish(bgr, dict(empty_payload('approaching_category'), category=self.visit['category']))
        try:
            distance = self.robot.approach(corners, self.camera_intrinsics(), self.pipeline.geometry)
        except RuntimeError as error:
            if not str(error).startswith('No controller IK solution'):
                raise
            self.visit.update(status='unreachable', error=str(error))
            return bgr, f'Inventory: {self.visit["category"]} unreachable'
        self.visited = True
        self.visit.update(status='visited', distance_m=float(distance))
        self.settle_after_motion('inventory_count')
        print(f'Inventory: approached {self.visit["category"]} ({distance:.2f} m)', flush=True)
        return bgr, f'Inventory: approached {self.visit["category"]}; waiting for fresh RGB-D'

    def count_inventory(self, bgr, rgb, depth, intrinsics, pose):
        names = (list(self.items) if self.inventory_backend == 'direct' else
                 [name for name, row in self.products.items() if row['category'] == self.visit['category']])
        prompts, owners = [], []
        for k, name in enumerate(names):
            for prompt in self.products[name]['sam3_prompts']:
                prompts.append(prompt)
                owners.append(k)
        found = []
        if prompts and self.inventory_backend == 'direct':
            raw = self.pipeline.foreground(self.pipeline.segmenter.detect(rgb, prompts), depth, intrinsics, pose)
            found = [(float(raw.scores[i]), names[owners[int(raw.prompts[i])]], mask)
                     for i, mask in enumerate(raw.masks)]
        elif prompts:
            instruction = self.pipeline.instruction
            try:
                for prompt, owner in zip(prompts, owners):
                    # Coarse CLIP is not updated or invoked during fine SAM3-only inference.
                    self.pipeline.instruction = prompt
                    result = self.pipeline.fine(rgb, depth, intrinsics, pose)
                    found.extend((float(score), names[owner], mask) for score, mask in zip(result.scores, result.masks))
            finally:
                self.pipeline.instruction = instruction
        kept = []
        for row in sorted(found, key=lambda row: -row[0]):
            if all(iou(row[2], other[2]) < SAME for other in kept):
                kept.append(row)
        counted = Counter(name for _, name, _ in kept)
        requested = list(self.items) if self.inventory_backend == 'direct' else self.visit['items']
        self.counts.update({name: counted[name] for name in requested})
        instances = []
        for score, name, mask in kept:
            points = self.pipeline.geometry.mask_to_base(depth, mask, intrinsics, pose)
            instances.append(dict(item=name, counted=name in requested, score=round(score, 4),
                category=self.products[name]['category'],
                position_base_m=np.median(points, 0).round(4).tolist() if len(points) else None))
        self.instances.extend(instances)
        masks = np.array([mask for _, _, mask in kept], bool).reshape(-1, *depth.shape)
        result = DetectionResult(masks, boxes_of(masks), np.array([names.index(name) for _, name, _ in kept], int),
            [f'{name} {score:.2f}' for score, name, _ in kept],
            np.array([np.median(depth[mask & (depth > 0)]) if (mask & (depth > 0)).any() else 0. for mask in masks]),
            np.array([score for score, _, _ in kept]), 'inventory')
        overlay = self.pipeline.render(bgr, result)
        if self.inventory_backend == 'direct':
            return self.finish_inventory(overlay)
        self.visit.update(status='counted', instances=instances, counts={name: self.counts[name] for name in requested})
        self.publish(overlay, dict(empty_payload('inventory_counted'), category=self.visit['category'],
                                   counts=self.visit['counts']))
        self.state = 'inventory_visit'
        status = f'Inventory {self.visit["category"]}: '+', '.join(f'{n} {self.counts[n]}' for n in requested)
        print(status, flush=True)
        return overlay, status

    def finish_inventory(self, bgr):
        report = Path(self.args.category_map).with_name('inventory.json')
        report.parent.mkdir(parents=True, exist_ok=True)
        temporary = report.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(stamp_unix=time.time(), model=self.args.model,
            coarse_backend=self.inventory_backend, fine_backend='sam3', counts=self.counts,
            visits=self.visits, instances=self.instances), indent=2, ensure_ascii=False)+'\n')
        temporary.replace(report)
        self.status = 'Inventory: '+', '.join(f'{n} {"unmeasured" if c is None else c}' for n, c in self.counts.items())
        self.publish(bgr, dict(empty_payload('inventory_done'), counts=self.counts))
        print(f'{self.status} (details {report})', flush=True)
        self.state = 'inventory_done'
        return bgr, self.status
