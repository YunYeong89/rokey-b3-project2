"""Inventory: upper-category scan -> category approach -> SAM3-only product counts.

DINOv3/CLIP (or native SAM3) finds category regions at SCAN_J;
only SAM3 product prompts are used in each reached region. --coarse-backend direct retains the whole-frame baseline.
Unmeasured counts are None in the report and -1 in the action result.
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import time

import cv2
import numpy as np

from vision_project.perception import DetectionResult, boxes_of, category_region, empty_payload, same_mask
from vision_project.robot import SCAN_J

SAME = .5
MARGIN, REAR = .06, .30  # m: include side-offset/rear copies in the measured category region


class InventoryObjects:
    """Physical identities shared by all category visits in one stationary-shelf inventory run.

    Match measured base-frame surfaces, never a SKU name or just center proximity. Voxel sampling makes close
    and far views comparable. Require overlap in both directions so adjacent/stacked objects stay separate.
    """
    def __init__(self):
        self.objects = []

    @staticmethod
    def cloud(points):
        points = np.asarray(points, float).reshape(-1, 3)
        points = points[np.isfinite(points).all(1)]
        if not len(points):
            return points
        _, kept = np.unique(np.round(points/.004).astype(np.int64), axis=0, return_index=True)
        return points[kept]

    def match(self, points):
        from scipy.spatial import cKDTree
        if not len(points):
            return None
        best, quality = None, 0.
        low, high, tree = points.min(0), points.max(0), cKDTree(points)
        for row in self.objects:
            for previous in row['clouds']:
                if not len(previous) or np.any(low > previous.max(0)+.012) or np.any(high < previous.min(0)-.012):
                    continue
                forward = (cKDTree(previous).query(points, distance_upper_bound=.012)[0] < .012).mean()
                backward = (tree.query(previous, distance_upper_bound=.012)[0] < .012).mean()
                overlap = min(float(forward), float(backward))
                if overlap >= .6 and overlap > quality:
                    best, quality = row, overlap
        return best

    def seed(self, points, category):
        points = self.cloud(points)
        row = self.match(points)
        if row is None:
            row = dict(id=len(self.objects), clouds=[], categories=set(), winner=None, observations=[])
            self.objects.append(row)
        row['clouds'].append(points)
        row['categories'].add(category)
        return row['id']

    def observe(self, points, observation):
        points = self.cloud(points)
        row = self.match(points)
        if row is None:
            index = self.seed(points, observation['category'])
            row = self.objects[index]
        else:
            row['clouds'].append(points)
        duplicate = row['winner'] is not None
        row['categories'].add(observation['category'])
        row['observations'].append(dict(observation))
        if row['winner'] is None or observation['score'] > row['winner']['score']:
            row['winner'] = dict(observation, object_id=row['id'])
        return row['id'], duplicate

    def confirmed(self, index):
        return self.objects[index]['winner'] is not None

    def corners(self, index):
        points = np.concatenate(self.objects[index]['clouds'])
        low, high = np.percentile(points, (2, 98), axis=0)
        return np.array(list(product(*zip(low, high))))

    def winners(self):
        return [dict(row['winner'], observations=row['observations']) for row in self.objects if row['winner'] is not None]


class InventoryCheck:
    """Worker mixin; only the inference thread owns scan/approach/count motion."""

    def start_inventory(self, product_ids):
        # products.json "inventory": false 상품은 재고 확인에서 뺌 (데모에 없는 상품)
        self.items = {pid: row for pid, row in self.products.items()
                      if row.get('inventory', True) and (not product_ids or pid in product_ids)}
        self.counts = {pid: None for pid in self.items}
        self.visits, self.views, self.instances, self.visit = [], [], [], None
        self.visited = False
        self.inventory_objects, self.measured = InventoryObjects(), set()
        self.inventory_backend = getattr(self.args, 'coarse_backend', 'direct')
        self.inventory_approach = None  # 범주 접근 자세 검사 (restock이 SCAN_J 뒤 지정: 손이 가판대 밖인 자세만)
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
            self.prepare_inventory(pose, result, depth, intrinsics)
            self.publish(self.pipeline.render(bgr, result), dict(empty_payload('inventory_scan'),
                         coarse_backend=self.inventory_backend, categories=[v['category'] for v in self.visits]))
            self.state = 'inventory_visit'
            return bgr, f'Inventory: {len(self.views)} observed category view(s) to visit'
        return self.count_inventory(bgr, rgb, depth, intrinsics, pose)

    def prepare_inventory(self, pose, result=None, depth=None, intrinsics=None):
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
        self.inventory_away = away
        anchors, unmapped = {}, {}
        masks, groups = getattr(result, 'masks', None), getattr(result, 'groups', None)
        if isinstance(masks, np.ndarray) and isinstance(groups, np.ndarray):
            for mask, group in zip(masks, groups):
                category_id = -int(group)-1
                category = next((row['label'] for row in saved['categories'] if row['id'] == category_id), None)
                if category is None:
                    continue
                points = self.pipeline.geometry.mask_to_base(depth, mask, intrinsics, pose)
                if len(points):
                    index = self.inventory_objects.seed(points, category)
                    anchors.setdefault(category_id, set()).add(index)
                else:
                    unmapped[category_id] = unmapped.get(category_id, 0)+1
        for row in saved['categories']:
            names = [name for name, item in self.items.items() if item['category'] == row['label']]
            if not names:
                continue
            visit = dict(category=row['label'], id=row['id'], items=names, status='not_observed', instances=[],
                         object_ids=sorted(anchors.get(row['id'], [])), unmapped_instances=unmapped.get(row['id'], 0))
            self.visits.append(visit)
            if not row['observed']:
                # Unnamed groups can contain this category; absence is then unmeasured, not zero.
                visit['status'] = 'unresolved' if unknown else 'not_observed'
                self.counts.update({name: None if unknown else 0 for name in names})
                if not unknown:
                    self.measured.update(names)
                continue
            corners = hierarchy.location(row['id'], fit=True)
            region = category_region(corners, away, MARGIN, REAR)
            self.views.append((visit, corners, region))

    def next_inventory_view(self, bgr):
        if self.visited:
            self.robot.move(SCAN_J)
            self.visited = False
        while self.views:
            self.visit, corners, region = self.views.pop(0)
            targets = self.visit['object_ids']
            pending = [index for index in targets if not self.inventory_objects.confirmed(index)]
            if targets and not pending and not self.visit['unmapped_instances']:
                self.visit.update(status='duplicate_skipped', duplicate_object_ids=targets)
                self.measured.update(self.visit['items'])
                self.refresh_inventory_counts()
                print(f'Inventory: skipping {self.visit["category"]}; objects {targets} already counted', flush=True)
                continue
            if pending and len(pending) < len(targets) and not self.visit['unmapped_instances']:
                corners = np.concatenate([self.inventory_objects.corners(index) for index in pending])
                region = category_region(corners, self.inventory_away, MARGIN, REAR)
            self.pipeline.region = region
            break
        else:
            return self.finish_inventory(bgr)
        self.pipeline.parent = self.visit['id']
        self.publish(bgr, dict(empty_payload('approaching_category'), category=self.visit['category']))
        try:
            distance = self.robot.approach(corners, self.camera_intrinsics(), self.pipeline.geometry,
                                           validator=self.inventory_approach)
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
        categories = {self.visit['category']} if self.inventory_backend != 'direct' else set()
        if self.inventory_backend != 'direct':
            for index in self.visit['object_ids']:
                categories.update(self.inventory_objects.objects[index]['categories'])
            low, high = self.pipeline.region
            # Neighbor/alias categories in this ROI must compete in the same close SAM3 frame too.
            for row in self.inventory_objects.objects:
                if any(len(cloud) and ((cloud >= low) & (cloud <= high)).all(1).mean() >= .5
                       for cloud in row['clouds']):
                    categories.update(row['categories'])
        names = (list(self.items) if self.inventory_backend == 'direct' else
                 [name for name, row in self.products.items() if row['category'] in categories])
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
            if all(not same_mask(row[2], other[2], SAME) for other in kept):
                kept.append(row)
        requested = list(self.items) if self.inventory_backend == 'direct' else self.visit['items']
        self.measured.update(requested)
        instances = []
        for score, name, mask in kept:
            points = self.pipeline.geometry.mask_to_base(depth, mask, intrinsics, pose)
            observation = dict(item=name, counted=name in self.items, score=round(score, 4),
                category=self.products[name]['category'],
                position_base_m=np.median(points, 0).round(4).tolist() if len(points) else None)
            inspector = getattr(self, 'inspect_inventory_object', None)
            if inspector is not None:
                observation['mesh_validation'] = inspector(name, points, rgb, depth, mask, intrinsics, pose)
            index, duplicate = self.inventory_objects.observe(points, observation)
            instances.append(dict(observation, object_id=index, duplicate=duplicate,
                                  counted=not duplicate and name in self.items))
            if duplicate:
                print(f'Inventory: same object {index} seen as {name}; keeping one physical instance', flush=True)
        self.refresh_inventory_counts()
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

    def refresh_inventory_counts(self):
        self.instances = self.inventory_objects.winners()
        totals = Counter(row['item'] for row in self.instances)
        for name in self.measured:
            self.counts[name] = totals[name]
        for visit in self.visits:
            if visit['status'] in ('counted', 'duplicate_skipped'):
                visit['counts'] = {name: self.counts[name] for name in visit['items']}

    def finish_inventory(self, bgr):
        self.refresh_inventory_counts()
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
