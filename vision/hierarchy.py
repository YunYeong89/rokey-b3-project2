"""DINO-only coarse clusters, persisted locations, and instruction-time CLIP matching.

DINO and CLIP have different embedding spaces. Named DINO categories are routed
by CLIP text-to-text cosine after an English instruction arrives.
Semantic names come from explicitly named frozen DINO reference clusters, not
from CLIP or a trained classifier. Reference lookup follows coarse clustering.
"""
import json
from pathlib import Path
import time

import cv2
import numpy as np

STRIDE = 10000
CATEGORY_NAMES = ('cup_noodles', 'bagged_snacks', 'drinks', 'canned_food', 'boxed_snacks')
UNKNOWN = 100


class Hierarchy:
    def __init__(self, selector, threshold=.50, path=None, categories=None):
        from group import InstanceGrouper
        self.selector = selector
        self.grouper = InstanceGrouper(threshold)
        self.path = Path(path) if path is not None else None
        self._reference = None
        self._clip = None
        self.category_path = Path(categories) if categories is not None else None
        self.catalog = json.loads(self.category_path.read_text()) if self.category_path else None

    def parent_ids(self, features, groups):
        """Name unsupervised clusters by frozen reference cosine; preserve unmatched clusters."""
        if self.catalog is None or not len(features):
            return groups.copy()
        references = np.asarray([c['dino_center'] for c in self.catalog['categories']])
        if features.shape[1] != references.shape[1]:
            raise ValueError('DINO feature dimension differs from the upper-category references.')
        ids = np.asarray([c['id'] for c in self.catalog['categories']], int)
        parents = np.empty(len(groups), int)
        for group in np.unique(groups):
            selected = groups == group
            center = features[selected].mean(0); center /= np.linalg.norm(center)
            scores = references @ center
            best = int(scores.argmax())
            parents[selected] = ids[best] if scores[best] >= self.catalog['minimum_similarity'] else UNKNOWN + group
        return parents

    def coarse(self, features):
        return self.grouper(features) if len(features) else np.empty(0, int)

    def record(self, rgb, masks, boxes, features, groups, depth, intrinsics, joints, tf, *, parents=None, metadata=None, scores=None):
        """Store observed RGB-D groups with optional features and native confidence scores."""
        if self.path is None:
            return
        rows = []
        parents = self.parent_ids(features, groups) if parents is None else parents
        for group in np.unique(groups):
            members = np.flatnonzero(groups == group)
            instances, clouds, fit = [], [], []
            from itertools import product
            for member in members:
                core = cv2.erode(masks[member].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                points = tf.mask_to_base(depth, core, intrinsics, joints)
                if not len(points):
                    continue
                low, high = np.percentile(points, (2, 98), axis=0)
                # Keep each instance's bounds, so small objects are not trimmed by a large mask.
                corners = np.array(list(product(*zip(low, high))))
                clouds.append(np.clip(points[::max(1, int(np.ceil(len(points) / 1000)))], low, high))
                fit.extend(corners)
                instances.append(dict(mask=int(member), bounds_base_m=[low.tolist(), high.tolist()]))
            if not clouds:
                continue
            points, fit = np.concatenate(clouds), np.asarray(fit)
            low, high = fit.min(0), fit.max(0)
            row = dict(id=int(group), label=f'C{group}', members=members.tolist(),
                category_id=int(parents[members[0]]) if self.catalog else None,
                position_base_m=((low + high) / 2).tolist(),
                bounds_base_m=[low.tolist(), high.tolist()], instances=len(members),
                instance_bounds=instances, fit_points_base_m=fit.tolist(), points_base_m=points.tolist())
            if features is not None:
                center = features[members].mean(0); center /= np.linalg.norm(center)
                row['dino_center'] = center.tolist()
            if scores is not None:
                row['confidence_scores'] = np.asarray(scores)[members].tolist()
            rows.append(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rgb_path, instances_path = self.path.with_suffix('.rgb.png'), self.path.with_suffix('.instances.npz')
        cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        arrays = dict(masks=masks, boxes=boxes, groups=groups)
        if features is not None: arrays['features'] = features
        if scores is not None: arrays['scores'] = scores
        np.savez_compressed(instances_path, **arrays)
        payload = dict(version=3, stamp_unix=time.time(), frame='robot_base',
            reference_rgb=rgb_path.name,
            reference_instances=instances_path.name, clusters=rows)
        if features is not None:
            payload.update(algorithm='DINOv3 average-link cosine', coarse_similarity=self.grouper.threshold,
                           clip_model=self.selector.model_name)
        if metadata: payload.update(metadata)
        if self.catalog is not None:
            observed = []
            for category in self.catalog['categories']:
                children = [r for r in rows if r['category_id'] == category['id']]
                members = [m for child in children for m in child['members']]
                row = dict(id=category['id'], label=category['label'], label_ko=category['label_ko'],
                    language_prompts=category['language_prompts'],
                    cluster_ids=[r['id'] for r in children], members=members, instances=len(members),
                    observed=bool(children), points_base_m=[], fit_points_base_m=[])
                if children:
                    fit = np.concatenate([r['fit_points_base_m'] for r in children])
                    low, high = fit.min(0), fit.max(0)
                    row.update(position_base_m=((low+high)/2).tolist(), bounds_base_m=[low.tolist(),high.tolist()],
                        fit_points_base_m=fit.tolist(),
                        points_base_m=[p for r in children for p in r['points_base_m']])
                    if features is not None:
                        center = features[members].mean(0); center /= np.linalg.norm(center)
                        row['dino_center'] = center.tolist()
                    if scores is not None: row['confidence_scores'] = np.asarray(scores)[members].tolist()
                if 'sam3_prompts' in category: row['sam3_prompts'] = category['sam3_prompts']
                observed.append(row)
            payload.update(category_reference_file=str(self.category_path),
                category_assignment=('nearest frozen DINO reference after unsupervised clustering' if features is not None
                                     else 'SAM3 native text-prompt segmentation'), categories=observed)
            if features is not None: payload['minimum_category_similarity'] = self.catalog['minimum_similarity']
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False)); temporary.replace(self.path)
        self._reference = self._clip = None

    def match(self):
        """Match English text to stored category text; legacy unnamed maps use RGB references."""
        saved = json.loads(self.path.read_text())
        if saved['version'] not in (2, 3) or saved['clip_model'] != self.selector.model_name:
            raise ValueError('Rebuild the DINO cluster map at the scan pose with this CLIP model.')
        named = 'categories' in saved
        if self.catalog is not None and not named:
            raise ValueError('Run --grasp at scan_pose to rebuild the named upper-category map.')
        rows = saved['categories'] if named else [r for r in saved['clusters'] if r['members']]
        if not rows:
            return None, {}
        if self.selector.text is None:
            return None, {}
        key = (str(self.path), saved['stamp_unix'])
        if self._reference != key:
            if named:
                if all('clip_text_center' in row for row in rows):
                    centers = [row['clip_text_center'] for row in rows]
                else:
                    prompts = [p for row in rows for p in row['language_prompts']]
                    encoded = self.selector.encode_texts(prompts)
                    centers, start = [], 0
                    for row in rows:
                        count = len(row['language_prompts'])
                        center = encoded[start:start+count].mean(0); center /= np.linalg.norm(center)
                        centers.append(center); start += count
            else:
                rgb = cv2.cvtColor(cv2.imread(str(self.path.parent / saved['reference_rgb'])), cv2.COLOR_BGR2RGB)
                data = np.load(self.path.parent / saved['reference_instances'])
                images = self.selector.embed(rgb, data['masks'], data['boxes'])
                centers = []
                for row in rows:
                    center = images[row['members']].mean(0)
                    centers.append(center / np.linalg.norm(center))
            self._clip = np.stack(centers)
            self._reference = key
        scores = self._clip @ self.selector.text
        ids = [row['id'] for row in rows]
        best = int(scores.argmax())
        if named:
            for row, center in zip(rows, self._clip):
                row['clip_text_center'] = center.tolist()
            saved['last_instruction_match'] = dict(instruction=getattr(self.selector, 'instruction', None),
                stamp_unix=time.time(), metric='CLIP text-to-text cosine', selected_id=ids[best], selected_label=rows[best]['label'],
                observed=rows[best]['observed'], scores={row['label']: float(score) for row, score in zip(rows, scores)})
            temporary = self.path.with_suffix('.tmp')
            temporary.write_text(json.dumps(saved, ensure_ascii=False)); temporary.replace(self.path)
        return ids[best], dict(zip(ids, map(float, scores)))

    def name(self, group):
        return 'upper category ' + (CATEGORY_NAMES[group] if group < len(CATEGORY_NAMES) else f'C{group}')

    def location(self, group, fit=False):
        saved = json.loads(self.path.read_text())
        row = next((r for r in saved.get('categories', saved['clusters']) if r['id'] == group), None)
        key = 'fit_points_base_m' if fit and row and 'fit_points_base_m' in row else 'points_base_m'
        return np.asarray(row[key], float).reshape(-1, 3) if row is not None else np.empty((0, 3))

    @staticmethod
    def cluster(features, parent, grouper):
        groups = np.empty(len(features), int)
        for group, members in enumerate(grouper.cluster(features)):
            groups[members] = int(parent) * STRIDE + group
        return groups


def labels(groups):
    slots, names = [], []
    ids = list(dict.fromkeys(groups.tolist()))
    for index, group in enumerate(groups.tolist()):
        ordinal = groups[:index].tolist().count(group)
        parent = -group - 1 if group < 0 else group // STRIDE
        name = CATEGORY_NAMES[parent] if parent < len(CATEGORY_NAMES) else f'C{parent - UNKNOWN if parent >= UNKNOWN else parent}'
        if group >= 0:
            name += f'-G{group % STRIDE}'
        slots.append(ids.index(group)); names.append(f'{name}-{ordinal}')
    return np.array(slots, int), names
