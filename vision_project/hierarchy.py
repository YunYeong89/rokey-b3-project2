"""Coarse DINO clusters, persisted locations, CLIP instruction routing and optional CLIP visual naming.

DINO and CLIP have different embedding spaces. Named DINO categories are routed
by CLIP text-to-text cosine after an English instruction arrives.
The default Hierarchy names clusters with frozen DINO references. DinoClipHierarchy instead names groups
using CLIP images/text and records those scores separately; it is an experimental alternative.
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
                category_assignment=(metadata or {}).get('category_assignment',
                    'nearest frozen DINO reference after unsupervised clustering' if features is not None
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


class DinoClipHierarchy(Hierarchy):
    """DINO groups denoise coarse appearance; CLIP names them using upper-category text only.

    No product names, product reference images or frozen DINO category centers are used for assignment.
    The two models' embedding vectors stay in their separate spaces.
    """
    def __init__(self, selector, threshold, path, categories, minimum=.20, margin=.025):
        super().__init__(selector, threshold, path, categories)
        self.minimum, self.margin = minimum, margin
        self._category_texts = None
        self.metadata = {}

    def classify(self, rgb, masks, boxes, groups):
        categories = self.catalog['categories']
        if self._category_texts is None:
            centers = []
            for category in categories:
                center = self.selector.encode_texts(category['language_prompts']).mean(0)
                centers.append(center/max(np.linalg.norm(center), 1e-9))
            self._category_texts = np.asarray(centers)
        parents = np.empty(len(groups), int)
        scores = np.empty(len(groups))
        individual = np.empty((0, len(categories)))
        grouped = {}
        if len(groups):
            images = self.selector.embed(rgb, masks, boxes)
            individual = images @ self._category_texts.T
            for group in np.unique(groups):
                members = np.flatnonzero(groups == group)
                center = images[members].mean(0)
                confidence = self._category_texts @ (center/max(np.linalg.norm(center), 1e-9))
                grouped[str(int(group))] = confidence.tolist()
                winner = int(confidence.argmax())
                for i in members:
                    own = int(individual[i].argmax())
                    # A DINO cluster may mix visually similar cans from different upper categories.
                    split = own != winner and individual[i, own]-individual[i, winner] > self.margin
                    chosen, score = (own, individual[i, own]) if split else (winner, confidence[winner])
                    parents[i] = categories[chosen]['id'] if score >= self.minimum else UNKNOWN+int(group)
                    scores[i] = score
        keys, named = {}, []
        for group, parent in zip(groups, parents):
            key = int(group), int(parent)
            named.append(keys.setdefault(key, len(keys)))
        self.metadata = dict(algorithm='DINOv3 average-link groups + CLIP upper-category image/text cosine',
            category_assignment='CLIP category text after DINO grouping, with confident mixed-group splits',
            coarse_backend='dino-clip', proposal_model='sam2', minimum_clip_similarity=self.minimum,
            mixed_group_margin=self.margin, dino_groups=np.asarray(groups).tolist(),
            clip_category_labels=[c['label'] for c in categories], clip_instance_scores=individual.tolist(),
            clip_group_scores=grouped)
        return parents, np.asarray(named, int), scores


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


class Sam3Hierarchy(Hierarchy):
    """SAM3 query masks select a scanned category by overlap, without CLIP cosine or DINO features."""
    match_metric = 'SAM3 query/category mask overlap'

    def __init__(self, detector, path, categories, foreground):
        # Reuse only geometry/JSON methods, without the DINO grouper or CLIP selector initializer.
        self.detector, self.path, self.category_path = detector, Path(path), Path(categories)
        self.catalog = json.loads(self.category_path.read_text())
        self.foreground = foreground
        self._reference = self._clip = self._scan = self._query_key = None
        self.query = None
        self._match = (None, {})

    def record_scan(self, rgb, result, depth, intrinsics, joints, tf):
        super().record(rgb, result.masks, result.boxes, None, result.prompts, depth, intrinsics, joints, tf,
            parents=result.prompts, scores=result.scores,
            metadata=dict(model='sam3.1_multiplex', algorithm='SAM3 native text-prompt segmentation',
                          confidence_threshold=self.detector.confidence))
        self._scan = dict(rgb=rgb, result=result, depth=depth, intrinsics=np.asarray(intrinsics).copy(), joints=joints.copy(), tf=tf)
        self._query_key = None

    def match(self):
        if self._scan is None or not self.detector.instruction:
            return None, {}
        key = (json.loads(self.path.read_text())['stamp_unix'], self.detector.instruction)
        if key == self._query_key:
            return self._match
        scan = self._scan
        query = self.detector.detect(scan['rgb'], [self.detector.instruction])
        query = self.foreground(query, scan['depth'], scan['intrinsics'], scan['joints'])
        self.query = query
        coarse = scan['result']
        scores = {}
        if len(query.masks):
            for category in self.catalog['categories']:
                members = coarse.masks[coarse.prompts == category['id']]
                region = np.any(members, axis=0) if len(members) else np.zeros(scan['depth'].shape, bool)
                fractions = (query.masks & region).sum((1, 2)) / query.masks.sum((1, 2))
                scores[category['id']] = float(np.average(fractions, weights=np.maximum(query.scores, 1e-8)))
            selected = max(scores, key=scores.get)
            if scores[selected] < .25:
                # SAM3 can localize a named item even when the broad category prompts miss it.
                # Preserve that observation explicitly instead of guessing a category name.
                selected = UNKNOWN
                all_masks = np.concatenate((coarse.masks, query.masks))
                all_boxes = np.concatenate((coarse.boxes, query.boxes))
                all_groups = np.r_[coarse.prompts, np.full(len(query.masks), UNKNOWN)]
                target = dict(id=UNKNOWN, label='target', label_ko='대상', language_prompts=[],
                              sam3_prompts=[self.detector.instruction])
                self.catalog['categories'].append(target)
                try:
                    super().record(scan['rgb'], all_masks, all_boxes, None, all_groups,
                        scan['depth'], scan['intrinsics'], scan['joints'], scan['tf'], parents=all_groups,
                        scores=np.r_[coarse.scores, query.scores], metadata=dict(model='sam3.1_multiplex',
                            algorithm='SAM3 native text-prompt segmentation', confidence_threshold=self.detector.confidence))
                finally:
                    self.catalog['categories'].pop()
                scores[UNKNOWN] = float(query.scores.max())
        else:
            selected = None
        saved = json.loads(self.path.read_text())
        if selected != UNKNOWN:
            saved['categories'] = [r for r in saved['categories'] if r['id'] != UNKNOWN]
            saved['clusters'] = [r for r in saved['clusters'] if r['id'] != UNKNOWN]
        saved['last_instruction_match'] = dict(instruction=self.detector.instruction, metric=self.match_metric,
            selected_id=selected, selected_label=('target' if selected == UNKNOWN else
                next((c['label'] for c in self.catalog['categories'] if c['id'] == selected), None)),
            scores={str(k): v for k, v in scores.items()}, query_masks=len(query.masks),
            query_confidence=query.scores.tolist(), direct_target_fallback=selected == UNKNOWN)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(saved, ensure_ascii=False)); temporary.replace(self.path)
        # Fallback rewrites the snapshot; cache against the resulting timestamp too.
        self._query_key = (saved['stamp_unix'], self.detector.instruction)
        self._match = selected, scores
        return self._match
