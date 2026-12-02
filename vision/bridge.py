"""SAM2.1-small -> measured background rejection -> DINO coarse clusters on simulated RGB-D.

At the scan pose, DINO cluster centers, RGB references and base-frame points are stored in JSON.
On --classify or --grasp startup, the arm moves to scan_pose and stores five named DINO categories.
After an instruction arrives, CLIP compares its text with category-text references. With --classify or --grasp,
the arm approaches the cluster's measured location along a collision-checked path. Stage 2 re-detects
instances only in its projected 3D region, rejects background, and clusters DINO features there.
--classify stops at those visual groups. --grasp plans a provisional pose, moves to its actual pre-grasp,
re-observes RGB-D and refines the pose; --pick executes it, lifts 10 mm and retreats at the lifted height;
--place then carries it over the open box on the table (--place-at), releases it there and returns to scan_pose.
A submitted line may list instructions ("coke, pepero box" or "[coke, pepero box]"): they run one after the other,
each from a fresh scan at scan_pose.
--inventory (vision/inventory.py) visits every observed category the same way and counts the items of
configs/inventory.json there.
"""
from argparse import Namespace
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np

from sim import robot  # before the model paths below go on sys.path
from sim.camera import HEIGHT, SHM_NAME, WIDTH, RgbdShm
from sim.teleop import ArmShm, eased, load_pose, move_duration
from vision.TF import TF
from vision.grasp_pose_select import (RANKS, ROOT, GraspSelector, add_backend_arguments, approach_view, backend_options,
                                      describe, measured, orbit_views, pick_key)
from vision.gripper import GripperMask
from vision.background import BackgroundFilter
from vision.planning import COARSE, STEPS, GraspPlanner, PlanningScene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model' / 'DINOv3'))
from grasp_clustering import GraspStream, create_parser  # noqa: E402
from vision.hierarchy import Hierarchy, labels as hierarchy_labels  # noqa: E402

FRAMES = 5     # still RGB-D frames fused per object at the closer view
SETTLE = 0.5   # s of simulation time after a move's planned end before its frames are used
REGION = 0.03  # m the box around the first-stage targets grows by when the second stage matches objects to it
BACK_OFF = 0.05    # m the closer view backs off by when no IK solution has a clear path
PATH_SAMPLES = 30  # joint samples checked along a planned move
CLEARANCE = 0.03   # m the arm (camera mount and open gripper included) keeps from the scan view's surfaces in stage 1
CLOSED = 255.0     # 2F-85 command that closes the gripper until it stops on the object
PICK = ('opening', 'to pre-grasp', 'reaching in', 'closing', 'lifting 10mm', 'retreating')
PLACE_AT = (0.0, 0.55, 0.08)  # m, base frame: top center of the open box's opening (assets/scene/scene.mjcf place_box)
DROP = 0.03    # m the carried object's lowest measured point stays above the box rim when it is released
ABOVE = 0.10   # m above the release pose the arm comes in and leaves at
SLOTS = ((-0.075, -0.06), (0.075, -0.06), (-0.075, 0.06), (0.075, 0.06))  # m from --place-at: quadrant centers of the
                                                                          # 300 x 240 mm box, one per placed object
CONTAINED = 0.8    # share of a stage-2 mask inside a larger one that makes it a part of that one
SEEN = 0.2         # share of a stage-2 mask the first-stage target points must land on for it to be a target
SEEN_DEPTH = 0.03  # m between a projected first-stage point and this view's depth for the point to count as seen
SEGMENTERS = ('fastsam', 'sam2.1_tiny', 'sam2.1_small', 'sam2.1_base_plus', 'sam2.1_large')  # --grasp-model


def split_instructions(text):
    """A submitted line -> its instructions in order: "coke, tuna; cup noodle" or "[coke, 'tuna']"."""
    text = text.strip()
    if text.startswith('[') and text.endswith(']'):
        text = text[1:-1]
    return [item for item in (part.strip().strip('\'"').strip() for part in re.split(r'[,;]', text)) if item]


def inner(mask, px=2):
    """The mask shrunk by px: its border pixels often carry the background's depth."""
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)).astype(bool)


def mask_boxes(masks):
    """XYXY boxes (N, 4) of masks (N, H, W)."""
    boxes = np.zeros((len(masks), 4), np.float32)
    for k, mask in enumerate(masks):
        rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        boxes[k] = cols[0], rows[0], cols[-1], rows[-1]
    return boxes


def target_region(point_sets, direction=None, rear=0.15, margin=REGION):
    """Measured cluster bounds grown by margin, with a rear extension along direction (the first camera's optical
    axis) for occluded copies."""
    points = np.concatenate(point_sets)
    low, high = np.percentile(points, (2, 98), axis=0)
    low, high = low - margin, high + margin
    if direction is not None:
        low += np.minimum(direction * rear, 0)
        high += np.maximum(direction * rear, 0)
    return (low, high), points[::max(1, len(points) // 5000)]


def region_roi(region, tf, intrinsics, joints, shape):
    """Project the measured 3D cluster box; no simulator labels or fixed screen regions."""
    from itertools import product
    corners = np.array(list(product(*zip(*region[0]))))
    inverse = np.linalg.inv(tf.base_camera(joints))
    camera = corners @ inverse[:3, :3].T + inverse[:3, 3]
    if (camera[:, 2] <= .05).any():
        return (0, 0, shape[1], shape[0])
    fx, fy, cx, cy = intrinsics
    uv = camera[:, :2] / camera[:, 2:] * (fx, fy) + (cx, cy)
    low = np.maximum(0, np.floor(uv.min(0) - 4)).astype(int)
    high = np.minimum(shape[::-1], np.ceil(uv.max(0) + 5)).astype(int)
    return tuple(np.r_[low, high])


def segment_roi(segmenter, rgb, roi):
    """Run segmentation on the camera ROI and restore masks to full-frame coordinates."""
    x1, y1, x2, y2 = roi
    full = np.zeros((0, *rgb.shape[:2]), bool)
    if x2 <= x1 or y2 <= y1:
        return full
    masks, _ = segmenter(rgb[y1:y2, x1:x2])
    full = np.zeros((len(masks), *rgb.shape[:2]), bool)
    full[:, y1:y2, x1:x2] = masks
    return full


def seen_before(points, depth, tf, intrinsics, joints):
    """Pixels of this view where the first-stage target points land on the surface this view sees (their projected
    depth within SEEN_DEPTH of the measured one, so whatever now stands in front gets none), grown by 3 px to close
    the gaps of the farther first view."""
    camera_base = np.linalg.inv(tf.base_camera(joints))
    x, y, z = (points @ camera_base[:3, :3].T + camera_base[:3, 3]).T
    fx, fy, cx, cy = intrinsics
    front = z > 0.05
    u = np.round(x[front] / z[front] * fx + cx).astype(int)
    v = np.round(y[front] / z[front] * fy + cy).astype(int)
    z = z[front]
    inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    u, v, z = u[inside], v[inside], z[inside]
    seen = (depth[v, u] > 0) & (np.abs(depth[v, u] - z) < SEEN_DEPTH)
    hits = np.zeros(depth.shape, np.uint8)
    hits[v[seen], u[seen]] = 1
    return cv2.dilate(hits, np.ones((7, 7), np.uint8)) > 0


def within_region(mask, depth, region, seen, tf, intrinsics, joints):
    """Return pixels inside the measured 3D ROI and whether at least half the valid core belongs there.
    Optional previous-view hits restrict tracked instances; None permits newly visible rear instances.
    """
    v, u = np.nonzero(inner(mask) & (depth > 0))
    points = tf.camera_to_base(tf.pixel_to_camera(u, v, depth[v, u], intrinsics), joints)
    low, high = region[0]
    inside = np.all((points >= low) & (points <= high), axis=1)
    cut = np.zeros_like(mask)
    cut[v[inside], u[inside]] = True
    return cut, bool(inside.sum() >= max(1, len(inside) / 2)
                     and (seen is None or (mask & seen).sum() >= SEEN * mask.sum()))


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


class InstanceSegmenter:
    """SAM2.1 on a projected 3D cluster ROI, followed by geometric and containment filtering."""

    def __init__(self, model, evaluator=None):
        from eval import SAM2Evaluator  # model/sam2, on sys.path through grasp_clustering's instruction.py
        self.evaluator = evaluator if evaluator is not None else SAM2Evaluator(Namespace(
            model=model, device='auto', conf=0.8, stability_thresh=0.95, points_per_side=32, points_per_batch=16))
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.predictor = SAM2ImagePredictor(self.evaluator.model)

    def guided(self, rgb, supports):
        """Box prompts from reprojected measured masks, without product labels or simulator geometry."""
        supports = [support for support in supports if support.sum() >= 20]
        if not supports:
            return np.zeros((0, *rgb.shape[:2]), bool)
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

    def __call__(self, rgb, within, roi=None, supports=()):
        """RGB and within(mask) -> bool (a target) -> object masks (N, H, W), largest first."""
        roi = roi if roi is not None else (0, 0, rgb.shape[1], rgb.shape[0])
        masks = segment_roi(lambda crop: (self.evaluator.predict(crop).masks, None), rgb, roi)
        if len(supports):
            return tracked_objects(masks, self.guided(rgb, supports), within)
        return single_objects(masks, within)


def in_view(points, base_camera, intrinsics):
    """Every supplied instance-bound corner must project inside the full color frame."""
    inverse = np.linalg.inv(base_camera)
    p = points @ inverse[:3, :3].T + inverse[:3, 3]
    if not len(p) or (p[:, 2] <= 0).any():
        return False
    fx, fy, cx, cy = intrinsics
    uv = p[:, :2] / p[:, 2:] * (fx, fy) + (cx, cy)
    return bool(((uv >= 0) & (uv <= (2 * cx, 2 * cy))).all())


def approach(tf, points, surfaces, intrinsics, joints, fit_all=False):
    """Stage 1 planning: arm joints for a closer view of the target points (base frame). approach_view gives the
    camera pose; among its IK solutions, smallest joint change first, the first whose eased joint path keeps the arm
    (vision/planning.PlanningScene: its collision geoms with the camera mount and the open gripper) CLEARANCE from the
    surfaces the current frame measured (base frame) and adds no self contact is taken. If none is, the view backs
    off by BACK_OFF toward the current distance (only turning toward the targets in the end; staying put if even that
    fails). Returns (joints, distance reached, planned distance, middle of targets)."""
    base_camera = tf.base_camera(joints)
    view, center = approach_view(points, base_camera, intrinsics, fit_all=fit_all)
    scene = PlanningScene([(surfaces, base_camera[:3, 3], COARSE, -1)])
    touching = scene.arm(joints, CLEARANCE)[1]

    def clear(q):  # end of the move first: most rejections happen there
        return all(GraspPlanner.clear(scene, eased(joints, q, s), CLEARANCE, touching)
                   for s in np.linspace(1.0, 0.0, PATH_SAMPLES))

    planned, current = np.linalg.norm(center - view[:3, 3]), np.linalg.norm(center - base_camera[:3, 3])
    farthest = max(planned, current)
    for distance in np.unique(np.r_[np.arange(planned, farthest, BACK_OFF), farthest]):
        view[:3, 3] = center - distance * view[:3, 2]
        found = next((q for q in tf.solve(view, joints)
                      if (not fit_all or in_view(points, tf.base_camera(q), intrinsics)) and clear(q)), None)
        if found is not None:
            return found, distance, planned, center
    return np.array(joints, dtype=float), current, planned, center


def orbit(tf, center, surfaces, joints):
    """Joints of the extra views of an identified target (grasp_pose_select.orbit_views about its center, base frame)
    in visiting order, [(name, joints)]: per view the IK solution with the smallest joint change whose eased path from
    the previous view keeps the arm CLEARANCE from the measured surfaces (as approach); a view without one is skipped,
    and trailing views are dropped until the path back to joints is clear too."""
    scene = PlanningScene([(surfaces, tf.base_camera(joints)[:3, 3], COARSE, -1)])
    touching = scene.arm(joints, CLEARANCE)[1]

    def clear(start, q):
        return all(GraspPlanner.clear(scene, eased(start, q, s), CLEARANCE, touching)
                   for s in np.linspace(1.0, 0.0, PATH_SAMPLES))

    path, current = [], np.asarray(joints, float)
    for name, view in orbit_views(center, tf.base_camera(joints)):
        found = next((q for q in tf.solve(view, current) if clear(current, q)), None)
        if found is not None:
            path.append((name, found))
            current = found
    while path and not clear(path[-1][1], joints):
        path.pop()
    return path


class GraspSearch:
    """Automatic scan/JSON -> wait for English text -> whole-category camera view -> stage 2.
    --grasp also fuses depth and plans poses after a target is detected; --pick executes the best pose.
    """
    MOVING = ('scan', 'approach', 'pre_grasp', 'pick')  # states whose frames wait for the requested move to end
    STAGE2 = ('approach', 'pre_grasp')                  # states that skip the full-frame stage 1
    TEXT_TARGET = True  # an instruction selects the target; False: a submitted line only restarts the search

    def __init__(self, args, evaluator=None):
        self.args = args
        self.pose_name, self.scan = args.scan_pose, load_pose(args.scan_pose)
        self.tf = TF()
        self.grasp_requested = args.grasp
        self.selector = None  # Load the grasp backend only after a target is detected at stage 2.
        self.segmenter = None if args.model == 'sam3' or args.grasp_model == 'fastsam' else InstanceSegmenter(args.grasp_model, evaluator)
        self.arm = None  # attached on the first move: the simulation's Teleop creates it
        self.state, self.note, self.ready, self.region, self.markers = 'start', 'grasp: starting scan', 0.0, None, []
        self.objects = None  # (masks, boxes, groups, distances, joints) of the stage-2 objects, for the live view
        self.far = None      # (surfaces, camera position) measured at the scan pose, for the stage-2 planning scene
        self.place = getattr(args, 'place', False)  # --place: carry the picked object into the box
        self.pick, self.chosen, self.picking = args.pick or self.place, None, 0  # (label, GraspPose), next move
        self.moves = []  # (joints, gripper, note) of the pick (and place) moves
        self.placed = 0  # objects released into the box so far: the next one goes to SLOTS[placed]

    def start(self):
        self.state, self.markers, self.objects, self.chosen = 'start', [], None, None

    def step(self, stream, frame, masks, labels):
        """Advance the search with this frame and its ranked masks (nearest first) and labels; returns a status note."""
        source = stream.source
        if self.state == 'start':
            change = np.degrees(np.abs(self.scan - source.joints).max())
            self.move(self.scan, source)
            self.state, self.note = 'scan', f'grasp: moving to {self.pose_name}'
            print(f'Grasp search: moving to {self.pose_name}; largest joint move {change:.1f} deg', flush=True)
        elif self.state in self.MOVING and source.stamp >= self.ready:
            if self.state == 'scan':
                if not stream.map_recorded:
                    return 'grasp: waiting for a settled scan frame'
                if stream.instruction:
                    self.plan(stream, frame, masks)
                else:
                    self.state, self.note = 'waiting', 'grasp: upper categories saved; waiting for English instruction'
            elif self.state in ('approach', 'pre_grasp'):
                self.grasp(stream, frame, masks, labels)
            else:
                self.next_pick(source)
        return self.note

    def move(self, q, source, gripper=None):
        """Request the joint move (target or waypoints) with an optional gripper command; it is over SETTLE s after its
        planned end, counted from the newest frame."""
        if self.arm is None:
            self.arm = ArmShm()
        start = source.joints.copy()
        self.arm.move(q, gripper)
        source.read(timeout=1.0)
        self.ready = source.stamp + move_duration(start, q) + SETTLE

    def plan(self, stream, frame, masks):
        """Select a category through the stream's matcher, then frame all its observed members."""
        depth, source = frame[1], stream.source
        self.parent, scores = stream.hierarchy.match()
        self.parent_only = False
        point_sets = [stream.hierarchy.location(self.parent)]
        if not sum(map(len, point_sets)):
            return self.finish(f'no "{stream.current}" at {self.pose_name}')
        points = np.concatenate(point_sets)
        fit_points = stream.hierarchy.location(self.parent, fit=True)
        base_camera = self.tf.base_camera(source.joints)
        surfaces = measured([depth], stream.gripper, source.intrinsics, base_camera, stride=8)
        self.far = surfaces, base_camera[:3, 3]
        q, distance, planned, center = approach(self.tf, fit_points, surfaces, source.intrinsics, source.joints, fit_all=True)
        if not in_view(fit_points, self.tf.base_camera(q), source.intrinsics):
            return self.finish('no reachable view includes every observed category instance')
        self.region = target_region(point_sets, base_camera[:3, 2], stream.args.region_rear)
        self.tracks = []
        for mask in masks:
            cut, belongs = within_region(mask, depth, self.region, None, self.tf, source.intrinsics, source.joints)
            if belongs:
                self.tracks.append(self.tf.mask_to_base(depth, cut, source.intrinsics, source.joints))
        metric = getattr(stream.hierarchy, 'match_metric', 'CLIP text-to-text cosine')
        print(f'Instruction matched {stream.hierarchy.name(self.parent)}; {metric} {scores}', flush=True)
        print(f'Grasp "{stream.current}": {len(masks)} object(s) at {self.pose_name}, approaching to '
              f'{distance:.2f} m (planned {planned:.2f} m) from their middle {center.round(3).tolist()} m (base), '
              f'largest joint move {np.degrees(np.abs(q - source.joints).max()):.0f} deg', flush=True)
        self.move(q, source)
        self.state, self.note = 'approach', f'grasp: approaching ({distance:.2f} m)'

    def observe(self, stream, frame, segmenter=None):
        """Stage 2 detection in the selected 3D region: ROI segmentation, gripper/background rejection, DINO fine groups,
        nearest first (also kept in self.objects for the live view). segmenter (crop -> masks, boxes) replaces the
        stream's SAM3/FastSAM ROI segmenter. Returns (rgb, masks, boxes, labels, keep, cut): keep the indices of the
        objects lying in the region, cut their pixels inside it."""
        (bgr, depth), source = frame, stream.source
        intrinsics, joints = source.intrinsics.copy(), source.joints.copy()
        roi = region_roi(self.region, self.tf, intrinsics, joints, depth.shape)
        self.roi = roi

        def within(mask):
            return within_region(mask, depth, self.region, None, self.tf, intrinsics, joints)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        supports = [seen_before(points, depth, self.tf, intrinsics, joints)
                    for points in getattr(self, 'tracks', [])]
        if self.segmenter is not None:
            masks = self.segmenter(rgb, lambda mask: within(mask)[1], roi, supports)
        else:
            # Re-detect at stage 2; SAM3 supplies native instruction masks, FastSAM supplies proposals.
            masks = segment_roi(segmenter or stream.segmenter, rgb, roi)
            masks = single_objects(masks, lambda mask: within(mask)[1])
        boxes = mask_boxes(masks)
        foreground = np.any(supports, axis=0) if supports else None
        masks, boxes = stream.filter_background(depth, *stream.gripper.filter(depth, masks, boxes),
                                                foreground=foreground)
        masks, boxes, groups = stream.fine(rgb, masks, boxes, self.parent, self.parent_only)
        order, z = stream.ranker(depth, masks)
        masks, boxes, groups = masks[order], boxes[order], groups[order]
        labels = stream.labels(groups)[1]
        self.objects = (masks, boxes, groups, z, joints)
        keep, cut = [], []
        for k, mask in enumerate(masks):
            part, enough = within(mask)
            if enough:
                keep.append(k)
                cut.append(part)
        return rgb, masks, boxes, labels, keep, cut

    def grasp(self, stream, frame, masks, labels):
        """Re-detect only the selected 3D region, DINO cluster, then CLIP-select the requested item.
        Newly exposed rear objects need not overlap first-view pixels. --grasp additionally fuses depth and plans poses.
        """
        depth, source = frame[1], stream.source
        intrinsics, joints = source.intrinsics.copy(), source.joints.copy()
        rgb, masks, _, labels, keep, cut = self.observe(stream, frame)
        if not keep:
            return self.finish('targets not found at the closer view')
        if self.selector is None and getattr(self, 'grasp_requested', False):
            args = self.args
            self.selector = GraspSelector(args.top_k, args.positions, backend=args.grasp_backend, **backend_options(args))
        if self.selector is None:
            return self.finish(f'classified {len(keep)} instance(s): ' + ' '.join(labels[k] for k in keep))
        depths, stamp = [depth], source.stamp
        while len(depths) < FRAMES:  # the arm is still: later frames see the same masks
            _, _, (_, later) = source.read(timeout=1.0)
            if source.stamp != stamp:
                depths.append(later)
                stamp = source.stamp
            time.sleep(0.005)
        refining = self.state == 'pre_grasp'
        if refining:
            # Preserve the selected physical instance by its measured 3D support.
            seen = seen_before(self.pre_points, depth, self.tf, intrinsics, joints)
            overlaps = [seen & masks[k] for k in keep]
            index = int(np.argmax([overlap.sum() for overlap in overlaps]))
            if not overlaps[index].any():
                return self.finish('selected instance not observed at pre-grasp')
            keep, cut = [keep[index]], [cut[index]]
        results = self.selector(rgb, depths, cut, [labels[k] for k in keep], intrinsics, joints, far=self.far,
                                ownership_masks=masks[keep], observe_only=not refining)
        for label, (result, poses, seconds, stats) in results.items():
            print(f'{label}: {len(result.points)} points, {result.regions} region(s), heatmap '
                  f'{sum(result.latency.values()) / 1e3:.1f} s, poses {seconds:.1f} s '
                  f'-> {(self.selector.live / f"{label}.ply").relative_to(ROOT)}', flush=True)
            print('\n'.join(describe(result, poses)), flush=True)
            if not poses:
                print(f'  candidates: {dict(stats)}', flush=True)
        self.markers = [(rank, pose) for _, poses, _, _ in results.values() for rank, pose in enumerate(poses)]
        note = (f'{len(self.markers)} grasp pose(s) on {len(results)}/{len(keep)} object(s): '
                + ' '.join(labels[k] for k in keep))
        best = max(((pick_key(pose), label, pose) for label, (_, poses, _, _) in results.items() for pose in poses
                    if pose.terms.get('pick_allowed', True) or
                    (not refining and pose.terms.get('observation_only', False))), default=None, key=lambda row: row[0])
        if best is not None and not refining:
            _, label, provisional = best
            index = next(k for k in keep if labels[k] == label)
            self.pre_points = self.tf.mask_to_base(depth, inner(masks[index]), intrinsics, joints)
            self.tracks = [self.pre_points]
            self.region = target_region([self.pre_points], self.selector.planner.shelf_normal * -1, .05)
            self.provisional = provisional
            self.move(provisional.pre, source, provisional.ctrl)
            self.state, self.note = 'pre_grasp', f'grasp: pre-grasp observation of {label}'
            self.markers = []
            print(f'Grasp search: scan 2 -> pre-grasp of {label}; re-observe RGB-D before final planning', flush=True)
            return
        if refining:
            for _, poses, _, _ in results.values():
                for pose in poses:
                    pose.terms.update(observed_at_pre_grasp=True,
                                      refinement_m=float(np.linalg.norm(pose.center - self.provisional.center)))
        if self.markers and best is None:
            note += '; no pose allowed by the GEAL top-seam picking policy'
        if not self.pick or best is None:
            return self.finish(note)
        print(f'Grasp search: {note}; picking {best[1]}', flush=True)
        self.chosen, self.picking, self.state = best[1:], 0, 'pick'
        self.next_pick(source)

    def next_pick(self, source):
        """Request the next move of the chosen pose: the PICK moves (open to its gap in place, to the pre-grasp pose,
        straight in, close, lift and back out), with --place then the place_moves; done after the last one."""
        label, pose = self.chosen
        if self.picking == 0:
            self.moves = [(path, gripper, note) for (path, gripper), note in zip(
                ((source.joints, pose.ctrl), (pose.pre, None), (pose.reach, None), (pose.reach[-1], CLOSED),
                 (pose.leave[:STEPS], None), (pose.leave[STEPS:], None)), PICK)]
            if self.place:
                self.moves += self.place_moves(pose)
        if self.picking == len(self.moves):
            placed = len(self.moves) > len(PICK)
            self.placed += placed
            return self.finish(f'{"placed" if placed else "picked"} {label} (opened {pose.gap * 1e3:.0f} mm, '
                               f'TCP {pose.tcp[:3, 3].round(3).tolist()} m'
                               + (f'; released {DROP * 1e3:.0f} mm above the box rim)' if placed else ')'))
        path, gripper, note = self.moves[self.picking]
        self.move(path, source, gripper)
        self.note = f'grasp: {note} {label}'
        self.picking += 1

    def place_moves(self, pose):
        """Moves that carry the picked object over the box (--place-at: top center of its opening, base frame),
        release it there and return to scan_pose: the grasp TCP turned about the base z axis toward the box (the
        object hangs as it was grasped: an upright can stays upright), placed so the grasp center is over the next
        free SLOTS quadrant and the object's lowest measured point DROP above the rim; the arm comes in and leaves
        ABOVE that. [] (only the pick) when the arm reaches no such pose."""
        box = np.asarray(self.args.place_at, float) + (*SLOTS[self.placed % len(SLOTS)], 0.0)
        grasp = pose.tcp
        turn = np.arctan2(box[1], box[0]) - np.arctan2(grasp[1, 3], grasp[0, 3])
        turn = (turn + np.pi) % (2 * np.pi) - np.pi
        c, s = np.cos(turn), np.sin(turn)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ grasp[:3, :3]
        # The held object's points and grasp center relative to the TCP, in the base orientation at the release.
        held = (self.pre_points - grasp[:3, 3]) @ grasp[:3, :3] @ rotation.T
        center = (pose.center - grasp[:3, 3]) @ grasp[:3, :3] @ rotation.T
        release = np.eye(4)
        release[:3, :3] = rotation
        release[:3, 3] = (*(box[:2] - center[:2]), box[2] + DROP - np.percentile(held[:, 2], 2))
        above = release.copy()
        above[2, 3] += ABOVE
        seed = pose.reach[-1].copy()
        seed[0] += turn  # the grasp arm pose turned toward the box: the nearest IK branch keeps the object's hang
        q_above = next(iter(self.tf.solve(above @ self.tf.tcp_camera, seed)), None)
        q_release = None if q_above is None else next(iter(self.tf.solve(release @ self.tf.tcp_camera, q_above)), None)
        if q_release is None:
            print(f'Place: no IK for the release pose over the box {box.round(3).tolist()} m; only picking', flush=True)
            return []
        print(f'Place: release TCP {release[:3, 3].round(3).tolist()} m (turned {np.degrees(turn):.0f} deg about '
              f'base z), object bottom {DROP * 1e3:.0f} mm above the rim at {box[2]:.3f} m', flush=True)
        return [(q_above, None, 'carrying to the box:'), (q_release, None, 'lowering'),
                (q_release, pose.ctrl, 'releasing'), (q_above, None, 'rising from'),
                (self.scan, None, f'back to {self.pose_name} after placing')]

    def finish(self, note):
        self.state, self.note = 'done', f'grasp: {note}'
        print(f'Grasp search: {note}', flush=True)

    def draw(self, overlay, source):
        """Grasp poses in their rank color (rank 1 largest), projected with the current camera pose: a dot at the grasp
        center (the heatmap point moved along the closing axis), a 4 cm stub toward the palm and the pad opening across
        the closing axis."""
        if not self.markers:
            return
        fx, fy, cx, cy = source.intrinsics
        camera_base = np.linalg.inv(self.tf.base_camera(source.joints))
        for rank, pose in self.markers:
            t, a, c = pose.center, pose.tcp[:3, 2], pose.tcp[:3, 1]
            ends = np.array([t, t - 0.04 * a, t - pose.gap / 2 * c, t + pose.gap / 2 * c])
            ends = ends @ camera_base[:3, :3].T + camera_base[:3, 3]
            if (ends[:, 2] <= 0).any():
                continue
            pixels = np.round(ends[:, :2] / ends[:, 2:] * (fx, fy) + (cx, cy)).astype(int)
            tcp, palm, left, right = (tuple(int(v) for v in p) for p in pixels)
            color = tuple(int(255 * c) for c in RANKS[rank % len(RANKS)][1][::-1])  # RGB -> BGR
            cv2.line(overlay, tcp, palm, color, 2, cv2.LINE_AA)
            cv2.line(overlay, left, right, color, 2, cv2.LINE_AA)
            cv2.circle(overlay, tcp, max(6 - rank, 3), color, -1, cv2.LINE_AA)
            caption = f'{pose.terms.get("backend", "grasp")} {pose.terms.get("rank", rank + 1)}'
            cv2.putText(overlay, caption, (tcp[0] + 7, tcp[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)


def create_search(args, evaluator=None):
    """The stream's arm-moving search: --inventory (vision/inventory.py), --grasp / --classify, else None."""
    if getattr(args, 'inventory', False):
        from vision.inventory import InventorySearch
        return InventorySearch(args, evaluator)
    return GraspSearch(args, evaluator) if args.grasp or args.classify else None


class SimGraspStream(GraspStream):
    """GraspStream on the simulated wrist camera instead of a RealSense, without the gripper's own masks,
    plus the two-stage grasp search with --grasp."""

    def __init__(self, args):
        if args.category_map is None:
            args.category_map = ROOT / 'pointcloud' / robot.NAME / 'categories.json'
        if args.model == 'sam2' and args.variant is None:
            args.variant = 'sam2.1_small'
        super().__init__(args)
        self.hierarchy = Hierarchy(self.selector, args.coarse_sim, args.category_map, args.categories)
        self.map_recorded = False
        self.gripper = GripperMask()
        shared = (getattr(self.segmenter, 'evaluator', None)
                  if args.model == 'sam2' and args.variant == args.grasp_model else None)
        self.search = create_search(args, shared)
        self.category_tf = self.search.tf if self.search else TF()
        self.background = BackgroundFilter() if args.background_filter else None
        self.background_tf = self.category_tf if self.background else None
        self.background_removed = 0
        self.ranked = None  # (masks, groups) of the last rank(), nearest first
        self.queue, self.current = [], None  # instructions still to run from the submitted line, the running one

    def open_source(self):
        """Attach to the simulation's RGB-D shared memory, waiting until the simulation has created it."""
        print(f"Source: simulation shared memory '{self.args.shm_name}'.", flush=True)
        while True:
            try:
                return RgbdShm(self.args.shm_name)
            except FileNotFoundError:
                time.sleep(0.5)

    def set_instruction(self, text):
        """A submitted line: one instruction or a list of them (split_instructions), run in order; the line stays
        self.instruction (shown in the window), the running one is self.current."""
        self.instruction = text
        if self.search is not None and not self.search.TEXT_TARGET:  # --inventory: any line re-runs the check
            self.map_recorded = False
            if text:
                self.search.start()
            return
        items = split_instructions(text) if text else []
        self.queue = items[1:]
        if len(items) > 1:
            print(f'Instruction list ({len(items)}): {items}', flush=True)
        self.target(items[0] if items else None)

    def target(self, text):
        """The next instruction of the submitted line: CLIP text, a fresh scan and a restarted search."""
        self.current = text
        if text:
            super().set_instruction(text)
        else:
            self.selector.text = None
        self.map_recorded = False
        if self.search and text:
            self.search.start()

    def next_instruction(self):
        """After a finished search, start the next listed instruction (from scan_pose, so it sees the new scene)."""
        if self.search is not None and self.search.state == 'done' and self.queue:
            text = self.queue.pop(0)
            print(f'Instruction list: next "{text}" ({len(self.queue)} more after it)', flush=True)
            self.target(text)

    def rank(self, frame):
        """Stage 1: segmentation, measured background rejection and DINO-only coarse clustering."""
        bgr, depth = frame
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        masks, boxes = self.gripper.filter(depth, *self.segmenter(rgb))
        masks, boxes = self.filter_background(depth, masks, boxes)
        masks = single_objects(masks, lambda mask: True)
        boxes = mask_boxes(masks)
        if self.merger:
            masks, boxes, self.merged = self.merger(depth, masks, boxes)
        total = len(masks)
        keep = self.selector.keep(masks)
        masks, boxes = masks[keep], boxes[keep]
        features = self.embedder(rgb, masks, boxes) if len(masks) else np.empty((0, 384), np.float32)
        coarse = self.hierarchy.coarse(features)
        parents = self.hierarchy.parent_ids(features, coarse)
        at_scan = self.source is not None and np.abs(self.source.joints - load_pose(self.args.scan_pose)).max() < .01
        mapping = not self.instruction or (self.search is not None and self.search.state == 'scan')
        settled = self.search is None or (self.search.state == 'scan' and self.source.stamp >= self.search.ready)
        if at_scan and settled and mapping and not self.map_recorded:
            self.hierarchy.record(rgb, masks, boxes, features, coarse, depth,
                                  self.source.intrinsics, self.source.joints, self.category_tf)
            self.map_recorded = True
            print(f'Upper-category scan saved: {self.hierarchy.path}', flush=True)
        if not at_scan:
            self.map_recorded = False
        parent = None
        if self.instruction and self.hierarchy.path.exists() and (self.search is None or self.map_recorded):
            parent, self.cluster_scores = self.hierarchy.match()
        keep = np.ones(len(masks), bool) if parent is None else parents == parent
        masks, boxes = masks[keep], boxes[keep]
        groups = -parents[keep] - 1
        order, z = self.ranker(depth, masks)
        self.ranked = masks[order], groups[order]
        return masks[order], boxes[order], groups[order], z, total

    def filter_background(self, depth, masks, boxes, foreground=None):
        self.background_removed = 0
        if self.background is not None and self.source is not None:
            before = len(masks)
            exclude = self.gripper(depth)
            if foreground is not None:
                exclude = exclude | foreground
            masks, boxes, _ = self.background(depth, masks, boxes, self.source.intrinsics,
                self.background_tf.base_camera(self.source.joints), exclude)
            self.background_removed = before - len(masks)
        return masks, boxes

    def fine(self, rgb, masks, boxes, parent, parent_only=True):
        """Stage 2: DINO-only fine groups in the selected 3D region; optional instruction matching afterward."""
        self.fine_scores = {}
        keep = self.selector.keep(masks)
        masks, boxes = masks[keep], boxes[keep]
        if not len(masks):
            return masks, boxes, np.empty(0, int)
        features = self.embedder(rgb, masks, boxes)
        groups = self.hierarchy.cluster(features, parent, self.grouper)
        if not parent_only and self.selector.text is not None:
            scores = self.group_scores(self.selector.embed(rgb, masks, boxes), groups, self.selector.text)
            self.fine_scores = {int(group): float(score) for group, score in zip(groups, scores)}
            keep = self.chosen(scores)
            masks, boxes, groups = masks[keep], boxes[keep], groups[keep]
        return masks, boxes, groups

    @staticmethod
    def group_scores(images, groups, text):
        """Instruction score of every mask: CLIP cosine of its DINO group's mean image embedding (images (N, D)) with
        the instruction's text embedding; self.chosen() then keeps the instruction's objects."""
        scores = np.empty(len(groups))
        for group in np.unique(groups):
            hit = groups == group
            center = images[hit].mean(0)
            scores[hit] = center @ text / np.linalg.norm(center)
        return scores

    labels = staticmethod(hierarchy_labels)

    def process(self, frame):
        """GraspStream.process, then one step of the grasp search with the same ranked masks. While the arm stays
        at the grasp view the stage-2 objects and their labels are drawn instead of this frame's clusters."""
        if self.search is not None:
            if self.search.state == 'start':
                note = self.search.step(self, frame, np.empty((0, *frame[1].shape), bool), [])
                return frame[0].copy(), note
            if self.search.state in self.search.MOVING and self.source.stamp < self.search.ready:
                return frame[0].copy(), self.search.note
        stage2 = self.search is not None and self.search.state in self.search.STAGE2
        overlay, status = (frame[0].copy(), 'Stage 2: selected category ROI') if stage2 else super().process(frame)
        if self.background is not None:
            status += (f' | BG -{self.background_removed} ({len(self.background.planes)} planes)'
                       if self.source is not None else ' | BG: no camera metadata')
        if self.search is None:
            return overlay, status
        masks, groups = self.ranked
        note = self.search.step(self, frame, masks, self.labels(groups)[1])
        self.next_instruction()
        objects = self.search.objects
        if objects is not None and np.abs(self.source.joints - objects[-1]).max() < 0.01:
            overlay = self.render(frame[0], *objects[:4])
        self.search.draw(overlay, self.source)
        if objects is not None and self.args.classify and not self.args.grasp:
            x1, y1, x2, y2 = self.search.roi
            if x2 > x1 and y2 > y1:
                crop = overlay[y1:y2, x1:x2]
                scale = min(WIDTH / crop.shape[1], HEIGHT / crop.shape[0])
                crop = cv2.resize(crop, None, fx=scale, fy=scale)
                focused = np.full_like(overlay, 32)
                y, x = (HEIGHT - crop.shape[0]) // 2, (WIDTH - crop.shape[1]) // 2
                focused[y:y+crop.shape[0], x:x+crop.shape[1]] = crop
                overlay = focused
        return overlay, f'{status} | {note}'

    def run(self):
        """Pre-open run()'s window (same name) at the top-left and on top, then run the stream as is.
        It is shown once before moving: on macOS the first imshow re-places a window that was moved earlier."""
        window = f"{self.name} instruction"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.imshow(window, np.zeros((HEIGHT + 40, WIDTH, 3), np.uint8))  # run() adds a 40 px status bar
        cv2.moveWindow(window, 0, 0)
        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
        cv2.waitKey(1)
        super().run()


def create_sim_parser():
    """grasp_clustering's arguments with the simulation shared memory as the default source, plus the grasp search."""
    parser = create_parser(model_choices=('sam2', 'fastsam', 'sam3'))
    parser.description = ('Simulated RGB-D: SAM2.1-small + DINO/CLIP, or --model sam3 for native text grounding. '
                          '--grasp starts at scan_pose and saves five upper categories. English text selects a category '
                          'through the selected model path, then --classify / --grasp approaches '
                          'its 3D region for model-specific second-stage detection and item selection.')
    parser.epilog = ('SAM2/FastSAM path defaults to SAM2.1-small in both stages. --grasp-model overrides stage 2 there. '
                     '--model sam3 uses SAM3.1 in both stages and does not use --clip-model, --min-score or DINO thresholds.')
    parser.set_defaults(shm_name=SHM_NAME, model='sam2', margin=0.0, merge_step=0.0)
    parser.add_argument('--coarse-sim', type=float, default=.50,
                        help='DINO cosine threshold for coarse visual clusters; --group-sim controls fine clusters.')
    parser.add_argument('--region-rear', type=float, default=.15,
                        help='Depth extension (m) behind the observed coarse cluster for rear instances in stage 2.')
    parser.add_argument('--category-map', type=Path,
                        help='Observed categories/locations JSON. Default: pointcloud/<robot>/categories.json, '
                             'or pointcloud/<robot>/sam3/categories.json with --model sam3.')
    parser.add_argument('--categories', type=Path, default=ROOT / 'configs' / 'upper_categories.json',
                        help='Five upper-category names and manually named frozen DINO reference centers.')
    parser.add_argument('--classify', action='store_true',
                        help='On an instruction: approach its stored parent location and show DINO fine clusters.')
    parser.add_argument('--no-background-filter', action='store_false', dest='background_filter',
                        help='Disable measured-pointcloud background rejection before depth merging and DINOv3.')
    parser.add_argument('--background-filter', action='store_true',
                        help='Opt in to structural-plane mask rejection (disabled by default for flat packages).')
    parser.set_defaults(background_filter=False)
    parser.add_argument('--grasp', action='store_true',
                        help='Start at --scan-pose and save upper categories. On an instruction, frame every observed '
                             'category instance for scan 2, plan provisionally, re-observe RGB-D at the actual '
                             'pre-grasp and refine '
                             'its top-k gripper poses (pointcloud/<backend>/grasp/<label>.ply).')
    parser.add_argument('--inventory', action='store_true',
                        help='Inventory check (vision/inventory.py): start at --scan-pose, save upper categories, visit '
                             'every observed one and count the items of --inventory-file in it; their count fields are '
                             'rewritten. Any submitted line re-runs the check.')
    parser.add_argument('--inventory-file', type=Path, default=ROOT / 'configs' / 'inventory.json',
                        help='Items to count: English name -> upper category (configs/upper_categories.json label), '
                             'CLIP prompts, SAM3 prompts and the last count.')
    parser.add_argument('--top-k', type=int, default=3, help='Gripper poses per model per object with --grasp (default: DINOv3 3).')
    parser.add_argument('--pick', action='store_true',
                        help='With --grasp, execute the best pose: open, pre-grasp, straight in, close, lift 10 mm '
                             'and return to pre-grasp plus 10 mm in height.')
    parser.add_argument('--place', action='store_true',
                        help='Implies --grasp --pick: then carry the object over the open box on the table, release it '
                             f'{DROP * 1e3:.0f} mm above the rim and return to --scan-pose.')
    parser.add_argument('--place-at', type=float, nargs=3, default=PLACE_AT, metavar=('X', 'Y', 'Z'),
                        help='Top center of the box opening (robot base frame, m); default: the box in the scene.')
    add_backend_arguments(parser)
    parser.add_argument('--scan-pose', default='scan_pose', help='First-stage arm pose in configs/<robot>/pose.json.')
    robot.add_argument(parser)
    parser.add_argument('--grasp-model', choices=SEGMENTERS, default='sam2.1_small',
                        help='SAM2/FastSAM stage-2 segmenter. --model sam3 always uses its native SAM3 ROI detector.')
    parser.add_argument('--sam3-checkpoint', type=Path, default=ROOT / 'model/sam3/checkpoints/sam3.1_multiplex.pt',
                        help='SAM3.1 multiplex checkpoint used by --model sam3 in both stages.')
    parser.add_argument('--sam3-confidence', type=float, default=.5,
                        help='Native SAM3 detection confidence threshold; independent of CLIP --min-score.')
    return parser


def create_stream(args):
    if getattr(args, 'place', False):
        args.grasp = args.pick = True
    if args.model == 'sam3':
        from vision.sam3 import Sam3GraspStream
        return Sam3GraspStream(args)
    return SimGraspStream(args)
