"""Per query point / approach diagnosis of the OctMAE grasp backend on a recorded observation.

Replays the final pre-grasp observation of a vision_with_ur5e recording through GraspEngine (as validate_grasp.py
recorded_replay), then re-runs GraspPlanner on each query point with only its cone axis (front entry / straight
down, all rolls) and with the full cone, printing the completed size and the rejection counters.

Usage: python Agent_util/diagnose_octmae.py --reference-root /path/to/vision_with_ur5e --target pepero_1
"""
import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'Agent_util')]
from validate_grasp import identity  # noqa: E402
import vision_project.planning as planning  # noqa: E402
from vision_project.grasp import GraspEngine  # noqa: E402
from vision_project.perception import DetectionResult, create_parser  # noqa: E402
from vision_project.robot import CameraGeometry, ModelKinematics, task_pose  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-root', type=Path, required=True)
    parser.add_argument('--target', nargs='+', default=['pepero_1'])
    parser.add_argument('--folder', default='Agent_util/m0609_no_background_final_20261201')
    args = parser.parse_args()
    reference = args.reference_root.resolve()
    raw = json.loads((reference / 'configs/m0609/calibration.json').read_text())
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = raw['rotation'], raw['translation']
    transform = np.linalg.inv(ModelKinematics(CameraGeometry()).pinch_controller) @ transform
    transform[:3, 3] *= 1000
    geometry = CameraGeometry(transform)
    options = create_parser().parse_args([])
    engine = GraspEngine(options, geometry)
    captured = {}
    original = planning.GraspPlanner.__call__

    def spy(self, scene, result, owner, target, camera, joints, **kwargs):
        captured.update(scene=scene, result=result, owner=owner, target=target, camera=camera, joints=joints)
        return original(self, scene, result, owner, target, camera, joints, **kwargs)

    planning.GraspPlanner.__call__ = spy
    for name in args.target:
        folder = reference / args.folder / name
        scan, final = np.load(folder / 'perception.npz'), np.load(folder / 'pre_grasp_perception.npz')
        index = identity(scan)
        pose = task_pose(engine.tf.base_tcp(scan['joints']) @ engine.tf.pinch_controller)
        mask = cv2.erode(scan['masks'][index].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        points = geometry.mask_to_base(scan['depths'][0], mask, scan['intrinsics'], pose)
        low, high = np.percentile(points, (2, 98), axis=0)
        region = low - .03 + np.array([0., -.05, 0.]), high + .03
        index, q = identity(final), final['joints']
        pose = task_pose(engine.tf.base_tcp(q) @ engine.tf.pinch_controller)
        engine.configure(final['intrinsics'], final['depths'][0].shape, SimpleNamespace(
            gripper_region=cv2.imread(str(reference / 'configs/m0609/gripper_mask.png'), 0) > 0, args=options))
        result = DetectionResult(final['ownership_masks'][[index]], np.zeros((1, 4)), np.zeros(1, int), [name],
                                 np.ones(1), np.ones(1), 'fine')
        plans = engine.plan(final['rgb'], final['depths'], result, final['intrinsics'], pose, q, region=region)
        completion = captured['result']
        size = np.round(np.array(completion.fit['size_m']) * 1e3).astype(int).tolist()
        print(f'\n=== {name}: {len(plans)} plan(s); completed size {size} mm (base x, y, z)', flush=True)
        for centroid in completion.centroids:
            for label, tilts in (('axis only', ()), ('full cone', planning.TILTS)):
                saved, planning.TILTS = planning.TILTS, tilts
                variant = copy.copy(completion)
                variant.centroids = [centroid]
                poses = original(engine.planner, captured['scene'], variant, captured['owner'], captured['target'],
                                 captured['camera'], captured['joints'])
                planning.TILTS = saved
                stats = {k: v for k, v in engine.planner.stats.items() if v and not k.startswith('centroid')}
                found = (f'pose approach {np.round(poses[0].tcp[:3, 2], 2).tolist()} open {poses[0].gap*1e3:.0f} mm'
                         if poses else 'none')
                print(f'  {centroid.mode:6s} {label:9s} {found} | {stats}', flush=True)


if __name__ == '__main__':
    main()
