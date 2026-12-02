"""Pixels of the robot's own gripper in the wrist camera, kept out of segmentation masks and point clouds.

The D435i and the gripper are both fixed to the flange, so the gripper can only appear inside a fixed image region:
configs/<robot>/gripper_mask.png, the union of its silhouettes over the whole finger stroke rendered from the robot
model, dilated for mounting error. A pixel counts as gripper when its depth is under `near` and it is inside the
region (no data there = finger) or has valid depth (anything that close is the robot itself). Objects seen through the
region while the fingers are open keep their valid far depth and stay. `near` is the D435 minimum range (0.2 m) when
the whole gripper is closer (UR5e: 2F-85 fingers 0.09-0.16 m, no data), else the gripper's farthest rendered depth
plus a margin, written to gripper_mask.json next to the PNG (M0609: RG2 fingertips about 0.2 m away, valid depth).

    python -m vision.gripper [--robot m0609]   # render the region from the robot model and write configs/<robot>/
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # also allow `python vision/gripper.py`
from sim import robot as selected  # noqa: E402
from sim.camera import HEIGHT, WIDTH  # noqa: E402
from vision.TF import CAMERA, ROBOT  # noqa: E402

REGION = selected.GRIPPER_MASK
NEAR = 0.2      # m, D435 minimum depth (RealSenseNoise depth_range)
MARGIN = 0.03   # m past the gripper's farthest depth that still counts as gripper
FINGERS = selected.GRIPPER


def make_region(robot=ROBOT, path=REGION, steps=16, dilate=8):
    """Render every geom fixed to the flange from the wrist camera at `steps` finger openings, write the union
    dilated by `dilate` px as a 0/255 PNG (and `near` to gripper_mask.json when the gripper reaches past NEAR) and
    return (region as bool (H, W), near)."""
    model = mujoco.MjModel.from_xml_path(str(robot))
    model.opt.gravity[:] = 0  # the arm holds its zero pose while the fingers move
    data = mujoco.MjData(model)
    wrist = model.body(selected.FLANGE).id

    def on_wrist(body):
        while body not in (0, wrist):
            body = model.body_parentid[body]
        return body == wrist

    geoms = [g for g in range(model.ngeom) if on_wrist(model.geom_bodyid[g])]
    finger = model.actuator(FINGERS).id
    renderer, depth = mujoco.Renderer(model, HEIGHT, WIDTH), mujoco.Renderer(model, HEIGHT, WIDTH)
    renderer.enable_segmentation_rendering()
    depth.enable_depth_rendering()
    region, far = np.zeros((HEIGHT, WIDTH), bool), 0.0
    for ctrl in np.linspace(*model.actuator_ctrlrange[finger], steps):
        data.ctrl[finger] = ctrl
        mujoco.mj_step(model, data, nstep=int(1.5 / model.opt.timestep))  # let the fingers settle
        renderer.update_scene(data, CAMERA)
        depth.update_scene(data, CAMERA)
        ids, z = renderer.render(), depth.render()
        seen = (ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(ids[..., 0], geoms)
        region |= seen
        far = max(far, float(z[seen].max()) if seen.any() else 0.0)
    renderer.close()
    depth.close()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
    region = cv2.dilate(region.astype(np.uint8), kernel) > 0
    cv2.imwrite(str(path), region.astype(np.uint8) * 255)
    near = max(NEAR, far + MARGIN)
    sidecar = Path(path).with_suffix('.json')
    if near > NEAR:
        sidecar.write_text(json.dumps({'near': round(near, 4), 'gripper_far': round(far, 4)}) + '\n')
    else:
        sidecar.unlink(missing_ok=True)
    return region, near


class GripperMask:
    """Gripper pixels of a wrist frame from gripper_mask.png and the depth image (0 = no data)."""

    def __init__(self, path=REGION, near=None):
        if not Path(path).exists():
            raise FileNotFoundError(f'{path} not found: run python -m vision.gripper --robot {selected.NAME}')
        self.region = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0
        sidecar = Path(path).with_suffix('.json')
        self.near = near or (json.loads(sidecar.read_text())['near'] if sidecar.exists() else NEAR)

    def __call__(self, depth):
        """depth (H, W) m -> bool (H, W), True on the gripper."""
        return (depth < self.near) & (self.region | (depth > 0))

    def filter(self, depth, masks, boxes, keep=0.5, return_indices=False):
        """Take gripper pixels out of segmentation masks (N, H, W) with xyxy boxes (N, 4). A mask left with less
        than `keep` of its area is the gripper (or mostly hidden by it) and is dropped; trimmed masks get the
        box of what is left."""
        trimmed = masks & ~self(depth)
        area, left = masks.sum((1, 2)), trimmed.sum((1, 2))
        index = np.flatnonzero((left > 0) & (left >= keep * area))
        masks, boxes = trimmed[index], boxes[index].copy()
        for i in np.flatnonzero(left[index] < area[index]):
            rows, cols = np.flatnonzero(masks[i].any(1)), np.flatnonzero(masks[i].any(0))
            boxes[i] = cols[0], rows[0], cols[-1], rows[-1]
        return (masks, boxes, index) if return_indices else (masks, boxes)


def main():
    parser = argparse.ArgumentParser(description='Render the gripper region of the wrist camera from the robot '
                                                 'model and write configs/<robot>/gripper_mask.png.')
    selected.add_argument(parser)
    parser.add_argument('--dilate', type=int, default=8, help='Margin in px around the rendered gripper.')
    args = parser.parse_args()
    region, near = make_region(dilate=args.dilate)
    print(f'Saved {REGION.relative_to(ROOT)}: gripper region {region.mean() * 100:.1f}% of the {WIDTH}x{HEIGHT} frame, '
          f'gripper pixels under {near:.3f} m')


if __name__ == '__main__':
    main()
