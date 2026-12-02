"""RGB-based records of nominal grasp planning, including infeasible results."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import textwrap
from uuid import uuid4

import cv2
import numpy as np

from vision_project.model_loader import model_directory
from vision_project.robot import ROBOT, ROBOT_MODEL, PICK_EXTRA_DEPTH_MM, eased


def project(points, base_camera, intrinsics):
    """Project base-meter points into RGB pixels; points behind the camera stay invalid."""
    points = np.asarray(points, float).reshape(-1, 3)
    local = (points-base_camera[:3, 3]) @ base_camera[:3, :3]
    valid = np.isfinite(local).all(1) & (local[:, 2] > .001)
    pixels = np.full((len(points), 2), np.nan)
    pixels[valid] = local[valid, :2]/local[valid, 2:]*intrinsics[:2]+intrinsics[2:]
    return pixels


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


class GraspRecorder:
    def __init__(self, args, geometry, directory=None):
        self.args, self.geometry = args, geometry
        if directory is None:
            root = model_directory().parent
            if not (root/'package.xml').is_file():
                root = Path(__file__).resolve().parents[1]
                if not (root/'package.xml').is_file():
                    from ament_index_python.packages import get_package_share_directory
                    root = Path(get_package_share_directory('vision_project'))
            directory = root/'images'/'grasp'
        self.directory = Path(directory)

    def save(self, *, bgr, depth, result, intrinsics, pose, joints, plans, selected, engine, stage, stamp_ns,
             instruction=None, planning_attempted=True, error=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        count = len(plans)
        kind = 'observation' if stage == 'pre_grasp_observation' else 'grasp'
        status = 'feasible' if count else 'no_feasible'
        now = datetime.now(timezone.utc)
        variant = (Path(self.args.sam3_checkpoint).name if self.args.model == 'sam3' else
                   self.args.variant or {'sam2': 'sam2.1_small', 'fastsam': 'FastSAM-s'}[self.args.model])
        models = dict(grasp={'octmae': 'OctMAE'}.get(self.args.grasp_backend, 'DINOv3'), grasp_backend=self.args.grasp_backend,
                      segmentation=self.args.model, segmentation_variant=variant, robot=ROBOT_MODEL,
                      robot_collision_model=str(ROBOT), planner='geometric + MuJoCo IK/collision')
        slug = re.sub(r'[^A-Za-z0-9_-]+', '-', f'{self.args.model}_{self.args.grasp_backend}_{ROBOT_MODEL}')
        stem = f'{now:%Y%m%dT%H%M%S_%fZ}_{stage}_{status}_{slug}_{uuid4().hex[:8]}'
        files = {kind: str(self.directory/(stem+suffix)) for kind, suffix in
                 (('rgb', '_rgb.png'), ('overlay', '_grasp.png'), ('metadata', '.json'))}
        image = bgr.copy()
        if result is not None:
            for mask in result.masks:
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, contours, -1, (255, 180, 0), 1)
        base_camera = self.geometry.base_camera(pose)
        height, width = image.shape[:2]

        def pixel(point):
            p = project(np.asarray(point)[None], base_camera, intrinsics)[0]
            return None if not np.isfinite(p).all() else tuple(map(int, np.rint(np.clip(p, -1e6, 1e6))))

        def line(a, b, color, thickness=1):
            a, b = pixel(a), pixel(b)
            if a is not None and b is not None:
                visible, a, b = cv2.clipLine((0, 0, width, height), a, b)
                if visible:
                    cv2.line(image, a, b, color, thickness, cv2.LINE_AA)

        proposals = getattr(engine, 'proposals', {}) if planning_attempted else {}
        stats = getattr(engine, 'stats', {}) if planning_attempted else {}
        quality = getattr(engine, 'diagnostics', {}) if planning_attempted else {}
        for points in proposals.values():
            for point in points:
                p = pixel(point)
                if p is not None and 0 <= p[0] < width and 0 <= p[1] < height:
                    cv2.drawMarker(image, p, (0, 220, 255), cv2.MARKER_TILTED_CROSS, 9, 1)
        rows = []
        for plan in plans:
            paths = {}
            sequences = dict(transit=[eased(joints, plan.pre, t) for t in np.linspace(0, 1, 30)],
                             reach=plan.reach, leave=plan.leave)
            for name, sequence in sequences.items():
                points = np.array([engine.tf.base_tcp(q)[:3, 3] for q in sequence]).reshape(-1, 3)
                paths[name] = points
                color = {'transit': (255, 200, 0), 'reach': (0, 220, 0), 'leave': (200, 80, 255)}[name]
                for a, b in zip(points[:-1], points[1:]):
                    line(a, b, color, 2 if plan is selected else 1)
            if len(paths['reach']):
                line(paths['transit'][-1], paths['reach'][0], (0, 220, 0), 2)
            if len(paths['reach']) and len(paths['leave']):
                line(paths['reach'][-1], paths['leave'][0], (200, 80, 255), 2)
            tcp, center = plan.tcp, plan.center
            for axis, color in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0))):
                line(tcp[:3, 3], tcp[:3, 3]+.04*tcp[:3, axis], color, 2)
            left, right = center-plan.gap/2*tcp[:3, 1], center+plan.gap/2*tcp[:3, 1]
            for side in (left, right):
                line(side-.015*tcp[:3, 2], side+.015*tcp[:3, 2], (0, 255, 0), 2)
            line(left, right, (0, 255, 0), 1)
            p = pixel(center)
            if p is not None and 0 <= p[0] < width and 0 <= p[1] < height:
                cv2.drawMarker(image, p, (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
                cv2.putText(image, f'{plan.terms["label"]} open={plan.gap*1000:.1f}mm', p,
                            cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 0), 1, cv2.LINE_AA)
            rows.append(dict(label=plan.terms['label'], selected=plan is selected, tcp_base_m=tcp,
                             center_base_m=center, opening_mm=plan.gap*1000, terms=plan.terms,
                             pre_joints_rad=plan.pre, reach_joints_rad=plan.reach, leave_joints_rad=plan.leave,
                             path_base_m=paths, path_rgb_px={name: project(p, base_camera, intrinsics) for name, p in paths.items()}))
        header = [f'{stage} | feasible {kind} poses: {count}',
                  f'Instruction: {instruction}',
                  f'Seg: {models["segmentation"]}/{variant} | Grasp: {models["grasp"]} ({self.args.grasp_backend})',
                  f'Robot: {ROBOT_MODEL} | Planner: geometric + MuJoCo IK/collision',
                  f'Nominal planning; execution-only +{PICK_EXTRA_DEPTH_MM:.0f}mm is NOT included',
                  'Yellow X: unverified grasp proposals | Green: grasp/reach | Cyan: transit | Purple: leave']
        if kind == 'observation':
            header.append('Observation transit only; nominal grasp sketch is NOT an executable grasp yet')
        if error:
            header.append('Error: '+str(error))
        if not count:
            header.append('Stats: '+json.dumps(json_value(stats), allow_nan=False))
        # Use a separate panel so labels never obscure the camera image.
        panel_width = max(width, 640)
        header = [part for text in header for part in textwrap.wrap(text, width=(panel_width-16)//7)]
        panel = np.zeros((24*len(header)+12, panel_width, 3), np.uint8)
        for index, text in enumerate(header):
            cv2.putText(panel, text, (8, 22+24*index), cv2.FONT_HERSHEY_SIMPLEX, .46,
                        (200, 230, 255) if count else (100, 160, 255), 1, cv2.LINE_AA)
        canvas = np.zeros((panel.shape[0]+height, panel_width, 3), np.uint8)
        canvas[:panel.shape[0]] = panel
        canvas[panel.shape[0]:, :width] = image
        metadata = dict(timestamp_utc=now.isoformat(), rgb_stamp_ns=int(stamp_ns), stage=stage,
                        status=status, feasible_pose_count=count, feasible_grasp_count=count if kind == 'grasp' else 0,
                        pose_kind=kind, planning_attempted=planning_attempted, models=models, instruction=instruction,
                        error=error, intrinsics=intrinsics, base_camera=base_camera, controller_tcp=pose,
                        current_joints_rad=joints, image_shape=bgr.shape, image_panel_height_px=panel.shape[0],
                        valid_depth_pixels=int((np.isfinite(depth) & (depth > 0)).sum()),
                        planner_stats=stats, observation_quality=quality,
                        dino_proposals_base_m=proposals, plans=rows, files=files,
                        execution_depth_offset_mm=PICK_EXTRA_DEPTH_MM, execution_depth_collision_checked=False)
        if not cv2.imwrite(files['rgb'], bgr) or not cv2.imwrite(files['overlay'], canvas):
            raise OSError('OpenCV could not write grasp diagnostic PNG files')
        Path(files['metadata']).write_text(json.dumps(json_value(metadata), indent=2, allow_nan=False, ensure_ascii=False),
                                           encoding='utf-8')
        return files
