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
from vision_project.robot import ROBOT, ROBOT_MODEL, eased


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


def diagnostic_lines(stats, quality):
    """Describe measured losses and failed checks without guessing a physical root cause."""
    lines = []
    for label in sorted(set(stats) | set(quality)):
        details = quality.get(label, {})
        if 'usable_depth_ratio' in details:
            lines.append(f'{label}: usable depth {details["usable_depth_ratio"]:.0%}, '
                         f'fused points {details.get("fused_points", 0)}, failure={details.get("failure")}')
        fit = details.get('completion') or {}
        if fit.get('asset') is not None:
            lines.append(f'Mesh {fit["asset"]}: similarity {fit["similarity"]:.3f}, '
                         f'margin {fit["similarity_margin"] or 0.:.3f}, measured points {fit["measured_points"]}')
        if fit.get('size_m') is not None:
            size = np.round(np.asarray(fit['size_m'])*1000, 1).tolist()
            kind = 'OBB' if fit.get('shape') == 'obb' else 'Fitted'
            lines.append(f'{kind} XYZ size {size} mm; views {fit.get("views", 1)}; '
                         f'method={fit.get("method", "OctMAE")}')
        if fit.get('exponents') is not None:
            lines.append(f'SQ exponents={np.round(fit["exponents"], 3).tolist()}; '
                         f'fit median/p90={fit["median_error_m"]*1000:.2f}/{fit["p90_error_m"]*1000:.2f}mm; '
                         f'free-space RMS={fit["free_space_violation_m"]*1000:.2f}mm')
        for query in details.get('queries', []):
            counters = query['counters']
            failed = {k: v for k, v in counters.items() if v and
                      k.startswith(('geom:', 'hand:', 'arm:', 'observation:', 'search:')) and k != 'observation: pose'}
            lines.append(f'{query["mode"]}: feasible={query["feasible"]}, candidates={counters.get("candidates", 0)}; '
                         +json.dumps(failed))
        if not details.get('queries') and stats.get(label):
            lines.append(f'{label} checks: '+json.dumps(json_value(stats[label])))
    return lines


def cloud_panel(predictions, measured, rejections):
    """Orthographic geometry views, including failed proposals; millimeters in the robot base frame."""
    canvas = np.full((400, 1200, 3), 25, np.uint8)
    completed = [np.asarray(p.completed) for p in predictions.values() if getattr(p, 'completed', None) is not None]
    completed = np.concatenate(completed) if completed else np.empty((0, 3))
    measured = np.asarray(measured).reshape(-1, 3)
    all_points = np.vstack([measured, completed])
    if not len(all_points):
        cv2.putText(canvas, 'No fused/completed target cloud: inspect depth/mask quality', (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (100, 160, 255), 1)
        return canvas
    low, high = np.percentile(all_points, (0, 100), axis=0)
    center = (low+high)/2
    scale = 320/max(float((high-low).max()), .04)
    for column, (axes, label) in enumerate((((0, 2), 'Front X/Z'), ((1, 2), 'Side Y/Z'), ((0, 1), 'Top X/Y'))):
        def uv(points):
            xy = (np.asarray(points)[:, axes]-center[list(axes)])*scale*[1, -1]
            return np.rint(xy+[column*400+200, 220]).astype(int)
        for points, color in ((measured, (60, 80, 255)), (completed, (255, 190, 70))):
            pixels = uv(points)
            keep = ((pixels[:, 0] >= column*400+5) & (pixels[:, 0] < (column+1)*400-5)
                    & (pixels[:, 1] >= 75) & (pixels[:, 1] < 395))
            pixels = pixels[keep]
            canvas[pixels[:, 1], pixels[:, 0]] = color
        for row in rejections:
            if row.get('tcp_base_m') is not None:
                point = np.array(row['tcp_base_m'])[:3, 3]
                p = uv(point[None])[0]
                if column*400 <= p[0] < (column+1)*400 and 75 <= p[1] < 395:
                    cv2.drawMarker(canvas, tuple(p), (0, 220, 255), cv2.MARKER_TILTED_CROSS, 12)
        cv2.putText(canvas, label+' (base m)', (column*400+10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (230, 230, 230), 1)
        cv2.putText(canvas, 'Red: measured | Blue: fitted / OBB', (column*400+10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (230, 230, 230), 1)
    return canvas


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
             instruction=None, planning_attempted=True, error=None, depths=None, views=(), orbit_diagnostics=(),
             product_id=None, order_id=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        count = len(plans)
        kind = 'observation' if stage == 'pre_grasp_observation' else 'grasp'
        status = 'feasible' if count else 'no_feasible'
        now = datetime.now(timezone.utc)
        variant = (Path(self.args.sam3_checkpoint).name if self.args.model == 'sam3' else
                   self.args.variant or {'sam2': 'sam2.1_small', 'fastsam': 'FastSAM-s'}[self.args.model])
        backend = 'normal' if getattr(self.args, 'normal', False) else self.args.grasp_backend
        planner = {'normal': 'frontal bbox mid-height + 20mm pad insertion + IK (no scene collision checks)',
                   'foundationpose': 'FoundationPose + pointcloud ICP; frontal bounds mid-height + 20mm pad insertion + IK (no scene collision checks)',
                   'mesh': 'registered mesh + JSON center/top grasps, global score + MuJoCo IK/collision'}.get(
                       backend, 'geometric + MuJoCo IK/collision')
        models = dict(grasp={'normal': 'Mask-center frontal heuristic', 'octmae': 'OctMAE', 'geometric': 'Measured geometric completion',
                             'superquadric': 'Superquadric fitting (nonlearned)', 'obb': 'Measured 3D OBB queries',
                             'mesh': 'Mesh-library registration (product_scan_3d)',
                             'foundationpose': 'FoundationPose + measured pointcloud ICP'}.get(
                          backend, 'DINOv3'), grasp_backend=backend,
                      segmentation=self.args.model, segmentation_variant=variant, robot=ROBOT_MODEL,
                      robot_collision_model=str(ROBOT), planner=planner)
        slug = re.sub(r'[^A-Za-z0-9_-]+', '-', f'{self.args.model}_{backend}_{ROBOT_MODEL}')
        stem = f'{now:%Y%m%dT%H%M%S_%fZ}_{stage}_{status}_{slug}_{uuid4().hex[:8]}'
        files = {kind: str(self.directory/(stem+suffix)) for kind, suffix in
                 (('rgb', '_rgb.png'), ('overlay', '_grasp.png'), ('metadata', '.json'),
                  ('data', '_data.npz'), ('geometry', '_cloud.png'))}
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
        predictions = getattr(engine, 'predictions', {}) if planning_attempted else {}
        summaries = diagnostic_lines(stats, quality)
        rejections = [row for details in quality.values() for query in details.get('queries', [])
                      for row in query['rejections']]
        for prediction in predictions.values():
            fit = getattr(prediction, 'fit', {})
            if fit.get('shape') == 'obb':
                corners, rotation = np.array(fit['obb_corners']), np.array(fit['obb_rotation'])
                for i in range(8):
                    for j in range(i+1, 8):
                        if (abs((corners[i]-corners[j]) @ rotation) > 1e-8).sum() == 1:
                            line(corners[i], corners[j], (255, 255, 0), 1)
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
                  f'Seg: {models["segmentation"]}/{variant} | Grasp: {models["grasp"]} ({backend})',
                  f'Robot: {ROBOT_MODEL} | Planner: {planner}',
                  'Yellow X: unverified grasp proposals | Green: grasp/reach | Cyan: transit | Purple: leave']
        if kind == 'observation':
            header.append('Observation transit only; nominal grasp sketch is NOT an executable grasp yet')
        if error:
            header.append('Error: '+str(error))
        header.extend(summaries)
        header.append('Depth, masks, measured/completed clouds: *_data.npz | 3D views: *_cloud.png')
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
                        diagnostic_summary=summaries, orbit_diagnostics=orbit_diagnostics,
                        grasp_proposals_base_m=proposals, dino_proposals_base_m=proposals, plans=rows, files=files)
        data = dict(rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depths=np.asarray(depths if depths is not None else [depth]),
                    intrinsics=np.asarray(intrinsics), base_camera=base_camera, joints_rad=np.asarray(joints),
                    masks=np.asarray(result.masks) if result is not None else np.empty((0, *depth.shape), bool))
        measured = []
        for index, (label, prediction) in enumerate(predictions.items()):
            cloud = np.asarray(prediction.points)
            data[f'target_{index}_points'] = cloud
            data[f'target_{index}_completed'] = (np.asarray(prediction.completed) if getattr(prediction, 'completed', None)
                                                is not None else np.empty((0, 3)))
            measured.append(cloud)
        metadata['target_cloud_labels'] = list(predictions)
        metadata.update(product_id=product_id, order_id=order_id, object_reports={})
        from vision_project.visualization import save_object_report, slug
        registrations = getattr(engine, 'registrations', {}) if planning_attempted else {}
        for label, prediction in predictions.items():
            registration = registrations.get(label)
            if registration is None and hasattr(prediction, 'mesh_parts'):
                registration = prediction
            plan = next((p for p in plans if p.terms.get('label') == label and p is selected),
                        next((p for p in plans if p.terms.get('label') == label), None))
            folder = self.directory/slug(product_id or instruction)/stem/slug(label)
            try:
                metadata['object_reports'][str(label)] = save_object_report(
                    folder, product_id or instruction, label, prediction, registration, plan,
                    bgr, base_camera, intrinsics, order_id, stage)
                files.setdefault('summary', metadata['object_reports'][str(label)]['summary'])
            except (OSError, ValueError, TypeError, cv2.error) as failure:
                metadata['object_reports'][str(label)] = dict(error=str(failure))
                print(f'Could not save object geometry image ({label}): {failure}', flush=True)
        metadata['view_names'] = [view.name for view in views]
        metadata['view_timestamps'] = [dict(rgb_stamp_ns=view.stamp_ns, depth_stamp_ns=view.depth_stamp_ns)
                                       for view in views]
        for index, view in enumerate(views):
            for key in ('rgb', 'depths', 'mask', 'ownership', 'intrinsics', 'base_camera'):
                data[f'view_{index}_{key}'] = np.asarray(getattr(view, key))
            if view.joints is not None:
                data[f'view_{index}_joints_rad'] = view.joints
        np.savez_compressed(files['data'], **data)
        geometry = cloud_panel(predictions, np.concatenate(measured) if measured else np.empty((0, 3)), rejections)
        if not cv2.imwrite(files['geometry'], geometry):
            raise OSError('OpenCV could not write grasp cloud diagnostic PNG')
        if not cv2.imwrite(files['rgb'], bgr) or not cv2.imwrite(files['overlay'], canvas):
            raise OSError('OpenCV could not write grasp diagnostic PNG files')
        Path(files['metadata']).write_text(json.dumps(json_value(metadata), indent=2, allow_nan=False, ensure_ascii=False),
                                           encoding='utf-8')
        return files
