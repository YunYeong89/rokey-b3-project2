"""Paired centroid benchmark: common close RGB-D/SAM3 masks, four independent estimators.

FoundationPose's accepted frontal mesh-bounds center is a model reference, not GT.
No grasp, gripper, IK search for a grasp, or pick/place execution occurs here.
Only capture moves the observation camera; estimation/evaluation can run offline.
"""
from argparse import Namespace
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from annotations import digest, load_manifest, write_json
from artifacts import dataset_directory, dataset_reference
from backends import create_backend, timed

METHODS = ('foundationpose', 'octmae', 'dino', 'depth_centroid')
DEFINITIONS = dict(
    foundationpose='Registered full-mesh frontal width/height midpoint with registered center depth, before pad insertion',
    octmae='Midpoint of completed geometry 1st/99th percentile bounds (production center query)',
    dino='Highest-mean-heat horizontal section supported by selected DINO heatmap candidates (production query)',
    depth_centroid='Cleaned visible depth frontal-axis box 2nd/98th percentile midpoint, before pad insertion')


def write_csv(path, rows):
    defaults = (['method', 'category', 'target_id', 'product_id', 'step', 'status', 'valid',
                 'x_mm', 'y_mm', 'z_mm', 'reference_valid', 'distance_mm']
                if Path(path).name != 'summary.csv' else
                ['method', 'category', 'target_id', 'product_id', 'attempts', 'valid_estimates',
                 'reference_pairs', 'mean_distance_mm', 'mean_ms'])
    fields = list(dict.fromkeys(defaults + [key for row in rows for key in row]))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def camera_geometry(config):
    from vision_project.robot import CameraGeometry
    return CameraGeometry(np.asarray(config['tcp_to_camera_mm'], float))


class ObservationUnavailable(RuntimeError):
    pass


def frontal_observation(robot, depth, mask, intrinsics, pose, tf, config, label):
    """The pickplace normal/FoundationPose pre-grasp observation, before any pose estimation."""
    from vision_project.grasp import GraspEngine
    from vision_project.perception import create_parser
    from vision_project.robot import task_pose
    options = create_parser().parse_args([])
    # No learned backend is constructed for the observation-only depth plan.
    options.grasp_backend = 'dino'
    options.minimum_depth, options.shelf_normal = config['minimum_depth'], config['shelf_normal']
    options.observation_min_distance = config.get('observation_min_distance', .35)
    options.observation_fill = config.get('observation_fill', .7)
    engine = GraspEngine(options, tf)
    engine.configure(intrinsics, depth.shape, SimpleNamespace(gripper_region=None))
    result = SimpleNamespace(masks=mask[None], scores=np.array([1.]), labels=[label])
    plans = engine.normal_plan(depth, result, intrinsics, pose, np.radians(robot.joints()), observe_only=True)
    plan = engine.best(plans)
    if plan is None:
        raise ObservationUnavailable(f'No frontal observation plan for {label}: {engine.diagnostics}')
    if not plan.terms.get('observation_only') or plan.terms.get('pick_allowed') or len(plan.reach) or len(plan.leave):
        raise RuntimeError('Centroid benchmark requires an observation-only plan')
    robot.validate_plan(engine.tf, plan)
    target = task_pose(robot.forward(plan.pre))
    robot.move_path(plan.pre, config.get('observe_speed', 3.))
    actual, joints = np.asarray(robot.pose(), float), np.asarray(robot.joints(), float)
    error_mm = float(np.max(abs(actual[:3]-target[:3])))
    error_deg = float(np.max(abs(joints-np.degrees(plan.pre))))
    if not np.isfinite([error_mm, error_deg]).all() or error_mm > 3. or error_deg > 1.:
        raise RuntimeError(f'Frontal observation did not reach its target: {error_mm:.1f} mm / {error_deg:.2f} deg')
    center = np.asarray(plan.terms['observed_center_base_m'])
    distance = float(np.linalg.norm(center-tf.base_camera(actual)[:3, 3]))
    print(f'Grasp benchmark frontal observation: {label}, distance {distance:.3f} m, '
          f'tilt {plan.terms["observation_tilt_deg"]:.1f} deg; reached {error_mm:.1f} mm / {error_deg:.2f} deg', flush=True)
    return dict(distance_m=distance, pre_joints_deg=np.degrees(plan.pre).tolist(),
                position_error_mm=error_mm, joint_error_deg=error_deg, terms=plan.terms)


def input_frames(output, acquisition):
    """Iterate every scheduled attempt, including missing/ambiguous target masks."""
    for route in acquisition.get('routes', []):
        for view in route.get('views', []):
            if view['status'] != 'captured':
                continue
            dataset = dataset_directory(output, view)
            manifest = load_manifest(dataset)
            if digest(dataset / 'manifest.json') != view['manifest_sha256']:
                raise ValueError('Close-view manifest changed after target selection')
            for step, frame in enumerate(manifest['frames'], 1):
                for key in ('depth', 'target_mask'):
                    path = (dataset / frame[key]).resolve()
                    if not path.is_relative_to(dataset.resolve()) or digest(path) != frame[key+'_sha256']:
                        raise ValueError(f'Common input changed or escaped the dataset: {frame[key]}')
                yield view, dataset, frame, step


def select_target_masks(view, dataset, manifest, segmentation, anchor, config):
    """Use production inventory surface overlap to avoid pairing adjacent copies of one SKU."""
    from vision_project.inventory_check import InventoryObjects
    tracker = InventoryObjects()
    target_id = tracker.seed(anchor, view['category'])
    tf = camera_geometry(config)
    for step, frame in enumerate(manifest['frames'], 1):
        folder = segmentation / f'step_{step:03d}'
        prediction = json.loads((folder / 'prediction.json').read_text())
        with np.load(folder / 'masks.npz', allow_pickle=False) as saved:
            masks = saved['masks'].copy()
        with np.load(dataset / frame['depth'], allow_pickle=False) as saved:
            depth = saved['depth_m'].copy()
        k = [frame['intrinsics'][key] for key in ('fx', 'fy', 'ppx', 'ppy')]
        matched = []
        for index, (label, mask) in enumerate(zip(prediction['product_ids'], masks)):
            if label != view['product_id']:
                continue
            cloud = InventoryObjects.cloud(tf.mask_to_base(depth, mask, k, frame['tcp_pose_mm_deg']))
            match = tracker.match(cloud)
            if match is not None and match['id'] == target_id:
                matched.append((index, cloud))
        status = 'matched' if len(matched) == 1 else 'not_detected' if not matched else 'ambiguous'
        mask = masks[matched[0][0]] if status == 'matched' else np.zeros(depth.shape, bool)
        target = dataset / Path(frame['rgb']).parent / 'target_mask.npz'
        np.savez_compressed(target, mask=mask)
        Image.fromarray(mask.astype(np.uint8)*255).save(target.with_suffix('.png'))
        frame.update(target_status=status, target_mask=target.relative_to(dataset).as_posix(),
                     target_mask_sha256=digest(target), depth_sha256=digest(dataset / frame['depth']),
                     target_prediction_index=matched[0][0] if status == 'matched' else None)
        if status == 'matched':
            tracker.seed(matched[0][1], view['category'])
    write_json(dataset / 'manifest.json', manifest)
    # Selection metadata is added after segmentation; the inference itself saw the same RGB/depth.
    settings = json.loads((segmentation / 'settings.json').read_text())
    settings['manifest_sha256'] = digest(dataset / 'manifest.json')
    write_json(segmentation / 'settings.json', settings)
    view.update(manifest_sha256=settings['manifest_sha256'],
                matched_frames=sum(frame['target_status'] == 'matched' for frame in manifest['frames']),
                attempted_frames=len(manifest['frames']))


def capture_worker(output):
    import torch
    from hierarchical import CoarseDetector, capture_view, coarse_worker, geometry, make_routes, stage_settings, category_products
    from run import infer_worker, stamp
    config = json.loads((output / 'settings.json').read_text())
    dataset = dataset_directory(output, config)
    manifest = load_manifest(dataset)
    if digest(dataset / 'manifest.json') != config['manifest_sha256']:
        raise ValueError('SCAN manifest changed')
    report = dict(status='running', routes=[], started=stamp(),
                  segmentation='Common SAM3.1 masks for all four centroid methods',
                  matching='Production InventoryObjects bidirectional surface overlap, no model-specific target selection')
    node = executor = robot = camera = None
    try:
        device = config['device']
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        report['device'] = device
        with torch.inference_mode():
            backend = create_backend('sam3.1', config, manifest['products'], device)
            detector = CoarseDetector(backend, config, output / 'categories.json', device, 'sam3.1')
            coarse = output / 'detection/coarse'
            settings = stage_settings(coarse, config, dataset, 'sam3.1', 'coarse',
                                      evaluation_catalog=category_products(detector.catalog))
            prediction, depth, frame = coarse_worker(coarse, dataset, manifest, detector, settings, 'sam3.1', torch)
            report['routes'] = make_routes(prediction, depth, frame, manifest['products'], config)
            write_json(output / 'acquisition.json', report)
            import rclpy
            from rclpy.callback_groups import ReentrantCallbackGroup
            from vision_project.realsense import RosCamera
            from vision_project.robot import ObservationRobot, SCAN_J, spin
            rclpy.init()
            node = rclpy.create_node('grasp_benchmark_capture')
            executor = spin(node)
            robot = ObservationRobot(node, ReentrantCallbackGroup(), config['robot_namespace'],
                                     config['motion_timeout'], configure=False)
            camera, tf = RosCamera(), geometry(config)
            selected_products = set()
            for route in report['routes']:
                route['views'] = []
                if route['status'] != 'observed':
                    continue
                if all(name in selected_products for name in route['requested_products']):
                    route['status'] = 'instance_zero_already_selected'
                    continue
                route['status'] = 'approaching'
                write_json(output / 'acquisition.json', report)
                robot.move(SCAN_J)
                k = [frame['intrinsics'][key] for key in ('fx', 'fy', 'ppx', 'ppy')]
                try:
                    route['distance_m'] = robot.approach(np.asarray(route['corners_base_m']), k, tf, allow_retreat=False)
                except RuntimeError as error:
                    if not str(error).startswith('No controller IK solution'):
                        raise
                    route.update(status='unreachable', error=str(error))
                    write_json(output / 'acquisition.json', report)
                    continue
                category_joints = robot.joints()
                route_id = route.get('view_id', route['category'])
                overview = output / 'detection/categories' / route_id
                overview_data = output / 'inputs/categories' / route_id
                overview_manifest = capture_view(overview_data, route, robot, camera, node,
                                                 dict(config, steps=1), manifest['products'])
                stage_settings(overview, config, overview_data, 'sam3.1', 'fine', steps=1,
                               active_products=route['active_products'])
                if not infer_worker(overview, 'sam3.1', backend, device):
                    raise RuntimeError('Category SAM3 inference failed')
                source = overview_manifest['frames'][0]
                with np.load(overview_data / source['depth'], allow_pickle=False) as saved:
                    category_depth = saved['depth_m'].copy()
                with np.load(overview / 'step_001/masks.npz', allow_pickle=False) as saved:
                    category_masks = saved['masks'].copy()
                    labels = saved['product_ids'].tolist()
                k = [source['intrinsics'][key] for key in ('fx', 'fy', 'ppx', 'ppy')]
                for index, (label, mask) in enumerate(zip(labels, category_masks)):
                    if label not in route['requested_products'] or label in selected_products:
                        continue
                    # Instance 0 is the first confidence-ranked mask for this SKU;
                    # never substitute another instance when its depth/observation fails.
                    selected_products.add(label)
                    anchor = tf.mask_to_base(category_depth, mask, k, source['tcp_pose_mm_deg'])
                    view = dict(category=route['category'], product_id=label, target_id=f'{label}_000',
                                instance_index=0, source_mask_index=index,
                                status='depth_unavailable', category_view_id=route_id)
                    route['views'].append(view)
                    if len(anchor) < 12:
                        continue
                    low, high = np.percentile(anchor, (2, 98), axis=0)
                    view.update(status='approaching', anchor_bounds_base_m=[low.tolist(), high.tolist()])
                    write_json(output / 'acquisition.json', report)
                    robot.move(category_joints)
                    try:
                        view['frontal_observation'] = frontal_observation(
                            robot, category_depth, mask, k, source['tcp_pose_mm_deg'], tf, config, label)
                        view['distance_m'] = view['frontal_observation']['distance_m']
                    except ObservationUnavailable as error:
                        view.update(status='unreachable', error=str(error))
                        continue
                    view.update(status='capturing')
                    view_dataset = output / 'inputs/views' / view['category'] / view['target_id']
                    view['dataset'] = dataset_reference(view_dataset, output)
                    write_json(output / 'acquisition.json', report)
                    sequence = capture_view(view_dataset, route, robot, camera, node, config, manifest['products'])
                    segmentation = output / 'detection/products' / view['category'] / view['target_id']
                    stage_settings(segmentation, config, view_dataset, 'sam3.1', 'fine', active_products=[label])
                    if not infer_worker(segmentation, 'sam3.1', backend, device):
                        raise RuntimeError('Close-view SAM3 inference failed')
                    select_target_masks(view, view_dataset, sequence, segmentation, anchor, config)
                    view['status'] = 'captured'
                    write_json(output / 'acquisition.json', report)
                route.update(status='visited', missing_products=[name for name in route['requested_products'] if name not in selected_products])
                write_json(output / 'acquisition.json', report)
            robot.move(SCAN_J)
        report['status'] = 'completed'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        for route in report['routes']:
            if route['status'] == 'approaching':
                route.update(status='failed', error=report['error'])
            for view in route.get('views', []):
                if view['status'] in ('approaching', 'capturing'):
                    view.update(status='failed', error=report['error'])
        if robot is not None:
            try:
                robot.stop_motion()
            except Exception as stop_error:
                report['stop_error'] = str(stop_error)
        print(f'Grasp capture failed: {report["error"]}', flush=True)
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
    finally:
        if camera is not None:
            camera.close()
        if executor is not None:
            executor.shutdown(timeout_sec=2.)
        if node is not None:
            node.destroy_node()
            rclpy.try_shutdown()
        report['finished'] = stamp()
        write_json(output / 'acquisition.json', report)
    return report['status'] == 'completed'


def read_input(dataset, frame, config):
    for key, sha in (('rgb', 'rgb_sha256'), ('depth', 'depth_sha256'), ('target_mask', 'target_mask_sha256')):
        if digest(dataset / frame[key]) != frame[sha]:
            raise ValueError(f'Common input changed: {frame[key]}')
    rgb = np.asarray(Image.open(dataset / frame['rgb']).convert('RGB'))
    with np.load(dataset / frame['depth'], allow_pickle=False) as saved:
        depth = saved['depth_m'].copy()
    with np.load(dataset / frame['target_mask'], allow_pickle=False) as saved:
        mask = saved['mask'].copy()
    if mask.shape != depth.shape or mask.shape != rgb.shape[:2] or mask.dtype != bool:
        raise ValueError('RGB/depth/target mask dimensions or mask dtype disagree')
    from vision_project.grasp import main_surface
    tf = camera_geometry(config)
    k = np.asarray([frame['intrinsics'][key] for key in ('fx', 'fy', 'ppx', 'ppy')])
    valid = mask & np.isfinite(depth) & (depth >= config['minimum_depth']) & (depth > 0)
    surface = main_surface(depth, valid) if valid.any() else valid
    points = tf.mask_to_base(depth, surface, k, frame['tcp_pose_mm_deg'])
    return dict(rgb=rgb, depth=depth, mask=mask, points=points, intrinsics=k,
                camera=tf.base_camera(frame['tcp_pose_mm_deg']))


def load_estimator(method, config, device):
    from vision_project.model_loader import load_affordance, load_completion, load_foundationpose
    if method == 'octmae':
        return load_completion().CompletionPipeline(Namespace(device=device, camera=np.zeros(3)))
    if method == 'dino':
        return load_affordance().AffordancePipeline(Namespace(device=device, voxel=.0055,
                                     camera=np.zeros(3), top_k=30, spacing=.02))
    if method == 'foundationpose':
        from vision_project.mesh_grasp import FoundationPosePipeline
        pipeline = FoundationPosePipeline(Path(config['mesh_grasp_config']), device)
        pipeline.all_assets = tuple(pipeline.assets)
        pipeline.estimator = load_foundationpose().FoundationPose(device=device, iterations=3)
        return pipeline
    return None


def estimate(method, estimator, sample, config):
    """Reuse production geometry without constructing a robot/IK planner."""
    from vision_project.grasp import axis_box, frontal_center
    cloud, camera = sample['points'], sample['camera']
    if len(cloud) < 12:
        raise ValueError('Fewer than 12 usable target depth points')
    inward = -np.asarray(config['shelf_normal'], float)
    inward[2] = 0
    inward /= np.linalg.norm(inward)
    extras, model, heat_points, heat, candidates = {}, np.empty((0, 3)), np.empty((0, 3)), np.empty(0), []
    valid = True
    if method == 'depth_centroid':
        center, height = axis_box(cloud, inward)
        extras.update(height_bounds_m=list(height), measured_mean_base_m=cloud.mean(0).tolist())
    else:
        if method == 'foundationpose' and sample.get('product_id'):
            label = sample['product_id']
            keys = {key for key, item in estimator.config['objects'].items() if label in item.get('products', [])}
            estimator.assets = [asset for asset in estimator.all_assets if asset.key in keys]
            if not estimator.assets:
                raise ValueError(f'No FoundationPose mesh configured for {label}; global mesh search disabled')
        estimator.processor.camera = camera[:3, 3]
        estimator.view = (sample['rgb'], sample['mask'], sample['intrinsics'], camera)
        if method in ('foundationpose', 'octmae'):
            estimator.depths, estimator.ownership = [sample['depth']], sample['mask']
        result = estimator(cloud)
        if method == 'foundationpose':
            vertices = np.concatenate([v for v, _ in result.mesh_parts])
            center = frontal_center(vertices, result.object_pose[:3, 3].copy(), inward)
            valid = bool(result.fit['registration_accepted'])
            model = result.model_points
            extras.update(registration=result.fit, registered_object_center_base_m=result.object_pose[:3, 3].tolist(),
                          selected_asset=result.asset.key, registration_accepted=valid)
        elif method == 'octmae':
            center, model = np.asarray(result.fit['center']), result.completed
            candidates = [dict(point_base_m=row.point.tolist(), mode=row.mode) for row in result.centroids]
            extras.update(completion=result.fit)
        else:
            from vision_project.planning import grasp_centroids, SPACING, UP
            heat_points = np.asarray(result.points, float)
            heat = 1/(1+np.exp(-np.asarray(result.affordance, float)))
            sections = grasp_centroids(cloud, camera[:3, 3], heat_points, heat, axis=UP)
            levels = heat_points[result.grasps] @ UP
            sections = sorted((row for row in sections if np.any(abs(levels-row.point@UP) <= SPACING/2)),
                              key=lambda row: -row.heat)
            candidates = [dict(point_base_m=row.point.tolist(), heat=row.heat, shape=row.shape, size_m=row.size) for row in sections]
            if not candidates:
                raise ValueError('No DINO heatmap-supported grasp section')
            center = np.asarray(candidates[0]['point_base_m'])
            extras.update(peak_surface_point_base_m=heat_points[int(heat.argmax())].tolist(),
                          heat_weighted_surface_center_base_m=np.average(heat_points, axis=0, weights=heat).tolist())
    center = np.asarray(center, float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('Estimator returned a non-finite centroid')
    return dict(centroid_base_mm=(center*1000).tolist(), valid=valid,
                status='accepted' if valid else 'registration_rejected', definition=DEFINITIONS[method],
                candidates=candidates, **extras), dict(model_base_m=np.asarray(model), heat_points_base_m=heat_points, heat=heat)


def project(points, sample):
    points = np.asarray(points, float).reshape(-1, 3)
    local = (points-sample['camera'][:3, 3]) @ sample['camera'][:3, :3]
    pixels = np.full((len(local), 2), np.nan)
    keep = np.isfinite(local).all(1) & (local[:, 2] > .001)
    pixels[keep] = local[keep, :2]/local[keep, 2:] * sample['intrinsics'][:2] + sample['intrinsics'][2:]
    return pixels


def save_images(folder, method, row, sample, arrays):
    """All raster/NPZ writes happen after the estimator timer has stopped."""
    import cv2
    from vision_project.visualization import geometry_views
    folder.mkdir(parents=True, exist_ok=True)
    image = (sample['rgb'][:, :, ::-1].copy() if sample is not None else np.full((480, 640, 3), 24, np.uint8))
    if sample is not None:
        contours, _ = cv2.findContours(sample['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (80, 220, 80), 1)
    def annotated(base, message):
        canvas = np.zeros((base.shape[0]+70, base.shape[1], 3), np.uint8)
        canvas[:base.shape[0]] = base
        lines = [f'{method} | {row["status"]} | {row["product_id"]} | step {row["step"]:03d}', message]
        for index, text in enumerate(lines):
            cv2.putText(canvas, text[:125], (6, base.shape[0]+24+index*23), cv2.FONT_HERSHEY_SIMPLEX, .43,
                        (220, 230, 240), 1, cv2.LINE_AA)
        return canvas
    center = row.get('centroid_base_mm')
    message = 'Base XYZ mm: '+', '.join(f'{number:.2f}' for number in center) if center is not None else row.get('error', 'Target mask unavailable')
    markers = [('centroid', np.asarray(center)/1000)] if center is not None else []
    def mark_centroid(base):
        if markers and sample is not None:
            p = project([markers[0][1]], sample)[0]
            if np.isfinite(p).all() and (p >= 0).all() and (p < base.shape[1::-1]).all():
                cv2.drawMarker(base, tuple(np.floor(p).astype(int)), (220, 90, 240), cv2.MARKER_CROSS, 18, 2)
        return base
    mark_centroid(image)
    images = dict(centroid=annotated(image, message))
    cloud = sample['points'] if sample is not None else np.empty((0, 3))
    model = arrays.get('model_base_m', np.empty((0, 3)))
    images['geometry'] = geometry_views(cloud, model, [], markers)
    if method == 'foundationpose':
        # The pair shares the same RGB, mask and centroid marker. Only the mesh layer differs.
        images['unregistered'] = annotated(image.copy(), message+' | mesh hidden')
        registered = image.copy()
        if sample is not None and len(model):
            xy = project(model[::max(1, len(model)//15000)], sample)
            keep = np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy < image.shape[1::-1]).all(1)
            pixels = np.floor(xy[keep]).astype(int)
            layer = registered.copy()
            layer[pixels[:, 1], pixels[:, 0]] = (255, 180, 50)
            registered = cv2.addWeighted(registered, .3, layer, .7, 0)
        images['registered'] = annotated(mark_centroid(registered), message+' | mesh shown')
    elif method == 'dino':
        heatmap = image.copy()
        points, heat = arrays.get('heat_points_base_m', np.empty((0, 3))), arrays.get('heat', np.empty(0))
        if sample is not None and len(points):
            xy = project(points, sample)
            keep = np.isfinite(xy).all(1) & (xy >= 0).all(1) & (xy < image.shape[1::-1]).all(1)
            pixels = np.floor(xy[keep]).astype(int)
            colors = cv2.applyColorMap(np.uint8(np.clip(heat[keep], 0, 1)*255)[:, None], cv2.COLORMAP_TURBO)[:, 0]
            for pixel, color in zip(pixels, colors):
                cv2.circle(heatmap, tuple(pixel), 2, color.tolist(), -1)
        images['heatmap'] = annotated(mark_centroid(heatmap), message+' | heat 0..1 (blue to red)')
    elif method == 'octmae':
        images['completion'] = images['geometry']
    artifacts = {}
    for name, raster in images.items():
        filename = name+'.png'
        if not cv2.imwrite(str(folder / filename), raster):
            raise OSError(f'Could not save {folder / filename}')
        artifacts[name] = filename
    np.savez_compressed(folder / 'geometry.npz', measured_base_m=cloud, **arrays)
    artifacts['data'] = 'geometry.npz'
    return artifacts


def method_worker(output, method):
    import torch
    from run import stamp
    config = json.loads((output / 'settings.json').read_text())
    acquisition = json.loads((output / 'acquisition.json').read_text())
    folder = output / method
    folder.mkdir()
    report = dict(method=method, status='running', started=stamp(), attempts=0,
                  definition=DEFINITIONS[method], results=[], warmup_requests=config['warmup'])
    device = config['device']
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    report['device'] = device
    config['mesh_grasp_config'] = str(output / config['mesh_grasp_config'])
    load_error, estimator, warmed = None, None, False
    try:
        with torch.inference_mode():
            frames = list(input_frames(output, acquisition))
            try:
                if frames:
                    estimator, report['load_ms'] = timed(torch, device, lambda: load_estimator(method, config, device))
            except Exception as error:
                load_error = f'{type(error).__name__}: {error}'
                report['load_error'] = load_error
                print(f'{method} unavailable: {load_error}', flush=True)
            for view, dataset, frame, step in frames:
                destination = folder / view['category'] / view['target_id'] / f'step_{step:03d}'
                row = dict(method=method, category=view['category'], target_id=view['target_id'],
                    product_id=view['product_id'], step=step, frame_id=frame['id'],
                    rgb_sha256=frame['rgb_sha256'], depth_sha256=frame['depth_sha256'],
                    target_mask_sha256=frame['target_mask_sha256'], source_dataset=dataset_reference(dataset, output),
                    centroid_base_mm=None, valid=False, status=frame['target_status'], inference_ms=None,
                    definition=DEFINITIONS[method])
                sample, arrays = None, {}
                try:
                    sample = read_input(dataset, frame, config)
                    sample['product_id'] = view['product_id']
                    if frame['target_status'] == 'matched':
                        if load_error:
                            row.update(status='model_unavailable', error=load_error)
                        else:
                            def request():
                                try:
                                    return estimate(method, estimator, sample, config)
                                except Exception as error:
                                    return dict(status='failed', valid=False, centroid_base_mm=None,
                                                error=f'{type(error).__name__}: {error}'), {}
                            if not warmed:
                                for _ in range(config['warmup']):
                                    request()
                                warmed = True
                            (prediction, arrays), elapsed = timed(torch, device, request)
                            row.update(prediction, inference_ms=elapsed)
                except Exception as error:
                    row.update(status='input_failed', error=f'{type(error).__name__}: {error}')
                row['artifacts'] = save_images(destination, method, row, sample, arrays)
                write_json(destination / 'centroid.json', row)
                report['results'].append((destination / 'centroid.json').relative_to(folder).as_posix())
                report['attempts'] += 1
                print(f'{method} {view["target_id"]} {step}/{config["steps"]}: {row["status"]}', flush=True)
        report['status'] = 'failed' if load_error else 'completed'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        print(f'{method} estimation failed: {report["error"]}', flush=True)
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
    finally:
        report['finished'] = stamp()
        write_json(folder / 'model.json', report)
    return report['status'] == 'completed'


def difference(row, reference):
    """A rejected FoundationPose candidate is never replaced by the depth fallback reference."""
    if not row.get('valid') or not reference.get('valid'):
        return dict(reference_valid=bool(reference.get('valid')), delta_x_mm=None, delta_y_mm=None,
                    delta_z_mm=None, distance_mm=None)
    delta = np.asarray(row['centroid_base_mm']) - np.asarray(reference['centroid_base_mm'])
    return dict(reference_valid=True, delta_x_mm=float(delta[0]), delta_y_mm=float(delta[1]),
                delta_z_mm=float(delta[2]), distance_mm=float(np.linalg.norm(delta)))


def summarize(output):
    import cv2
    from run import distribution, stamp
    config = json.loads((output / 'settings.json').read_text())
    acquisition_path = output / 'acquisition.json'
    acquisition = json.loads(acquisition_path.read_text()) if acquisition_path.is_file() else dict(
        status='failed', routes=[], error='No acquisition report')
    rows, groups, failures = [], {}, []
    reports = {}
    for method in METHODS:
        model_path = output / method / 'model.json'
        reports[method] = json.loads(model_path.read_text()) if model_path.is_file() else dict(status='not_run')
    for view, dataset, frame, step in input_frames(output, acquisition):
        per_frame, panels = {}, []
        common = dict(category=view['category'], target_id=view['target_id'], product_id=view['product_id'], step=step,
                      frame_id=frame['id'], rgb_sha256=frame['rgb_sha256'], depth_sha256=frame['depth_sha256'],
                      target_mask_sha256=frame['target_mask_sha256'])
        for method in METHODS:
            path = output / method / view['category'] / view['target_id'] / f'step_{step:03d}' / 'centroid.json'
            if not path.is_file():
                failures.append(str(path.relative_to(output)))
            row = json.loads(path.read_text()) if path.is_file() else dict(
                **common, method=method, status='not_run', valid=False, centroid_base_mm=None, inference_ms=None)
            if any(row.get(key) != value for key, value in common.items()):
                raise ValueError('Centroid results do not refer to identical RGB-D, mask, target and step')
            if path.is_file() and row.get('artifacts') and any(not (path.parent / filename).is_file()
                    for filename in row['artifacts'].values()):
                row = dict(row, valid=False, status='artifact_missing')
                failures.append(str(path.relative_to(output)))
            per_frame[method] = row
            image = cv2.imread(str(path.with_name('centroid.png'))) if path.is_file() else None
            if image is None:
                image = np.full((550, 640, 3), 24, np.uint8)
                cv2.putText(image, method+' | '+row['status'], (10, 40), cv2.FONT_HERSHEY_SIMPLEX, .6, (220, 220, 220), 1)
            panels.append(image)
        reference = per_frame['foundationpose']
        comparisons = []
        for panel_index, (method, row) in enumerate(per_frame.items()):
            metric = difference(row, reference)
            point = row['centroid_base_mm'] or [None]*3
            reference_point = reference['centroid_base_mm'] if reference.get('valid') else [None]*3
            flat = dict(**common, method=method, status=row['status'], valid=row['valid'],
                        x_mm=point[0], y_mm=point[1], z_mm=point[2],
                        reference_x_mm=reference_point[0], reference_y_mm=reference_point[1], reference_z_mm=reference_point[2],
                        inference_ms=row['inference_ms'], **metric)
            rows.append(flat)
            comparisons.append(flat)
            groups.setdefault((method, view['category'], view['target_id'], view['product_id']), []).append(flat)
            caption = f'Distance to FP: {metric["distance_mm"]:.2f} mm' if metric['distance_mm'] is not None else 'Distance to FP: unavailable'
            cv2.putText(panels[panel_index], caption, (6, panels[panel_index].shape[0]-5),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (70, 220, 255), 1, cv2.LINE_AA)
        destination = output / 'comparisons' / view['category'] / view['target_id'] / f'step_{step:03d}'
        destination.mkdir(parents=True, exist_ok=True)
        write_json(destination / 'comparison.json', dict(reference_method='foundationpose',
            interpretation='Euclidean discrepancy from an accepted model registration; not measured GT error', methods=comparisons))
        # Preserve each full panel's aspect ratio; resize all to the common source image size.
        h, w = panels[0].shape[:2]
        panels = [cv2.resize(panel, (w, h)) for panel in panels]
        montage = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        if not cv2.imwrite(str(destination / 'comparison.png'), montage):
            raise OSError('Could not save centroid comparison montage')
    summaries = []
    for (method, category, target, product_id), selected in groups.items():
        distances = [row['distance_mm'] for row in selected if row['distance_mm'] is not None]
        elapsed = [row['inference_ms'] for row in selected if row['inference_ms'] is not None]
        summary = dict(method=method, category=category, target_id=target, product_id=product_id,
            attempts=len(selected), valid_estimates=sum(row['valid'] for row in selected),
            reference_pairs=len(distances), unavailable_reference=sum(not row['reference_valid'] for row in selected),
            mean_distance_mm=float(np.mean(distances)) if distances else None,
            median_distance_mm=float(np.median(distances)) if distances else None,
            p95_distance_mm=float(np.percentile(distances, 95)) if distances else None,
            max_distance_mm=max(distances) if distances else None, **distribution(elapsed),
            status_counts={status: sum(row['status'] == status for row in selected) for status in sorted({row['status'] for row in selected})})
        summaries.append(summary)
        target_folder = output / method / category / target
        target_folder.mkdir(parents=True, exist_ok=True)
        write_json(target_folder / 'summary.json', summary)
        write_csv(target_folder / 'centroids.csv', selected)
    for method in METHODS:
        folder = output / method
        folder.mkdir(exist_ok=True)
        selected = [row for row in rows if row['method'] == method]
        selected_summary = [row for row in summaries if row['method'] == method]
        write_csv(folder / 'centroids.csv', selected)
        write_csv(folder / 'summary.csv', [dict(row, status_counts=json.dumps(row['status_counts'])) for row in selected_summary])
        write_json(folder / 'summary.json', dict(model=reports[method], targets=selected_summary))
    write_csv(output / 'centroids.csv', rows)
    write_csv(output / 'distances.csv', [row for row in rows if row['method'] != 'foundationpose'])
    write_csv(output / 'summary.csv', [dict(row, status_counts=json.dumps(row['status_counts'])) for row in summaries])
    report = dict(schema='vision_project_grasp_centroid_v1', updated=stamp(), reference='foundationpose',
        reference_definition=DEFINITIONS['foundationpose'], definitions=DEFINITIONS, units='mm', frame='robot_base',
        acquisition=acquisition, models=reports, targets=summaries, artifact_failures=failures,
        interpretation='Discrepancy from accepted FoundationPose frontal center, not absolute accuracy against human GT',
        missing_reference='Rejected/failed registration yields null distances; depth fallback is never substituted',
        timing='Independent method request on shared cleaned points/RGB-D/mask; excludes loading, warmup, input preprocessing and all I/O')
    write_json(output / 'summary.json', report)
    print(f'Saved grasp centroid benchmark: {output}', flush=True)
    return acquisition['status'] == 'completed' and not failures and all(row['status'] == 'completed' for row in reports.values())
