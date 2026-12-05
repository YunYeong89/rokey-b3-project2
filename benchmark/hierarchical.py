"""Model-specific upper detection -> physical category approach -> unchanged fine detection.

All four proposal models pass through the same production DINOv3 grouping and
DinoClipHierarchy upper-category classifier. Lower detection keeps the flat
benchmark's native SAM3 / internal-CLIP FastSAM / SAM2+CLIP implementations.
GT is only read by evaluation, never by routing, movement or inference.
"""
from itertools import product
import json
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image

from annotations import digest, load_manifest, write_json, read_rgb
from artifacts import dataset_directory, dataset_reference, save_step
from backends import Sam31, create_backend, suppress, timed
from scoring import rates


def category_catalog(path):
    source = json.loads(Path(path).read_text())
    rows = [{key: row[key] for key in ('id', 'label', 'language_prompts', 'sam3_prompts')}
            for row in source['categories']]
    if len({row['label'] for row in rows}) != len(rows) or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Upper-category IDs and labels must be unique')
    if not rows or any(not re.fullmatch(r'[A-Za-z0-9_-]+', row['label']) or
                       row['label'] == 'unknown' or not isinstance(row['id'], int) or not 0 <= row['id'] < 100 or
                       any(not row[key] or any(not isinstance(text, str) or not text.strip() for text in row[key])
                           for key in ('sam3_prompts', 'language_prompts')) for row in rows):
        raise ValueError('Upper categories require safe labels, IDs below 100 and nonempty text prompts')
    return dict(categories=rows)


def category_products(catalog):
    return {**{row['label']: dict(name=row['label'], sam3_prompts=row['sam3_prompts'])
               for row in catalog['categories']}, 'unknown': dict(name='unknown', sam3_prompts=['unknown object'])}


def geometry(config):
    from vision_project.robot import CameraGeometry
    return CameraGeometry(np.asarray(config['tcp_to_camera_mm'], float))


def region_membership(mask, depth, intrinsics, pose, region, tf):
    k = [intrinsics[key] for key in ('fx', 'fy', 'ppx', 'ppy')]
    points = tf.mask_to_base(depth, mask, k, pose)
    if not len(points):
        return None
    low, high = np.asarray(region, float)
    return bool(((points >= low) & (points <= high)).all(1).mean() >= .5)


def infer_in_region(backend, rgb, depth, frame, config, torch, device):
    from backends import infer
    tf = geometry(config)
    def request():
        prediction = infer(backend, rgb, config, torch, device)
        def filter_masks():
            return [index for index, mask in enumerate(prediction['masks']) if region_membership(mask, depth,
                frame['intrinsics'], frame['tcp_pose_mm_deg'], frame['region_base_m'], tf) is True]
        keep, region_ms = timed(torch, device, filter_masks)
        prediction['masks'] = prediction['masks'][keep]
        prediction['scores'] = prediction['scores'][keep]
        prediction['product_ids'] = [prediction['product_ids'][index] for index in keep]
        prediction['region_filter_ms'] = region_ms
        return prediction
    prediction, elapsed = timed(torch, device, request)
    prediction['inference_ms'] = elapsed
    return prediction


def evaluation_truth(frame, labels, objects, dataset, manifest, config):
    """Upper GT is derived from human SKU masks; close-view GT is restricted to the measured 3D ROI."""
    if config.get('evaluation_stage') == 'coarse':
        return labels, [dict(obj, product_id=manifest['products'][obj['product_id']]['category']) for obj in objects], []
    if 'region_base_m' not in frame:
        return labels, objects, []
    with np.load(Path(dataset) / frame['depth'], allow_pickle=False) as saved:
        depth = saved['depth_m']
    tf, selected, excluded = geometry(config), [], []
    scoped = labels.copy()
    for obj in objects:
        inside = region_membership(labels == obj['id'], depth, frame['intrinsics'], frame['tcp_pose_mm_deg'],
                                   frame['region_base_m'], tf)
        if inside is True:
            selected.append(obj)
        else:
            scoped[labels == obj['id']] = 0
            excluded.append(dict(instance_id=obj['id'], product_id=obj['product_id'],
                                 reason='outside_region' if inside is False else 'depth_unavailable'))
    return scoped, selected, excluded


class CoarseDetector:
    def __init__(self, backend, config, catalog_path, device, model):
        from vision_project.model_loader import load_grasp_clustering
        load_grasp_clustering()  # establishes the production DINO/CLIP import paths
        from group import DinoEmbedder, InstanceGrouper
        from instruction import ClipSelector
        from vision_project.hierarchy import DinoClipHierarchy
        self.backend, self.config, self.device, self.model = backend, config, device, model
        self.embedder = DinoEmbedder(config['dino_size'], device)
        self.selector = ClipSelector(config['coarse_clip_model'], device)
        self.grouper_type = InstanceGrouper
        self.hierarchy = DinoClipHierarchy(self.selector, config['coarse_sim'], None, catalog_path,
                                          config['coarse_min_score'], config['coarse_margin'])
        self.catalog = self.hierarchy.catalog
        self.names = {row['id']: row['label'] for row in self.catalog['categories']}

    def detect(self, rgb, depth, torch):
        from vision_project.perception import boxes_of
        def proposals():
            if isinstance(self.backend, Sam31):
                detector = self.backend.model
                detector._image_key = detector._state = None
                detector._predictions.clear()
                prompts = [prompt for row in self.catalog['categories'] for prompt in row['sam3_prompts']]
                found = detector.detect(rgb, prompts)
                raw, native_scores = found.masks, found.scores
            else:
                raw, native_scores = self.backend.proposals(rgb), None
            raw = raw & ~((depth > 0) & (depth < self.config['minimum_depth']))
            area = raw.mean((1, 2))
            raw_keep = np.flatnonzero((area > self.config['min_mask_area']) & (area < self.config['max_mask_area']))
            masks = raw[raw_keep]
            scores = (native_scores[raw_keep] if native_scores is not None else masks.sum((1, 2)))
            keep = suppress(masks, scores, self.config['mask_nms_iou'])
            return len(raw), masks[keep], boxes_of(masks[keep])
        def request():
            (raw_count, masks, boxes), segmentation_ms = timed(torch, self.device, proposals)
            def features():
                return (np.concatenate([self.embedder(rgb, masks[start:start+16], boxes[start:start+16])
                        for start in range(0, len(masks), 16)]) if len(masks) else np.empty((0, 384)))
            vectors, dino_ms = timed(torch, self.device, features)
            def classify():
                groups = self.grouper_type(self.config['coarse_sim'])(vectors) if len(vectors) else np.empty(0, int)
                return self.hierarchy.classify(rgb, masks, boxes, groups)
            (parents, groups, scores), clip_ms = timed(torch, self.device, classify)
            return dict(masks=masks, scores=scores,
                product_ids=[self.names.get(int(parent), 'unknown') for parent in parents],
                groups=groups.tolist(), raw_masks=raw_count, segmentation_ms=segmentation_ms,
                dino_ms=dino_ms, clip_ms=clip_ms, postprocess_ms=0.,
                grouping=dict(self.hierarchy.metadata, proposal_model=self.model))
        result, elapsed = timed(torch, self.device, request)
        result['inference_ms'] = elapsed
        return result


def make_routes(prediction, depth, frame, products, config):
    from vision_project.perception import category_region
    from vision_project.inventory_check import MARGIN, REAR
    tf = geometry(config)
    k = [frame['intrinsics'][key] for key in ('fx', 'fy', 'ppx', 'ppy')]
    away = tf.base_camera(frame['tcp_pose_mm_deg'])[:3, 2]
    clouds, bounds = {}, {}
    for label, mask in zip(prediction['product_ids'], prediction['masks']):
        if label == 'unknown':
            continue
        import cv2
        core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        points = tf.mask_to_base(depth, core, k, frame['tcp_pose_mm_deg'])
        if not len(points):
            continue
        low, high = np.percentile(points, (2, 98), axis=0)
        bounds.setdefault(label, []).append(np.array(list(product(*zip(low, high)))))
        clouds.setdefault(label, []).append(points[::max(1, int(np.ceil(len(points)/1000)))])
    from vision_project.robot import approach_view
    camera = tf.base_camera(frame['tcp_pose_mm_deg'])
    def partition(instances):
        corners = np.concatenate(instances)
        desired, center = approach_view(corners, camera, k)
        required = float(np.linalg.norm(center-desired[:3, 3]))
        current = float(np.linalg.norm(center-camera[:3, 3]))
        if required > current+1e-6 and len(instances) > 1:
            centers = np.array([row.mean(0) for row in instances])
            order = np.argsort(centers[:, np.ptp(centers, axis=0).argmax()], kind='stable')
            middle = len(order)//2
            return partition([instances[i] for i in order[:middle]])+partition([instances[i] for i in order[middle:]])
        return [(corners, required, current)]
    routes = []
    for category in dict.fromkeys(row['category'] for row in products.values()):
        requested = [name for name, row in products.items() if row['category'] == category]
        if category not in bounds:
            routes.append(dict(category=category, view_id=category, requested_products=requested,
                               status='depth_unavailable' if category in prediction['product_ids'] else 'not_observed'))
            continue
        sections = partition(bounds[category])
        for index, (corners, required, current) in enumerate(sections, 1):
            region = np.asarray(category_region(corners, away, MARGIN, REAR))
            competing = {category}
            for other, samples in clouds.items():
                if any(((points >= region[0]) & (points <= region[1])).all(1).mean() >= .5 for points in samples):
                    competing.add(other)
            route = dict(category=category, requested_products=requested,
                view_id=category if len(sections) == 1 else f'{category}_{index:03d}',
                status='observed' if required <= current+1e-6 else 'framing_unreachable',
                scan_distance_m=current, preferred_distance_m=required,
                corners_base_m=corners.tolist(), region_base_m=region.tolist(),
                competing_categories=sorted(competing),
                active_products=[name for name, row in products.items() if row['category'] in competing])
            if route['status'] == 'framing_unreachable':
                route['error'] = f'Framing requires {required:.3f} m but current distance is {current:.3f} m; retreat disabled'
            routes.append(route)
    return routes


def stage_settings(destination, root_config, dataset, model, stage, **extra):
    destination.mkdir(parents=True, exist_ok=True)
    config = dict(root_config, model_subdirectory=False, evaluation_stage=stage,
                  models=[model], dataset=dataset_reference(dataset, destination),
                  manifest_sha256=digest(dataset / 'manifest.json'), **extra)
    write_json(destination / 'settings.json', config)
    return config


def coarse_worker(destination, dataset, manifest, detector, config, model, torch):
    from run import stamp
    catalog = category_products(detector.catalog)
    report = dict(model=model, status='running', frames=[], backend=dict(
        proposal_model=model, upper_classifier='Production DINOv3 grouping + CLIP'), created=stamp())
    latest = None
    try:
        frames = manifest['frames'][:config['steps']]
        for step, frame in enumerate(frames, 1):
            rgb = read_rgb(dataset, frame)
            with np.load(dataset / frame['depth'], allow_pickle=False) as saved:
                depth = saved['depth_m'].copy()
            if step == 1:
                for _ in range(config['warmup']):
                    detector.detect(rgb, depth, torch)
            prediction = detector.detect(rgb, depth, torch)
            latest = prediction, depth, frame
            folder = destination / f'step_{step:03d}'
            labels = prediction['product_ids']
            artifacts = {}
            if config.get('scan_images_saved', True):
                artifacts = save_step(folder, rgb, prediction['masks'], labels, prediction['scores'],
                                      frame, model, step, catalog, dataset / frame['rgb'])
            else:
                folder.mkdir()
            row = {key: value for key, value in prediction.items() if key not in ('masks', 'scores')}
            row.update(model=model, frame_id=frame['id'], step=step, stamp_ns=frame['stamp_ns'],
                       rgb_sha256=frame['rgb_sha256'], scores=prediction['scores'].tolist(),
                       predicted_count=len(labels), artifacts=artifacts,
                       counts={key: labels.count(key) for key in catalog})
            write_json(folder / 'prediction.json', row)
            report['frames'].append(frame['id'])
            print(f'{model} coarse {step}/{len(frames)}: masks={len(labels)}, '
                  f'inference={prediction["inference_ms"]:.1f} ms', flush=True)
        report['status'] = 'completed'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        write_json(destination / 'model.json', report)
    return latest


def summarize_coarse(destination):
    """Retain upper detection metadata/timings without depending on discarded SCAN pixels."""
    from run import distribution, write_csv, stamp
    config = json.loads((destination / 'settings.json').read_text())
    name = config['models'][0]
    model_path = destination / 'model.json'
    model = json.loads(model_path.read_text()) if model_path.exists() else dict(status='failed', frames=[], error='No worker report')
    rows = [json.loads(path.read_text()) for path in sorted(destination.glob('step_*/prediction.json'))]
    if len(rows) != config['steps']:
        model = dict(model, status='failed', error='Incomplete SCAN inference metadata')
    timings = [{key: row[key] for key in ('model', 'frame_id', 'step', 'inference_ms', 'segmentation_ms',
                'dino_ms', 'clip_ms', 'postprocess_ms', 'raw_masks') if key in row} for row in rows]
    summary = dict(model=name, status=model['status'], measured_frames=len(rows), evaluated_frames=0,
        timing=distribution([row['inference_ms'] for row in rows]), instance_metrics=None, products={},
        missed_instances=[], excluded_gt=[], backend=model.get('backend'), error=model.get('error'),
        scoring='SCAN images are not retained; only close-view masks are evaluated')
    write_json(destination / 'model_summary.json', summary)
    write_json(destination / 'summary.json', dict(updated=stamp(), scan_images_saved=False,
        missing_gt=['scan_images_not_saved'], models=[summary]))
    write_csv(destination / 'timings.csv', timings)
    write_csv(destination / 'frames.csv', [])
    write_csv(destination / 'products.csv', [])
    write_csv(destination / 'summary.csv', [dict(model=name, status=model['status'], measured_frames=len(rows),
                                               evaluated_frames=0, **summary['timing'])])
    return model['status'] == 'completed'


def capture_view(dataset, route, robot, camera, node, config, products):
    """Record a new, stationary RGB-D sequence at this model's actual category view."""
    from run import stamp
    dataset.mkdir(parents=True)
    joints = robot.joints()
    manifest = dict(schema='vision_project_scan_benchmark_v1', stage='category_close_view', created=stamp(),
                    products=products, category=route['category'], tcp_to_camera_mm=config['tcp_to_camera_mm'], frames=[])
    after = node.get_clock().now().nanoseconds + int(config['settle'] * 1e9)
    for step in range(1, config['steps'] + 1):
        deadline = time.monotonic() + config['frame_timeout']
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'No fresh synchronized frame for {route["category"]}')
            try:
                _, exposure, (bgr, depth) = camera.read(timeout=.2)
            except TimeoutError:
                continue
            if exposure >= after and 0 <= node.get_clock().now().nanoseconds - exposure <= 1_000_000_000:
                break
        actual = robot.joints()
        if np.max(np.abs(actual - joints)) > config['pose_tolerance_deg']:
            raise RuntimeError('Robot moved during close-view capture')
        frame_id = f'view_{step:03d}'
        folder = dataset / frame_id
        folder.mkdir()
        Image.fromarray(bgr[:, :, ::-1]).save(folder / 'rgb.png')
        np.savez_compressed(folder / 'depth.npz', depth_m=depth)
        manifest['frames'].append(dict(id=frame_id, rgb=f'{frame_id}/rgb.png', depth=f'{frame_id}/depth.npz',
            rgb_sha256=digest(folder / 'rgb.png'), stamp_ns=int(exposure), depth_stamp_ns=int(camera.depth_stamp_ns),
            intrinsics=dict(camera.intrinsics), joints_at_receipt_deg=actual.tolist(),
            tcp_pose_mm_deg=np.asarray(robot.pose(), dtype=float).tolist(), region_base_m=route['region_base_m'],
            width=bgr.shape[1], height=bgr.shape[0]))
        write_json(dataset / 'manifest.json', manifest)
        after = exposure + max(1, int(config['interval'] * 1e9))
        print(f'Captured {route["category"]} {step}/{config["steps"]}', flush=True)
    return manifest


def model_worker(output, model):
    """One process owns this model, its independent routes and its close-view acquisitions."""
    import torch
    from run import infer_worker, stamp
    config = json.loads((output / 'settings.json').read_text())
    dataset = dataset_directory(output, config)
    manifest = load_manifest(dataset)
    if digest(dataset / 'manifest.json') != config['manifest_sha256']:
        raise ValueError('SCAN manifest changed after session configuration')
    destination = output / model
    destination.mkdir()
    report = dict(model=model, status='running', routes=[], started=stamp(),
                  routing_step=config['steps'], routing_policy='Latest saved SCAN frame, without GT')
    node = executor = camera = robot = None
    try:
        device = config['device']
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        report['device'] = device
        with torch.inference_mode():
            def load_models():
                backend = create_backend(model, config, manifest['products'], device)
                coarse = CoarseDetector(backend, config, output / 'categories.json', device, model)
                return backend, coarse
            (backend, detector), report['load_ms'] = timed(torch, device, load_models)
            coarse_config = stage_settings(destination / 'coarse', config, dataset, model, 'coarse',
                                            evaluation_catalog=category_products(detector.catalog))
            prediction, depth, frame = coarse_worker(destination / 'coarse', dataset, manifest, detector,
                                                     coarse_config, model, torch)
            report['routes'] = make_routes(prediction, depth, frame, manifest['products'], config)
            write_json(destination / 'hierarchy.json', report)
            for route in report['routes']:
                print(f'{model} category view {route["view_id"]}: {route["status"]} '
                      f'{route.get("error", "")}', flush=True)
            if any(route['status'] == 'observed' for route in report['routes']):
                import rclpy
                from rclpy.callback_groups import ReentrantCallbackGroup
                from vision_project.realsense import RosCamera
                from vision_project.robot import ObservationRobot, SCAN_J, spin
                rclpy.init()
                node = rclpy.create_node('hierarchy_benchmark_' + model.replace('.', '_').replace('-', '_'))
                executor = spin(node)
                robot = ObservationRobot(node, ReentrantCallbackGroup(), config['robot_namespace'],
                                         config['motion_timeout'], configure=False)
                camera = RosCamera()
                tf = geometry(config)
                for route in report['routes']:
                    if route['status'] != 'observed':
                        continue
                    route['status'] = 'approaching'
                    write_json(destination / 'hierarchy.json', report)
                    start = time.perf_counter()
                    robot.move(SCAN_J)
                    k = [frame['intrinsics'][key] for key in ('fx', 'fy', 'ppx', 'ppy')]
                    try:
                        distance = robot.approach(np.asarray(route['corners_base_m']), k, tf, allow_retreat=False)
                    except RuntimeError as error:
                        if not str(error).startswith('No controller IK solution'):
                            raise
                        route.update(status='unreachable', error=str(error),
                                     approach_ms=(time.perf_counter() - start) * 1000)
                        write_json(destination / 'hierarchy.json', report)
                        continue
                    route.update(status='capturing', distance_m=distance,
                                 approach_ms=(time.perf_counter() - start) * 1000)
                    view = destination / 'fine' / route.get('view_id', route['category'])
                    view_dataset = view / 'inputs'
                    route['directory'] = view.relative_to(destination).as_posix()
                    write_json(destination / 'hierarchy.json', report)
                    capture_start = time.perf_counter()
                    capture_view(view_dataset, route, robot, camera, node, config, manifest['products'])
                    route['capture_ms'] = (time.perf_counter() - capture_start) * 1000
                    stage_settings(view, config, view_dataset, model, 'fine',
                                   active_products=route['active_products'], category=route['category'], view_id=route.get('view_id', route['category']))
                    route['status'] = 'visited' if infer_worker(view, model, backend, device) else 'inference_failed'
                    write_json(destination / 'hierarchy.json', report)
                robot.move(SCAN_J)
            report['status'] = ('completed' if all(row['status'] != 'inference_failed' for row in report['routes'])
                                else 'failed')
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        for route in report['routes']:
            if route['status'] in ('approaching', 'capturing'):
                route.update(status='failed', error=report['error'])
        if robot is not None:
            try:
                robot.stop_motion()
            except Exception as stop_error:
                report['stop_error'] = str(stop_error)
        print(f'{model} hierarchical benchmark failed: {report["error"]}', flush=True)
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
        write_json(destination / 'hierarchy.json', report)
    return report['status'] == 'completed'


def summarize_session(output, require_truth=False):
    """Keep stage scores separate; missing category routes never become successful zero counts."""
    import csv
    from run import distribution, stamp, summarize, write_csv
    config = json.loads((output / 'settings.json').read_text())
    reports, combined, rows = [], {key: [] for key in ('timings', 'frames', 'products')}, []
    for model in config['models']:
        folder = output / model
        folder.mkdir(exist_ok=True)
        path = folder / 'hierarchy.json'
        hierarchy = json.loads(path.read_text()) if path.is_file() else dict(
            model=model, status='failed', error='No hierarchical worker report', routes=[])
        routes = hierarchy['routes']
        stages = [('coarse', '', folder / 'coarse')]
        stages.extend(('fine', route['category'], folder / route['directory'])
                      for route in routes if 'directory' in route)
        summaries, failures = [], []
        model_tables = {key: [] for key in combined}
        for stage, category, directory in stages:
            if not (directory / 'settings.json').is_file():
                failures.append(f'Missing stage settings: {stage}/{category}')
                continue
            if stage == 'coarse' and config.get('scan_images_saved') is False:
                summarize_coarse(directory)
            else:
                summarize(directory, require_truth)
            evaluation = json.loads((directory / 'summary.json').read_text())
            summary = json.loads((directory / 'model_summary.json').read_text())
            if summary['status'] != 'completed':
                failures.append(f'{stage}/{category}: {summary.get("error")}')
            summaries.append(dict(stage=stage, category=category, directory=directory.relative_to(folder).as_posix(),
                                  missing_gt=evaluation['missing_gt'], **summary))
            for kind in combined:
                with (directory / (kind + '.csv')).open(newline='') as stream:
                    model_tables[kind].extend(dict(row, stage=stage, category=category,
                        view_id=directory.name if stage == 'fine' else '') for row in csv.DictReader(stream))
        status = 'failed' if failures else hierarchy['status']
        model_rows = []
        for stage in ('coarse', 'fine'):
            selected = [row for row in summaries if row['stage'] == stage]
            metrics = [row['instance_metrics'] for row in selected if row['instance_metrics'] is not None]
            measured = [float(row['inference_ms']) for row in model_tables['timings'] if row['stage'] == stage]
            totals = rates(*(sum(row[key] for row in metrics) for key in ('tp', 'fp', 'fn'))) if metrics else {
                key: None for key in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')}
            model_rows.append(dict(model=model, stage=stage, status=status,
                measured_frames=len(measured), evaluated_frames=sum(row['evaluated_frames'] for row in selected),
                **distribution(measured), **totals, requested_categories=len({route['category'] for route in routes}),
                visited_categories=len({route['category'] for route in routes if route['status'] == 'visited'}),
                requested_views=len(routes), visited_views=sum(route['status'] == 'visited' for route in routes),
                not_observed_categories=sum(route['status'] == 'not_observed' for route in routes),
                unreachable_categories=sum(route['status'] == 'unreachable' for route in routes),
                framing_unreachable_views=sum(route['status'] == 'framing_unreachable' for route in routes),
                depth_unavailable_categories=sum(route['status'] == 'depth_unavailable' for route in routes),
                failed_categories=sum(route['status'] in ('failed', 'inference_failed') for route in routes),
                unmeasured_gt=sum(obj['reason'] == 'depth_unavailable' for row in selected for obj in row['excluded_gt']),
                approach_ms=sum(route.get('approach_ms', 0) for route in routes)))
        report = dict(model=model, status=status, error=hierarchy.get('error'), stage_errors=failures,
                      routes=routes, stages=summaries, aggregates=model_rows)
        write_json(folder / 'summary.json', report)
        write_csv(folder / 'summary.csv', model_rows)
        rows.extend(model_rows)
        for kind in combined:
            write_csv(folder / (kind + '.csv'), model_tables[kind])
            combined[kind].extend(model_tables[kind])
        reports.append(report)
    write_csv(output / 'summary.csv', rows)
    for kind, table in combined.items():
        write_csv(output / (kind + '.csv'), table)
    write_json(output / 'summary.json', dict(schema='vision_project_hierarchical_results_v1', updated=stamp(),
        models=reports, scan_images_saved=config.get('scan_images_saved', True),
        evaluation_scope=('Visited close-view SKU masks; upper detection metadata/timings only' if config.get('scan_images_saved') is False
                          else 'Separate per-frame upper-category and visited close-view SKU masks'),
        fine_coverage='Not-observed/unreachable/depth-unavailable categories are unmeasured at fine stage; see routes',
        count_unit='Per-frame visible instances; frames/views can contain the same physical item',
        routing='Each model uses its own latest SCAN prediction; human GT never controls movement',
        timings='Inference includes segmentation and applicable DINO/CLIP/ROI; excludes loading, warmup, motion, capture and I/O'))
    return all(row['status'] == 'completed' for row in reports)


def annotate_session(output):
    from annotations import annotate
    config = json.loads((output / 'settings.json').read_text())
    datasets = [] if config.get('scan_images_saved') is False else [dataset_directory(output, config)]
    for model in config['models']:
        path = output / model / 'hierarchy.json'
        if path.is_file():
            for route in json.loads(path.read_text())['routes']:
                if 'directory' in route:
                    dataset = output / model / route['directory'] / 'inputs'
                    if (dataset / 'manifest.json').is_file():
                        datasets.append(dataset)
    for dataset in datasets:
        print(f'Annotating dataset: {dataset}', flush=True)
        if annotate(dataset) is False:
            break
