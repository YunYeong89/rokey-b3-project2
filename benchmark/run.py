#!/usr/bin/env python3
"""Capture up to 20 SCAN-pose RGB-D frames and compare four segmentation models.

Source checkout, ROS Python environment (bringup/camera only; stop pickplace launch):
  python benchmark/run.py
  python benchmark/run.py --device cuda --steps 20
Default/live: move to SCAN_J, capture, run all four models, save data, return HOME_J.
Manual GT annotation and later F1 evaluation do not delay the robot's return:
  python benchmark/run.py annotate --output benchmark/data/<run>
  python benchmark/run.py evaluate --output benchmark/data/<run>
Separate capture/offline commands remain available:
  python benchmark/run.py capture --move-scan --steps 20
  python benchmark/run.py annotate
  python benchmark/run.py run
Inference can precede annotation; then score saved predictions without rerunning models:
  python benchmark/run.py evaluate --output benchmark/data/<run>

Default layout: benchmark/data/<run>/inputs + <model>/step_001 ... step_020.
Each step saves labeled overlays, a mask-only preview, per-instance binary PNGs,
an integer instance map, labels.json and a complete overlapping-mask NPZ archive.

Standalone capture moves only with --move-scan. Offline run/annotate/evaluate never move the robot.
In flat mode every model sees the same saved RGB and product prompts, without category ROI.
Ground truth is human-confirmed visible-instance masks, never SAM3 predictions.
Model loading/warmups, capture, GT scoring and image/JSON/CSV I/O are outside request timing.
FastSAM uses its own internal CLIP; SAM2 uses the same CLIP/crops/selection policy.
SAM3.1 uses native text grounding. Add --hierarchical for per-model category approaches:
  python benchmark/run.py --hierarchical --steps 20
Upper stages then share DINOv3/CLIP; lower stages retain the above model-specific methods.
SCAN pixels are temporary RGB-D buffers; only close-view images are retained.
Broad categories are split into views, and category approach cannot increase camera distance.
Each visited category records up to --steps close-view frames, saved under <model>/fine/<category>.
Grasp centroid comparison (common SAM3.1 masks; observation motion, no picking):
  python benchmark/run.py grasp --steps 20
  python benchmark/run.py evaluate --output benchmark/data/<run>
Grasp mode approaches categories and individual products, records --steps fresh frames per target,
then compares FoundationPose, OctMAE, DINO heatmap sections and the production depth fallback.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from annotations import annotate, digest, load_manifest, load_truth, write_json, read_rgb
from artifacts import LAYOUT, dataset_directory, dataset_reference, save_step, step_directory, model_directory as result_directory
from backends import MODELS
from scoring import evaluate, rates


def stamp():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def write_csv(path, rows):
    headers = {
        'timings.csv': ['model', 'frame_id', 'step', 'inference_ms', 'segmentation_ms', 'clip_ms', 'postprocess_ms', 'raw_masks'],
        'summary.csv': ['model', 'status', 'measured_frames', 'evaluated_frames', 'mean_ms', 'median_ms', 'p95_ms',
                        'std_ms', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1'],
        'frames.csv': ['model', 'frame_id', 'step', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'iou_threshold',
                       'f1_iou75', 'pixel_f1', 'counts_correct', 'masks_correct', 'inference_ms', 'segmentation_ms',
                       'clip_ms', 'postprocess_ms', 'raw_masks'],
        'products.csv': ['model', 'frame_id', 'step', 'product_id', 'gt_count', 'predicted_count', 'tp', 'fp', 'fn',
                         'precision', 'recall', 'f1', 'count_correct', 'masks_correct', 'pixel_f1', 'pixel_iou'],
    }
    fields = list(dict.fromkeys(headers.get(Path(path).name, []) + [key for row in rows for key in row]))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def catalog(path, selected):
    from vision_project.model_loader import products
    available = products(path)
    if selected and set(selected) - available.keys():
        raise ValueError(f'Unknown product IDs: {sorted(set(selected) - available.keys())}')
    result = {name: row for name, row in available.items() if not selected or name in selected}
    for name, row in result.items():
        prompts = row.get('sam3_prompts')
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', name) or not isinstance(prompts, list) or not prompts or
                any(not isinstance(text, str) or not text.strip() for text in prompts)):
            raise ValueError(f'Invalid product ID/prompts: {name}')
    if not result:
        raise ValueError('At least one product is required')
    return result


def capture(args, run_models=False):
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from vision_project.realsense import RosCamera
    from vision_project.robot import HOME_J, ObservationRobot, SCAN_J, spin
    products = catalog(args.products, args.product_ids)
    if args.dataset.exists():
        raise FileExistsError(f'Dataset already exists; choose a new --dataset: {args.dataset}')
    if run_models and args.output.exists():
        raise FileExistsError(f'Output already exists; choose a new --output: {args.output}')
    scan_buffer = None
    args.scan_images_saved = not (run_models and getattr(args, 'hierarchical', False))
    if not args.scan_images_saved:
        scan_buffer = TemporaryDirectory(prefix='vision_benchmark_scan_')
        args.dataset = Path(scan_buffer.name) / 'scan'
    rclpy.init()
    node, camera, executor = rclpy.create_node('scan_benchmark_capture'), None, None
    manifest = dict(schema='vision_project_scan_benchmark_v1', created=stamp(),
                    stage='scan_pose_full_scene', products=products, scan_joints_deg=list(SCAN_J), frames=[])
    robot, home_error, failed, result = None, None, False, False
    session = dict(started=stamp(), dataset=(dataset_reference(args.dataset, args.output) if run_models else str(args.dataset)),
                   home_attempted=False, home_reached=False,
                   benchmark_success=False)
    try:
        if getattr(args, 'hierarchical', False):
            from vision_project.calibration import load
            manifest['tcp_to_camera_mm'] = load().tolist()
        executor = spin(node)
        robot = ObservationRobot(node, ReentrantCallbackGroup(), args.robot_namespace, args.motion_timeout,
                                 configure=args.move_scan)
        if args.move_scan:
            robot.move(SCAN_J)
        if np.max(np.abs(robot.joints() - SCAN_J)) > args.pose_tolerance_deg:
            raise RuntimeError('Robot is not at SCAN_J; position it there or explicitly pass --move-scan')
        camera = RosCamera()
        after = node.get_clock().now().nanoseconds + int(args.settle * 1e9)
        args.dataset.mkdir(parents=True)
        for index in range(1, args.steps + 1):
            deadline = time.monotonic() + args.frame_timeout
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError('No fresh synchronized frame at SCAN_J')
                try:
                    _, exposure, (bgr, depth) = camera.read(timeout=.2)
                except TimeoutError:
                    continue
                if exposure >= after and 0 <= node.get_clock().now().nanoseconds - exposure <= 1_000_000_000:
                    break
            joints = robot.joints()
            if np.max(np.abs(joints - SCAN_J)) > args.pose_tolerance_deg:
                raise RuntimeError('Robot moved away from SCAN_J during capture; capture stopped')
            frame_id = f'scan_{index:03d}'
            folder = args.dataset / frame_id
            folder.mkdir()
            if args.scan_images_saved:
                Image.fromarray(bgr[:, :, ::-1]).save(folder / 'rgb.png')
                np.savez_compressed(folder / 'depth.npz', depth_m=depth)
                rgb_file, depth_file = 'rgb.png', 'depth.npz'
            else:
                np.savez_compressed(folder / 'buffer.npz', rgb=bgr[:, :, ::-1], depth_m=depth)
                rgb_file = depth_file = 'buffer.npz'
            manifest['frames'].append(dict(id=frame_id, rgb=f'{frame_id}/{rgb_file}', depth=f'{frame_id}/{depth_file}',
                rgb_sha256=digest(folder / rgb_file), stamp_ns=int(exposure),
                depth_stamp_ns=int(camera.depth_stamp_ns), intrinsics=camera.intrinsics,
                joints_at_receipt_deg=joints.tolist(), width=bgr.shape[1], height=bgr.shape[0]))
            if getattr(args, 'hierarchical', False):
                manifest['frames'][-1]['tcp_pose_mm_deg'] = np.asarray(robot.pose(), dtype=float).tolist()
            if not args.scan_images_saved:
                manifest['frames'][-1]['rgb_format'] = 'npz_rgb'
            write_json(args.dataset / 'manifest.json', manifest)
            print(f'Captured {frame_id} ({index}/{args.steps})', flush=True)
            after = exposure + max(1, int(args.interval * 1e9))
        camera.close()
        camera = None
        if not args.scan_images_saved:
            args.output.mkdir(parents=True, exist_ok=True)
            metadata = dict(manifest, scan_images_saved=False, frames=[
                {key: value for key, value in frame.items() if key not in ('rgb', 'depth', 'rgb_format')}
                for frame in manifest['frames']])
            write_json(args.output / 'scan_metadata.json', metadata)
            session['dataset'] = None
            session['scan_images_saved'] = False
        print(f'Dataset saved: {args.dataset}' if args.scan_images_saved else
              'SCAN RGB-D buffered temporarily; only close-view images will be retained', flush=True)
        result = run(args, output_prepared=True) if run_models else True
        session['benchmark_success'] = bool(result)
    except BaseException as error:
        failed = True
        session['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if run_models and robot is not None:
            session['home_attempted'] = True
            try:
                if failed:
                    robot.stop_motion()
                if robot.call('motion/check_motion', robot.srv.CheckMotion.Request()).status != 0:
                    raise RuntimeError('Controller is still moving; HOME return was not started')
                print('Returning to HOME_J after benchmark failure' if failed else
                      'Benchmark data saved; returning to HOME_J', flush=True)
                robot.move(HOME_J)
                if np.max(np.abs(robot.joints() - HOME_J)) > args.pose_tolerance_deg:
                    raise RuntimeError('Robot did not reach HOME_J')
                session['home_reached'] = True
                print('HOME_J reached', flush=True)
            except Exception as error:
                home_error = error
                session['home_error'] = f'{type(error).__name__}: {error}'
                print(f'HOME return failed: {session["home_error"]}', flush=True)
        if camera is not None:
            camera.close()
        if executor is not None:
            executor.shutdown(timeout_sec=2.)
        node.destroy_node()
        rclpy.try_shutdown()
        if scan_buffer is not None:
            scan_buffer.cleanup()
            # Keep persistent settings free of expired temporary dataset references.
            if args.output.exists():
                for path in [args.output / 'settings.json', *args.output.glob('*/coarse/settings.json')]:
                    if path.is_file():
                        saved = json.loads(path.read_text())
                        saved['dataset'] = None
                        write_json(path, saved)
        if run_models:
            session.update(finished=stamp(), captured_frames=len(manifest['frames']))
            args.output.mkdir(parents=True, exist_ok=True)
            write_json(args.output / 'robot_session.json', session)
    if home_error is not None:
        raise RuntimeError(f'Benchmark ended but HOME return failed: {home_error}') from home_error
    return result


def infer_worker(output, name, backend=None, device=None):
    import torch
    from backends import create_backend, infer, timed
    config = json.loads((output / 'settings.json').read_text())
    dataset = dataset_directory(output, config)
    manifest = load_manifest(dataset)
    if digest(dataset / 'manifest.json') != config['manifest_sha256']:
        raise ValueError('Dataset manifest changed after this benchmark run was configured')
    frames = manifest['frames'][:config['steps']]
    folder = result_directory(output, name, config)
    folder.mkdir(parents=True, exist_ok=config.get("model_subdirectory") is False)
    report = dict(model=name, status='running', frames=[], created=stamp())
    try:
        device = device or config['device']
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        report['device'] = device
        report['versions'] = {package: importlib.metadata.version(package) for package in
                              ('torch', 'torchvision', 'ultralytics', 'numpy')}
        with torch.inference_mode():
            load_ms = 0.
            if backend is None:
                backend, load_ms = timed(torch, device, lambda: create_backend(name, config, manifest['products'], device))
            else:
                from backends import ProductPrompts
                ProductPrompts.__init__(backend, {key: row for key, row in manifest['products'].items()
                                                if key in config['active_products']})
            report.update(load_ms=load_ms, backend=backend.metadata, warmup_requests=config['warmup'])
            first = read_rgb(dataset, frames[0])
            def request(rgb, frame):
                if config.get('evaluation_stage') == 'fine':
                    from hierarchical import infer_in_region
                    with np.load(dataset / frame['depth'], allow_pickle=False) as saved:
                        depth = saved['depth_m'].copy()
                    return infer_in_region(backend, rgb, depth, frame, config, torch, device)
                return infer(backend, rgb, config, torch, device)
            for _ in range(config['warmup']):
                request(first, frames[0])
            for step, frame in enumerate(frames, 1):
                rgb = read_rgb(dataset, frame)
                prediction = request(rgb, frame)
                destination = step_directory(output, name, frame, step, config)
                masks = prediction.pop('masks')
                scores = np.asarray(prediction.pop('scores'), float)
                labels = prediction['product_ids']
                if masks.shape != (len(labels), *rgb.shape[:2]) or scores.shape != (len(labels),):
                    raise ValueError('Backend returned inconsistent masks, labels or scores')
                artifacts = save_step(destination, rgb, masks, labels, scores, frame, name, step,
                                      manifest['products'], dataset / frame['rgb'])
                row = dict(model=name, frame_id=frame['id'], step=step, stamp_ns=frame['stamp_ns'],
                    rgb_sha256=frame['rgb_sha256'], predicted_count=len(masks),
                    scores=scores.tolist(), artifacts=artifacts,
                    counts={product: labels.count(product) for product in manifest['products']}, **prediction)
                write_json(destination / 'prediction.json', row)
                report['frames'].append(frame['id'])
                print(f'{name} {step}/{len(frames)}: masks={len(masks)}, inference={row["inference_ms"]:.1f} ms', flush=True)
            report['status'] = 'completed'
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        print(f'{name} failed: {report["error"]}', flush=True)
    finally:
        write_json(folder / 'model.json', report)
    return report['status'] == 'completed'


def distribution(values):
    if not values:
        return dict(mean_ms=None, median_ms=None, p95_ms=None, std_ms=None)
    return dict(mean_ms=float(np.mean(values)), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), std_ms=float(np.std(values)))


def summarize(output, require_truth=False):
    config = json.loads((output / 'settings.json').read_text())
    if config.get('evaluation_stage') == 'coarse' and config.get('scan_images_saved') is False:
        from hierarchical import summarize_coarse
        return summarize_coarse(output)
    if config.get('mode') == 'grasp_centroid' and not config.get('evaluation_stage'):
        from grasp_benchmark import summarize as summarize_grasps
        return summarize_grasps(output)
    if config.get('mode') == 'hierarchical' and not config.get('evaluation_stage'):
        from hierarchical import summarize_session
        return summarize_session(output, require_truth)
    dataset = dataset_directory(output, config)
    manifest = load_manifest(dataset)
    if digest(dataset / 'manifest.json') != config['manifest_sha256']:
        raise ValueError('Dataset manifest changed after this benchmark run was configured')
    frames = manifest['frames'][:config['steps']]
    evaluation_catalog = config.get('evaluation_catalog', manifest['products'])
    truths, missing_gt = {}, []
    for frame in frames:
        folder = dataset / Path(frame['rgb']).parent
        if not (folder / 'gt.json').is_file() or not (folder / 'gt.npz').is_file():
            missing_gt.append(frame['id'])
        else:
            truths[frame['id']] = load_truth(dataset, frame, manifest['products'], (frame['height'], frame['width']))
    if missing_gt and require_truth:
        raise ValueError(f'Human-reviewed GT missing for {missing_gt}; run annotate before evaluate')
    evaluated = not missing_gt
    metrics, timing_rows, item_rows, model_rows, reports = [], [], [], [], []
    for name in config['models']:
        model_path = result_directory(output, name, config) / 'model.json'
        model = json.loads(model_path.read_text()) if model_path.exists() else dict(status='failed', error='No worker report')
        completed = model['status'] == 'completed'
        if completed and any(not (step_directory(output, name, frame, step, config) / filename).is_file()
                             for step, frame in enumerate(frames, 1) for filename in ('prediction.json', 'masks.npz')):
            model = dict(model, status='failed', error='Incomplete prediction artifacts; metrics withheld')
            completed = False
        results = []
        elapsed = []
        for step, frame in enumerate(frames, 1):
            prediction_path = step_directory(output, name, frame, step, config) / 'prediction.json'
            if not prediction_path.is_file():
                continue
            prediction = json.loads(prediction_path.read_text())
            if prediction['rgb_sha256'] != frame['rgb_sha256']:
                raise ValueError(f'Prediction refers to changed RGB: {name}/{frame["id"]}')
            timing = {key: prediction[key] for key in ('model', 'frame_id', 'step', 'inference_ms',
                                                       'segmentation_ms', 'clip_ms', 'postprocess_ms', 'raw_masks')}
            timing.update({key: prediction[key] for key in ('dino_ms', 'region_filter_ms') if key in prediction})
            timing_rows.append(timing)
            elapsed.append(prediction['inference_ms'])
            if not evaluated or not completed:
                continue
            with np.load(prediction_path.with_name('masks.npz'), allow_pickle=False) as saved:
                masks, scores = saved['masks'].copy(), saved['scores'].copy()
                if 'product_ids' in saved.files and saved['product_ids'].tolist() != prediction['product_ids']:
                    raise ValueError(f'Mask archive/JSON product labels disagree: {name}/{frame["id"]}')
            gt, objects = truths[frame['id']]
            excluded = []
            if config.get('evaluation_stage'):
                from hierarchical import evaluation_truth
                gt, objects, excluded = evaluation_truth(frame, gt, objects, dataset, manifest, config)
            result = evaluate(masks, prediction['product_ids'], scores, gt, objects,
                              evaluation_catalog, config['iou_threshold'])
            result75 = evaluate(masks, prediction['product_ids'], scores, gt, objects, evaluation_catalog, .75)
            result['excluded_gt'] = excluded
            unmeasured = {obj['product_id'] for obj in excluded if obj['reason'] == 'depth_unavailable'}
            if unmeasured:
                result['all_counts_correct'] = result['all_masks_correct'] = None
                for item in result['products']:
                    if item['product_id'] in unmeasured:
                        item['count_correct'] = item['masks_correct'] = None
            result.update(model=name, frame_id=frame['id'], step=step, inference_ms=prediction['inference_ms'])
            write_json(prediction_path.with_name('evaluation.json'), result)
            results.append(result)
            metrics.append(dict(timing,
                **{key: result[key] for key in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')},
                iou_threshold=config['iou_threshold'], f1_iou75=result75['f1'], pixel_f1=result['pixel']['f1'],
                counts_correct=result['all_counts_correct'], masks_correct=result['all_masks_correct'],
                excluded_gt=len(excluded), unmeasured_gt=sum(obj['reason'] == 'depth_unavailable' for obj in excluded)))
            for item in result['products']:
                item_rows.append(dict(model=name, frame_id=frame['id'], step=step,
                    **{key: item[key] for key in ('product_id', 'gt_count', 'predicted_count', 'tp', 'fp', 'fn',
                                                  'precision', 'recall', 'f1', 'count_correct', 'masks_correct')},
                    pixel_f1=item['pixel']['f1'], pixel_iou=item['pixel_iou']))
        totals = rates(*(sum(row[key] for row in results) for key in ('tp', 'fp', 'fn')))
        products = {}
        if results:
            for product in evaluation_catalog:
                selected = [next(item for item in row['products'] if item['product_id'] == product) for row in results]
                products[product] = dict(**rates(*(sum(row[key] for row in selected) for key in ('tp', 'fp', 'fn'))),
                    gt_opportunities=sum(row['gt_count'] for row in selected),
                    predicted_instances=sum(row['predicted_count'] for row in selected),
                    frames_with_correct_masks=sum(row['masks_correct'] is True for row in selected),
                    frames_with_correct_counts=sum(row['count_correct'] is True for row in selected),
                    unmeasured_frames=sum(row['count_correct'] is None for row in selected),
                    measured_frames=len(selected))
        summary = dict(model=name, status=model['status'], measured_frames=len(elapsed), evaluated_frames=len(results),
                       timing=distribution(elapsed), instance_metrics=totals if results else None, products=products,
                       missed_instances=[dict(frame_id=row['frame_id'], **obj) for row in results for obj in row['missed']],
                       excluded_gt=[dict(frame_id=row['frame_id'], **obj) for row in results for obj in row['excluded_gt']],
                       backend=model.get('backend'), error=model.get('error'))
        reports.append(summary)
        model_folder = result_directory(output, name, config)
        model_folder.mkdir(exist_ok=True)
        write_json(model_folder / ('model_summary.json' if model_folder == output else 'summary.json'), summary)
        for filename, rows in (('timings.csv', timing_rows), ('frames.csv', metrics), ('products.csv', item_rows)):
            write_csv(model_folder / filename, [row for row in rows if row['model'] == name])
        model_rows.append(dict(model=name, status=model['status'], measured_frames=len(elapsed),
            evaluated_frames=len(results), **summary['timing'],
            **(totals if results else {key: None for key in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1')})))
    write_csv(output / 'timings.csv', timing_rows)
    write_csv(output / 'summary.csv', model_rows)
    write_csv(output / 'frames.csv', metrics)
    write_csv(output / 'products.csv', item_rows)
    report = dict(schema='vision_project_scan_results_v1', updated=stamp(), dataset=str(dataset),
        evaluated=evaluated, missing_gt=missing_gt, iou_threshold=config['iou_threshold'], models=reports,
        scoring='Confidence-ordered, product-aware one-to-one mask IoU matching against human GT',
        count_unit='Per-frame visible instances; the same physical item may occur in up to 20 frames',
        empty_case='Precision/recall/F1 with a zero denominator are null, not invented perfect scores',
        timings='Per full frame across all product prompts; no per-product request time duplication')
    write_json(output / 'summary.json', report)
    print(f'Saved JSON/CSV: {output}; evaluated={evaluated}', flush=True)
    if missing_gt:
        print('Masks/timings are saved. Confirm GT with annotate, then evaluate this output; inference need not repeat.', flush=True)
    return all(model['status'] == 'completed' for model in reports)


def run(args, output_prepared=False):
    manifest = load_manifest(args.dataset)
    from vision_project.model_loader import model_directory
    model_dir = model_directory()
    args.output.mkdir(parents=True, exist_ok=output_prepared)
    config = dict(layout=LAYOUT, dataset=dataset_reference(args.dataset, args.output),
        scan_images_saved=getattr(args, 'scan_images_saved', True),
        manifest_sha256=digest(args.dataset / 'manifest.json'),
        models=args.models, steps=min(args.steps, len(manifest['frames'])),
        device=args.device, warmup=args.warmup, model_dir=str(model_dir), points_per_side=args.points_per_side,
        sam3_checkpoint=str(args.sam3_checkpoint or model_dir / 'sam3/checkpoints/sam3.1_multiplex.pt'),
        fastsam_variant=args.fastsam_variant, sam3_confidence=args.sam3_confidence,
        clip_min_score=args.clip_min_score, clip_margin=args.clip_margin,
        min_mask_area=args.min_mask_area, max_mask_area=args.max_mask_area,
        mask_nms_iou=args.mask_nms_iou, iou_threshold=args.iou_threshold,
        prompts={product: row['sam3_prompts'] for product, row in manifest['products'].items()},
        protocol='Native SAM3 text; FastSAM internal CLIP; SAM2 + same CLIP. No DINOv3 or category ROI.')
    hierarchical = getattr(args, 'hierarchical', False)
    if hierarchical:
        from hierarchical import category_catalog
        categories = category_catalog(args.categories)
        known = {row['label'] for row in categories['categories']}
        if any(row.get('category') not in known for row in manifest['products'].values()):
            raise ValueError('Every selected product must have a known upper category')
        write_json(args.output / 'categories.json', categories)
        config.update(mode='hierarchical', tcp_to_camera_mm=manifest['tcp_to_camera_mm'],
            **{key: getattr(args, key) for key in ('robot_namespace', 'motion_timeout', 'pose_tolerance_deg',
                'settle', 'interval', 'frame_timeout', 'dino_size', 'coarse_clip_model', 'coarse_sim',
                'coarse_min_score', 'coarse_margin', 'minimum_depth')})
        config['protocol'] = ('Model-specific upper proposals -> common DINOv3/CLIP -> independent category approach; '
                              'native SAM3 / FastSAM internal CLIP / SAM2+CLIP lower detection within the 3D region')
    if args.command == 'grasp':
        from grasp_benchmark import METHODS, DEFINITIONS
        from vision_project.model_loader import package_resource
        policy = args.mesh_grasp_config or package_resource('mesh_grasp.json')
        write_json(args.output / 'mesh_policy.json', json.loads(policy.read_text()))
        config.update(mode='grasp_centroid', methods=list(METHODS), centroid_definitions=DEFINITIONS,
                      mesh_grasp_config='mesh_policy.json', shelf_normal=args.shelf_normal,
                      instance_index=0, foundationpose_mesh_scope='selected_product_only')
        config.update({key: getattr(args, key) for key in ('observation_min_distance', 'observation_fill', 'observe_speed')})
        config['protocol'] = ('Common SAM3.1 masks at category/product close views; paired model centroids against '
                              'accepted FoundationPose frontal center. Observation only, no grasp execution.')
    write_json(args.output / 'settings.json', config)
    if args.command == 'grasp':
        from grasp_benchmark import METHODS
        process = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '_grasp_capture',
                                  '--output', str(args.output)], check=False)
        if process.returncode != 0:
            summarize(args.output)
            raise RuntimeError('Grasp capture failed; further observation motion stopped')
        for method in METHODS:
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '_grasp_infer',
                            '--output', str(args.output), '--method', method], check=False)
        return summarize(args.output)
    for name in args.models:
        # Each process releases all accelerator memory before the next model is loaded.
        process = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                        '_hier_model' if hierarchical else '_infer',
                        '--output', str(args.output), '--model', name], check=False)
        if hierarchical and process.returncode != 0:
            summarize(args.output)
            raise RuntimeError(f'Hierarchical worker failed for {name}; further approaches stopped')
    return summarize(args.output)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest='command', required=True)
    session_id = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%dT%H%M%S_%f')
    for command in ('live', 'grasp', 'capture', 'annotate', 'run', 'evaluate', '_infer', '_hier_model', '_grasp_capture', '_grasp_infer'):
        sub = commands.add_parser(command)
        if command in ('live', 'grasp', 'capture', 'annotate', 'run'):
            sub.add_argument('--dataset', type=Path, default=None if command in ('live', 'grasp') else HERE / 'data/scan')
        if command == 'annotate':
            sub.add_argument('--output', type=Path, help='Use the dataset recorded in this benchmark output')
        if command in ('live', 'grasp', 'run', 'evaluate', '_infer', '_hier_model', '_grasp_capture', '_grasp_infer'):
            sub.add_argument('--output', type=Path, required=command in ('evaluate', '_infer', '_hier_model', '_grasp_capture', '_grasp_infer'),
                default=HERE / 'data' / session_id)
        if command in ('live', 'grasp', 'capture', 'run'):
            sub.add_argument('--steps', type=int, choices=range(1, 21), default=20)
        if command in ('live', 'grasp', 'capture'):
            sub.add_argument('--products', type=Path, default=ROOT / 'resource/products.json')
            sub.add_argument('--product-ids', nargs='+')
            if command == 'capture':
                sub.add_argument('--move-scan', action='store_true', help='Explicitly initialize tool/TCP and move to SCAN_J once')
            else:
                sub.set_defaults(move_scan=True)
            sub.add_argument('--robot-namespace', default='/dsr01/dsr_controller2/')
            sub.add_argument('--motion-timeout', type=float, default=120.)
            sub.add_argument('--pose-tolerance-deg', type=float, default=1.)
            sub.add_argument('--settle', type=float, default=1.)
            sub.add_argument('--interval', type=float, default=.25)
            sub.add_argument('--frame-timeout', type=float, default=15.)
        if command == 'grasp':
            sub.set_defaults(hierarchical=True, models=['sam3.1'])
            sub.add_argument('--mesh-grasp-config', type=Path)
            sub.add_argument('--shelf-normal', type=float, nargs=3, default=[0., 1., 0.])
            sub.add_argument('--observation-min-distance', type=float, default=.35)
            sub.add_argument('--observation-fill', type=float, default=.7)
            sub.add_argument('--observe-speed', type=float, default=3.)
        if command in ('live', 'grasp'):
            sub.add_argument('--hierarchical', action='store_true', help='Per-model upper detection and physical category approaches')
            sub.add_argument('--categories', type=Path, default=ROOT / 'resource/upper_categories.json')
            sub.add_argument('--dino-size', type=int, default=224)
            sub.add_argument('--coarse-clip-model', default='ViT-B/32')
            sub.add_argument('--coarse-sim', type=float, default=.5)
            sub.add_argument('--coarse-min-score', type=float, default=.20)
            sub.add_argument('--coarse-margin', type=float, default=.025)
            sub.add_argument('--minimum-depth', type=float, default=.20)
        if command in ('live', 'grasp', 'run'):
            if command != 'grasp':
                sub.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
            sub.add_argument('--device', choices=('auto', 'cuda', 'cpu', 'mps'), default='auto')
            sub.add_argument('--warmup', type=int, default=1)
            sub.add_argument('--sam3-checkpoint', type=Path)
            sub.add_argument('--fastsam-variant', choices=('FastSAM-s', 'FastSAM-x'), default='FastSAM-s')
            sub.add_argument('--points-per-side', type=int, default=32)
            sub.add_argument('--sam3-confidence', type=float, default=.5)
            sub.add_argument('--clip-min-score', type=float, default=.25)
            sub.add_argument('--clip-margin', type=float, default=.025)
            sub.add_argument('--min-mask-area', type=float, default=.001)
            sub.add_argument('--max-mask-area', type=float, default=.8)
            sub.add_argument('--mask-nms-iou', type=float, default=.5)
            sub.add_argument('--iou-threshold', type=float, default=.5)
        elif command in ('_infer', '_hier_model'):
            sub.add_argument('--model', choices=MODELS, required=True)
        elif command == '_grasp_infer':
            from grasp_benchmark import METHODS
            sub.add_argument('--method', choices=METHODS, required=True)
    return p


def main():
    p = parser()
    argv = sys.argv[1:]
    if not argv or (argv[0].startswith('-') and argv[0] not in ('-h', '--help')):
        argv = ['live', *argv]
    args = p.parse_args(argv)
    for key in ('dataset', 'output', 'products', 'sam3_checkpoint', 'categories', 'mesh_grasp_config'):
        if getattr(args, key, None) is not None:
            setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.command in ('live', 'grasp') and args.dataset is None:
        args.dataset = args.output / 'inputs'
    if args.command in ('capture', 'live', 'grasp'):
        if (not np.isfinite([args.motion_timeout, args.pose_tolerance_deg, args.frame_timeout,
                             args.interval, args.settle]).all() or
                min(args.motion_timeout, args.pose_tolerance_deg, args.frame_timeout) <= 0 or
                min(args.interval, args.settle) < 0):
            p.error('Timeouts/tolerance must be positive and capture intervals nonnegative')
    if args.command in ('run', 'live', 'grasp'):
        if (args.warmup < 0 or args.points_per_side < 1 or len(set(args.models)) != len(args.models) or
                not 0 <= args.clip_margin <= 2 or not -1 <= args.clip_min_score <= 1 or
                not 0 <= args.sam3_confidence <= 1 or not 0 < args.mask_nms_iou <= 1 or
                not 0 < args.iou_threshold <= 1 or not 0 <= args.min_mask_area < args.max_mask_area <= 1):
            p.error('Invalid model, threshold, mask-area or warmup setting')
    if getattr(args, 'hierarchical', False):
        if (args.dino_size <= 0 or args.dino_size % 16 or
                not -1 <= args.coarse_sim <= 1 or not -1 <= args.coarse_min_score <= 1 or
                not 0 <= args.coarse_margin <= 2 or not np.isfinite(args.minimum_depth) or args.minimum_depth < 0):
            p.error('Invalid hierarchical DINO/CLIP/depth setting')
    if args.command == 'grasp':
        if not np.isfinite(args.shelf_normal).all() or np.linalg.norm(np.asarray(args.shelf_normal)[:2]) < 1e-6:
            p.error('Shelf normal must have a finite nonzero horizontal component')
        if (not np.isfinite([args.observation_min_distance, args.observation_fill, args.observe_speed]).all() or
                min(args.observation_min_distance, args.observe_speed) <= 0 or not 0 < args.observation_fill < 1):
            p.error('Observation distance/speed must be positive and fill must be between zero and one')
    if args.command in ('live', 'grasp'):
        return 0 if capture(args, run_models=True) else 1
    elif args.command == 'capture':
        capture(args)
    elif args.command == 'annotate':
        if args.output is not None:
            config = json.loads((args.output / 'settings.json').read_text())
            if config.get('mode') == 'hierarchical' and not config.get('evaluation_stage'):
                from hierarchical import annotate_session
                annotate_session(args.output)
                return 0
            args.dataset = dataset_directory(args.output, config)
        annotate(args.dataset)
    elif args.command == 'run':
        return 0 if run(args) else 1
    elif args.command == 'evaluate':
        return 0 if summarize(args.output, require_truth=True) else 1
    elif args.command == '_infer':
        return 0 if infer_worker(args.output, args.model) else 1
    elif args.command == '_hier_model':
        from hierarchical import model_worker
        return 0 if model_worker(args.output, args.model) else 1
    elif args.command == '_grasp_capture':
        from grasp_benchmark import capture_worker
        return 0 if capture_worker(args.output) else 1
    elif args.command == '_grasp_infer':
        from grasp_benchmark import method_worker
        return 0 if method_worker(args.output, args.method) else 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
