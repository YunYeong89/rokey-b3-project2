"""Inventory-based mesh diagnostics. --dry-run permits observation motion, never grasp/gripper commands.

ros2 run vision_project mesh_check --dry-run --headless
ros2 run vision_project mesh_check --dry-run --stationary --headless
python -m vision_project.mesh_check --dry-run --replay <run-directory>
"""
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np
import open3d as o3d

from vision_project.mesh_grasp import MeshPipeline, transform_points
from vision_project.model_loader import package_resource, products
from vision_project.perception import create_parser


class RegistrationReport:
    """The same label-independent matcher as grasp, with labels used only for evaluation afterward."""
    def __init__(self, config, output):
        self.pipeline = MeshPipeline(config)
        self.thresholds = {**json.loads(package_resource('mesh_grasp.json').read_text())['validation'],
                           **self.pipeline.config.get('validation', {})}
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.rows = []

    def evaluate(self, product, points, base_camera, rgb=None, depth=None, mask=None, intrinsics=None):
        folder = self.output/f'{len(self.rows):03d}_{product}'
        folder.mkdir(parents=True, exist_ok=True)
        inputs = dict(product=np.asarray(product), points_base_m=points, base_camera=base_camera)
        for key, value in dict(rgb=rgb, depth=depth, mask=mask, intrinsics=intrinsics).items():
            if value is not None:
                inputs[key] = value
        np.savez_compressed(folder/'input.npz', **inputs)
        pipeline = self.pipeline
        pipeline.processor.camera = np.asarray(base_camera)[:3, 3]
        pipeline.view = (rgb, mask, intrinsics, base_camera) if mask is not None and intrinsics is not None else None
        pipeline.depths = None if depth is None else [depth]
        expected = [key for key, entry in pipeline.config['objects'].items() if product in entry.get('products', [])]
        row = dict(product=product, expected_assets=expected, artifacts=str(folder.resolve()),
                   quality_pass=False, expected_shape_match=False, passed=False)
        try:
            result = pipeline(points)
            best = result.fit['ranking'][0]
            limits = self.thresholds
            margin = result.fit['similarity_margin']
            checks = dict(similarity=best['similarity'] >= limits['min_similarity'],
                          inlier_ratio=best['inlier_ratio'] >= limits['min_inlier_ratio'],
                          rmse=best['rmse_m'] <= limits['max_rmse_m'],
                          margin=margin is not None and margin >= limits['min_similarity_margin'])
            row.update(selected_asset=result.asset.key, registration=result.fit, latency=result.latency,
                       checks=checks, quality_pass=all(checks.values()),
                       expected_shape_match=result.asset.key in expected)
            row['passed'] = row['quality_pass'] and row['expected_shape_match']
            for name, cloud in [('measured', result.points), ('registered', result.model_points)]:
                pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(cloud)))
                o3d.io.write_point_cloud(str(folder/f'{name}.ply'), pcd)
            mesh = o3d.geometry.TriangleMesh()
            for vertices, faces in result.mesh_parts:
                mesh += o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                                 o3d.utility.Vector3iVector(faces))
            o3d.io.write_triangle_mesh(str(folder/'registered_mesh.ply'), mesh)
            from vision_project.grasp_recording import cloud_panel
            cv2.imwrite(str(folder/'alignment.png'), cloud_panel({'mesh': result}, result.points, []))
            if rgb is not None and intrinsics is not None:
                overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if mask is not None:
                    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 1)
                visible = pipeline.visible(result.model_points, result.model_normals)
                local = transform_points(visible, np.linalg.inv(base_camera))
                local = local[local[:, 2] > .001]
                pixels = np.rint(local[:, :2]/local[:, 2, None]*intrinsics[:2]+intrinsics[2:]).astype(int)
                h, w = overlay.shape[:2]
                pixels = pixels[(pixels[:, 0] >= 0)&(pixels[:, 0] < w)&(pixels[:, 1] >= 0)&(pixels[:, 1] < h)]
                layer = overlay.copy()
                layer[pixels[:, 1], pixels[:, 0]] = (255, 160, 0)
                overlay = cv2.addWeighted(overlay, .35, layer, .65, 0)
                text = (f'{product} -> {result.asset.key}: {"PASS" if row["passed"] else "REVIEW"} '
                        f'sim={best["similarity"]:.3f} inlier={best["inlier_ratio"]:.2f} '
                        f'rmse={best["rmse_m"]*1000:.1f}mm')
                cv2.putText(overlay, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
                cv2.imwrite(str(folder/'overlay.png'), overlay)
        except ValueError as error:
            row['error'] = str(error)
        self.rows.append(row)
        (folder/'result.json').write_text(json.dumps(row, indent=2)+'\n')
        self.save()
        print(f'Mesh validation: {product} -> {row.get("selected_asset", "failed")}, '
              f'{"PASS" if row["passed"] else "REVIEW"}; {folder}', flush=True)
        return row

    def save(self, **context):
        report = dict(stamp_unix=time.time(), dry_run=True, grasp_executed=False,
                      thresholds=self.thresholds,
                      assets=self.pipeline.config['objects'], observations=self.rows,
                      passed=sum(row['passed'] for row in self.rows), total=len(self.rows), **context)
        (self.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        return report


def create_check_parser():
    parser = create_parser()
    parser.description = 'Mesh validation only: SCAN_J -> inventory category views -> SAM3 masks -> registration.'
    parser.set_defaults(headless=True, grasp=False, pick=False, normal=False, orbit=False, instruction=None)
    parser.add_argument('--dry-run', action='store_true', required=True,
                        help='Required: observation motion allowed; no grasp planning/execution or RG2 commands.')
    parser.add_argument('--stationary', action='store_true', help='Evaluate only at the current pose; no scan/approach motion.')
    parser.add_argument('--product-ids', nargs='+', default=['cola', 'pepsi', 'cup_ramen', 'pepero'])
    parser.add_argument('--products', type=Path, default=package_resource('products.json'))
    parser.add_argument('--output', type=Path, default=Path.home()/'.ros/vision_project/mesh_check'/
                        datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    parser.add_argument('--replay', type=Path, help='A saved input.npz or a directory containing saved inputs; no ROS needed.')
    return parser


def live_check(args, catalog):
    from vision_project.detection import GraspDetector
    from vision_project.inventory_check import InventoryCheck

    args.scan, args.grasp, args.pick, args.configure_tool = True, False, False, not args.stationary
    args.node_name = 'mesh_check'
    if args.stationary:
        args.coarse_backend = 'direct'

    class MeshCheck(InventoryCheck, GraspDetector):
        def __init__(self):
            super().__init__(args)
            self.products = catalog
            self.registration = RegistrationReport(args.mesh_grasp_config, args.output)
            self.start_inventory(args.product_ids)
            if args.stationary:
                self.state = 'inventory_count'

        def _read_input(self):
            pass

        def set_instruction(self, text):
            pass

        def queue(self, command, response):
            response.success, response.message = False, 'Mesh validation owns observation motion'
            return response

        def inspect_inventory_object(self, name, points, rgb, depth, mask, intrinsics, pose):
            if name not in self.items:
                return dict(status='not_requested')
            return self.registration.evaluate(name, points, self.pipeline.geometry.base_camera(pose),
                                              rgb, depth, mask, np.asarray(intrinsics))

        def process(self, frame):
            try:
                overlay, status = self.inventory_step(frame)
                if self.state == 'inventory_done':
                    missing = [pid for pid in args.product_ids if not any(row['product'] == pid
                               for row in self.registration.rows)]
                    self.registration.save(counts=self.counts, visits=self.visits, unobserved_products=missing,
                                           observation_motion=not args.stationary)
                    print(f'Mesh report: {self.registration.output/"report.json"}', flush=True)
                    self.stop.set()
                return overlay, status
            except Exception as error:
                self.registration.save(error=str(error), observation_motion=not args.stationary)
                raise

    return MeshCheck()


def main():
    import sys
    parser = create_check_parser()
    # Replay works in the scientific Python environment without importing ROS.
    argv = sys.argv[1:]
    if '--ros-args' in argv:
        from rclpy.utilities import remove_ros_args
        argv = remove_ros_args(sys.argv)[1:]
    args = parser.parse_args(argv)
    if args.grasp or args.pick or args.normal or args.orbit:
        parser.error('mesh_check supports registration only; omit --grasp/--pick/--normal/--orbit')
    if args.model != 'sam3':
        parser.error('mesh_check inventory needs --model sam3')
    if args.replay:
        paths = sorted(args.replay.rglob('input.npz')) if args.replay.is_dir() else [args.replay]
        if not paths:
            parser.error('No input.npz files found for replay')
        report = RegistrationReport(args.mesh_grasp_config, args.output)
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                report.evaluate(str(data['product'].item()), data['points_base_m'], data['base_camera'],
                                **{key: data[key] for key in ('rgb', 'depth', 'mask', 'intrinsics') if key in data})
        print(f'Mesh report: {report.output/"report.json"}', flush=True)
        return

    import rclpy
    catalog = products(args.products)
    unknown = set(args.product_ids)-catalog.keys()
    if unknown:
        parser.error(f'Unknown products: {sorted(unknown)}')
    rclpy.init()
    try:
        live_check(args, catalog).run()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
