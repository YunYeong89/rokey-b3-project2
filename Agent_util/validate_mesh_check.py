"""Offline checks and optional real scan replay; no robot or model startup."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'Agent_util')]
from vision_project.mesh_check import RegistrationReport, create_check_parser, default_output, live_check
from vision_project.mesh_grasp import transform_points, rigid
from validate_inventory_hierarchy import InventoryTests
from validate_mesh_grasp import SESSIONS, load_view


class MeshCheckTests(unittest.TestCase):
    def test_default_images_location_in_source_and_installed_space(self):
        self.assertEqual(default_output().parent, ROOT/'images/mesh_check')
        with tempfile.TemporaryDirectory() as directory:
            share = Path(directory)/'share/vision_project'
            with patch('vision_project.mesh_check.model_directory', return_value=Path(directory)/'external/model'), \
                 patch('vision_project.mesh_check.package_resource', return_value=share/'resource/mesh_grasp.json'):
                self.assertEqual(default_output().parent, share/'images/mesh_check')
        self.assertEqual(create_check_parser().parse_args(['--dry-run', '--output', '/tmp/custom']).output,
                         Path('/tmp/custom'))

    def test_worker_mesh_handoff_uses_registered_geometry_without_normal_only_terms(self):
        tree = ast.parse((ROOT/'vision_project/worker.py').read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Worker')
        held = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == 'held')
        scope = dict(np=np)
        exec(compile(ast.Module(body=[held], type_ignores=[]), 'worker.py', 'exec'), scope)
        tcp = rigid(np.diag([1., -1., -1.]), [.3, -.6, .5])
        local = np.array([[x, y, z] for x in (-.04, .04) for y in (-.03, .03) for z in (-.06, -.02)])
        points = transform_points(local, tcp)
        fake = SimpleNamespace(selected=SimpleNamespace(tcp=tcp, terms=dict(backend='mesh', label='target', width_m=.06)),
            engine=SimpleNamespace(predictions={'target': SimpleNamespace(model_points=points)}),
            PlaceItem=SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw)))
        result = scope['held'](fake, SimpleNamespace(goal=SimpleNamespace(order_id='order')), 'cola')
        self.assertAlmostEqual(result.center_offset, 40.)
        self.assertAlmostEqual(result.face_width, 60.)
        self.assertAlmostEqual(result.grasp_height, (tcp[2, 3]-points[:, 2].min())*1000)
        fake.selected.terms.update(backend='foundationpose', fallback=False, contact_width_m=.055)
        result = scope['held'](fake, SimpleNamespace(goal=SimpleNamespace(order_id='order')), 'cola')
        self.assertAlmostEqual(result.center_offset, 40.)
        self.assertAlmostEqual(result.face_width, 55.)
        fake.products = {'cola': dict(size_mm=[66.,66.,122.])}
        fake.selected.terms.update(fallback=True, face_width_m=.06, face_projection_m=0.,
            bottom_base_m=.4, grasp_frontal_center_base_m=transform_points(np.array([[0.,0.,-.045]]),tcp)[0].tolist())
        result = scope['held'](fake, SimpleNamespace(goal=SimpleNamespace(order_id='order')), 'cola')
        self.assertAlmostEqual(result.center_offset, 45.)

    def test_live_stationary_has_no_motion_or_gripper_and_reports_absence(self):
        fixture = InventoryTests().make_inventory()
        args = create_check_parser().parse_args(['--dry-run', '--stationary', '--product-ids', 'cola'])
        args.category_map = fixture.args.category_map
        with tempfile.TemporaryDirectory() as directory:
            args.output = Path(directory)
            class Detector:
                def __init__(self, options):
                    self.__dict__.update(fixture.__dict__)
                    self.args, self.stop = options, Event()
                    self.robot.move.side_effect = AssertionError('Stationary check must not move')
                    self.robot.approach.side_effect = AssertionError('Stationary check must not approach')
                    self.grip = Mock(side_effect=AssertionError('Dry run must never command the RG2'))
            detection = ModuleType('vision_project.detection')
            detection.GraspDetector = Detector
            fixture.pipeline.segmenter.detect.side_effect = None
            fixture.pipeline.segmenter.detect.return_value = SimpleNamespace(
                masks=np.zeros((0, 20, 20), bool), scores=np.array([]), prompts=np.array([], int))
            fixture.pipeline.foreground.side_effect = lambda result, *args: result
            with patch.dict(sys.modules, {'vision_project.detection': detection}):
                checker = live_check(args, fixture.products)
            checker.process((np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))))
            self.assertTrue(checker.stop.is_set())
            self.assertFalse(args.configure_tool or args.grasp or args.pick)
            checker.robot.move.assert_not_called()
            checker.robot.approach.assert_not_called()
            checker.grip.assert_not_called()
            saved = json.loads((Path(directory)/'report.json').read_text())
            self.assertEqual(saved['unobserved_products'], ['cola'])
            self.assertEqual(saved['total'], 0)
            self.assertEqual(checker.inspect_inventory_object('cider', None, None, None, None, None, None),
                             dict(status='not_requested'))
            self.assertEqual(len(checker.registration.rows), 0)

    def test_scan_report_and_replay_without_ros(self):
        with tempfile.TemporaryDirectory() as directory:
            report = RegistrationReport(None, Path(directory)/'initial')
            asset = next(a for a in report.pipeline.assets if a.key == 'coke_bc')
            base_camera = np.eye(4)
            base_camera[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
            base_camera[:3, 3] = [0., .2, .6]
            points = transform_points(asset.points, rigid(np.eye(3), [0., -.65, .6]))
            facing = np.einsum('ij,ij->i', asset.normals, base_camera[:3, 3]-points) > 0
            # The Pepsi label must accept the same geometry as cola, without constraining the matcher.
            row = report.evaluate('pepsi', points[facing], base_camera,
                                  rgb=np.full((480, 640, 3), 100, np.uint8),
                                  mask=np.ones((480, 640), bool), intrinsics=np.array([400., 400., 320., 240.]))
            self.assertEqual(row['selected_asset'], 'coke_bc')
            self.assertTrue(row['passed'])
            self.assertEqual(len(row['registration']['ranking']), 3)
            self.assertTrue((Path(row['artifacts'])/'registered_mesh.ply').is_file())
            for name in ('alignment', 'error_map', 'overlay', 'summary'):
                picture = cv2.imread(row['images'][name])
                self.assertIsNotNone(picture, name)
                self.assertGreater(float(picture.std()), 5.)
            self.assertEqual(cv2.imread(row['images']['summary']).shape, (1260, 1200, 3))
            self.assertEqual(cv2.imread(row['geometry_report']['summary']).shape, (940, 1440, 3))
            geometry = json.loads(Path(row['geometry_report']['metadata']).read_text())
            self.assertEqual(geometry['bbox_source'], 'registered_mesh_base_bounds')
            replay = Path(directory)/'replay'
            subprocess.run([sys.executable, '-m', 'vision_project.mesh_check', '--dry-run', '--grasp-backend', 'mesh',
                            '--replay', str(report.output), '--output', str(replay)], check=True, cwd=ROOT)
            saved = json.loads((replay/'report.json').read_text())
            self.assertEqual(saved['observations'][0]['registration'], row['registration'])
            self.assertFalse(saved['grasp_executed'])

    def test_insufficient_depth_is_saved_as_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            report = RegistrationReport(None, directory)
            row = report.evaluate('cup_ramen', np.empty((0, 3)), np.eye(4))
            self.assertFalse(row['passed'])
            self.assertIn('12 distinct', row['error'])
            self.assertIsNotNone(cv2.imread(row['images']['summary']))
            self.assertEqual(json.loads((Path(directory)/'report.json').read_text())['passed'], 0)

    def test_inventory_inspector_receives_separate_instances(self):
        inventory = InventoryTests().make_inventory()
        inventory.inspect_inventory_object = lambda name, points, *args: dict(product=name, points=len(points))
        inventory.start_inventory(['cola'])
        bgr, depth = np.zeros((20, 20, 3), np.uint8), np.ones((20, 20))
        for _ in range(5):
            inventory.inventory_step((bgr, depth))
            if inventory.state == 'inventory_done':
                break
        self.assertEqual(len(inventory.instances), 2)
        self.assertTrue(all(row['mesh_validation']['points'] > 0 for row in inventory.instances))

    def test_launch_dry_run_starts_only_diagnostics(self):
        modules = {name: ModuleType(name) for name in ('launch', 'launch.actions', 'launch.substitutions',
                                                      'launch_ros', 'launch_ros.actions')}
        modules['launch'].LaunchDescription = list
        modules['launch.actions'].DeclareLaunchArgument = lambda name, **kw: SimpleNamespace(name=name, **kw)
        modules['launch.actions'].OpaqueFunction = lambda **k: None
        modules['launch.substitutions'].LaunchConfiguration = lambda name: SimpleNamespace(perform=lambda c: c[name])
        modules['launch_ros.actions'].Node = lambda **kw: SimpleNamespace(**kw)
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location('robot_launch', ROOT/'launch/robot.launch.py')
            launch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(launch)
            defaults = launch.generate_launch_description()
            self.assertEqual(next(row.default_value for row in defaults
                                  if getattr(row, 'name', None) == 'grasp_backend'), 'foundationpose')
            values = dict(sim='false', robot_namespace='/test/', gripper_ip='test', grasp_backend='mesh',
                          mesh_grasp_config='', dry_run='true', coarse_backend='sam3', stationary='true',
                          mesh_products='cola pepsi cup_ramen pepero', mesh_output='/tmp/mesh-check', bridge='true',
                          observe_speed='3.0')
            nodes = launch.nodes(values)
            self.assertEqual([n.executable for n in nodes], ['mesh_check'])
            args = create_check_parser().parse_args(nodes[0].arguments)
            self.assertTrue(args.dry_run and args.stationary)
            self.assertFalse(args.grasp or args.pick or args.normal or args.orbit)
            values.update(dry_run='false')
            worker = next(n for n in launch.nodes(values) if n.executable == 'worker')
            self.assertIn('--no-normal', worker.arguments)
            self.assertIn('mesh', worker.arguments)
            values.update(grasp_backend='foundationpose', dry_run='true')
            args = create_check_parser().parse_args(launch.nodes(values)[0].arguments)
            self.assertEqual(args.grasp_backend, 'foundationpose')
            values.update(dry_run='false')
            worker = next(n for n in launch.nodes(values) if n.executable == 'worker')
            self.assertIn('foundationpose', worker.arguments)
            self.assertIn('--no-normal', worker.arguments)


def real_scans(scan_root, output):
    """Single-object source captures use an ROI cluster in place of SAM masks; pinhole is nominal.

    These views contributed to the reference mesh and are replay evidence, not held-out accuracy.
    Raw scan poses are never supplied as object-pose initializations to the matcher.
    """
    report = RegistrationReport(None, output)
    for result_dir, session, correction_name, expected in SESSIONS:
        folder = scan_root/'results'/result_dir/'raw'/session
        settings = json.loads((folder/'session.json').read_text())['scan']
        roi = np.array([settings['roi_min_m'], settings['roi_max_m']])
        roi[0, 2] = .01
        correction = np.array(json.loads((scan_root/'config'/correction_name).read_text())['matrix'])
        product = dict(coke_bc='cola', cup='cup_ramen', pepero='pepero')[expected]
        for path in sorted(folder.glob('view-*.npz')):
            points, camera, mask, depth = load_view(path, correction, roi)
            from validate_mesh_grasp import INTRINSICS
            row = report.evaluate(product, points, camera, depth=depth, mask=mask,
                                  intrinsics=np.array(INTRINSICS))
            row.update(source_view=str(path), session=session)
    report.save(evaluation='source_scan_replay_with_roi_masks_and_nominal_intrinsics; not held-out/live inventory')
    print(json.dumps({session: dict(total=sum(r['session'] == session for r in report.rows),
        shape_matches=sum(r['session'] == session and r['expected_shape_match'] for r in report.rows),
        passed=sum(r['session'] == session and r['passed'] for r in report.rows))
        for _, session, *_ in SESSIONS}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scan-root', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'Agent_util/artifacts/mesh_check_real')
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MeshCheckTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.scan_root:
        real_scans(args.scan_root, args.output)
