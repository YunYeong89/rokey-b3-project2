"""Superquadric/OBB regressions and identical-RGB-D replay against the simulation mesh.

python Agent_util/validate_shape_backends.py --reference-root /path/to/vision_with_ur5e
Mesh truth is used only for evaluation, never as a fit input.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import cv2
import mujoco
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'Agent_util')]
from vision_project.grasp import (SuperquadricCompletion, ObbQueries, GraspEngine, View,
    superquadric_log_radius, superquadric_distance, superquadric_normals)
from vision_project.perception import create_parser, DetectionResult
from vision_project.robot import CameraGeometry, ModelKinematics
from vision_project.grasp_recording import GraspRecorder


class ShapeTests(unittest.TestCase):
    def test_field_and_normals_are_finite_for_ellipsoids_and_flat_box_faces(self):
        points = np.array([[.03, 0, 0], [0, .04, 0], [0, 0, .06], [.003, .004, .005]])
        for exponents in ((1., 1.), (.06, .06), (.1, 1.)):
            axes = np.array([.03, .04, .06])
            distance = superquadric_distance(points, axes, exponents)
            np.testing.assert_allclose(distance[:3], 0, atol=1e-10)
            self.assertLess(distance[-1], 0)
            normals = superquadric_normals(points, axes, exponents)
            self.assertTrue(np.isfinite(normals).all())
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
            np.testing.assert_allclose(normals[:3], np.eye(3), atol=1e-10)

    def test_obb_queries_are_center_and_its_vertical_line_at_measured_max_z(self):
        rng = np.random.default_rng(3)
        local = rng.uniform([-.04, -.012, -.08], [.04, .012, .08], (800, 3))
        rotation = Rotation.from_euler('xyz', [15, 25, 35], degrees=True).as_matrix()
        points = local @ rotation.T+[.1, -.7, .4]
        pipeline = ObbQueries()
        pipeline.processor.camera = np.array([.1, -.3, .4])
        result = pipeline(points)
        center, top = result.points[result.grasps]
        np.testing.assert_allclose(center, result.fit['center'])
        np.testing.assert_allclose(top[:2], center[:2])
        self.assertEqual(top[2], points[:, 2].max())
        self.assertFalse(np.allclose(result.fit['obb_rotation'], np.eye(3)))
        R, extent = np.array(result.fit['obb_rotation']), np.array(result.fit['obb_extent_m'])
        self.assertTrue((abs((points-center) @ R) <= extent/2+1e-12).all())
        np.testing.assert_array_equal(result.model_points, points)  # no synthetic contact faces

    def test_planar_obb_does_not_invent_hidden_thickness(self):
        x, z = np.meshgrid(np.linspace(-.04, .04, 15), np.linspace(.3, .46, 20))
        points = np.column_stack([x.ravel(), np.full(x.size, -.7), z.ravel()])
        result = ObbQueries()(points)
        self.assertLess(min(result.fit['obb_extent_m']), 1e-10)
        self.assertEqual(result.centroids[1].point[2], .46)

    def test_partial_noisy_superquadric_has_a_closed_finite_volume_and_small_measured_error(self):
        angle, z = np.meshgrid(np.linspace(-1.3, 1.3, 40), np.linspace(-.055, .055, 24))
        points = np.column_stack([.033*np.sin(angle).ravel(), .033*np.cos(angle).ravel(), z.ravel()])
        points += np.random.default_rng(1).normal(0, .0003, points.shape)
        points += [.1, -.7, .4]
        backend = SuperquadricCompletion()
        backend.processor.camera = np.array([.1, -.3, .4])
        result = backend(points)
        self.assertLess(result.fit['median_error_m'], .002)
        self.assertTrue(np.isfinite(result.completed).all())
        center, R = np.array(result.fit['center']), np.array(result.fit['rotation'])
        radius = superquadric_log_radius((result.solid_points-center) @ R,
                                        np.array(result.fit['axes_m']), result.fit['exponents'])
        self.assertLess(radius.max(), 1e-8)
        self.assertTrue((np.array(result.fit['axes_m']) > 0).all())


def mesh_for(model, data, name):
    vertices, triangles = [], []
    offset = 0
    for geom in np.flatnonzero(model.geom_bodyid == model.body(name).id):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[geom]
        v = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]]
        vertices.append(v @ data.geom_xmat[geom].reshape(3, 3).T+data.geom_xpos[geom])
        triangles.append(model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh]+model.mesh_facenum[mesh]]+offset)
        offset += len(v)
    result = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.concatenate(vertices)),
                                     o3d.utility.Vector3iVector(np.concatenate(triangles)))
    return result


def replay(reference):
    raw = json.loads((reference/'configs/m0609/calibration.json').read_text())
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = raw['rotation'], raw['translation']
    transform = np.linalg.inv(ModelKinematics(CameraGeometry()).pinch_controller) @ transform
    transform[:3, 3] *= 1000
    geometry = CameraGeometry(transform)
    model = mujoco.MjModel.from_xml_path(str(reference/'assets/scene/scene_m0609.mjcf'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out = ROOT/'Agent_util/artifacts/shape_backends'
    out.mkdir(parents=True, exist_ok=True)
    sources = [
        '20261202T022424_628019Z_final_grasp_feasible_sam2_geometric_m0609_9ca2b6c8',
        '20261202T022439_754053Z_final_grasp_feasible_sam2_geometric_m0609_4aebb1f4',
        '20261202T022455_021662Z_final_grasp_feasible_sam2_geometric_m0609_6626e1ec']
    rows = []
    for source in sources:
        folder = ROOT/'Agent_util/artifacts/orbit'
        metadata = json.loads((folder/(source+'.json')).read_text())
        saved = np.load(folder/(source+'_data.npz'))
        name, pose = metadata['target_cloud_labels'][0], metadata['controller_tcp']
        views = [View(*[saved[f'view_{i}_{key}'] for key in
                       ('rgb', 'depths', 'mask', 'ownership', 'intrinsics', 'base_camera')], view_name)
                 for i, view_name in enumerate(metadata['view_names'])]
        truth = mesh_for(model, data, name)
        o3d.utility.random.seed(0)
        gt = np.asarray(truth.sample_points_uniformly(12000).points)
        vertices = np.asarray(truth.vertices)
        center = (vertices.min(0)+vertices.max(0))/2
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(truth))
        row = dict(target=name, truth_size_mm=(np.ptp(vertices, axis=0)*1000).tolist(), methods=[])
        draw = []
        for backend in ('geometric', 'superquadric', 'obb'):
            args = create_parser().parse_args(['--grasp-backend', backend])
            engine = GraspEngine(args, geometry)
            engine.configure(saved['intrinsics'], saved['depths'][0].shape,
                SimpleNamespace(gripper_region=cv2.imread(str(reference/'configs/m0609/gripper_mask.png'), 0) > 0))
            result = DetectionResult(saved['masks'], np.zeros((1, 4)), np.zeros(1, int), [name], np.ones(1), np.ones(1), 'fine')
            plans = engine.plan(saved['rgb'], saved['depths'], result, saved['intrinsics'], pose, saved['joints_rad'], views=views)
            if name not in engine.predictions:
                row['methods'].append(dict(backend=backend, error=engine.diagnostics[name]))
                continue
            prediction = engine.predictions[name]
            surface = prediction.completed
            accuracy = scene.compute_distance(o3d.core.Tensor(surface.astype(np.float32))).numpy()
            coverage = cKDTree(surface).query(gt)[0] <= .005
            record = dict(backend=backend, fit=prediction.fit, latency=prediction.latency, poses=len(plans),
                surface_mean_error_mm=float(accuracy.mean()*1000), gt_surface_coverage_5mm=float(coverage.mean()),
                center_error_mm=float(np.linalg.norm(np.asarray(prediction.fit['center'])-center)*1000))
            row['methods'].append(record)
            draw.append((backend, surface, prediction.points[:-2], prediction.points[prediction.grasps]))
            GraspRecorder(args, geometry, out).save(bgr=cv2.cvtColor(saved['rgb'], cv2.COLOR_RGB2BGR),
                depth=saved['depths'][0], depths=saved['depths'], result=result, intrinsics=saved['intrinsics'], pose=pose,
                joints=saved['joints_rad'], plans=plans, selected=engine.best(plans), engine=engine, stage='final_grasp',
                stamp_ns=metadata['rgb_stamp_ns'], views=views)
            print(name, backend, 'size_mm', np.round(np.asarray(prediction.fit['size_m'])*1000, 1).tolist(),
                  'error_mm', round(record['surface_mean_error_mm'], 2), 'coverage', round(record['gt_surface_coverage_5mm'], 3),
                  'poses', len(plans), flush=True)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(draw), 3, figsize=(12, 4*len(draw)), squeeze=False)
        for r, (backend, surface, observed, queries) in enumerate(draw):
            for c, (x, y, title) in enumerate(((0, 2, 'Front X/Z'), (1, 2, 'Side Y/Z'), (0, 1, 'Top X/Y'))):
                ax = axes[r, c]
                ax.scatter(gt[:, x]*1000, gt[:, y]*1000, c='lightgray', s=1)
                ax.scatter(surface[:, x]*1000, surface[:, y]*1000, c='tab:blue', s=1)
                ax.scatter(observed[:, x]*1000, observed[:, y]*1000, c='tab:red', s=.5)
                ax.scatter(queries[:, x]*1000, queries[:, y]*1000, c='orange', marker='x', s=45)
                ax.set_title(backend+' | '+title)
                ax.set_aspect('equal', adjustable='box')
                ax.set_xlabel('mm')
        fig.suptitle(name+' | gray: mesh truth, red: measured, blue: fitted / OBB display, orange: queries')
        fig.tight_layout()
        fig.savefig(out/(name+'_comparison.png'), dpi=150)
        plt.close(fig)
        rows.append(row)
    (out/'report.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-root', type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ShapeTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.reference_root:
        replay(args.reference_root.resolve())
