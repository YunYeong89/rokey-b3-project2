"""Package FP+ICP selection, frontal mid-height, pad insertion and portable inference.

python Agent_util/validate_foundationpose.py [--inference]
Inference fixtures render the exact scanned library meshes; truth is evaluation
only. They do not establish physical robot pose accuracy.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision_project.grasp import GraspEngine, frontal_center
from vision_project.mesh_grasp import FoundationPosePipeline, bounding_box_center, rigid, transform_points
from vision_project.model_loader import load_foundationpose
from vision_project.perception import create_parser
from vision_project.robot import CameraGeometry, SCAN_J


class FoundationPoseTests(unittest.TestCase):
    def test_default_backend_and_lazy_model_loading(self):
        args = create_parser().parse_args([])
        self.assertEqual(args.grasp_backend, 'foundationpose')
        self.assertFalse(args.normal)
        engine = GraspEngine(args, CameraGeometry())
        self.assertIsInstance(engine.pipeline, FoundationPosePipeline)
        self.assertIsNone(engine.pipeline.estimator)

    def test_bbox_center_is_not_point_density_centroid(self):
        box = np.array([[x,y,z] for x in (-.03,.03) for y in (-.02,.02) for z in (.2,.4)])
        points = np.vstack((box, np.tile(box[0], (100,1))))
        center, source = bounding_box_center(points)
        np.testing.assert_allclose(center, [0,0,.3], atol=1e-10)
        self.assertGreater(np.linalg.norm(points.mean(0)-center), .05)
        flat = points.copy(); flat[:,1] = .4
        center, source = bounding_box_center(flat)
        np.testing.assert_allclose(center, [0,.4,.3])
        self.assertIn('degenerate', source)

    def test_frontal_mid_height_and_width_retain_registered_depth(self):
        # Many bottom points and an off-center canonical origin must not lower
        # the requested half-height. This is neither CoM nor a density centroid.
        points = np.array([[-.04,-.6,.2],[.06,-.6,.4],[-.04,-.64,.2],[.06,-.64,.4]])
        points = np.vstack((points, np.tile(points[0],(100,1))))
        center = frontal_center(points, [.07,-.625,.23], [0,-1,0])
        np.testing.assert_allclose(center, [.01,-.625,.3])

    def frame(self, distance=.55):
        args = create_parser().parse_args([])
        engine = GraspEngine(args, CameraGeometry())
        k, shape = (610.,610.,319.5,239.5), (480,640)
        engine.configure(k, shape, SimpleNamespace(gripper_region=None,args=args))
        q = np.radians(SCAN_J)
        pose = engine.tf.controller_pose(engine.tf.base_tcp(q))
        camera = engine.geometry.base_camera(pose)
        # 가까운 .45 m 장면은 pre-grasp의 J3가 약 139도로 펜던트 제한을 넘습니다.
        center = camera[:3,3]+distance*np.r_[camera[:2,2]/np.linalg.norm(camera[:2,2]),0.]
        center[2] = camera[2,3]-.12
        v,u = np.mgrid[:shape[0],:shape[1]]
        ray = np.stack(((u-k[2])/k[0],(v-k[3])/k[1],np.ones(shape)),-1)@camera[:3,:3].T
        depth = (center[1]+.03-camera[1,3])/ray[...,1]
        hit = camera[:3,3]+depth[...,None]*ray
        mask = (depth>0)&(abs(hit[...,0]-center[0])<.03)&(abs(hit[...,2]-center[2])<.05)
        depth = np.where(mask,depth,0.).astype(np.float32)
        result = SimpleNamespace(masks=[mask],scores=[.9],labels=['item'])
        return engine,depth,result,k,pose,q

    def test_unreachable_pre_grasp_is_not_executed_despite_valid_mask(self):
        engine,depth,result,k,pose,q = self.frame(distance=.45)
        self.assertGreater(result.masks[0].sum(), 100)
        self.assertFalse(engine.normal_plan(depth,result,k,pose,q))
        self.assertEqual(engine.diagnostics['item']['failure'], 'normal_ik_or_joint_limit')

    def test_pad_center_is_20mm_inward_and_tcp_offset_is_separate(self):
        engine,depth,result,k,pose,q = self.frame()
        plans = engine.normal_plan(depth,result,k,pose,q)
        self.assertTrue(plans,engine.diagnostics)
        plan = plans[0]
        center = np.array(plan.terms['grasp_frontal_center_base_m'])
        np.testing.assert_allclose(plan.center-center,[0,-.02,0],atol=1e-10)
        pad = plan.tcp[:3,3]+plan.tcp[:3,2]*plan.terms['tcp_pad_offset_m']
        np.testing.assert_allclose(pad,plan.center,atol=1e-10)
        self.assertGreater(np.linalg.norm(plan.tcp[:3,3]-plan.center),.001)
        self.assertEqual(plan.terms['insertion_mm'],20)
        low,high = plan.terms['height_bounds_base_m']
        self.assertAlmostEqual(plan.center[2],(low+high)/2)

    def test_missing_checkpoint_is_not_a_geometry_fallback(self):
        engine,depth,result,k,pose,q = self.frame()
        class Missing:
            processor = SimpleNamespace()
            def __call__(self,points): raise FileNotFoundError('weights missing')
        engine.pipeline = Missing()
        with self.assertRaisesRegex(FileNotFoundError,'weights missing'):
            engine.registered_plan(np.zeros((*depth.shape,3),np.uint8),[depth],result,k,pose,q)

    def test_low_quality_uses_bbox_without_failed_mesh_geometry(self):
        engine,depth,result,k,pose,q = self.frame()
        class Rejected:
            processor = SimpleNamespace()
            def __call__(self,points):
                return SimpleNamespace(fit=dict(registration_accepted=False,similarity=.1))
        engine.pipeline = Rejected()
        plans = engine.registered_plan(np.zeros((*depth.shape,3),np.uint8),[depth],result,k,pose,q)
        self.assertTrue(plans)
        self.assertTrue(plans[0].terms['fallback'])
        self.assertIn('bbox',plans[0].terms['center_source'])
        self.assertIsNone(engine.predictions['item'].completed)

    def test_registered_mesh_height_bounds_override_object_origin(self):
        engine,depth,result,k,pose,q = self.frame()
        points = engine.geometry.mask_to_base(depth,result.masks[0],k,pose)
        center = (points.min(0)+points.max(0))/2
        mesh = np.vstack((points,points+[0,-.04,0]))
        registration = SimpleNamespace(fit=dict(registration_accepted=True),
            object_pose=rigid(np.eye(3),center+[0,-.02,-.025]),model_points=mesh,
            mesh_parts=[(mesh,np.empty((0,3),int))])
        plans = engine.normal_plan(depth,result,k,pose,q,registration=registration)
        self.assertTrue(plans)
        self.assertAlmostEqual(plans[0].center[2],(mesh[:,2].min()+mesh[:,2].max())/2)
        self.assertNotAlmostEqual(plans[0].center[2],registration.object_pose[2,3])

    def test_unmatched_cloud_fails_actual_similarity_gate(self):
        pipeline = FoundationPosePipeline()
        pipeline.estimator = SimpleNamespace(register=lambda *a,**kw:(rigid(np.eye(3),[0,0,.7]),{}))
        pipeline.view = np.zeros((32,32,3),np.uint8),np.ones((32,32),bool),np.array([30,30,16,16]),np.eye(4)
        pipeline.depths = np.full((1,32,32),.7,np.float32)
        x,y = np.meshgrid(np.linspace(-.25,.25,32),np.linspace(-.25,.25,32))
        result = pipeline(np.c_[x.ravel(),y.ravel(),np.full(x.size,.7)])
        self.assertFalse(result.fit['registration_accepted'])
        self.assertFalse(result.fit['quality_checks']['similarity'])
        self.assertEqual(len(result.fit['ranking']),3)


def inference(output):
    import torch
    from vision_project.mesh_check import RegistrationReport
    torch.set_num_threads(4); torch.manual_seed(0)
    report = RegistrationReport(None,output,'foundationpose','auto')
    runtime = load_foundationpose()
    k = np.array([600.,600.,320.,240.]); camera = np.eye(4)
    rows = []
    for index,asset in enumerate(report.pipeline.assets):
        renderer = runtime.MeshRenderer(asset.parts)
        truth = rigid(Rotation.from_euler('xyz',[90,8,15],degrees=True).as_matrix(), [.015,-.01,.65])
        rgb,depth,_ = renderer.render([truth],k,480,640)
        rgb = np.rint(rgb[0]*255).astype(np.uint8)
        depth = depth[0];mask = depth>0
        rng = np.random.default_rng(index)
        depth[mask] += rng.normal(0,.001,mask.sum())
        v,u = np.nonzero(mask)
        points = np.c_[(u-k[2])*depth[v,u]/k[0],(v-k[3])*depth[v,u]/k[1],depth[v,u]]
        pid = report.pipeline.config['objects'][asset.key]['products'][0]
        row = report.evaluate(pid,points,camera,rgb,depth,mask,k)
        row['evaluation_only_true_pose'] = truth.tolist()
        if row.get('selected_asset')==asset.key:
            estimated = np.array(row['registration']['T_base_object'])
            row['center_error_mm'] = float(np.linalg.norm(estimated[:3,3]-truth[:3,3])*1000)
        rows.append(row)
        report.save(fixture='controlled gray render of the exact scanned mesh; not a real camera accuracy test')
    if not all(row['passed'] for row in rows):
        raise SystemExit('Some synthetic reference-mesh registrations failed quality/shape checks; inspect report.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'images/mesh_check/foundationpose_package_20261203')
    args=parser.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FoundationPoseTests))
    if not result.wasSuccessful():raise SystemExit(1)
    if args.inference:inference(args.output)
