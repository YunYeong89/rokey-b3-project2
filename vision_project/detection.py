"""ROS flow: upper-category scan/approach -> individual selection -> centered observation -> checked grasp.
SAM3 fine detection uses --coarse-backend dino-reference (default), dino-clip or sam3 for category scan/routing.
--coarse-backend direct retains the direct SAM3 whole-frame/frontal pick flow.

--scan keeps detection-only observation; --grasp plans and re-observes; --pick executes once.
"""
import json
import sys
from dataclasses import replace
from queue import Empty, SimpleQueue
import time

import cv2
import numpy as np
import rclpy
from rclpy.utilities import remove_ros_args
from std_srvs.srv import Trigger

from vision_project import calibration
from vision_project.detect_obj import ObjectDetector
from vision_project.perception import create_parser, empty_payload
from vision_project.grasp_recording import GraspRecorder
from vision_project.motion_gate import PickRestart
from vision_project.robot import (CameraGeometry, HOME_J, SCAN_J, ObservationRobot,
                                  NORMAL_VELOCITY, NORMAL_ACC, task_pose)


class GraspDetector(ObjectDetector):
    """Publish detections and checked grasp plans; one inference thread owns all motion."""
    def __init__(self, args):
        super().__init__(args, CameraGeometry(calibration.load()))
        self.commands = SimpleQueue()
        self.state = 'start' if args.scan else 'detecting'
        self.direct = args.model == 'sam3' and getattr(args, 'coarse_backend', 'direct') == 'direct'
        self.fresh_after_ns = 0
        self.engine = None
        self.recorder = None
        self.grasp_recording = None
        if args.grasp:
            from vision_project.grasp import GraspEngine
            self.engine = GraspEngine(args, self.pipeline.geometry)
            self.recorder = GraspRecorder(args, self.pipeline.geometry)
        self.far, self.plans, self.selected = None, [], None
        self.rg, self.gripper_closed = None, False
        self.plan_joints = None
        self.target_views = []
        self.target_label = None
        self.focus_view = None
        self.joint_history = None
        if args.grasp and args.orbit and not getattr(args, 'normal', False) and args.orbit_mode == 'continuous':
            from sensor_msgs.msg import JointState
            from rclpy.qos import qos_profile_sensor_data
            from vision_project.robot import JointHistory
            self.joint_history = JointHistory()
            namespace = args.robot_namespace.rstrip('/').rsplit('/', 1)[0]
            topic = args.joint_state_topic or namespace+'/joint_states'
            self.joint_subscription = self.node.create_subscription(JointState, topic, self.joint_history.callback,
                qos_profile_sensor_data, callback_group=self.callback_group)
            print(f'Continuous observation joint states: {topic}', flush=True)
        frontal = getattr(args, 'normal', False) or args.grasp_backend == 'foundationpose'
        profile = dict(velocity=NORMAL_VELOCITY, acceleration=NORMAL_ACC) if frontal else {}
        self.robot = ObservationRobot(self.node, self.callback_group, args.robot_namespace, args.motion_timeout,
                                      configure=getattr(args, 'configure_tool', True),
                                      emergency=getattr(args, 'emergency', False), role='worker', **profile)
        self.services = [
            self.node.create_service(Trigger, 'get_detections', self.get_detections, callback_group=self.callback_group),
            self.node.create_service(Trigger, 'get_grasp_positions', self.get_positions, callback_group=self.callback_group),
            self.node.create_service(Trigger, 'scan_objects', lambda request, response: self.queue('scan', response),
                                     callback_group=self.callback_group),
            self.node.create_service(Trigger, 'home_pose', lambda request, response: self.queue('home', response),
                                     callback_group=self.callback_group)]

    def queue(self, command, response):
        self.commands.put(command)
        response.success, response.message = True, f'{command} observation motion queued'
        return response

    def run(self):
        try:
            return super().run()
        finally:
            if self.rg is not None:
                self.rg.close_connection()

    def set_instruction(self, text):
        super().set_instruction(text)
        if self.args.scan:
            self.far, self.plans, self.selected, self.plan_joints = None, [], None, None
            self.target_views, self.target_label = [], None
            self.focus_view = None
            if self.state == 'waiting' and (self.direct or self.pipeline.map_recorded):
                self.state = ('fine' if self.direct else 'select') if text else 'waiting'
            elif self.state not in ('start', 'scan'):
                self.state = 'rescan'
            self.result = empty_payload('moving')

    def settle_after_motion(self, state):
        self.fresh_after_ns = self.node.get_clock().now().nanoseconds+int(self.args.settle*1e9)
        self.state = state
        self.detect_tries = 0  # 새 시점: 집기 검출 시도 횟수를 다시 셈

    def record_grasp(self, context, error=None):
        try:
            self.grasp_recording = self.recorder.save(**context, plans=self.plans, selected=self.selected,
                                                       engine=self.engine, error=error)
            print(f'Grasp images: {self.grasp_recording["overlay"]}', flush=True)
            if 'summary' in self.grasp_recording:
                print(f'Object geometry images: {self.grasp_recording["summary"]}', flush=True)
            print(f'Grasp diagnostic data: {self.grasp_recording["metadata"]}', flush=True)
        except (OSError, ValueError, TypeError, cv2.error) as failure:
            self.grasp_recording = {'error': str(failure)}
            print(f'Could not save grasp images: {failure}', flush=True)

    def process(self, frame):
        bgr, depth = frame
        record_context, recorded = None, False
        try:
            while True:
                try:
                    command = self.commands.get_nowait()
                except Empty:
                    break
                if command == 'scan':
                    self.args.scan = True
                if command == 'plan':
                    if self.state == 'grasp_ready':
                        self.state = 'grasp_refine'
                else:
                    self.plans, self.selected = [], None
                    self.target_views, self.target_label = [], None
                    self.focus_view = None
                    self.state = 'start' if command == 'scan' else 'home'
            if self.state in ('start', 'home', 'rescan'):
                home_only = self.state == 'home'
                if self.state != 'rescan':
                    self.publish(bgr, empty_payload('moving_home'))
                    self.robot.move(HOME_J)
                if not home_only:
                    self.publish(bgr, empty_payload('moving_scan'))
                    self.robot.move(SCAN_J)
                first = ('fine' if self.pipeline.instruction else 'waiting') if self.direct else 'scan'
                self.settle_after_motion('home_ready' if home_only else first)
                return bgr, 'Waiting for a fresh settled RGB-D frame'
            if self.source.stamp_ns < self.fresh_after_ns:
                return bgr, 'Waiting for a fresh settled RGB-D frame'
            if self.state in ('waiting', 'home_ready', 'error', 'picked', 'grasp_ready'):
                if self.state == 'home_ready':
                    self.publish(bgr, empty_payload('home_ready'))
                return bgr, f'{self.state}: type an English instruction or request /scan_objects'
            intrinsics = self.camera_intrinsics()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if self.engine is not None:
                self.engine.configure(intrinsics, depth.shape, self.pipeline)
            # 모델 초기화가 오래 걸려도 TCP와 관절값은 바로 이어 읽어 같은 상태끼리 비교합니다.
            pose = self.robot.pose()
            if self.engine is not None:
                joints = np.radians(self.robot.joints())
                self.robot.validate_model(self.engine.tf, joints, pose)
            if self.state == 'scan':
                result = self.pipeline.scan(rgb, depth, intrinsics, pose)
                self.state = 'select' if self.pipeline.instruction else 'waiting'
                payload = self.pipeline.payload(result, depth, intrinsics, pose)
                payload.update(ready=False, state=self.state)
            elif self.state == 'select':
                category = getattr(self, 'pick_category', None)
                print(f'Pick category selection: {category or "instruction match"}', flush=True)
                points, corners, scores = (self.pipeline.select_category(category) if category is not None
                                           else self.pipeline.select_category())
                base_camera = self.pipeline.geometry.base_camera(pose)
                if category is not None:
                    from vision_project.perception import category_region
                    self.pipeline.region = category_region(corners, base_camera[:3, 2])
                else:
                    self.pipeline.set_region(points, base_camera)
                self.publish(bgr, empty_payload('approaching_category'))
                validator = None
                if self.engine is not None:
                    base_camera = self.pipeline.geometry.base_camera(pose)
                    self.far = self.engine.surfaces([depth], intrinsics, pose, stride=8), base_camera[:3, 3]
                    if not getattr(self.args, 'normal', False):
                        # 범주로 다가가는 이동 경로가 매대(잰 면)와 부딪히지 않는 시점만
                        validator = self.engine.observation_validator([depth], intrinsics, pose, joints)
                # 범주 접근은 inventory와 같은 시점입니다. 정면 수평 자세는 최종 집기에만 고정합니다.
                print(f'Pick category approach: {len(points)} measured points; '
                      f'center {np.round(np.mean(corners, axis=0)*1000, 1).tolist()} mm', flush=True)
                distance = self.robot.approach(corners, intrinsics, self.pipeline.geometry, validator)
                print(f'Category {self.pipeline.parent}: observation distance {distance:.3f} m; scores {scores}', flush=True)
                self.settle_after_motion('fine')
                return bgr, 'Category approach finished; waiting for a fresh frame'
            elif self.state in ('fine', 'grasp_refine'):
                refining = self.state == 'grasp_refine'
                if not refining:
                    self.target_views, self.target_label = [], None
                    self.focus_view = None
                if self.engine is not None:
                    self.plans, self.selected, self.grasp_recording = [], None, None
                    record_context = dict(bgr=bgr, depth=depth, result=None, intrinsics=intrinsics, pose=pose,
                                          joints=joints.copy(), stamp_ns=self.source.stamp_ns,
                                          stage='final_grasp' if refining else 'pre_grasp_observation',
                                          instruction=self.pipeline.instruction, planning_attempted=False,
                                          product_id=getattr(self, 'record_product_id', None),
                                          order_id=getattr(self, 'record_order_id', None))
                failure = None
                try:
                    if refining and getattr(self, 'focus_view', None) is not None:
                        from vision_project.perception import DetectionResult, boxes_of
                        anchor = self.focus_view
                        points = self.view_points(anchor)
                        mask = (self.pipeline.reproject(points, depth, intrinsics, pose) if self.direct else
                                self.pipeline.track_target(rgb, depth, intrinsics, pose, points)[0])
                        result = DetectionResult(mask[None], boxes_of(mask[None]), np.zeros(1, int),
                            [self.target_label], np.array([np.median(depth[mask & (depth > 0)])]), np.ones(1), 'fine')
                    else:
                        result = (self.pipeline.single if self.direct else self.pipeline.fine)(rgb, depth, intrinsics, pose)
                    if not len(result.masks):
                        failure = 'Requested object was not segmented at this observation pose'
                except ValueError as error:
                    if self.engine is None or not str(error).startswith('Orbit target'):
                        raise
                    failure = str(error)
                if failure is not None and self.engine is not None:
                    # 집기: 한 장으로 판단하지 않고 --pick-detect-frames 장까지 새 프레임으로 다시 찾음
                    tries = max(1, int(getattr(self.args, 'pick_detect_frames', 5)))
                    self.detect_tries = getattr(self, 'detect_tries', 0)+1
                    stage = 'frontal' if refining else 'category'
                    if self.detect_tries < tries:
                        self.fresh_after_ns = self.source.stamp_ns+int(
                            getattr(self.args, 'pick_detect_interval', .3)*1e9)
                        print(f'Pick {stage} detection {self.detect_tries}/{tries}: {failure}; next frame', flush=True)
                        return bgr, f'Pick {stage} detection {self.detect_tries}/{tries} failed; waiting for the next frame'
                    if not refining and not self.direct:
                        result = self.retry_fine(rgb, depth, intrinsics, pose)
                        failure = None if len(result.masks) else failure
                    if failure is not None:
                        raise ValueError(f'{failure} ({tries} frames)')
                self.detect_tries = 0
                if record_context is not None:
                    record_context['result'] = result
                payload = self.pipeline.payload(result, depth, intrinsics, pose)
                if self.engine is not None:
                    if not len(result.masks):
                        raise ValueError('Requested object was not segmented at this observation pose')
                    normal = getattr(self.args, 'normal', False)
                    self.robot.gate.wait()
                    depths = [depth] if normal else self.still_depths(depth, joints)
                    views = ()
                    if not normal and not refining and (self.args.grasp_backend == 'foundationpose' or
                            self.args.grasp_backend in ('octmae', 'geometric', 'superquadric', 'obb', 'mesh') and getattr(self.args, 'orbit', False)):
                        # Observe a single physical instance; never mix same-product neighbors' views.
                        index = max(range(len(result.masks)), key=lambda i: (result.scores[i], result.masks[i].sum()))
                        result = replace(result, masks=result.masks[[index]], boxes=result.boxes[[index]],
                            groups=result.groups[[index]], labels=[result.labels[index]],
                            depths=result.depths[[index]], scores=result.scores[[index]])
                        record_context['result'] = result
                        self.pipeline.focus(result.masks[0], depth, intrinsics, pose)
                        self.target_label = result.labels[0]
                    if not normal and refining and self.args.grasp_backend in ('octmae', 'geometric', 'superquadric', 'obb', 'mesh') and getattr(self.args, 'orbit', False):
                        # Detailed motion belongs at the reached individual view, after stage-2 selection/approach.
                        if not getattr(self, 'target_views', ()):
                            self.observe_orbit(rgb, depths, result.masks[0], intrinsics, pose, joints)
                        views = self.target_views[1:]
                    record_context.update(depths=depths, views=views,
                                          orbit_diagnostics=getattr(self.engine, 'orbit_diagnostics', []))
                    self.publish(bgr, empty_payload('planning_grasp' if refining else 'planning_pre_grasp'))
                    print(f'Pick {"grasp" if refining else "individual observation"} planning: '
                          f'{getattr(self, "record_product_id", None) or self.pipeline.instruction}; '
                          f'backend={"normal" if normal else self.args.grasp_backend}', flush=True)
                    record_context['planning_attempted'] = True
                    options = dict(region=self.pipeline.region, far=self.far, observe_only=not refining)
                    if views:
                        options.update(views=views, complete_primary=not refining)
                    self.robot.gate.wait()
                    if normal:
                        record_context['stage'] = 'normal_grasp' if refining else 'pre_grasp_observation'
                        self.plans = self.engine.normal_plan(depth, result, intrinsics, pose, joints,
                                                             observe_only=not refining)
                    else:
                        self.plans = self.engine.plan(rgb, depths, result, intrinsics, pose, joints, **options)
                    self.robot.gate.wait()
                    self.selected = self.engine.best(self.plans)
                    self.record_grasp(record_context, error=None if self.selected is not None else 'No feasible pose')
                    recorded = True
                    if self.selected is None:
                        raise ValueError(f'No feasible {"grasp" if refining else "pre-grasp observation"} pose: {self.engine.stats}')
                    self.robot.validate_plan(self.engine.tf, self.selected)
                    if not refining:
                        index = self.selected.terms['mask_index'] if normal else result.labels.index(self.selected.terms['label'])
                        self.pipeline.focus(result.masks[index], depth, intrinsics, pose)
                        if normal or self.args.grasp_backend == 'foundationpose' or (self.args.grasp_backend in ('octmae', 'geometric', 'superquadric', 'obb', 'mesh') and getattr(self.args, 'orbit', False)):
                            from vision_project.grasp import View
                            target = result.masks[index]
                            core = cv2.erode(target.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                            self.focus_view = View(rgb.copy(), depths, core, target.copy(), intrinsics,
                                self.pipeline.geometry.base_camera(pose), 'selected_stage2')
                            self.target_label = result.labels[index]
                        self.grip(self.selected.gap*1000)
                        self.move_pick_path(self.selected.pre, 'observation', getattr(self.args, 'observe_speed', 1.))
                        self.settle_after_motion('grasp_refine')
                        return bgr, 'At centered pre-grasp observation; waiting for fresh RGB-D to refine the grasp'
                    self.plan_joints = joints.copy()
                    payload.update(detection_only=False, grasp_backend='normal' if normal else self.args.grasp_backend, grasps=self.engine.payload(self.plans),
                                   selected_grasp=self.engine.payload([self.selected])[0], state='grasp_ready', ready=True,
                                   observation_quality=getattr(self.engine, 'diagnostics', {}),
                                   grasp_recording=self.grasp_recording,
                                   orbit_diagnostics=getattr(self.engine, 'orbit_diagnostics', []),
                                   capture_stamp_ns=record_context['stamp_ns'])
                    self.state = 'grasp_ready'
                    if self.args.pick:
                        self.publish(self.pipeline.render(bgr, result), payload)
                        self.execute(payload)
                        return bgr, 'Picked; stopped at pre-grasp plus 10 mm in height'
            elif self.state == 'detecting':
                result = self.pipeline.single(rgb, depth, intrinsics, pose)
                payload = self.pipeline.payload(result, depth, intrinsics, pose)
            else:
                return bgr, f'{self.state}: type an English instruction or request /scan_objects'
            payload['robot_tcp_mm_zyz_deg'] = list(pose)
            overlay = self.pipeline.render(bgr, result)
            self.publish(overlay, payload)
            return overlay, f'{self.state}: {len(result.masks)} detections, {payload["clusters"]} groups'
        except (ValueError, RuntimeError, TimeoutError, ConnectionError) as error:
            if record_context is not None and not recorded:
                self.record_grasp(record_context, error=str(error))
            failed_stage = self.state
            self.state = 'error'
            payload = empty_payload('error')
            payload['error'] = str(error)
            payload['state_at_failure'] = failed_stage
            if self.engine is not None:
                payload['observation_quality'] = getattr(self.engine, 'diagnostics', {})
                payload['grasp_recording'] = self.grasp_recording
                payload['orbit_diagnostics'] = getattr(self.engine, 'orbit_diagnostics', [])
            self.publish(bgr, payload)
            print(f'Detection stopped: stage={failed_stage}, '
                  f'product={getattr(self, "record_product_id", None)}; {error}', flush=True)
            return bgr, str(error)

    def get_detections(self, request, response):
        response.success = bool(self.result['ready']) and time.monotonic()-self.updated < 3.
        response.message = json.dumps(self.result)
        return response

    def still_depths(self, depth, joints):
        depths = [depth]
        stamp = self.source.stamp_ns
        while len(depths) < self.args.grasp_frames:
            _, later_stamp, (_, later) = self.source.read(timeout=3.)
            if later_stamp > stamp and later_stamp >= self.fresh_after_ns:
                depths.append(later)
                stamp = later_stamp
        if abs(np.radians(self.robot.joints())-joints).max() > .01:
            raise RuntimeError('Robot moved during the still RGB-D capture')
        return depths

    def view_points(self, view):
        from vision_project.grasp import measured
        return measured(view.depths, self.engine.gripper, view.intrinsics, view.base_camera,
                        stride=1, region=view.mask)

    def observe_orbit(self, rgb, depths, mask, intrinsics, pose, joints):
        if getattr(self.args, 'orbit_mode', 'stopped') == 'stopped':
            return self.observe_orbit_stopped(rgb, depths, mask, intrinsics, pose, joints)
        return self.observe_orbit_continuous(rgb, depths, mask, intrinsics, pose, joints)

    def observe_orbit_continuous(self, rgb, depths, mask, intrinsics, pose, joints):
        """One controller motion; infer masks and integrate depth while the robot keeps moving."""
        from types import SimpleNamespace
        from vision_project.grasp import Fusion, View
        from vision_project.planning import GraspPlanner, ARM_GAP
        if self.joint_history is None:
            raise ValueError('Continuous observation requires stamped actual joint states')
        anchor_q, _ = self.joint_history.at(self.source.stamp_ns, timeout=1.)
        if abs(anchor_q-joints).max() > .01:
            raise ValueError('Stamped joint states disagree with the stationary controller pose')
        core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        anchor = View(rgb.copy(), depths, core, mask.copy(), intrinsics,
            self.pipeline.geometry.base_camera(pose), 'scan2', self.source.stamp_ns,
            getattr(self.source, 'depth_stamp_ns', self.source.stamp_ns), joints.copy())
        self.target_views = [anchor]
        points = self.view_points(anchor)
        if not len(points):
            raise ValueError('Continuous observation target has no measured depth')
        path, scene, touching = self.engine.continuous_orbit(
            np.percentile(points, (2, 98), axis=0).mean(0), depths, intrinsics, pose, joints)
        self.robot.validate_plan(self.engine.tf, SimpleNamespace(pre=path[0], reach=path[1:], leave=np.empty((0, 6))))
        diagnostic = self.engine.orbit_diagnostics[0]
        diagnostic.update(status='moving', frames=[], rejected_frames=0, accepted_frames=0, rejected_by={})
        def rejected(reason):
            diagnostic['rejected_frames'] += 1
            diagnostic['rejected_by'][reason] = diagnostic['rejected_by'].get(reason, 0)+1
        fusion = Fusion(views=2)
        fusion.add(anchor, self.engine.gripper)
        # Both clocks are ROS header times; no service-receipt timestamps or desired joints are used.
        motion = self.robot.start_spline(path[1:])
        deadline = self.robot.gate.clock()+self.args.motion_timeout
        last_camera = anchor.base_camera
        try:
            while not motion.done():
                self.robot.gate.wait()
                if self.robot.gate.clock() >= deadline:
                    raise TimeoutError('Continuous observation spline timed out')
                try:
                    _, stamp, (bgr, depth) = self.source.read(timeout=.1)
                except TimeoutError:
                    continue
                depth_stamp = self.source.depth_stamp_ns
                frame_info = dict(rgb_stamp_ns=int(stamp), depth_stamp_ns=int(depth_stamp))
                if abs(stamp-depth_stamp) > 10_000_000:
                    rejected('rgb_depth_skew')
                    continue
                try:
                    q, bracket = self.joint_history.at(depth_stamp)
                except ValueError:
                    rejected('joint_time_bracket')
                    continue
                if not GraspPlanner.clear(scene, q, ARM_GAP, touching):
                    raise RuntimeError('Measured spline motion violates the checked observation clearance')
                camera = self.engine.tf.base_camera(q)
                rotation = np.arccos(np.clip((np.trace(last_camera[:3, :3].T @ camera[:3, :3])-1)/2, -1., 1.))
                if (np.linalg.norm(camera[:3, 3]-last_camera[:3, 3]) < .015 and rotation < np.radians(5)):
                    continue
                live_pose = self.engine.tf.controller_pose(self.engine.tf.base_tcp(q))
                K = self.camera_intrinsics()
                color = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                try:
                    target, tracking = self.pipeline.track_target(color, depth, K, live_pose, points)
                except ValueError:
                    rejected('target_support')
                    continue
                core = cv2.erode(target.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                view = View(color, [depth.copy()], core, target, K, camera, f'moving_{len(self.target_views):03d}',
                            int(stamp), int(depth_stamp), q.copy())
                fusion.add(view, self.engine.gripper)
                self.target_views.append(view)
                last_camera = camera.copy()
                frame_info.update(joint_bracket_ms=bracket/1e6, **tracking)
                diagnostic['frames'].append(frame_info)
                diagnostic['accepted_frames'] += 1
                payload = empty_payload('observing_orbit')
                payload.update(observation_mode='continuous', captured_views=len(self.target_views),
                               fused_target_points=len(fusion.cloud().points))
                self.publish(bgr, payload)
            self.robot.finish_spline(motion)
        except PickRestart:
            raise
        except BaseException:
            # A sensor/model failure must never leave a controller motion running in the background.
            if not motion.done():
                self.robot.stop_motion()
            raise
        self.settle_after_motion('fine')
        if abs(np.radians(self.robot.joints())-joints).max() > .01:
            raise RuntimeError('Continuous observation did not return to its anchor')
        diagnostic['status'] = 'completed'
        if len(self.target_views) < 2:
            raise ValueError('Continuous observation captured no matched, synchronized moving RGB-D views')
        print('Continuous observation: '+json.dumps(diagnostic), flush=True)

    def observe_orbit_stopped(self, rgb, depths, mask, intrinsics, pose, joints):
        """Collect four local, reversible excursions before planning the pre-grasp observation."""
        from types import SimpleNamespace
        from vision_project.grasp import View
        core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        anchor = View(rgb.copy(), depths, core, mask.copy(), intrinsics,
                      self.pipeline.geometry.base_camera(pose), 'scan2')
        self.target_views = [anchor]
        points = self.view_points(anchor)
        if not len(points):
            raise ValueError('Orbit target has no usable measured depth')
        center = np.percentile(points, (2, 98), axis=0).mean(0)
        for name, path, diagnostic in self.engine.orbit(center, depths, intrinsics, pose, joints):
            back = path[-2::-1]
            self.robot.validate_plan(self.engine.tf, SimpleNamespace(pre=path[0], reach=path[1:], leave=back))
            self.publish(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), empty_payload('observing_orbit'))
            self.robot.move_path(path[1:])
            self.settle_after_motion('fine')
            try:
                deadline = self.robot.gate.clock()+self.args.motion_timeout
                while True:
                    self.robot.gate.wait()
                    _, stamp, (bgr, depth) = self.source.read(timeout=3.)
                    if stamp >= self.fresh_after_ns:
                        break
                    if self.robot.gate.clock() > deadline:
                        raise TimeoutError('No fresh RGB-D after orbit motion')
                q, live_pose = np.radians(self.robot.joints()), self.robot.pose()
                self.robot.validate_model(self.engine.tf, q, live_pose)
                live_intrinsics = self.camera_intrinsics()
                frames = self.still_depths(depth, q)
                color = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                target, tracking = self.pipeline.track_target(color, depth, live_intrinsics, live_pose, points)
                core = cv2.erode(target.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                self.target_views.append(View(color.copy(), frames, core, target, live_intrinsics,
                    self.pipeline.geometry.base_camera(live_pose), name))
                diagnostic.update(status='captured', **tracking)
            except ValueError as error:
                diagnostic.update(status='unmatched', reason=str(error))
            finally:
                self.robot.move_path(back)
                self.settle_after_motion('fine')
            if abs(np.radians(self.robot.joints())-joints).max() > .01:
                raise RuntimeError('Robot did not return to the orbit anchor')
        print('Orbit observations: '+json.dumps(self.engine.orbit_diagnostics), flush=True)

    def hold_width(self, plan):
        """Grasp width (mm): the frontal mask width across the jaws minus --grip-squeeze, not a full close."""
        face = plan.terms.get('face_width_m')
        return None if face is None else max(0., min(face, plan.gap)*1000-self.args.grip_squeeze)

    def retry_fine(self, rgb, depth, intrinsics, pose):
        """범주 시점에서 대상 문구가 SAM3 기준을 못 넘으면 같은 영상으로 한 번 더: --pick-retry-confidence로 낮춰 찾고,
        재고 확인처럼 다른 상품 문구와 겨뤄 같은 물체(겹침 50% 이상)를 다른 상품이 더 높은 점수로 잡으면 뺌"""
        from vision_project.perception import same_mask
        low = float(getattr(self.args, 'pick_retry_confidence', .3))
        target = self.pipeline.fine(rgb, depth, intrinsics, pose, confidence=low)
        instruction, keep = self.pipeline.instruction, np.ones(len(target.masks), bool)
        others = sorted({p for row in getattr(self, 'products', {}).values() for p in row['sam3_prompts']}-{instruction})
        try:
            for prompt in others if len(target.masks) else []:
                self.pipeline.instruction = prompt
                other = self.pipeline.fine(rgb, depth, intrinsics, pose, confidence=low)
                for i, (mask, score) in enumerate(zip(target.masks, target.scores)):
                    if any(s > score and same_mask(mask, m, .5) for m, s in zip(other.masks, other.scores)):
                        keep[i] = False
        finally:
            self.pipeline.instruction = instruction
        print(f'Pick: "{instruction}" not segmented above the SAM3 threshold; retry at {low:g}: '
              f'{len(target.masks)} candidate(s), {int(keep.sum())} kept after other product prompts '
              f'(scores {np.round(target.scores, 3).tolist()})', flush=True)
        return replace(target, masks=target.masks[keep], boxes=target.boxes[keep], groups=target.groups[keep],
                       labels=[label for label, k in zip(target.labels, keep) if k], depths=target.depths[keep],
                       scores=target.scores[keep])

    def grip(self, width=None, hold=None):
        # Planning also needs an open gripper at the actual observation pose.
        from vision_project.onrobot import RG
        if self.rg is None:
            self.rg = RG('rg2', self.args.gripper_ip, self.args.gripper_port)
        with self.robot.gate.command():
            if hold:
                # 닫기 명령부터는 실제 파지 여부를 확정할 수 없으므로 집기 재시작 대상에서 제외합니다.
                self.robot.gate.set_phase('carrying')
                self.gripper_closed = True
            if width is None:
                self.rg.close_gripper()
            else:
                self.rg.move_gripper(int(round(width*10)))
        self.gripper_closed = width is None if hold is None else hold  # 닫은 뒤에는 쥐고 있다고 봄 (센서 판정 없이)
        time.sleep(.5)
        deadline = self.robot.gate.clock()+5.
        while True:
            self.robot.gate.wait()
            status = self.rg.status_word()
            if status & 0b1111100:
                raise RuntimeError(f'RG2 safety status: {status}')
            if not status & 1:  # 너비/물체 감지로 실패 처리하지 않음 (잘못 잡아도 그대로 진행)
                return
            if self.robot.gate.clock() > deadline:
                raise TimeoutError('RG2 did not finish its command')
            time.sleep(.1)

    def execute(self, payload):
        from vision_project.planning import pick_paths
        plan = self.selected
        if not plan.terms['pick_allowed'] or not len(plan.reach) or not len(plan.leave):
            raise RuntimeError('An observation-only pose cannot be executed as a grasp')
        if abs(np.radians(self.robot.joints())-self.plan_joints).max() > .01:
            raise RuntimeError('Robot moved after grasp planning; request a fresh plan')
        self.state = 'picking'
        paths = pick_paths(self.plan_joints, plan.pre, plan.reach, plan.leave)
        self.grip(plan.gap*1000)
        self.move_pick_path(paths['entry'][1:], 'entry')
        self.grip(self.hold_width(plan), hold=True)
        self.move_pick_path(paths['lift'][1:], 'lift')
        self.move_pick_path(paths['retreat'][1:], 'retreat')
        payload.update(state='picked', ready=False, robot_tcp_mm_zyz_deg=self.robot.pose(),
                       gripper_width_mm=self.rg.get_width(), grip_detected=bool(self.rg.status_word() & 2))
        self.state = 'picked'
        self.settle_after_motion('picked')
        while True:
            _, stamp, (bgr, _) = self.source.read(timeout=3.)
            if stamp >= self.fresh_after_ns:
                break
        self.publish(bgr, payload)

    def move_pick_path(self, path, phase, speed=1.):
        """서비스 성공 응답과 실제 도달을 구분하고, 미도달이면 집기·다음 단계로 진행하지 않습니다."""
        path = np.asarray(path, float).reshape(-1, 6)
        # 같은 관절 목표의 컨트롤러 FK와 실측 TCP를 비교해, 모델 편차를 미도달로 오인하지 않습니다.
        target = task_pose(self.robot.forward(path[-1]))
        before = self.robot.pose()
        print(f'Pick {phase}: TCP {np.round(before[:3], 1).tolist()} -> {np.round(target[:3], 1).tolist()} mm; '
              f'{len(path)} joint waypoints', flush=True)
        print(f'Pick {phase}: target joints {np.round(np.degrees(path[-1]), 2).tolist()} deg', flush=True)
        self.robot.move_path(path, speed)
        actual = self.robot.pose()
        actual_joints = self.robot.joints()
        position_error = float(np.max(np.abs(np.asarray(actual[:3])-target[:3])))
        joint_error = float(np.max(np.abs(actual_joints-np.degrees(path[-1]))))
        print(f'Pick {phase}: actual TCP {np.round(actual[:3], 1).tolist()} mm; '
              f'position error {position_error:.1f} mm, joint error {joint_error:.2f} deg', flush=True)
        print(f'Pick {phase}: actual joints {np.round(actual_joints, 2).tolist()} deg', flush=True)
        if not np.isfinite([position_error, joint_error]).all() or position_error > 3. or joint_error > 1.:
            raise RuntimeError(f'Pick {phase} did not reach its target: {position_error:.1f} mm / '
                               f'{joint_error:.2f} deg; not advancing the grasp sequence')

    def get_positions(self, request, response):
        requested = time.monotonic()
        started = self.robot.gate.clock()
        if self.args.grasp and self.state == 'grasp_ready':
            self.commands.put('plan')
        active = ('detecting', 'fine', 'scan', 'select', 'grasp_refine', 'grasp_ready')
        while not self.stop.is_set() and self.robot.gate.clock()-started < self.args.motion_timeout:
            self.robot.gate.wait()
            if self.args.grasp:
                if self.state in ('error', 'picked', 'home_ready', 'waiting'):
                    break
                if self.state == 'grasp_ready' and self.result['ready'] and self.updated >= requested:
                    break
            elif self.updated >= requested or self.state not in active:
                break
            time.sleep(.02)
        self.get_detections(request, response)
        if self.args.grasp:
            response.success = (response.success and self.updated >= requested and self.state == 'grasp_ready'
                                and bool(self.result.get('grasps')))
        else:
            response.success = response.success and self.updated >= requested and self.result['clusters'] == 1
        if not response.success:
            payload = dict(self.result)
            payload.update(clusters=0, targets={}, target_points=[], ready=False, grasps=[], selected_grasp=None)
            response.message = json.dumps(payload)
        return response


def parse_args(parser=None):
    """detection / worker 공통 인자 검사 (parser: 추가 인자를 넣은 create_parser())."""
    parser = parser or create_parser()
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    args.grasp = args.grasp or args.pick
    args.scan = args.scan or args.grasp
    if args.normal or args.grasp_backend == 'foundationpose':
        args.orbit = False
    if min(args.top_k, args.positions, args.grasp_frames) < 1:
        parser.error('--top-k, --positions and --grasp-frames must be positive')
    if not np.isfinite(args.coarse_min_score) or not -1 <= args.coarse_min_score <= 1:
        parser.error('--coarse-min-score must be a finite cosine in [-1, 1]')
    if (not np.isfinite(args.observation_min_distance) or args.observation_min_distance <= 0
            or not 0 < args.observation_fill < 1):
        parser.error('--observation-min-distance must be positive and --observation-fill must be between 0 and 1')
    return args


def main(pick=False):
    args = parse_args()
    if pick:
        args.scan = args.grasp = args.pick = True
    rclpy.init()
    try:
        GraspDetector(args).run()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
