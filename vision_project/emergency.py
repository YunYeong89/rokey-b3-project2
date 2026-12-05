"""손 skeleton과 RGB-D를 이용하는 별도 프로세스의 근접 감시 노드.

감시 전용 (기본값, 로봇 명령 없음):
    ros2 run vision_project emergency
접근 로그 검증 (제어 서비스 클라이언트도 생성하지 않음):
    ros2 run vision_project emergency --log-only
    주문·supervisor ACK 없이도 정지 거리 진입 시 한 번만 로그를 출력합니다.
제어 연동 후:
    ros2 run vision_project emergency --control

mediapipe가 별도로 필요합니다. 모델은 model/hand_skeleton/download_weights.sh로 받습니다.
--hand-model을 생략하면 패키지의 model/hand_skeleton/hand_landmarker.task를 자동으로 사용합니다.
소스·설치 경로와 VISION_MODEL_DIR를 기존 모델 로더와 동일하게 처리하며, 실행 시 자동 다운로드하지 않습니다.
기존 카메라 토픽을 구독하며 MuJoCo FK만 사용합니다. IK나 이동 경로를 다시 계산하지 않습니다.
로봇 충돌 형상의 보수적인 OBB와 손가락 선분·손바닥 사이의 최소거리를 사용합니다.

연동 계약 (std_msgs/String JSON):
  /robot_state: 기존 supervisor 상태. job.kind가 'order' 또는 'restock'일 때 제어합니다.
  /emergency/status: ready, would_pause, block_motion, pause_id, pause_elapsed_s,
      paused_total_s, distance_mm, reason, pick_restart_id. 집기 전 손 개입은 기존 이동을 취소하고 재검출합니다.
  /emergency/supervisor_ack: supervisor가 5 Hz 이상으로 발행해야 하는 확인 메시지:
      {"protocol": 1, "ready": true, "pause_id": null,
       "gates_closed": false, "timers_frozen": false, "motion_active": false}
      ready=true는 worker/place의 새 모션·그리퍼 명령 차단, 일시정지 시간의 타임아웃 제외,
      실행 중인 모션과 병행 가능한 pause/resume 콜백 구성이 모두 구현됐다는 뜻입니다.
      정지 중에는 status의 pause_id를 그대로 돌려주고 gates_closed/timers_frozen을 true로 확인합니다.
      motion_active는 실행 중인 이동 호출의 유무이며, 없으면 idle 확인·pause 정리 후 다음 단계를 진행합니다.
      확인 메시지가 없으면 --control이어도 제어를 활성화하지 않습니다.
  /emergency/held_geometry (선택): {"held": true, "center_tcp_mm": [x,y,z], "size_mm": [x,y,z]}.
      controller TCP 축의 보수적인 물체 상자입니다. 해제 시 {"held": false}를 발행합니다.
      이 입력이 없으면 쥔 상품의 형상은 감시에 포함되지 않습니다.

pick에서는 150 mm 이내에서 pause, 200 mm 밖의 손 또는 손 미검출 상태가 1초 동안 유지되면 재개/집기 재검출합니다.
현재 주문의 place 단계에서는 손 검출·거리·손 깊이 및 손 감시 입력 상태로 pause하지 않습니다.
바구니 준비·담기·주문 사진·마지막 HOME 복귀도 place에 포함하며, 통신 이상과 컨트롤러 오류는 계속 처리합니다.
손 미검출도 정상적인 RGB-D·추론·관절 입력이 연속으로 유지될 때만 인정합니다.
손이 검출됐지만 깊이를 잃었거나 입력이 끊기면 자동 재개하지 않습니다.
일시정지 거리는 요청 기준이며 제동거리 보장이 아닙니다. 안전 인증 비상정지 회로의 대체가 아닙니다.
robot.launch.py는 기본적으로 supervisor/worker/place의 게이트와 함께 --control로 실행합니다.
"""

import argparse
from dataclasses import dataclass, field
from itertools import product
import json
from pathlib import Path
import sys
from threading import Event, Lock, Thread
import time
from uuid import uuid4

import cv2
import mujoco
import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from vision_project import calibration
from vision_project.model_loader import model_directory
from vision_project.planning import fingers, within
from vision_project.realsense import RosCamera
from vision_project.robot import CameraGeometry, GRIPPER_BASE, JointHistory, ModelKinematics


EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
         (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17))
CORNERS = np.array(list(product((-1., 1.), repeat=3)))


@dataclass
class Reading:
    valid: bool = False
    stamp_ns: int = 0
    updated: float = field(default_factory=time.monotonic)
    hands: dict = field(default_factory=dict)
    distance: float = None
    closest_body: str = ''
    reason: str = 'Waiting for RGB-D, hand model and joint states'


def box_distance(points, rotation, origin, center, half):
    local = (points-origin) @ rotation-center
    return float(np.linalg.norm(np.maximum(np.abs(local)-half, 0.), axis=1).min())


class HandGeometry:
    def __init__(self, args):
        self.tf = ModelKinematics(CameraGeometry(calibration.load()))
        self.padding = (args.hand_radius_mm+args.model_margin_mm)/1000+.0025
        model, data = self.tf.model, self.tf.data
        self.mount = model.body(GRIPPER_BASE).id
        grip = np.array([within(model, int(b), self.mount) for b in model.geom_bodyid])
        self.fixed = np.flatnonzero((model.geom_group == 3) & ~grip)
        self.bounds = model.geom_aabb[self.fixed].copy()
        self.names = [model.body(int(model.geom_bodyid[g])).name for g in self.fixed]
        # RG2 폭을 모를 때 손가락의 한 자세만 가정하지 않고, 전체 개폐 범위를 둘러쌉니다.
        _, names, positions, _, _ = fingers()
        qadr = [model.joint(name).qposadr[0] for name in names]
        points = []
        for q in positions:
            data.qpos[qadr] = q
            mujoco.mj_kinematics(model, data)
            R = data.xmat[self.mount].reshape(3, 3)
            origin = data.xpos[self.mount]
            for g in np.flatnonzero((model.geom_group == 3) & grip):
                bound = model.geom_aabb[g]
                vertices = (bound[:3]+CORNERS*bound[3:]) @ data.geom_xmat[g].reshape(3, 3).T
                points.append((vertices+data.geom_xpos[g]-origin) @ R)
        vertices = np.concatenate(points)
        self.grip_center = (vertices.min(0)+vertices.max(0))/2
        self.grip_half = (vertices.max(0)-vertices.min(0))/2

    def measure(self, result, depth, intrinsics, joints, payload):
        if not result.hand_landmarks and not np.any(np.isfinite(depth) & (depth > .08) & (depth < 2.5)):
            return Reading(reason='No valid scene depth; hand absence cannot be confirmed')
        camera = self.tf.base_camera(joints)
        data = self.tf.data
        rotations = data.geom_xmat[self.fixed].reshape(-1, 3, 3)
        origins = data.geom_xpos[self.fixed]
        fx, fy, cx, cy = intrinsics
        if not np.isfinite(intrinsics).all() or min(fx, fy) <= 0:
            raise ValueError('Invalid camera intrinsics')
        distances, nearest = {}, ''
        minimum = float('inf')
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            label = handedness[0].category_name
            if label in distances:
                return Reading(hands={'ambiguous_identity': None}, reason='Ambiguous hand identity')
            uv = np.array([[p.x*depth.shape[1], p.y*depth.shape[0]] for p in landmarks])
            z = []
            for u, v in np.rint(uv).astype(int):
                if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
                    z.append(np.nan)
                    continue
                patch = depth[max(0, v-2):v+3, max(0, u-2):u+3]
                values = patch[np.isfinite(patch) & (patch > .08) & (patch < 2.5)]
                z.append(float(np.median(values)) if len(values) >= 3 else np.nan)
            z = np.array(z)
            if len(z) != 21 or not np.isfinite(z).all():
                distances[label] = None
                continue
            local = np.c_[(uv[:, 0]-cx)*z/fx, (uv[:, 1]-cy)*z/fy, z]
            if not np.isfinite(local).all() or any(np.linalg.norm(local[a]-local[b]) > .12 for a, b in EDGES):
                distances[label] = None
                continue
            hand = local @ camera[:3, :3].T+camera[:3, 3]
            samples = [hand]
            for a, b in EDGES:
                count = max(2, int(np.ceil(np.linalg.norm(hand[b]-hand[a])/.005))+1)
                samples.append(hand[a]+np.linspace(0, 1, count)[:, None]*(hand[b]-hand[a]))
            # 손바닥 내부도 채워 skeleton 선분 사이의 빈 영역을 놓치지 않습니다.
            for a, b in ((5, 9), (9, 13), (13, 17)):
                samples.append(np.array([hand[0]+u*(hand[a]-hand[0])+v*(hand[b]-hand[0])
                                         for u in np.linspace(0, 1, 9) for v in np.linspace(0, 1-u, 9)]))
            samples = np.concatenate(samples)
            local = np.einsum('gnj,gjk->gnk', samples[None]-origins[:, None], rotations)
            outside = np.maximum(np.abs(local-self.bounds[:, None, :3])-self.bounds[:, None, 3:], 0.)
            candidates = np.linalg.norm(outside, axis=2).min(axis=1).tolist()
            candidates.append(box_distance(samples, data.xmat[self.mount].reshape(3, 3),
                                           data.xpos[self.mount], self.grip_center, self.grip_half))
            names = self.names+['rg2_opening_envelope']
            if payload is not None:
                tcp = self.tf.base_tcp(joints) @ self.tf.pinch_controller
                candidates.append(box_distance(samples, tcp[:3, :3], tcp[:3, 3], *payload))
                names.append('held_object')
            if not np.isfinite(candidates).all():
                distances[label] = None
                continue
            index = int(np.argmin(candidates))
            distances[label] = max(0., candidates[index]-self.padding)
            if distances[label] < minimum:
                minimum, nearest = distances[label], names[index]
        valid = all(value is not None for value in distances.values())
        return Reading(valid=valid, hands=distances,
                       distance=min((v for v in distances.values() if v is not None), default=None),
                       closest_body=nearest, reason='Clear' if valid else 'Hand depth is unreliable')


class Emergency(Node):
    def __init__(self, args):
        super().__init__('emergency')
        self.args, self.lock, self.stop_event = args, Lock(), Event()
        self.history = JointHistory(max_gap=.05)
        self.reading, self.payload = Reading(), None
        self.supervisor, self.ack = {}, {}
        self.supervisor_at = self.ack_at = self.joints_at = 0.
        self.stopped_since, self.clear_since, self.hand_absent_since = None, None, None
        self.need_retreat = set()
        self.state, self.reason, self.pending = 'monitoring', 'Starting', None
        self.pause_id, self.pause_job, self.pause_started = None, None, None
        self.pause_confirmed, self.armed_once, self.paused_total = False, False, 0.
        self.hand_interrupted, self.discard_confirmed, self.discard_at = False, False, 0.
        self.discard_pick, self.pause_cause = False, ''
        self.pick_restart_id, self.pick_restart_order_id = None, None
        self.last_near = False
        self.group = ReentrantCallbackGroup()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(String, 'emergency/status', qos)
        joint_topic = args.joint_state_topic or args.robot_namespace.rstrip('/').rsplit('/', 1)[0]+'/joint_states'
        self.input_subscriptions = [self.create_subscription(JointState, joint_topic, self.joints,
                              qos_profile_sensor_data, callback_group=self.group)]
        for topic, name in (('robot_state', 'supervisor'), ('emergency/supervisor_ack', 'ack'),
                            ('emergency/held_geometry', 'payload')):
            self.input_subscriptions.append(self.create_subscription(String, topic,
                lambda message, name=name: self.receive(name, message), 10, callback_group=self.group))
        self.types, self.motion_clients = {}, {}
        # 검증/감시 모드에서는 정지·재개·컨트롤러 상태 조회 클라이언트를 만들지 않습니다.
        if args.control:
            from dsr_msgs2.srv import CheckMotion, GetRobotState, MovePause, MoveResume, MoveStop
            self.types = dict(pause=MovePause, resume=MoveResume, stop=MoveStop, check=GetRobotState,
                              discard=MoveStop, idle=CheckMotion, verify_idle=CheckMotion)
            paths = dict(pause='motion/move_pause', resume='motion/move_resume',
                         stop='motion/move_stop', check='system/get_robot_state',
                         discard='motion/move_stop', idle='motion/check_motion', verify_idle='motion/check_motion')
            self.motion_clients = {name: self.create_client(self.types[name], args.robot_namespace.rstrip('/')+'/'+path,
                                   callback_group=self.group) for name, path in paths.items()}
        self.timer = self.create_timer(.05, self.tick, callback_group=self.group)
        self.thread = Thread(target=self.inference, name='hand-proximity-inference', daemon=True)
        self.thread.start()

    def receive(self, name, message):
        try:
            value = json.loads(message.data)
            if not isinstance(value, dict):
                raise ValueError('Expected a JSON object')
            if name == 'payload':
                if value.get('held'):
                    center, size = np.array(value['center_tcp_mm'], float), np.array(value['size_mm'], float)
                    if center.shape != (3,) or size.shape != (3,) or not np.isfinite([center, size]).all() or (size <= 0).any():
                        raise ValueError('Invalid held geometry')
                    value = center/1000, size/2000
                else:
                    value = None
            with self.lock:
                setattr(self, name, value)
                if name != 'payload':
                    setattr(self, name+'_at', time.monotonic())
        except (ValueError, KeyError, TypeError) as error:
            self.get_logger().warning(f'Invalid {name} message: {error}')

    def joints(self, message):
        self.history.callback(message)
        with self.history.condition:
            if len(self.history.samples) < 2:
                return
            (t0, q0), (t1, q1) = list(self.history.samples)[-2:]
            if t1 <= t0:
                return
            speed = float(np.max(np.abs(q1-q0))/((t1-t0)/1e9))
        now = time.monotonic()
        with self.lock:
            self.joints_at = now
            if speed <= np.radians(self.args.stop_velocity_deg_s):
                self.stopped_since = self.stopped_since or now
            else:
                self.stopped_since = None

    def inference(self):
        camera = None
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(self.args.hand_model)),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=.6, min_hand_presence_confidence=.6,
                min_tracking_confidence=.6)
            geometry, camera, previous_ms = HandGeometry(self.args), RosCamera(), -1
            with vision.HandLandmarker.create_from_options(options) as detector:
                while not self.stop_event.is_set():
                    started = time.monotonic()
                    try:
                        _, stamp, (bgr, depth) = camera.read(timeout=.1)
                    except TimeoutError:
                        continue  # 별도 tick에서 프레임 누락을 감지합니다.
                    try:
                        age = (self.get_clock().now().nanoseconds-stamp)/1e9
                        if not 0 <= age <= self.args.watchdog:
                            raise ValueError('RGB-D frame timestamp is stale or uses a different clock')
                        joints, _ = self.history.at(stamp, timeout=.05)
                        milliseconds = stamp//1_000_000
                        if milliseconds <= previous_ms:
                            raise ValueError('Non-monotonic camera timestamp; restart the monitor after clock reset')
                        previous_ms = milliseconds
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), milliseconds)
                        with self.lock:
                            payload = self.payload
                        k = camera.intrinsics
                        reading = geometry.measure(result, depth, (k['fx'], k['fy'], k['ppx'], k['ppy']), joints, payload)
                        reading.stamp_ns = stamp
                    except (ValueError, RuntimeError) as error:
                        reading = Reading(stamp_ns=stamp, reason=str(error))
                    with self.lock:
                        self.reading = reading
                    self.stop_event.wait(max(0., 1/self.args.hz-(time.monotonic()-started)))
        except Exception as error:
            with self.lock:
                self.reading = Reading(reason=f'Hand monitor unavailable: {error}')
            self.get_logger().error(f'Hand monitor unavailable: {error}')
        finally:
            if camera is not None:
                camera.close()

    def request(self, kind):
        # 검증 옵션에서는 아래 RPC를 실행하지 않습니다. 우회 호출에도 같은 제한을 적용합니다.
        if not self.args.control:
            self.get_logger().info(f'Controller request suppressed in monitoring mode: {kind}')
            return
        request = (self.types[kind].Request(stop_mode=1 if kind == 'stop' else 2)
                   if kind in ('stop', 'discard') else self.types[kind].Request())
        self.pending = kind, self.motion_clients[kind].call_async(request), time.monotonic()

    def fault(self, reason):
        reason = (f'{reason}; pause_id={self.pause_id}; cause={self.pause_cause}; '
                  f'worker_phase={self.ack.get("worker_phase", "unknown")}; '
                  f'motion_active={self.ack.get("motion_active")}')
        self.state, self.reason, self.pending = 'fault', reason, None
        self.get_logger().error(reason)
        # pause/resume을 확인할 수 없으면 정지시키고 자동 재개하지 않습니다.
        if self.args.control and self.pause_id and self.motion_clients['stop'].service_is_ready():
            self.request('stop')

    def finish_pause(self):
        self.paused_total += time.monotonic()-self.pause_started
        self.pause_id, self.pause_job, self.pause_started = None, None, None
        self.pause_confirmed, self.hand_interrupted, self.discard_confirmed = False, False, False
        self.discard_pick = False
        self.state, self.reason = 'running', 'Motion clearance restored'

    def poll(self, safe_to_resume, resume_clear, restart_pick):
        if self.pending is None:
            return
        kind, future, started = self.pending
        if not future.done() and time.monotonic()-started <= self.args.rpc_timeout:
            return
        self.pending = None
        try:
            if not future.done():
                raise TimeoutError(f'{kind} RPC timed out; controller state is unknown')
            reply = future.result()
            if reply is None or not getattr(reply, 'success', kind == 'check'):
                raise RuntimeError(f'Controller rejected {kind}')
            if kind == 'pause':
                self.pause_confirmed = True
            elif kind == 'check':
                if reply.robot_state not in (1, 2):
                    raise RuntimeError(f'Resume forbidden in robot state {reply.robot_state}')
                if safe_to_resume:
                    if restart_pick:
                        self.discard_pick = True
                        self.discard_at = time.monotonic()
                        self.request('discard')
                    elif self.ack.get('motion_active') is False:
                        self.request('verify_idle')
                    elif self.ack.get('motion_active') is True:
                        self.state = 'resuming'
                        self.request('resume')
                    else:
                        raise RuntimeError('Motion ownership unavailable; restart all launch nodes with the same package version')
            elif kind == 'verify_idle':
                # refinement 등 이동이 없던 정지는 resume할 경로가 없습니다. 확인 후 pause 상태만 정리합니다.
                if reply.status != 0:
                    raise RuntimeError('Controller is not idle despite no owned motion; automatic resume forbidden')
                if safe_to_resume:
                    self.discard_pick = False
                    self.discard_at = time.monotonic()
                    self.request('discard')
            elif kind == 'discard':
                self.discard_confirmed = True
                if self.discard_pick:
                    self.pick_restart_id, self.pick_restart_order_id = self.pause_id, self.pause_job[1]
            elif kind == 'idle':
                if reply.status == 0 and safe_to_resume:
                    self.finish_pause()
                elif reply.status != 0 and time.monotonic()-self.discard_at > self.args.rpc_timeout:
                    raise RuntimeError('Controller did not become idle after pause cleanup')
            elif kind == 'resume':
                # 재개 RPC 직후 관절이 움직이는 것은 정상이며 정지 확인을 다시 요구하지 않습니다.
                if not resume_clear:
                    raise RuntimeError('Safety condition changed while resume was pending')
                self.finish_pause()
        except Exception as error:
            if kind == 'stop':
                self.reason += f'; stop acknowledgement failed: {error}'
                self.get_logger().error(self.reason)
            else:
                self.fault(str(error))

    def tick(self):
        now = time.monotonic()
        with self.lock:
            reading = self.reading
            supervisor_fresh = now-self.supervisor_at <= self.args.supervisor_timeout
            job = self.supervisor.get('job') or {}
            job_key = (job.get('kind'), job.get('order_id'))
            active = job.get('kind') in ('order', 'restock')  # restock도 worker의 pick/place 게이트로 움직임
            frame_age = (self.get_clock().now().nanoseconds-reading.stamp_ns)/1e9
            healthy = (reading.valid and 0 <= frame_age <= self.args.watchdog and
                       now-reading.updated <= self.args.watchdog and now-self.joints_at <= self.args.watchdog)
            integration = (now-self.ack_at <= self.args.integration_timeout and
                           self.ack.get('protocol') == 1 and self.ack.get('ready') is True)
            place_mode = bool(active and integration and self.ack.get('worker_phase') == 'place' and
                              self.ack.get('worker_order_id') == job.get('order_id'))
            services = bool(self.motion_clients) and all(client.service_is_ready() for client in self.motion_clients.values())
            ready = (healthy or place_mode) and supervisor_fresh and (not self.args.control or (integration and services))
            self.armed_once = self.armed_once or (self.args.control and ready)
            near = reading.distance is not None and reading.distance <= self.args.stop_mm/1000
            for hand, distance in reading.hands.items():
                if distance is None or distance <= self.args.stop_mm/1000:
                    self.need_retreat.add(hand)
                elif healthy and distance >= self.args.resume_mm/1000:
                    self.need_retreat.discard(hand)
            if healthy and not reading.hands:
                self.hand_absent_since = self.hand_absent_since or now
                if now-self.hand_absent_since >= self.args.clear_seconds:
                    self.need_retreat.clear()
            else:
                self.hand_absent_since = None
            clear = (healthy and not self.need_retreat and
                     all(value is not None and value >= self.args.resume_mm/1000 for value in reading.hands.values()))
            # 미검출을 확인한 1초를 재사용해, 다시 1초를 더 기다리지 않습니다.
            self.clear_since = (self.clear_since or self.hand_absent_since or now) if clear else None
            clear_stable = self.clear_since is not None and now-self.clear_since >= self.args.clear_seconds
            if not healthy:
                proximity_state = 'UNAVAILABLE'
            elif near:
                proximity_state = 'APPROACH'
            elif self.need_retreat:
                proximity_state = 'HAND_LOST_NEAR_ROBOT' if not reading.hands else 'RETREAT_REQUIRED'
            else:
                proximity_state = 'CLEAR' if clear_stable else 'CLEAR_PENDING'
            if self.args.log_only and not place_mode and healthy and near and not self.last_near:
                self.get_logger().info(
                    f'[LOG ONLY] Would pause: hand distance={reading.distance*1000:.1f} mm, '
                    f'closest={reading.closest_body or "none"}; robot commands disabled')
            if healthy:
                self.last_near = bool(near or self.need_retreat)
            stopped = (now-self.joints_at <= self.args.watchdog and self.stopped_since is not None and
                       now-self.stopped_since >= self.args.stop_confirm_seconds)
            gates = (integration and self.ack.get('pause_id') == self.pause_id and
                     self.ack.get('gates_closed') is True and self.ack.get('timers_frozen') is True)
            same_job = supervisor_fresh and active and job_key == self.pause_job
            allowed_state = self.supervisor.get('state') in ('busy', 'pausing', 'paused_safety', 'resuming')
            resume_clear = bool(same_job and allowed_state and (clear_stable or place_mode) and gates and services)
            safe_to_resume = bool(resume_clear and stopped)
            if self.pause_id and reading.hands:
                self.hand_interrupted = True
            restart_pick = bool(self.pause_id and self.hand_interrupted and gates and
                                self.ack.get('pick_restart_pause_id') == self.pause_id and
                                self.ack.get('pick_restart_order_id') == job.get('order_id'))
            if self.state != 'fault':
                if self.pause_id and supervisor_fresh and (not same_job or not allowed_state):
                    self.fault('Supervisor job/state changed while paused; automatic resume is forbidden')
                elif self.state == 'resuming' and not place_mode and (not healthy or near):
                    self.fault('Hand returned or perception failed while resume was pending')
            self.poll(safe_to_resume, resume_clear, restart_pick)
            hazard = ((not place_mode and (near or not healthy)) or not supervisor_fresh or not integration)
            if self.state != 'fault' and self.args.control and self.armed_once:
                if active and hazard and self.pause_id is None:
                    self.pause_id, self.pause_job, self.pause_started = uuid4().hex, job_key, now
                    self.pause_confirmed, self.state = False, 'pausing'
                    self.hand_interrupted = bool(near or reading.hands)
                    self.discard_confirmed, self.discard_pick = False, False
                    if near:
                        self.pause_cause = 'Hand within stop distance'
                    elif not healthy:
                        self.pause_cause = (f'Perception unavailable: {reading.reason}; '
                                            f'frame_age={frame_age:.3f}s, joint_age={now-self.joints_at:.3f}s')
                    elif not supervisor_fresh:
                        self.pause_cause = 'Supervisor heartbeat unavailable'
                    else:
                        self.pause_cause = 'Worker/place gate heartbeat unavailable'
                    self.reason = self.pause_cause
                    distance_text = 'unavailable' if reading.distance is None else f'{reading.distance*1000:.1f} mm'
                    self.get_logger().warning(f'Pausing pickplace: {self.reason}; distance={distance_text}, '
                                              f'closest={reading.closest_body or "none"}; pause_id={self.pause_id}; '
                                              f'worker_phase={self.ack.get("worker_phase", "unknown")}')
                    if self.motion_clients['pause'].service_is_ready():
                        self.request('pause')
                    else:
                        self.fault('Pause service unavailable')
                elif self.pause_id and self.pause_confirmed and stopped:
                    if self.state == 'pausing':
                        self.state = 'paused_safety'
                    if self.state == 'paused_safety' and safe_to_resume and self.pending is None:
                        self.reason = 'Safety clearance confirmed; checking controller state'
                        self.request('idle' if self.discard_confirmed else 'check')
                elif (self.state == 'pausing' and self.pause_confirmed and
                      now-self.pause_started > self.args.rpc_timeout):
                    self.fault('Robot did not stop after pause acknowledgement')
                if (self.discard_confirmed and not stopped and
                        now-self.discard_at > self.args.rpc_timeout and self.state != 'fault'):
                    self.fault('Robot did not stop after pause cleanup')
            if not self.pause_id and self.state != 'fault':
                self.state = 'monitoring' if not self.args.control else ('running' if ready else 'not_armed')
                self.reason = ('Place phase: hand-triggered pauses disabled' if place_mode else
                               reading.reason if healthy else 'RGB-D, depth, inference or joint states unavailable')
                if self.args.control and not integration:
                    self.reason = 'Supervisor motion gates/timeouts are not acknowledged; control is not armed'
            elapsed = now-self.pause_started if self.pause_started is not None else 0.
            data = dict(protocol=1, stamp_ns=self.get_clock().now().nanoseconds, state=self.state,
                        control_enabled=self.args.control, log_only=self.args.log_only,
                        sensor_ready=bool(healthy), proximity_state=proximity_state,
                        ready=bool(ready and self.state != 'fault'),
                        worker_phase=self.ack.get('worker_phase', 'unknown'),
                        worker_order_id=self.ack.get('worker_order_id'), hand_stop_enabled=not place_mode,
                        order_id=job.get('order_id'), would_pause=bool(active and not place_mode and (near or not healthy)),
                        block_motion=bool(self.args.control and (self.pause_id or self.state == 'fault' or (active and not ready))),
                        pause_id=self.pause_id, pause_elapsed_s=elapsed, paused_total_s=self.paused_total+elapsed,
                        pause_cause=self.pause_cause,
                        hand_interrupted=self.hand_interrupted, pick_restart_id=self.pick_restart_id,
                        pick_restart_order_id=self.pick_restart_order_id,
                        distance_mm=None if reading.distance is None else reading.distance*1000,
                        hands_mm={key: None if value is None else value*1000 for key, value in reading.hands.items()},
                        hand_absent_s=0. if self.hand_absent_since is None else now-self.hand_absent_since,
                        awaiting_retreat=sorted(self.need_retreat), closest_body=reading.closest_body,
                        frame_stamp_ns=reading.stamp_ns, payload_geometry_available=self.payload is not None,
                        reason=self.reason)
        self.publisher.publish(String(data=json.dumps(data, allow_nan=False)))

    def close(self):
        # 종료할 때 resume이나 그리퍼 열기 명령을 보내지 않습니다.
        self.stop_event.set()
        self.thread.join(timeout=2.)


def main():
    parser = argparse.ArgumentParser(description='Independent hand proximity monitor; native pause/resume after supervisor integration.')
    model_folder = model_directory()/'hand_skeleton'
    parser.add_argument('--hand-model', type=Path, default=model_folder/'hand_landmarker.task',
                        help='Optional model override; defaults to package model/hand_skeleton/hand_landmarker.task.')
    parser.add_argument('--robot-namespace', default='/dsr01/dsr_controller2/')
    parser.add_argument('--joint-state-topic')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--control', action='store_true', help='Enable controller calls only after supervisor integration ACK.')
    mode.add_argument('--log-only', action='store_true', help='Log proximity without any controller clients or motion requests.')
    parser.add_argument('--hz', type=float, default=20.)
    parser.add_argument('--stop-mm', type=float, default=150.)
    parser.add_argument('--resume-mm', type=float, default=200.)
    parser.add_argument('--clear-seconds', type=float, default=1.,
                        help='Continuous visible clearance or healthy hand-absence duration required before resume.')
    parser.add_argument('--hand-radius-mm', type=float, default=12.)
    parser.add_argument('--model-margin-mm', type=float, default=10.)
    parser.add_argument('--watchdog', type=float, default=.3)
    parser.add_argument('--supervisor-timeout', type=float, default=2.5)
    parser.add_argument('--integration-timeout', type=float, default=1.)
    parser.add_argument('--rpc-timeout', type=float, default=2.)
    parser.add_argument('--stop-velocity-deg-s', type=float, default=.5)
    parser.add_argument('--stop-confirm-seconds', type=float, default=.2)
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    args.hand_model = args.hand_model.expanduser().resolve()
    if not args.hand_model.is_file():
        parser.error(f'Hand model not found: {args.hand_model}. '
                     f'Download it with: bash "{model_folder / "download_weights.sh"}", '
                     'or specify an existing model with --hand-model.')
    positive = (args.hz, args.stop_mm, args.resume_mm, args.clear_seconds, args.watchdog,
                args.supervisor_timeout, args.integration_timeout, args.rpc_timeout,
                args.stop_velocity_deg_s, args.stop_confirm_seconds)
    if not np.isfinite(positive).all() or min(positive) <= 0 or args.resume_mm <= args.stop_mm:
        parser.error('Timing/distance values must be positive and resume-mm must exceed stop-mm.')
    if not np.isfinite([args.hand_radius_mm, args.model_margin_mm]).all() or min(args.hand_radius_mm, args.model_margin_mm) < 0:
        parser.error('Geometry margins must be finite and non-negative.')
    rclpy.init()
    node = Emergency(args)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        executor.shutdown(timeout_sec=2.)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
