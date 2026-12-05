"""worker: pick_and_place · inventory_check 액션 서버를 한 프로세스에 둡니다 (SAM3.1, 로봇, RG2, 카메라를 공유).

노드 /pick_and_place (액션 pick_and_place)와 /inventory_check (액션 inventory_check). 두 작업 모두 HOME_J(대기 자세)에서
시작하고 끝나며 goal은 한 번에 하나만 받습니다 (보내는 쪽은 supervisor).

pick_and_place, 상품마다:
  place 노드 /place/prepare (봉투 촬영 -> 넣을 자리) -> SCAN_J 상위 범주 분류 -> 주문 상품의 범주로 접근 ->
  새 RGB-D에서 SAM3.1 상품 재검출 -> 개별 정면 관측 -> SAM3.1 재검출·정합으로 집기 확정 -> HOME_J +150 mm ->
  place 노드 /place/item (넣기).
  마지막 상품 뒤 (넣은 상품이 있고 취소가 아니면): place 노드 /place/photo (연직 상단 사진 -> 웹 /order_photo -> 바구니를 테이블 끝 빈 칸으로).
  촬영 실패는 HOME 복귀 후 주문을 끝내고, 로봇 복귀 실패는 holding처럼 멈춥니다.
  사진이 --photo-timeout 안에 안 끝나면 /place/photo_cancel + move_stop -> place 응답과 컨트롤러 정지를 확인한 뒤에만
  HOME_J로. --photo-stop-timeout 안에 확인 못 하면 움직이지 않고 holding처럼 멈춤 (supervisor reset 전까지 명령 거절).
  잘못 검출했거나 너비가 맞지 않아도 그대로 집습니다. 못 찾음 · 봉투 자리 없음 · 집기 동작 실패는 그 상품만 건너뛰고,
  그리퍼를 닫은 뒤 실패하면 holding으로 멈춥니다 (supervisor reset 전까지). 취소는 상품 사이에서만 받습니다.
inventory_check: SCAN_J 상위 범주 -> 범주 시점 접근 -> SAM3.1 단독 정밀 검출로 개수.
restock (노드 /restock, 액션 restock, PickPlace 형식 재사용): 테이블에 눕혀 둔 상품을 가판대의 같은 상품 앞 빈자리에 진열
  (vision_project/restock.py RestockTask; picked = 진열한 상품).

    ros2 run vision_project worker --headless
"""
from dataclasses import dataclass, field
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import time

import cv2
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup

from vision_project.detection import GraspDetector, parse_args
from vision_project.inventory_check import InventoryCheck
from vision_project.model_loader import package_resource, products
from vision_project.motion_gate import PickRestart
from vision_project.perception import create_parser, empty_payload
from vision_project.restock import RestockTask
from vision_project.robot import HOME_J, SCAN_J, home_lift


@dataclass
class Job:
    kind: str                 # order | inventory | restock
    goal: object
    handle: object
    finished: Event = field(default_factory=Event)
    index: int = 0
    prepared: bool = False
    picked: list = field(default_factory=list)
    skipped: list = field(default_factory=list)  # [(상품 id, 이유)]
    cancel: bool = False
    result: dict = field(default_factory=dict)


class Worker(InventoryCheck, RestockTask, GraspDetector):
    def __init__(self, args):
        from rokey_interfaces.action import InventoryCheck as InventoryAction, PickPlace
        from rokey_interfaces.srv import PlaceItem, PreparePlace, RobotCommand
        super().__init__(args)
        self.direct = getattr(args, 'coarse_backend', 'dino-reference') == 'direct'
        self.PickPlace, self.InventoryAction = PickPlace, InventoryAction
        self.PlaceItem, self.PreparePlace, self.RobotCommand = PlaceItem, PreparePlace, RobotCommand
        self.products = products(args.products)
        self.state, self.job, self.last_feedback = 'idle', None, None
        self.basket_localizing = False
        self.inventory_node = rclpy.create_node('inventory_check')
        self.executor.add_node(self.inventory_node)
        self.restock_node = rclpy.create_node('restock')
        self.executor.add_node(self.restock_node)
        options = dict(goal_callback=self.accept, cancel_callback=lambda goal: CancelResponse.ACCEPT)
        self.actions = [
            ActionServer(self.node, PickPlace, 'pick_and_place', self.run_goal, callback_group=self.callback_group,
                         **options),
            ActionServer(self.inventory_node, InventoryAction, 'inventory_check', self.run_goal,
                         callback_group=ReentrantCallbackGroup(), **options),
            ActionServer(self.restock_node, PickPlace, 'restock', lambda handle: self.run_goal(handle, 'restock'),
                         callback_group=ReentrantCallbackGroup(), **options)]
        self.prepare_client = self.node.create_client(PreparePlace, 'place/prepare', callback_group=self.callback_group)
        self.place_client = self.node.create_client(PlaceItem, 'place/item', callback_group=self.callback_group)
        self.photo_client = self.node.create_client(RobotCommand, 'place/photo', callback_group=self.callback_group)
        self.photo_cancel_client = self.node.create_client(RobotCommand, 'place/photo_cancel',
                                                           callback_group=self.callback_group)
        self.node.create_service(RobotCommand, 'place/locate', self.locate_basket, callback_group=self.callback_group)
        print('Worker: actions /pick_and_place, /inventory_check, /restock (idle at HOME_J)', flush=True)

    def locate_basket(self, request, response):
        """Read-only localization at the settled bag view, reusing the worker's existing SAM3 model."""
        response.accepted = False
        if request.command != 'locate_basket':
            response.message = 'Expected locate_basket'
            return response
        if self.job is not None and not (self.job.kind == 'order' and self.state == 'order_next'):
            response.message = 'Worker is not waiting for place preparation'
            return response
        if getattr(self, 'basket_localizing', False):
            response.message = 'Basket localization already running'
            return response
        self.basket_localizing = True
        try:
            from vision_project.basket import bag_rect, basket_location, draw_rect
            config = SimpleNamespace(**json.loads(request.payload))
            motion = self.robot.call('motion/check_motion', self.robot.srv.CheckMotion.Request()).status
            joints = np.asarray(self.robot.joints(), float)
            if motion != 0 or (config.view_joints is not None
                               and np.max(abs(joints-config.view_joints)) > 1.):
                raise ValueError('Basket localization requires the stationary taught view pose')
            pose, intrinsics = self.robot.pose(), self.camera_intrinsics()
            after, shots, error = self.node.get_clock().now().nanoseconds, [], None
            for _ in range(config.basket_shots+2):  # up to two extra frames when one fails
                stamp, bgr, depth = self.fresh_frame(after)
                after = stamp+1
                prompts, result = self.detect_basket(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), config)
                try:
                    rect, mask = bag_rect(result, depth, intrinsics, pose, self.pipeline.geometry, config)
                    shots.append((rect, mask, bgr, depth, prompts))
                except ValueError as failure:
                    error = failure
                if len(shots) >= config.basket_shots:
                    break
            if len(shots) < config.basket_shots and len(shots) < max(2, (config.basket_shots+1)//2):
                raise ValueError(f'{error}; prompts={prompts}, confidence={config.basket_confidence:g}; '
                                 f'RGB={self.save_basket_image("basket_debug.jpg", bgr)}')
            found = basket_location([shot[0] for shot in shots], config)
            _, mask, bgr, depth, prompts = shots[found['frame']]
            if (self.robot.call('motion/check_motion', self.robot.srv.CheckMotion.Request()).status != 0
                    or np.max(abs(np.asarray(self.robot.joints())-joints)) > 1.):
                raise ValueError('Robot moved during basket localization')
            image = draw_rect(bgr, mask, found, intrinsics, pose, self.pipeline.geometry)
            found.update(prompt=prompts[found['prompt_index']], stamp_unix=time.time(), view_joints=joints.tolist(),
                         image=self.save_basket_image('basket_last.jpg', image),
                         height_map=self.save_basket_heights(depth, intrinsics, pose, found, config))
            response.accepted, response.message = True, json.dumps(found)
            print(f'Basket located: center {found["center"]} mm, yaw {found["yaw"]:.1f} deg, {found["shots"]} frames '
                  f'({found["prompt"]}, {found["score"]:.2f}) -> {found["image"]}, height map {found["height_map"]}',
                  flush=True)
        except Exception as error:
            response.message = str(error)
        finally:
            self.basket_localizing = False
        return response

    def fresh_frame(self, after, timeout=10.):
        """(stamp, BGR, depth) of the first RGB-D frame stamped at or after `after` (ns)"""
        deadline = self.robot.gate.clock()+timeout
        while True:
            self.robot.gate.wait()
            try:
                _, stamp, (bgr, depth) = self.source.read(timeout=1.)
                if stamp >= after:
                    return stamp, bgr, depth
            except TimeoutError:
                pass
            if self.robot.gate.clock() > deadline:
                raise TimeoutError('No fresh RGB-D frame for basket localization')
            time.sleep(.01)

    def detect_basket(self, rgb, config):
        """SAM3 bag masks: basket_prompts, then the fallback prompts, then basket_confidence"""
        prompts = list(config.basket_prompts)
        result = self.pipeline.segmenter.detect(rgb, prompts)
        fallbacks = list(getattr(config, 'basket_fallback_prompts', []))
        if not len(result.masks) and fallbacks:
            prompts = list(dict.fromkeys(prompts+fallbacks))
            result = self.pipeline.segmenter.detect(rgb, prompts)
        if not len(result.masks):
            result = self.pipeline.segmenter.detect(rgb, prompts, confidence=float(config.basket_confidence))
        return prompts, result

    @staticmethod
    def save_basket_image(name, image):
        from vision_project.model_loader import model_directory
        root = model_directory().parent  # the vision_project package, like images/grasp
        if not (root/'package.xml').is_file():
            root = Path(__file__).resolve().parents[1]
            if not (root/'package.xml').is_file():
                from ament_index_python.packages import get_package_share_directory
                root = Path(get_package_share_directory('vision_project'))
        path = root/'images'/name
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return str(path) if cv2.imwrite(str(path), image) else 'save failed'
        except Exception:
            return 'save failed'

    def save_basket_heights(self, depth, intrinsics, pose, found, config):
        """Height map of the located bag from the same frame as basket_last.jpg (same grid as place's BasketMap):
        basket_last_height.npy = (nu, nv) mm above the floor, NaN = unknown; basket_last_height.png = its color view."""
        try:
            from vision_project.basket import BasketMap
            sampled = np.zeros(depth.shape, bool)
            sampled[::2, ::2] = True
            sampled &= np.isfinite(depth) & (depth > .15) & (depth < 2.)
            geometry = self.pipeline.geometry
            points = geometry.mask_to_base(depth, sampled, intrinsics, pose)*1000
            bag = BasketMap(points, SimpleNamespace(**{**vars(config), 'center': found['center'], 'yaw': found['yaw']}),
                            geometry.base_camera(pose)[:3, 3]*1000)
            grid = bag.height_grid()
            path = Path(self.save_basket_image('basket_last_height.png', self.height_image(grid, config)))
            if not path.is_absolute():
                return 'save failed'
            np.save(path.with_suffix('.npy'), grid)
            return str(path)
        except Exception as error:
            print(f'Basket height map not saved: {error}', flush=True)
            return f'save failed: {error}'

    @staticmethod
    def height_image(grid, config, scale=12):
        """Color height map: rows = bag long side (u), columns = short side (v); 0 -> fill limit mm, gray = unknown"""
        top = float(config.fill[0])
        known = np.isfinite(grid)
        level = np.clip(np.nan_to_num(grid, nan=0.)/max(top, 1.)*255, 0, 255).astype(np.uint8)
        image = cv2.applyColorMap(level, cv2.COLORMAP_JET)
        image[~known] = (128, 128, 128)
        image = cv2.resize(image, (grid.shape[1]*scale, grid.shape[0]*scale), interpolation=cv2.INTER_NEAREST)
        peak = float(np.nanmax(grid)) if known.any() else float('nan')
        text = f'max {peak:.0f} mm (0-{top:.0f}), unknown {100*(1-known.mean()):.0f}%'
        banner = np.full((28, image.shape[1], 3), 255, np.uint8)
        cv2.putText(banner, text, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack([banner, image])

    # 수동 입력 · 직접 이동 서비스는 쓰지 않음 (작업은 액션으로만)
    def _read_input(self):
        pass

    def set_instruction(self, text):
        pass

    def queue(self, command, response):
        response.success, response.message = False, f'{command} is disabled; use the worker actions'
        return response

    def get_positions(self, request, response):
        response.success, response.message = False, 'use the pick_and_place action'
        return response

    # ------------------------------------------------------------------ 액션 (executor 스레드)
    def accept(self, request):
        return (GoalResponse.ACCEPT if self.job is None and self.state == 'idle'
                and not getattr(self, 'basket_localizing', False) else GoalResponse.REJECT)

    def run_goal(self, handle, kind=None):  # GraspDetector.execute(payload)는 집기 실행이라 이름을 구분
        kind = kind or ('order' if isinstance(handle.request, self.PickPlace.Goal) else 'inventory')
        order = kind != 'inventory'  # order와 restock은 PickPlace 결과 형식
        job = Job(kind, handle.request, handle)
        try:
            if kind == 'order':
                self.state = 'order_next'
            elif kind == 'restock':
                self.start_restock(list(handle.request.product_ids))
            else:
                self.start_inventory(list(handle.request.product_ids))
        except Exception as error:
            handle.abort()
            return (self.PickPlace if order else self.InventoryAction).Result(success=False, message=str(error))
        self.job = job  # 추론 스레드가 이 작업을 진행
        job.finished.wait()
        if job.result.pop('canceled', False):
            handle.canceled()
        elif job.result['success']:
            handle.succeed()
        else:
            handle.abort()
        return (self.PickPlace if order else self.InventoryAction).Result(**job.result)

    # ------------------------------------------------------------------ 추론 스레드
    def process(self, frame):
        job = self.job
        if job is None:
            return frame[0], 'Idle at HOME_J: waiting for an action goal'
        try:
            self.robot.gate.wait()
            if job.kind == 'restock':
                return self.restock_step(job, frame)
            if job.kind == 'inventory':
                overlay, status = self.inventory_step(frame)
                if self.state == 'inventory_done':
                    ids = [pid for pid in job.goal.product_ids if pid in self.items] or list(self.items)
                    counts = [-1 if self.counts.get(pid) is None else int(self.counts[pid]) for pid in ids]
                    self.complete(job, success=True, product_ids=ids, counts=counts, message=status)
                elif self.state != self.last_feedback:
                    self.last_feedback = self.state
                    job.handle.publish_feedback(self.InventoryAction.Feedback(
                        state=self.state, category=(getattr(self, 'visit', None) or {}).get('category', '')))
                return overlay, status
            return self.order_step(job, frame)
        except PickRestart:
            self.robot.gate.accept_restart()
            if job.kind == 'restock':  # 닫기 전 손 감지: 개수·선반 측정 전이면 처음부터, 아니면 같은 상품을 새로 검출
                self.state = 'restock_next' if self.restock['measured'] else 'restock_start'
                self.restock_feedback(job, 'replanning_after_hand')
                return frame[0], 'Restock pick invalidated by hand; detecting the table again'
            pid = job.goal.product_ids[job.index]
            self.start_item(self.products[pid]['sam3_prompts'][0], self.products[pid]['category'], recovering=True)
            self.feedback(job, 'replanning_after_hand')
            return frame[0], 'Pick invalidated by hand; waiting for a fresh scene before returning to SCAN_J'
        except Exception as error:
            print(f'Worker {job.kind} failed: {error}', flush=True)
            if job.kind == 'inventory':
                return frame[0], self.complete(job, success=False, product_ids=[], counts=[], message=str(error))
            return frame[0], self.complete(job, success=False, holding=self.gripper_closed, message=str(error))

    def order_step(self, job, frame):
        bgr, ids = frame[0], list(job.goal.product_ids)
        if self.state == 'pick_recovery':
            try:
                self.recover_pick(job)
            except Exception as error:
                return bgr, self.complete(job, success=False, holding=True,
                    message=f'Pick rescan recovery blocked (empty gripper); robot left stopped: {error}')
            return bgr, 'Returned to SCAN_J; detecting the same product again from a fresh frame'
        if self.state == 'order_next':
            job.cancel = job.cancel or job.handle.is_cancel_requested  # 취소는 상품 사이에서만
            if job.cancel or job.index >= len(ids):
                if not job.cancel and job.picked and not self.take_photo(job):
                    return bgr, self.complete(job, success=False, holding=True, message=(
                        'bag photo did not return the robot safely: robot left where it stopped '
                        '(gripper empty) - check the robot, then reset'))
                return bgr, self.complete(job, success=not job.cancel, canceled=job.cancel,
                                          message='canceled' if job.cancel else 'order complete')
            pid = ids[job.index]
            if pid not in self.products:
                return bgr, self.skip(job, 'not a robot product')
            self.feedback(job, 'preparing_place')
            self.robot.gate.set_phase('place', int(job.goal.order_id))
            print(f'Pick {pid}: preparing basket space before category detection', flush=True)
            reply = self.call(self.prepare_client, self.PreparePlace.Request(
                order_id=job.goal.order_id, product_id=pid, new_bag=job.goal.new_bag and not job.prepared),
                self.args.place_timeout)
            job.prepared = True
            if not reply.success and reply.message.startswith('robot error'):
                raise RuntimeError(f'place node: {reply.message}')  # 로봇이 어디 있는지 모르면 계속하지 않음
            if not reply.success:
                return bgr, self.skip(job, reply.message)
            self.record_product_id, self.record_order_id = pid, job.goal.order_id
            self.start_item(self.products[pid]['sam3_prompts'][0], self.products[pid]['category'])
            return bgr, f'{pid}: bag spot {reply.mode} at {[round(v) for v in reply.spot]}'
        if self.state == 'to_scan':
            self.feedback(job, 'picking')
            self.robot.move(SCAN_J)
            self.settle_after_motion('fine' if self.direct else 'scan')
            return bgr, 'At SCAN_J; waiting for a fresh settled RGB-D frame'
        if self.state == 'picked':
            return bgr, self.place(job, ids[job.index])
        overlay, status = GraspDetector.process(self, frame)
        if self.state == 'error':
            if self.gripper_closed:
                return bgr, self.complete(job, success=False, holding=True, message=status)
            self.robot.move(HOME_J)
            return overlay, self.skip(job, status)
        return overlay, status

    def take_photo(self, job):
        """마지막 상품을 넣은 뒤 봉투 사진 (/place/photo). 서비스 없음·촬영 실패는 HOME 복귀가 확인되면 주문을 끝냄.
        반환: 다음 동작(complete의 HOME_J)을 해도 되면 True. 시간 초과면 place 동작을 취소하고, place 응답(더 움직이지
        않음)과 컨트롤러 정지를 --photo-stop-timeout 안에 둘 다 확인해야 True — 아니면 False (worker는 움직이지 않음)"""
        self.robot.gate.set_phase('place', int(job.goal.order_id))
        if self.args.photo_timeout <= 0:
            return True
        if not self.photo_client.service_is_ready():
            print('Worker photo skipped: /place/photo unavailable', flush=True)
            return True
        self.robot.gate.wait()
        oid = int(job.goal.order_id)
        future = self.photo_client.call_async(self.RobotCommand.Request(command='photo', order_id=oid))
        if self.wait_future(future, self.args.photo_timeout):
            try:
                reply = future.result()
                print(f'Worker photo: {reply.message if reply else "no reply"}', flush=True)
                return bool(reply and json.loads(reply.message).get('at_home', False))
            except Exception as error:
                print(f'Worker photo response failed: {error}', flush=True)
                return False
        print(f'Worker photo timed out after {self.args.photo_timeout:g} s: canceling the place motion', flush=True)
        deadline = self.robot.gate.clock()+self.args.photo_stop_timeout
        try:
            if self.photo_cancel_client.service_is_ready():
                reply = self.call(self.photo_cancel_client,
                                  self.RobotCommand.Request(command='cancel', order_id=oid), 3.)
                print(f'Worker photo cancel: {reply.message}', flush=True)
            else:
                print('Worker photo cancel: /place/photo_cancel unavailable', flush=True)
        except Exception as error:
            print(f'Worker photo cancel failed: {error}', flush=True)
        try:
            self.robot.stop_motion()  # place 노드가 응답하지 않아도 컨트롤러는 멈추게
        except Exception as error:
            print(f'Worker move_stop: {error}', flush=True)
        if not self.wait_future(future, max(deadline-self.robot.gate.clock(), 0.)):
            print('Worker photo: place node did not return after cancel; not moving', flush=True)
            return False
        stopped = self.wait_stopped(deadline)
        print(f'Worker photo: canceled, robot {"stopped" if stopped else "NOT confirmed stopped; not moving"}',
              flush=True)
        return stopped

    def wait_future(self, future, timeout):
        deadline = self.robot.gate.clock()+timeout
        while not future.done():
            self.robot.gate.wait()
            if self.robot.gate.clock() > deadline:
                return False
            time.sleep(.02)
        self.robot.gate.wait()
        return True

    def wait_stopped(self, deadline, interval=.5, tolerance=.1):
        """컨트롤러 정지 확인: check_motion 0(정지)이 두 번 연속이고 그사이 관절 변화가 tolerance 도 이내"""
        last = None
        while self.robot.gate.clock() < deadline:
            self.robot.gate.wait()
            try:
                idle = self.robot.call('motion/check_motion', self.robot.srv.CheckMotion.Request()).status == 0
                joints = np.asarray(self.robot.joints(), float) if idle else None
            except Exception as error:
                print(f'Worker stop check: {error}', flush=True)
                idle, joints = False, None
            if idle and last is not None and float(np.max(abs(joints-last))) <= tolerance:
                return True
            last = joints
            time.sleep(interval)
        return False

    def start_item(self, prompt, category=None, recovering=False):
        self.far, self.plans, self.selected, self.plan_joints = None, [], None, None
        self.target_views, self.target_label, self.focus_view = [], None, None
        self.grasp_recording = None
        self.pick_category = category
        self.pipeline.parent, self.pipeline.region, self.pipeline.tracks = None, None, []
        self.pipeline.set_instruction(prompt)
        if self.engine is not None:
            self.engine.predictions = {}
        self.state = 'pick_recovery' if recovering else 'to_scan'
        self.result = empty_payload(self.state)
        self.robot.gate.set_phase('recovering' if recovering else 'pick', int(self.job.goal.order_id))

    def recover_pick(self, job):
        """새 깊이 영상과 현재 관절값으로 SCAN 복귀를 확인하며, 기존 상품 좌표·진입 경로는 쓰지 않습니다."""
        if self.gripper_closed:
            raise RuntimeError('Gripper closure has started; automatic pick restart is forbidden')
        after = self.node.get_clock().now().nanoseconds+int(self.args.settle*1e9)
        _, _, depth = self.fresh_frame(after)
        intrinsics, pose = self.camera_intrinsics(), self.robot.pose()
        joints = np.radians(self.robot.joints())
        self.robot.validate_model(self.engine.tf, joints, pose)
        self.engine.configure(intrinsics, depth.shape, self.pipeline)
        clear = self.engine.observation_validator([depth], intrinsics, pose, joints)
        if not clear(np.radians(SCAN_J)):
            raise RuntimeError('No collision-free return to SCAN_J in the freshly measured scene')
        self.robot.move(SCAN_J)
        pid = job.goal.product_ids[job.index]
        self.start_item(self.products[pid]['sam3_prompts'][0], self.products[pid]['category'])
        self.settle_after_motion('fine' if self.direct else 'scan')

    def place(self, job, pid):
        self.robot.gate.set_phase('place', int(job.goal.order_id))
        self.feedback(job, 'placing')
        self.robot.move(np.degrees(home_lift(self.engine.tf)[-1]))  # carry start: HOME_J + 150 mm, not HOME_J
        request = self.held(job, pid)
        if self.rg is not None:  # RG2 Modbus는 place 노드가 엶
            self.rg.close_connection()
            self.rg = None
        reply = self.call(self.place_client, request, self.args.place_timeout)
        if reply.success:
            self.gripper_closed = False
            job.picked.append(pid)
            job.index += 1
            self.state = 'order_next'
            self.feedback(job, 'placed')
            return f'{pid} placed ({len(job.picked)}/{len(job.goal.product_ids)}): {reply.message}'
        self.gripper_closed = reply.holding
        if reply.holding:
            return self.complete(job, success=False, holding=True, message=reply.message)
        if not reply.at_home:
            self.robot.move(HOME_J)
        return self.skip(job, reply.message)

    def held(self, job, pid):
        """쥔 상품의 TCP 기준 위치: 쥔 면 폭(손가락 방향), 상품 중심까지 거리, 바닥에서 TCP 높이 (mm)."""
        tcp, terms = self.selected.tcp, self.selected.terms
        if terms.get('backend') == 'mesh' or (terms.get('backend') == 'foundationpose' and not terms.get('fallback')):
            prediction = self.engine.predictions[terms['label']]
            local = (prediction.model_points-tcp[:3, 3])@tcp[:3, :3]
            center = (local.min(0)+local.max(0))/2
            return self.PlaceItem.Request(
                order_id=job.goal.order_id, product_id=pid, approach=tcp[:3, 2].tolist(),
                center_offset=float(-center[2]*1000),
                grasp_height=float((tcp[2, 3]-prediction.model_points[:, 2].min())*1000),
                face_width=float(terms.get('contact_width_m', terms['width_m'])*1000))
        approach = tcp[:3, 2]
        face_width = terms['face_width_m']*1000
        length, width, height = self.products[pid]['size_mm']
        depth = width if abs(face_width-length) <= abs(face_width-width) else length  # 쥔 면이 아닌 수평 변
        center_offset = float((tcp[:3, 3]@approach-terms['face_projection_m'])*1000-depth/2)
        if terms.get('backend') == 'foundationpose':
            assumed_center = np.asarray(terms['grasp_frontal_center_base_m'])
            center_offset = float((tcp[:3, 3]-assumed_center)@approach*1000)
        return self.PlaceItem.Request(
            order_id=job.goal.order_id, product_id=pid, approach=approach.tolist(),
            center_offset=center_offset,
            grasp_height=float(min(max((tcp[2, 3]-terms['bottom_base_m'])*1000, 0.), height)),
            face_width=float(face_width))

    def skip(self, job, reason):
        pid = job.goal.product_ids[job.index]
        job.skipped.append((pid, reason))
        job.index += 1
        self.state = 'order_next'
        print(f'Skipped {pid}: {reason}', flush=True)
        self.feedback(job, 'skipped')
        return f'Skipped {pid}: {reason}'

    def feedback(self, job, state):
        ids = job.goal.product_ids
        job.handle.publish_feedback(self.PickPlace.Feedback(
            state=state, current=ids[job.index] if job.index < len(ids) else '', done=len(job.picked),
            total=len(ids), picked=list(job.picked)))

    def complete(self, job, **result):
        # place 뒤 마지막 HOME 복귀까지 같은 단계로 유지합니다. 다음 상품은 start_item이 pick으로 전환합니다.
        if self.robot.gate.phase != 'place':
            self.robot.gate.set_phase('idle')
        holding = result.get('holding', False)
        if job.kind == 'restock' and self.rg is not None and not holding:  # RG2 Modbus는 place 노드도 씀
            self.rg.close_connection()
            self.rg = None
        if job.kind in ('order', 'restock'):
            result = dict(result, picked=job.picked, skipped=[p for p, _ in job.skipped],
                          reasons=[r for _, r in job.skipped], holding=holding)
        if not holding:
            try:
                self.robot.move(HOME_J)
            except Exception as error:
                result.update(success=False, message=f'{result.get("message", "")}; HOME_J failed: {error}')
        self.state, self.job, self.last_feedback = 'idle', None, None
        job.result = result
        job.finished.set()
        print(f'Worker {job.kind} finished: {result.get("message", "")}', flush=True)
        return result.get('message', '')

    def call(self, client, request, timeout=120.):
        self.robot.gate.wait()
        if not client.wait_for_service(timeout_sec=5.):
            raise RuntimeError(f'{client.srv_name} unavailable (is the place node running?)')
        future = client.call_async(request)
        deadline = self.robot.gate.clock()+timeout
        while not future.done():
            self.robot.gate.wait()
            if self.robot.gate.clock() > deadline:
                raise TimeoutError(f'{client.srv_name} timed out')
            time.sleep(.02)
        self.robot.gate.wait()
        return future.result()


def main():
    parser = create_parser()
    parser.description = 'pick_and_place and inventory_check action servers (category approach, then SAM3.1 frontal grasp).'
    parser.set_defaults(normal=False, headless=True)
    parser.add_argument('--products', type=Path, default=package_resource('products.json'))
    parser.add_argument('--place-timeout', type=float, default=300., help='Seconds to wait for /place/item.')
    parser.add_argument('--photo-timeout', type=float, default=300.,
                        help='Seconds to wait for the bag photo and basket handoff (two pushes) after the last item '
                             '(/place/photo); 0 = no photo.')
    parser.add_argument('--photo-stop-timeout', type=float, default=10.,
                        help='After a photo timeout: seconds to confirm the place node returned and the robot stopped.')
    args = parse_args(parser)
    if args.model != 'sam3':
        parser.error('worker needs --model sam3 (text-prompted SAM3.1 detection)')
    args.scan = args.grasp = args.pick = True
    args.instruction, args.node_name, args.configure_tool = None, 'pick_and_place', False
    rclpy.init()
    try:
        Worker(args).run()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
