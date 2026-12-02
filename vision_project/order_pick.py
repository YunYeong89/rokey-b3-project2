"""Serialize web orders around the existing single-object RGB-D grasp state machine.

Service callbacks only admit/wait for jobs. The inference thread owns every motion,
perception reset and gripper command. A failed order latches the server until restart.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import math
from threading import Event, Lock
import time

from vision_project.detection import GraspDetector
from vision_project.perception import empty_payload
from vision_project.robot import HOME_J, SCAN_J


@dataclass
class PickOrder:
    order_id: int
    keywords: tuple
    deadline: float
    completed: int = 0
    finished: Event = field(default_factory=Event)
    abort_reason: str = ''
    success: bool = False
    message: str = ''


class OrderPickDetector(GraspDetector):
    """Start at scan pose, then scan/pick/home/release once per keyword, in order."""

    def __init__(self, args, service_type):
        self._order_lock = Lock()
        self._order = None
        self._ready_for_order = False
        self._completed_orders = OrderedDict()
        super().__init__(args)
        self.state = 'order_start'
        self.services.append(self.node.create_service(
            service_type, args.pick_service, self.pick_keywords, callback_group=self.callback_group))
        print(f'Web picks: {args.pick_service}; normal={args.normal}; waiting for scan pose', flush=True)

    def set_instruction(self, text):
        # InstructionStream drains this input to the last text. It must never drive
        # an ordered job or initiate a pick while the service is idle.
        pass

    def queue(self, command, response):
        response.success = False
        response.message = f'pick is service-controlled; {command} is disabled (use {self.args.pick_service})'
        return response

    def get_positions(self, request, response):
        response.success = False
        response.message = f'pick is service-controlled; use {self.args.pick_service}'
        return response

    def pick_keywords(self, request, response):
        keywords = tuple(request.keywords)
        if not keywords or any(not isinstance(word, str) or not word.strip() for word in keywords):
            response.success, response.message = False, 'keywords must contain nonempty strings'
            return response
        with self._order_lock:
            cached = self._completed_orders.get(request.order_id)
            if cached is not None:
                previous_keywords, success, message = cached
                if keywords != previous_keywords:
                    success, message = False, 'order_id was already used for different keywords'
                response.success, response.message = success, message
                return response
            if self._order is not None:
                response.success, response.message = False, f'Robot busy with order {self._order.order_id}'
                return response
            if not self._ready_for_order or self.stop.is_set():
                response.success, response.message = False, 'Robot is not ready at scan pose; check startup/error state'
                return response
            order = PickOrder(request.order_id, keywords, time.monotonic()+self.args.order_timeout)
            self._order, self._ready_for_order = order, False
        print(f'Order {order.order_id} accepted: {list(keywords)}', flush=True)

        # One admitted callback occupies one executor thread. Other requests and
        # manual service calls return immediately, leaving controller replies free.
        while not order.finished.wait(.05):
            reason = ''
            if self.stop.is_set():
                reason = 'Pick node stopped'
            elif time.monotonic() >= order.deadline:
                reason = 'Order timed out; execution remains locked until the motion worker stops'
            if reason:
                with self._order_lock:
                    if order.finished.is_set():
                        break
                    order.abort_reason = reason
                response.success = False
                response.message = f'{reason}; placed {order.completed}/{len(keywords)}'
                return response
        response.success, response.message = order.success, order.message
        return response

    def publish(self, overlay, payload):
        with self._order_lock:
            order = self._order
        if order is not None:
            index = order.completed-1 if payload.get('state') == 'placed' else order.completed
            payload = dict(payload, order_id=order.order_id, done=order.completed, total=len(order.keywords),
                           current_keyword=order.keywords[max(0, min(index, len(order.keywords)-1))])
        super().publish(overlay, payload)

    def finish_order(self, success, message):
        with self._order_lock:
            order = self._order
            if order is None:
                return False
            if success and (order.abort_reason or self.stop.is_set() or time.monotonic() >= order.deadline):
                success = False
                message = order.abort_reason or 'Pick node stopped or order timed out before completion'
                self.state = 'order_error'
            order.success = success
            order.message = f'Order {order.order_id}: {message}; placed {order.completed}/{len(order.keywords)}'
            self._completed_orders[order.order_id] = order.keywords, success, order.message
            if len(self._completed_orders) > 128:
                self._completed_orders.popitem(last=False)
            self._order = None
            self._ready_for_order = success and not self.stop.is_set()
            order.finished.set()
        print(order.message, flush=True)
        return success

    def fail_order(self, bgr, reason):
        self.state = 'order_error'
        with self._order_lock:
            self._ready_for_order = False
        payload = dict(self.result, state=self.state, ready=False, error=reason)
        try:
            self.publish(bgr, payload)
        finally:
            self.finish_order(False, reason)

    def start_item(self, order):
        self.far, self.plans, self.selected, self.plan_joints = None, [], None, None
        self.target_views, self.target_label, self.focus_view = [], None, None
        self.grasp_recording = None
        self.pipeline.map_recorded = False
        self.pipeline.parent, self.pipeline.region, self.pipeline.tracks = None, None, []
        self.pipeline.set_instruction(order.keywords[order.completed])
        print(f'Order {order.order_id}: item {order.completed+1}/{len(order.keywords)} '
              f'({order.keywords[order.completed]})', flush=True)
        self.state = 'scan'

    def check_held(self):
        if self.rg is None or not self.rg.status_word() & 2:
            raise RuntimeError('Object is not held during home transfer')

    def require_pose(self, expected, message):
        joints = list(self.robot.joints())
        if len(joints) != 6 or any(not math.isfinite(q) or abs(q-home) > 1.
                                  for q, home in zip(joints, expected)):
            raise RuntimeError(message)

    def release_at_home(self):
        self.require_pose(HOME_J, 'Robot did not reach home pose; refusing to release')
        self.check_held()
        width_mm = self.rg.max_width/10.
        self.grip(width_mm)
        if self.rg.status_word() & 2 or abs(self.rg.get_width()-width_mm) > 1.:
            raise RuntimeError('RG2 did not fully release the object at home')

    def process(self, frame):
        bgr, _ = frame
        try:
            with self._order_lock:
                order = self._order
                abort_reason = order.abort_reason if order else ''
            if order is not None and (abort_reason or time.monotonic() >= order.deadline):
                self.fail_order(bgr, abort_reason or 'Order timed out')
                return bgr, 'Order stopped; restart after checking the robot and placed items'
            if self.state == 'order_error':
                return bgr, 'Order error; restart after checking the robot and placed items'
            if self.state == 'order_start':
                self.publish(bgr, empty_payload('moving_home'))
                self.robot.move(HOME_J)
                self.state = 'returning_scan'
            if self.state == 'returning_scan':
                self.publish(bgr, empty_payload('moving_scan'))
                self.robot.move(SCAN_J)
                self.settle_after_motion('scan_settling')
                return bgr, 'At scan pose; waiting for a fresh settled RGB-D frame'
            if self.source.stamp_ns < self.fresh_after_ns:
                return bgr, 'Waiting for a fresh settled RGB-D frame'
            if self.state == 'scan_settling':
                self.require_pose(SCAN_J, 'Robot did not reach scan pose')
                self.state = 'order_idle'
                self.publish(bgr, empty_payload(self.state))
                if order is not None and order.completed == len(order.keywords):
                    if not self.finish_order(True, 'All items released at home; returned to scan pose'):
                        self.fail_order(bgr, order.message)
                        return bgr, order.message
                    return bgr, 'Order complete; waiting for a web service request'
                if order is None:
                    with self._order_lock:
                        self._ready_for_order = True
                return bgr, 'Waiting at scan pose'
            if self.state == 'order_idle':
                if order is None:
                    return bgr, 'Waiting at scan pose for a web service request'
                self.start_item(order)
            if self.state == 'returning_home':
                self.check_held()
                self.publish(bgr, empty_payload('returning_home'))
                self.robot.move(HOME_J)
                self.settle_after_motion('releasing_at_home')
                return bgr, 'At home pose; waiting before release'
            if self.state == 'releasing_at_home':
                self.release_at_home()
                order.completed += 1
                self.publish(bgr, empty_payload('placed'))
                self.state = 'returning_scan'
                return bgr, f'Placed {order.completed}/{len(order.keywords)}; returning to scan pose'
            overlay, status = super().process(frame)
            if self.state == 'error':
                self.fail_order(bgr, self.result.get('error', 'Grasp pipeline failed'))
            elif self.state == 'picked':
                self.state = 'returning_home'
                status = 'Picked; returning home to release'
            return overlay, status
        except Exception as error:
            self.fail_order(bgr, str(error))
            return bgr, str(error)

    def run(self):
        try:
            return super().run()
        finally:
            self.stop.set()
            with self._order_lock:
                self._ready_for_order = False
            self.finish_order(False, 'Pick node stopped')
