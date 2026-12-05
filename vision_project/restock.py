"""restock: 테이블에 눕혀 둔 상품을 가판대의 같은 상품 앞 빈자리에 진열합니다 (vision_with_ur5e sim/restock.py handover 기반).

통신은 pick_and_place와 같습니다:
  /supervisor/command (RobotCommand) command="restock", payload {"product_ids": [...]} (비우면 RESTOCK 전부)
  -> worker 액션 /restock (rokey_interfaces/PickPlace 형식 재사용: result picked = 진열한 상품, skipped/reasons, holding;
     feedback state/current/done/total/picked) -> supervisor /robot_state.

    ros2 run vision_project restock [--products cola pepsi pepero cup_ramen]   # supervisor idle 뒤 보내고 결과까지 표시
    ros2 launch vision_project restock.launch.py                                # supervisor·worker·emergency·클라이언트

worker (HOME_J에서 시작·종료, 추론 스레드가 restock_step으로 진행):
1. HOME_J -> TCP를 base Z로 150 mm 올림 (home_lift): SAM3.1 하위 범주(products.json sam3_prompts) 마스크로 상품별 개수.
2. 가판대의 같은 상품: inventory_check와 같은 상위 -> 하위 범주 탐지 (SCAN_J 상위 범주 -> 범주 시점 접근 -> 범주 영역 안
   SAM3.1 상품 프롬프트 정밀 검출, 같은 물리 개체는 하나로) -> 상품마다 y축 정렬 ROI (실측 가판대 깊이 300 mm, 앞 끝 =
   범주 시점들의 선반 판 점군 +y 끝, 선반 앞면 법선 = planning.SHELF_NORMAL). 같은 상품이 없으면 넣지 않습니다.
3. 레이블마다 그 상품을 다 정리한 뒤 다음 레이블: HOME +150 mm 재촬영 -> 마스크 기반 FoundationPose 정합 -> 정합 점군 중심을
   위에서 수직으로, 패드는 중심보다 20 mm 깊게 잡음 (컨트롤러 TCP z >= 테이블 + 5 mm; 더 낮으면 5 mm까지만) ->
   들어 올림 -> 같은 상품 앞 빈자리에
   세워 넣음 (손 수평, 선반 안쪽 -y로 진입) -> 빠짐. 물체는 모두 눕혀 둔 상태라고 가정합니다.
"""
from collections import Counter
import json
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

RESTOCK = ('cola', 'pepsi', 'pepero', 'cup_ramen')  # 실기 진열 대상 (스팸은 메쉬가 없어 제외)
SHELF_DEPTH = .30     # m, 실측 가판대 깊이 (앞면에서 -y로)
FLOOR_MARGIN = .005   # m, 컨트롤러 TCP z 하한 = 테이블 윗면(base z=0) + 5 mm
SLOT_GAP = .005       # m, 같은 상품 앞에 놓을 때 앞뒤 간격
FRONT_OVERHANG = .25  # 놓은 상품 앞면이 선반 앞 끝 밖으로 나와도 되는 비율 (상품 깊이의 1/4; 3/4은 판 위)
PAD_DEPTH = .02       # m, 패드 중심 = 정합 중심에서 접근 방향으로 20 mm 더 (grasp.py 정면 진입과 같은 규칙)
OPEN_EXTRA = .01      # m, 그리퍼 여는 폭 = 패드 구간 단면 폭 + 10 mm
INSERT = .12          # m, 선반 앞에서 들어가기 전 거리 (+y)
LIFT = .10            # m, 집은 뒤 위로 들어 올리는 높이


def count_labels(labels):
    """[label, ...] -> {label: count}, 많은 상품부터 (같으면 이름순): 그 순서로 정리합니다."""
    counts = Counter(labels)
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def lane(copies, scene, depth=SHELF_DEPTH, side=.03):
    """같은 상품이 놓인 가판대 줄의 y축 정렬 ROI (base, m).

    copies: 같은 상품 개체별 base 점군 [(N, 3)], scene: 가판대를 본 시점(범주 시점)들의 base 점군.
    받침 높이 = 상품 바닥(2 백분위 z), 줄 x = 개체 중심 x 평균, 앞 끝 = 받침 높이의 선반 판 점들 중 줄 x 범위의 98 백분위 y,
    뒤 끝 = 앞 끝 - depth, 차 있는 앞쪽 = 개체 점의 최대 y. 판 점이 없으면 None (앞 끝을 모르면 넣지 않음).
    """
    support = min(np.percentile(points[:, 2], 2) for points in copies)
    centers = np.array([(points.min(0)+points.max(0))/2 for points in copies])
    width = max(np.ptp(points[:, 0]) for points in copies)
    x = float(centers[:, 0].mean())
    board = scene[(abs(scene[:, 2]-support) < .008) & (abs(scene[:, 0]-x) < width/2+side)]
    if len(board) < 20:
        return None
    front = float(np.percentile(board[:, 1], 98))
    return dict(x=x, width=float(width), support_z=float(support), front_y=front, back_y=front-depth,
                occupied_y=float(max(points[:, 1].max() for points in copies)))


def next_slot(roi, size, gap=SLOT_GAP, overhang=FRONT_OVERHANG):
    """ROI에서 같은 상품 바로 앞 빈자리의 상품 중심 (x, y, z), 자리가 없으면 None.

    size: 진열 자세 상품 크기 (x 폭, y 깊이, z 높이, m) = 정합 메쉬의 표준 좌표계 범위 (mesh_grasp.json up/front).
    상품 앞면이 선반 앞 끝보다 깊이의 overhang 비율까지 나오는 것은 허용합니다 (무게중심은 판 위).
    """
    if roi is None:
        return None
    y = roi['occupied_y']+gap+size[1]/2
    if y+size[1]/2 > roi['front_y']+overhang*size[1]:
        return None
    return np.array([roi['x'], y, roi['support_z']+size[2]/2])


def occupy(roi, slot, size):
    """놓은 상품만큼 줄의 차 있는 앞쪽을 갱신 (다음 같은 상품은 그 앞에)."""
    roi = dict(roi)
    roi['occupied_y'] = float(slot[1]+size[1]/2)
    return roi


def top_grasp(model_points, pinch_controller, floor=FLOOR_MARGIN, band=.012, depth=PAD_DEPTH):
    """정합 점군 중심을 위에서 수직으로 잡는 TCP(rg2_pinch, base<-TCP 4x4, m)와 여는 폭 (m).

    닫는 방향 = 점군 xy의 좁은 폭 방향 (누운 캔은 축에 수직, 누운 빼빼로는 88 mm 폭), 폭 = 패드 구간(닫는 방향에 수직으로
    +-band) 단면의 폭. grasp.py 정면 진입처럼 패드 중심 = 정합 중심 + depth (접근 방향, 아래로 20 mm), TCP = 패드 중심 -
    그 폭에서의 패드 오프셋 (planning.fingers). 컨트롤러 TCP(TCP @ pinch_controller)의 z가 floor보다 낮으면 그만큼만 올립니다.
    여는 폭 = 단면 폭 + OPEN_EXTRA.
    """
    from vision_project.planning import fingers
    points = np.asarray(model_points, float)
    center = (points.min(0)+points.max(0))/2
    flat = points[:, :2]-center[:2]
    _, _, axes = np.linalg.svd(flat, full_matrices=False)
    closing = np.r_[axes[1], 0.]
    approach = np.array([0., 0., -1.])
    rotation = np.column_stack((np.cross(closing, approach), closing, approach))
    across = flat@np.cross(closing, approach)[:2]
    section = flat[abs(across) < band]
    width = float(np.ptp((section if len(section) > 8 else flat)@closing[:2]))
    _, _, _, gaps, (_, low, high) = fingers()
    order = np.argsort(gaps)
    contact = float(np.clip(width, gaps.min(), gaps.max()))
    pad_offset = float((np.interp(contact, gaps[order], low[order])+np.interp(contact, gaps[order], high[order]))/2)
    pads = center+depth*approach
    pinch = np.eye(4)
    pinch[:3, :3], pinch[:3, 3] = rotation, pads-pad_offset*approach
    lowest = (pinch@pinch_controller)[2, 3]
    if lowest < floor:
        pinch[2, 3] += floor-lowest  # 바닥에서 5 mm 마진: 그보다 깊게는 내려가지 않음
    return pinch, width+OPEN_EXTRA


def release_pinch(pinch, object_pose, slot, rotational):
    """선반 자리에 세워 넣을 때의 집기 점 자세: 진열 자세(상품 위 = +z, 앞면 = +y)에서 손이 수평으로 -y(선반 안쪽)를 향하게.

    잡은 손과 상품의 관계(inv(pinch) @ object_pose)를 그대로 두고, 캔은 축 둘레 회전을 자유롭게, 상자는 앞뒤 180도 대칭
    둘 중 손 진입이 -y에 더 가까운 쪽을 고릅니다. 손이 -y에서 25도 넘게 벗어나면 None. 놓는 높이는 3 mm 위.
    """
    relative = np.linalg.inv(pinch)@object_pose
    approach_object = np.linalg.inv(relative)[:3, :3][:, 2]  # 손 진입 방향 (상품 좌표계)
    if rotational:
        yaw = np.arctan2(-1., 0.)-np.arctan2(approach_object[1], approach_object[0])
        rotations = [Rotation.from_euler('z', yaw).as_matrix()]
    else:
        rotations = [np.eye(3), Rotation.from_euler('z', np.pi).as_matrix()]
    best = None
    for rotation in rotations:
        target = np.eye(4)
        target[:3, :3], target[:3, 3] = rotation, np.asarray(slot)+[0., 0., .003]
        hand = target@np.linalg.inv(relative)
        score = hand[:3, 2]@[0., -1., 0.]
        if best is None or score > best[0]:
            best = score, hand
    return best[1] if best[0] > np.cos(np.radians(25)) else None


class RestockTask:
    """worker mixin: /restock 작업. GraspDetector의 카메라·로봇·RG2·SAM3.1과 GraspEngine의 FoundationPose·모델 기구학을
    그대로 쓰고, 추론 스레드가 프레임마다 restock_step을 불러 진행합니다 (모션 뒤에는 정착한 새 프레임을 기다림)."""

    def start_restock(self, product_ids):
        if self.engine is None or self.engine.pipeline is None or not hasattr(self.engine.pipeline, 'estimator'):
            raise RuntimeError('restock needs the worker with --grasp-backend foundationpose')
        wanted = [pid for pid in (product_ids or RESTOCK) if pid in self.products]
        self.restock = dict(ids=wanted, queue=[], lanes={}, total=0, measured=False)
        self.state = 'restock_start'

    def restock_frame(self, frame):
        """정착한 새 프레임 (rgb, depth, intrinsics, 컨트롤러 TCP 자세), 아직이면 None."""
        if self.source.stamp_ns < self.fresh_after_ns:
            return None
        bgr, depth = frame
        return np.ascontiguousarray(bgr[..., ::-1]), depth, self.camera_intrinsics(), self.robot.pose()

    def restock_detect(self, view, region):
        """SAM3.1 하위 범주 마스크 -> [(상품 id, mask, base 점군)] (region: base 점군 조건)."""
        rgb, depth, intrinsics, pose = view
        ids = self.restock['ids']
        prompts = [self.products[pid]['sam3_prompts'][0] for pid in ids]
        found = self.pipeline.segmenter.detect(rgb, prompts, self.args.sam3_confidence)
        found = self.pipeline.foreground(found, depth, intrinsics, pose)  # 그리퍼·배경·너무 가까운 점 제외
        items = []
        for mask, prompt in zip(found.masks, found.prompts):
            points = self.pipeline.geometry.mask_to_base(depth, mask, intrinsics, pose)
            points = points[region(points)] if len(points) else points
            if len(points) >= 30:
                items.append((ids[int(prompt)], mask, points))
        return items

    def restock_register(self, view, pid, mask, points):
        """그 상품 메쉬만으로 마스크 기반 FoundationPose 정합 -> 결과 (model_points, object_pose, asset, fit)."""
        rgb, depth, intrinsics, pose = view
        pipeline = self.engine.pipeline
        meshes = [key for key, entry in pipeline.config['objects'].items() if pid in entry['products']]
        everything, pipeline.assets = pipeline.assets, [asset for asset in pipeline.assets if asset.key in meshes]
        try:
            camera = self.pipeline.geometry.base_camera(pose)
            pipeline.processor.camera = camera[:3, 3]
            pipeline.view, pipeline.depths = (rgb, mask, intrinsics, camera), [depth]
            return pipeline(points)
        finally:
            pipeline.assets = everything

    def restock_feedback(self, job, state):
        queue = self.restock['queue']
        job.handle.publish_feedback(self.PickPlace.Feedback(
            state=state, current=queue[0] if queue else '', done=len(job.picked), total=self.restock['total'],
            picked=list(job.picked)))

    def restock_skip(self, job, reason):
        pid = self.restock['queue'].pop(0)
        job.skipped.append((pid, reason))
        print(f'Restock skipped {pid}: {reason}', flush=True)
        self.restock_feedback(job, 'skipped')
        self.state = 'restock_next'
        return f'Skipped {pid}: {reason}'

    def move_raised_home(self, straight=False):
        """HOME_J에서 TCP를 base Z로 150 mm 올린 촬영 자세 (straight: HOME_J에서 곧게 올림, 아니면 관절 이동)."""
        from vision_project.robot import home_lift
        path = home_lift(self.engine.tf)
        if straight:
            self.robot.move(np.degrees(path[0]))
            self.robot.move_path(path[1:])
        else:
            self.robot.move(np.degrees(path[-1]))

    def move_tcp(self, pinch, line=True):
        pose = self.engine.tf.controller_pose(pinch)
        (self.robot.move_line if line else self.robot.move_pose)(pose)

    def restock_shelf(self, job, frame):
        """가판대 탐지 단계: inventory_step을 진행하며 범주 시점의 선반 점군을 모으고, 끝나면 상품별 ROI를 만듭니다."""
        task = self.restock
        if self.state == 'inventory_count' and self.source.stamp_ns >= self.fresh_after_ns:
            from vision_project.planning import voxelize
            depth, intrinsics, pose = frame[1], self.camera_intrinsics(), self.robot.pose()
            task['scene'].append(voxelize(self.pipeline.geometry.mask_to_base(depth, depth > 0, intrinsics, pose), .005))
        overlay, status = self.inventory_step(frame)
        if self.state != 'inventory_done':
            return overlay, status
        copies = {}
        for row in self.inventory_objects.objects:
            if row['winner'] is not None:
                # 첫 점군은 SCAN_J 상위 범주 마스크(먼 시점, 이웃과 붙을 수 있음): 접근 시점 점군이 있으면 그것만 씀
                clouds = row['clouds'][1:] if len(row['clouds']) > 1 else row['clouds']
                copies.setdefault(row['winner']['item'], []).append(np.concatenate(clouds))
        scene = np.concatenate(task['scene']) if task['scene'] else np.empty((0, 3))
        task['lanes'] = {pid: lane(copies[pid], scene) for pid in dict.fromkeys(task['queue']) if pid in copies}
        print(f'Restock shelf lanes: {sorted(pid for pid, roi in task["lanes"].items() if roi)} '
              f'(shelf copies {dict((pid, len(c)) for pid, c in copies.items())})', flush=True)
        task['measured'] = True
        self.state = 'restock_next'
        return overlay, 'Restock: shelf lanes measured'

    def restock_step(self, job, frame):
        bgr = frame[0]
        task = self.restock
        if self.state.startswith('inventory_'):
            return self.restock_shelf(job, frame)
        if self.state == 'restock_start':
            self.restock_feedback(job, 'counting')
            # 주문의 start_item처럼 이동 전에 pick 단계: 손 개입은 집기 재시작(PickRestart)으로 처리됩니다.
            self.robot.gate.set_phase('pick', int(job.goal.order_id))
            self.move_raised_home(straight=True)
            self.settle_after_motion('restock_count')
            return bgr, 'Restock: raised HOME view; waiting for a fresh settled frame'
        if self.state == 'restock_next':
            job.cancel = job.cancel or job.handle.is_cancel_requested  # 취소는 상품 사이에서만
            if job.cancel or not task['queue']:
                return bgr, self.complete(job, success=not job.cancel, canceled=job.cancel,
                                          message='canceled' if job.cancel else 'restock complete')
            pid = task['queue'][0]
            if task['lanes'].get(pid) is None:
                return bgr, self.restock_skip(job, 'no same product lane on the shelf')
            self.restock_feedback(job, 'picking')
            self.robot.gate.set_phase('pick', int(job.goal.order_id))
            self.move_raised_home()
            self.settle_after_motion('restock_pick')
            return bgr, f'Restock {pid}: raised HOME view'
        view = self.restock_frame(frame)
        if view is None:
            return bgr, 'Waiting for a fresh settled RGB-D frame'
        if self.state == 'restock_count':
            table = self.restock_detect(view, lambda points: points[:, 2] > FLOOR_MARGIN)
            counts = count_labels([pid for pid, _, _ in table])
            task['queue'] = [pid for pid, count in counts.items() for _ in range(count)]
            task['total'] = len(task['queue'])
            print(f'Restock table counts: {counts}', flush=True)
            self.restock_feedback(job, 'scanning_shelf')
            task['scene'] = []
            self.start_inventory(list(counts))  # inventory_check의 상위 -> 하위 범주 탐지를 그대로 씀
            return bgr, f'Restock table: {counts}'
        if self.state == 'restock_pick':
            return bgr, self.restock_one(job, view)
        return bgr, f'Restock: unknown state {self.state}'

    def restock_one(self, job, view):
        """테이블의 다음 상품 하나를 잡아 같은 상품 앞 빈자리에 세워 넣습니다."""
        task = self.restock
        pid = task['queue'][0]
        items = [item for item in self.restock_detect(view, lambda points: points[:, 2] > FLOOR_MARGIN)
                 if item[0] == pid]
        if not items:
            return self.restock_skip(job, 'not found on the table')
        _, mask, points = min(items, key=lambda item: np.linalg.norm(item[2].mean(0)[:2]))
        result = self.restock_register(view, pid, mask, points)
        if not result.fit.get('registration_accepted', False):
            return self.restock_skip(job, 'FoundationPose registration not accepted')
        size = np.ptp(np.asarray(result.asset.points), axis=0)  # 진열 자세 크기 (표준 좌표계)
        slot = next_slot(task['lanes'][pid], size)
        if slot is None:
            task['lanes'][pid] = None  # 같은 상품 줄이 찼음: 남은 같은 상품은 건너뜀
            return self.restock_skip(job, 'no free slot in front of the same product')
        pinch, width = top_grasp(result.model_points, self.engine.tf.pinch_controller)
        release = release_pinch(pinch, result.object_pose, slot, result.asset.shape_class == 'rotational')
        if release is None:
            return self.restock_skip(job, 'no level shelf entry for this grasp')
        print(f'Restock {pid}: grasp {np.round(pinch[:3, 3]*1000, 1).tolist()} mm, open {width*1000:.0f} mm, '
              f'slot {np.round(slot*1000, 1).tolist()} mm', flush=True)
        above = pinch.copy(); above[2, 3] += LIFT
        outside = release.copy(); outside[1, 3] += INSERT
        self.grip(width*1000)
        self.move_tcp(above, line=False)
        self.move_tcp(pinch)
        self.grip(None, hold=True)  # 여기부터 실패하면 holding
        self.move_tcp(above)
        self.restock_feedback(job, 'placing')
        self.robot.gate.set_phase('place', int(job.goal.order_id))
        self.move_tcp(outside, line=False)
        self.move_tcp(release)
        self.grip(width*1000, hold=False)
        self.move_tcp(outside)
        task['lanes'][pid] = occupy(task['lanes'][pid], slot, size)
        task['queue'].pop(0)
        job.picked.append(pid)
        self.restock_feedback(job, 'placed')
        self.state = 'restock_next'
        return f'{pid} restocked ({len(job.picked)}/{task["total"]})'


def main():
    """supervisor에 restock 명령을 보내고 /robot_state로 진행·결과를 표시합니다 (worker·supervisor가 떠 있어야 함)."""
    import argparse
    import rclpy
    from rclpy.utilities import remove_ros_args
    from std_msgs.msg import String
    from rokey_interfaces.srv import RobotCommand
    parser = argparse.ArgumentParser(description='Send a restock job to the supervisor and print its progress.')
    parser.add_argument('--products', nargs='*', default=list(RESTOCK), help='products.json ids to restock')
    parser.add_argument('--wait', type=float, default=900., help='Seconds to wait for the supervisor to become idle.')
    parser.add_argument('--timeout', type=float, default=1800., help='Seconds to wait for the restock result.')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = rclpy.create_node('restock_client')
    finished, supervisor = {}, {}

    def state(message):
        data = json.loads(message.data)
        supervisor['state'] = data.get('state')
        if (data.get('job') or {}).get('kind') != 'restock':
            return
        if data.get('event') == 'feedback':
            print(f'Restock feedback: {data.get("feedback")}', flush=True)
        elif data.get('event') == 'result':
            finished.update(data.get('result') or {})
    node.create_subscription(String, 'robot_state', state, 10)
    client = node.create_client(RobotCommand, 'supervisor/command')

    def spin(seconds):
        until = time.monotonic()+seconds
        while rclpy.ok() and time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=.1)
    code = 1
    try:
        if not client.wait_for_service(timeout_sec=args.wait):
            raise RuntimeError('/supervisor/command unavailable (start the supervisor and worker first)')
        # supervisor는 시작 때 HOME_J 이동과 worker 액션 서버(모델 로딩)를 기다린 뒤 idle이 되고, 손 감지 연동이 켜져 있으면
        # emergency가 준비·CLEAR여야 받습니다: 그 전의 거절(busy, hand monitor not ready)은 대기 시간 안에서 다시 보냅니다.
        deadline, last = time.monotonic()+args.wait, None
        while True:
            spin(.5)
            if supervisor.get('state') == 'idle':
                future = client.call_async(RobotCommand.Request(
                    command='restock', order_id=0, payload=json.dumps(dict(product_ids=args.products))))
                rclpy.spin_until_future_complete(node, future, timeout_sec=10.)
                reply = future.result()
                if reply is not None and reply.accepted:
                    break
                message = 'no reply' if reply is None else reply.message
                if message != last:
                    print(f'Restock not accepted yet: {message}; retrying', flush=True)
                last = message
                spin(2.)
            if not rclpy.ok() or time.monotonic() > deadline:
                raise RuntimeError(f'restock not accepted within {args.wait:.0f} s '
                                   f'(supervisor state {supervisor.get("state")}, last reply: {last})')
        print('Restock accepted by the supervisor', flush=True)
        deadline = time.monotonic()+args.timeout
        while rclpy.ok() and not finished and time.monotonic() < deadline:
            spin(.5)
        print(f'Restock result: {finished or "timed out waiting for the result"}', flush=True)
        code = 0
    except RuntimeError as error:
        print(f'Restock client: {error}', flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
