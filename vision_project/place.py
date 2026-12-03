"""place 노드: 봉투 넣을 자리 확인(/place/prepare)과 쥔 상품 넣기(/place/item) (pickplace_sam2 봉투 로직 포팅).

봉투 위치는 티칭한 고정 값 (resource/place.json, $ROS_HOME/vision_project/place.json이 덮어씀):
  ros2 run vision_project place --teach view     # 지금 관절 = 봉투 촬영 자세 (카메라가 봉투 바로 위에서 내려다봄)
  ros2 run vision_project place --teach center   # 지금 TCP = 봉투 바닥 중심 (TCP 끝을 바닥 가운데에)
prepare (HOME_J, 빈 그리퍼): 봉투 촬영 자세에서 깊이 -> 높이 지도 -> 평소 채움 높이, 없으면 최대 높이까지 자리 -> HOME_J.
item (HOME_J, 쥔 채): 자리 위 운반 높이 -> 수직으로 내려 받침면 위 release_clearance에서 RG2 열기 -> 위로 -> HOME_J.
  정면으로 쥔 그대로(수평) 놓고, 그리퍼 몸통 아래에 봉투 안 물건이 있으면 그만큼 위에서 놓습니다(떨어뜨림).
  놓기 전 동작이 실패하면 그리퍼를 열지 않고 위로 올려 HOME_J -> holding.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from threading import Lock
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.utilities import remove_ros_args
from scipy.spatial.transform import Rotation

from vision_project import calibration
from vision_project.basket import BasketMap, Item, Placed
from vision_project.model_loader import package_resource, products
from vision_project.robot import HOME_J, CameraGeometry, ObservationRobot, spin

USER_CONFIG = Path(os.environ.get('ROS_HOME', Path.home()/'.ros'))/'vision_project'/'place.json'


def load_config(extra=None):
    """resource/place.json <- 티칭 값($ROS_HOME/vision_project/place.json) <- extra (예: resource/place_sim.json)"""
    config = json.loads(package_resource('place.json').read_text())
    for path in (USER_CONFIG, extra):
        if path and Path(path).exists():
            config.update(json.loads(Path(path).read_text()))
    return SimpleNamespace(**{key: value for key, value in config.items() if not key.startswith('_')})


def level_pose(xyz, direction):
    """그리퍼가 수평 direction을 향하고 손가락이 수평으로 닫히는 controller 자세 (TCP x = 닫힘, y = 위, z = 접근)"""
    z = np.array([direction[0], direction[1], 0.])
    z /= np.linalg.norm(z)
    x = np.cross([0., 0., 1.], z)
    angles = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_euler('ZYZ', degrees=True)
    return [float(v) for v in xyz]+angles.tolist()


def release_options(c, bag, spot, item, held):
    """정면으로 쥔 상품을 spot에 놓는 controller 자세 후보 [(떨어뜨리는 높이 mm, 자세)] — 덜 떨어뜨리는 순서.
    상품 중심이 spot 중심, 바닥이 받침면 위 release_clearance가 되게 TCP를 두고, 그리퍼 몸통(TCP ~ 플랜지 · 손목)
    아래 봉투 안 물건(자기 자리 제외)보다 gripper_below + rim_margin 위로 올림. 플랜지가 wrist_reach 밖인 방향은 뺌."""
    floor = c.center[2]
    want = floor+spot.base+c.release_clearance+held.grasp_height
    axis = math.radians(c.yaw+(90. if spot.rotated else 0.))
    axis = np.array([math.cos(axis), math.sin(axis)])  # 자리의 긴 변 방향
    prefer = np.asarray(held.approach[:2], float)
    prefer /= max(np.linalg.norm(prefer), 1e-6)
    if abs(item.length-item.width) < 3.:  # 둥글거나 정사각: 방향 자유 (집은 방향, 로봇에서 바깥쪽 먼저)
        radial = np.array([spot.x, spot.y])/max(math.hypot(spot.x, spot.y), 1e-6)
        dirs = [prefer, radial]+sorted([np.array([math.cos(a), math.sin(a)]) for a in np.radians(np.arange(0, 360, 45))],
                                       key=lambda d: -float(d @ radial))
    else:  # 긴 변이 손가락 방향이면 접근은 긴 변에 수직, 아니면 나란히
        jaw_long = abs(held.face_width-item.length) <= abs(held.face_width-item.width)
        base = np.array([-axis[1], axis[0]]) if jaw_long else axis
        dirs = sorted([base, -base], key=lambda d: -float(d @ prefer))
    half = max(c.gripper_half_width, held.face_width/2+15.)
    along, across = np.meshgrid(np.arange(-c.gripper_length, 15.1, 10.), np.arange(-half, half+.1, 10.))
    ring = np.linspace(0, 2*math.pi, 24, endpoint=False)
    local = np.r_[np.c_[along.ravel(), across.ravel()],
                  np.c_[-c.gripper_length+c.wrist_radius*np.cos(ring), c.wrist_radius*np.sin(ring)]]
    options = []
    for k, d in enumerate(dirs):
        tcp = np.array([spot.x, spot.y])+held.center_offset*d
        flange = tcp-c.gripper_length*d
        if not c.wrist_reach[0] <= np.linalg.norm(flange) <= c.wrist_reach[1]:
            continue
        side = np.array([-d[1], d[0]])
        xy = tcp+local[:, :1]*d+local[:, 1:]*side
        uv, own = bag._to_uv(xy), bag._to_uv(np.array([[spot.x, spot.y]]))[0]
        outside = (abs(uv[:, 0]-own[0]) > spot.du/2) | (abs(uv[:, 1]-own[1]) > spot.dv/2)
        heights = bag.heights_at(xy[outside, 0], xy[outside, 1])
        heights = heights[np.isfinite(heights)]
        z = max(want, floor+(heights.max() if heights.size else 0.)+c.gripper_below+c.rim_margin)
        options.append((z-want, k, level_pose([tcp[0], tcp[1], z], d)))
    return [(drop, pose) for drop, _, pose in sorted(options)]


class Place:
    def __init__(self, args):
        from rokey_interfaces.srv import PlaceItem, PreparePlace
        from vision_project.realsense import RosCamera
        self.args, self.config = args, load_config(args.config)
        if self.config.view_joints is None or self.config.center is None:
            raise SystemExit(f'Bag pose not taught: run `ros2 run vision_project place --teach view` and '
                             f'`--teach center` ({USER_CONFIG})')
        self.products = products(args.products)
        self.node = rclpy.create_node('place')
        group = ReentrantCallbackGroup()
        self.executor = spin(self.node)
        self.robot = ObservationRobot(self.node, group, args.robot_namespace, args.motion_timeout, configure=False)
        self.geometry = CameraGeometry(calibration.load())
        self.camera = RosCamera()
        self.placed, self.reserved, self.lock = [], None, Lock()
        self.node.create_service(PreparePlace, 'place/prepare', self.prepare, callback_group=group)
        self.node.create_service(PlaceItem, 'place/item', self.place, callback_group=group)
        print(f'Place: /place/prepare, /place/item; bag center {self.config.center} size {self.config.size}', flush=True)

    def item(self, pid):
        if pid not in self.products:
            raise ValueError(f'{pid} is not in products.json')
        spec = self.products[pid]
        length, width, height = spec['size_mm']
        return Item(pid, float(spec['weight_g']), float(max(length, width)), float(min(length, width)), float(height),
                    bool(spec.get('fragile')))

    def prepare(self, request, response):
        with self.lock:
            try:
                if request.new_bag:
                    self.placed, self.reserved = [], None
                item, bag, spot = self.item(request.product_id), self.scan(), None
                for limit in self.config.fill:  # 평소 채움 높이, 없으면 최대 높이까지
                    bag.fill_limit = limit
                    spot = bag.find_spot(item)
                    if spot is not None:
                        break
                if spot is not None and self.reachable(bag, spot, item) is None:
                    raise ValueError(f'No reachable release pose for {request.product_id} at '
                                     f'({spot.x:.0f}, {spot.y:.0f})')
                response.success = spot is not None
                if spot is None:
                    response.message = f'No room in the bag for {request.product_id}'
                else:
                    self.reserved = request.product_id, spot, bag
                    response.spot, response.mode = [spot.x, spot.y, self.config.center[2]+spot.base], 'upright'
                    response.message = (f'{request.product_id} spot ({spot.x:.0f}, {spot.y:.0f}) on '
                                        f'{"floor" if spot.base == 0 else f"{spot.base:.0f} mm"}')
            except ValueError as error:
                response.success, response.message = False, str(error)
            except Exception as error:
                response.success, response.message = False, f'robot error: {error}'
            try:
                self.robot.move(HOME_J)
            except Exception as error:
                response.success, response.message = False, f'robot error: HOME_J failed: {error}'
            print(f'Prepare: {response.message}', flush=True)
        return response

    def scan(self):
        self.robot.move(self.config.view_joints)
        after = self.node.get_clock().now().nanoseconds+int(self.config.settle*1e9)
        deadline = time.monotonic()+10.
        while True:
            try:
                _, stamp, (_, depth) = self.camera.read(timeout=1.)
                if stamp >= after:
                    break
            except TimeoutError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError('No fresh RGB-D frame at the bag view pose')
        pose, k = self.robot.pose(), self.camera.intrinsics
        sampled = np.zeros(depth.shape, bool)
        sampled[::2, ::2] = True
        points = self.geometry.mask_to_base(depth, sampled, (k['fx'], k['fy'], k['ppx'], k['ppy']), pose)*1000
        bag = BasketMap(points, self.config, self.geometry.base_camera(pose)[:3, 3]*1000, self.placed)
        if not bag.points_inside:
            raise RuntimeError('Bag not visible from the view pose; reteach view/center')
        return bag

    def place(self, request, response):
        with self.lock:
            pid, c = request.product_id, self.config
            response.success, response.holding, response.at_home = False, True, True
            if self.reserved is None or self.reserved[0] != pid:
                response.message = f'No reserved bag spot for {pid}'
                return response
            _, spot, bag = self.reserved
            item = self.item(pid)
            found = self.reachable(bag, spot, item, request)
            if found is None:
                response.message = f'No reachable release pose for {pid}'
                return response
            drop, pose, above = found
            grid = bag.height_grid()
            tallest = float(np.nanmax(grid)) if np.isfinite(grid).any() else c.fill[1]
            via_z = max(above[2], c.center[2]+max(c.fill[0], tallest)+request.grasp_height+c.carry_clearance)
            try:
                self.carry(pose, above, via_z)
            except Exception as error:
                response.at_home = self.retreat(via_z)
                response.message = f'Place motion failed, still holding {pid}: {error}'
                print(response.message, flush=True)
                return response
            try:
                self.release(request.face_width)
                response.holding = False
                self.placed.append(Placed(pid, spot.x, spot.y, spot.du, spot.dv, spot.base, spot.base+item.height,
                                          item.weight, item.fragile))
                self.reserved = None
                self.robot.move_line(above)
                self.robot.move(HOME_J)
                response.success = True
                response.message = f'{pid} placed at ({spot.x:.0f}, {spot.y:.0f})' + (f', dropped {drop:.0f} mm' if drop > 1 else '')
            except Exception as error:
                response.at_home = False
                response.message = f'Place failed after reaching the bag: {error}'
            print(response.message, flush=True)
        return response

    def reachable(self, bag, spot, item, held=None):
        """컨트롤러 IK가 있는 첫 놓기 자세 (drop, pose, above) 또는 None. held가 없으면(집기 전) 정면 집기 기준값"""
        held = held or SimpleNamespace(approach=[spot.x, spot.y, 0.], center_offset=80.-item.width/2,
                                       grasp_height=item.height/2, face_width=item.width)
        for drop, pose in release_options(self.config, bag, spot, item, held):
            above = pose[:2]+[pose[2]+self.config.approach]+pose[3:]
            if self.robot.ik_nearest(pose) is not None and self.robot.ik_nearest(above) is not None:
                return drop, pose, above
        return None

    def carry(self, pose, above, via_z):
        """운반 높이까지 올린 뒤 관절 보간으로 자리 위, 수직으로 내림 (팔을 다 펴야 하는 높이는 20 mm씩 낮춤)"""
        via = above[:2]+[via_z]+above[3:]
        while via[2]-20 >= above[2]:
            q = self.robot.ik_nearest(via)
            if q is not None and abs(q[2]) >= 20:
                break
            via[2] -= 20
        now = self.robot.pose()
        if now[2] < via[2]:
            self.robot.move_line(now[:2]+[via[2]]+now[3:])
        self.robot.move_pose(via)
        if via[2] > above[2]:
            self.robot.move_line(above)
        self.robot.move_line(pose)

    def retreat(self, z):
        """그리퍼를 연 적 없이 쥔 채 위로 올려 HOME_J -> 성공 여부"""
        try:
            now = self.robot.pose()
            if now[2] < z:
                self.robot.move_line(now[:2]+[z]+now[3:])
            self.robot.move(HOME_J)
            return True
        except Exception as error:
            print(f'Retreat failed, holding in place: {error}', flush=True)
            return False

    def release(self, face_width):
        from vision_project.onrobot import RG
        rg = RG('rg2', self.args.gripper_ip, self.args.gripper_port)
        try:
            rg.move_gripper(int(min(rg.max_width, (face_width+self.config.release_open)*10)))
            time.sleep(.5)
            deadline = time.monotonic()+5.
            while rg.status_word() & 1:
                if time.monotonic() > deadline:
                    raise TimeoutError('RG2 did not finish opening')
                time.sleep(.1)
        finally:
            rg.close_connection()


def teach(args):
    """지금 로봇 자세를 봉투 촬영 자세(view) 또는 봉투 바닥 중심(center)으로 저장"""
    node = rclpy.create_node('place_teach')
    spin(node, 2)
    robot = ObservationRobot(node, ReentrantCallbackGroup(), args.robot_namespace, args.motion_timeout)
    config = json.loads(USER_CONFIG.read_text()) if USER_CONFIG.exists() else {}
    if args.teach == 'view':
        config['view_joints'] = np.round(robot.joints(), 2).tolist()
    else:
        config['center'] = np.round(robot.pose()[:3], 1).tolist()
    USER_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    USER_CONFIG.write_text(json.dumps(config, indent=2)+'\n')
    print(f'Saved {args.teach} to {USER_CONFIG}: {config}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Bag placement node (/place/prepare, /place/item).')
    parser.add_argument('--teach', choices=('view', 'center'), help='Save the current robot pose and exit.')
    parser.add_argument('--products', type=Path, default=package_resource('products.json'))
    parser.add_argument('--config', type=Path, help='Placement JSON merged last (robot.launch.py sim:=true: place_sim.json).')
    parser.add_argument('--robot-namespace', default='/dsr01/dsr_controller2/')
    parser.add_argument('--motion-timeout', type=float, default=120.)
    parser.add_argument('--gripper-ip', default='192.168.1.1')
    parser.add_argument('--gripper-port', type=int, default=502)
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    rclpy.init()
    try:
        if args.teach:
            return teach(args)
        Place(args)
        while rclpy.ok():
            time.sleep(.5)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
