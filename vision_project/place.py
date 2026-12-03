"""place 노드: 봉투 넣을 자리 확인(/place/prepare)과 쥔 상품 넣기(/place/item) (pickplace_sam2 봉투 로직 포팅).

auto_locate이면 새 빈 바구니의 바닥 중심을 worker의 SAM3.1로 인식해 place.json에 저장합니다.
주문의 첫 prepare에서 HOME의 TCP를 base Z로 150 mm 올린 뒤 기존 고개 들기/좌우 탐색으로 빈 바구니를 찾습니다.
auto_locate=false이면 티칭한 고정 중심을 사용합니다 (resource/place.json, $ROS_HOME/vision_project/place.json이 덮어씀):
  ros2 run vision_project place --teach view     # 지금 관절 = 봉투 촬영 자세 (카메라가 봉투 바로 위에서 내려다봄)
  ros2 run vision_project place --teach center   # 지금 TCP = 봉투 바닥 중심 (TCP 끝을 바닥 가운데에)
prepare (HOME_J, 빈 그리퍼): 봉투 촬영 자세에서 깊이 -> 높이 지도 -> 평소 채움 높이, 없으면 최대 높이까지 자리 -> HOME_J.
item (HOME_J + 150 mm, 쥔 채): 자리 위 운반 높이 -> 수직으로 내려 받침면 위 release_clearance에서 RG2 열기 -> 위로 ->
  출발 자세 (HOME_J를 base Z로 150 mm 올린 자세, robot.home_lift).
  정면으로 쥔 그대로(수평) 놓고, 그리퍼 몸통 아래에 봉투 안 물건이 있으면 그만큼 위에서 놓습니다(떨어뜨림).
  운반 · 하강 · 복귀를 충돌 검사한 관절 경로로 실행합니다. 동작이 실패하면 그리퍼를 열지 않고 holding.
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
from vision_project.robot import HOME_J, CameraGeometry, ObservationRobot, home_lift, pose_matrix, spin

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
        z = max(want, floor+max(heights.max() if heights.size else 0., getattr(c, 'wall_height', 0.))
                +c.gripper_below+c.rim_margin)
        options.append((z-want, k, level_pose([tcp[0], tcp[1], z], d)))
    return [(drop, pose) for drop, _, pose in sorted(options)]


class PlacePlanner:
    """Plan and check the complete place motion, including the held item and the open-hand return.

    Lengths are meters and joints radians here. Controller IK is never selected again during execution.
    """
    def __init__(self, config, geometry):
        from vision_project.robot import ModelKinematics
        self.c, self.geometry = config, geometry
        self.tf = ModelKinematics(geometry)
        self.last_contact = []

    def basket_start(self, start):
        """Checked transit to HOME, then a base-Z lift with HOME TCP orientation and XY retained."""
        home = np.radians(HOME_J)
        offset = float(getattr(self.c, 'basket_search_home_z_offset_mm', 150.))
        if not math.isfinite(offset) or offset <= 0.:
            raise ValueError('basket_search_home_z_offset_mm must be positive and finite')
        scene = self.scene()
        scene.open(.11)
        lift = home_lift(self.tf, offset)
        if not self.checked(scene, lift):
            raise ValueError(f'No collision-free HOME +{offset:g} mm Z basket view: {self.last_contact[:1]}')
        transit = self.transit(scene, start, home)
        if transit is None or not self.checked(scene, transit):
            raise ValueError(f'No collision-free HOME path for basket search: {self.last_contact[:1]}')
        return transit, lift

    def basket_views(self, joints):
        """Small camera-up wrist tilt and base pans; every resulting transfer still needs planning."""
        start = np.radians(joints)
        tilt = math.radians(min(15., abs(getattr(self.c, 'basket_search_lift_deg', 8.))))
        options = [start.copy() for _ in range(3)]
        options[1][4] += tilt
        options[2][4] -= tilt
        options = [q for q in options if ((q >= self.tf.lo) & (q <= self.tf.hi)).all()]
        raised = max(options, key=lambda q: self.tf.base_camera(q)[2, 2])
        views = [start, raised]
        for pan in getattr(self.c, 'basket_search_pan_deg', [-15., 15.]):
            q = raised.copy()
            q[0] += math.radians(float(np.clip(pan, -30., 30.)))
            views.append(q)
        if self.c.view_joints is not None:
            views.append(np.radians(self.c.view_joints))
        unique = []
        for q in views:
            if ((q >= self.tf.lo) & (q <= self.tf.hi)).all() and not any(np.max(abs(q-old)) < 1e-6 for old in unique):
                unique.append(q)
        return [np.degrees(q) for q in unique]

    def scene(self, bag=None, item=None, held=None, placed_pose=None):
        from vision_project.environment import table_bounds
        from vision_project.planning import PlanningScene
        c = self.c
        bounds = np.asarray(c.table_bounds_mm)/1000 if hasattr(c, 'table_bounds_mm') else table_bounds()
        obstacles = [('place_table', bounds.mean(0), np.diff(bounds, axis=0)[0]/2, [1., 0., 0., 0.])]
        yaw = math.radians(c.yaw)
        quat = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        rotation = Rotation.from_euler('z', yaw).as_matrix()

        def box(name, offset, half):
            center = (np.asarray(c.center)+rotation @ np.asarray(offset))/1000
            obstacles.append((name, center, np.asarray(half)/1000, quat))

        length, width = c.size
        wall, thick = getattr(c, 'wall_height', 0.), getattr(c, 'wall_thickness', 5.)
        if c.center is not None:
            box('bag_floor', [0, 0, -thick/2], [length/2+thick, width/2+thick, thick/2])
        if c.center is not None and wall > 0:
            for sign in (-1, 1):
                box(f'bag_wall_x{sign}', [sign*(length+thick)/2, 0, wall/2],
                    [thick/2, width/2+thick, wall/2])
                box(f'bag_wall_y{sign}', [0, sign*(width+thick)/2, wall/2],
                    [length/2, thick/2, wall/2])
        clouds, meshes = [], []
        if bag is not None:
            # Inside the bag use solid columns; retain measured surfaces elsewhere in the camera view.
            grid = np.nan_to_num(bag.height_grid())
            for i, row in enumerate(grid):
                j = 0
                while j < len(row):
                    if row[j] <= 0:
                        j += 1
                        continue
                    end, h = j+1, float(row[j])
                    while end < len(row) and abs(row[end]-h) < .01:
                        end += 1
                    offset = [(i+.5)*bag.cell-length/2, (j+end)*bag.cell/2-width/2, h/2]
                    box(f'bag_contents_{i}_{j}', offset, [bag.cell/2, (end-j)*bag.cell/2, h/2])
                    j = end
            points = getattr(bag, 'observed', np.empty((0, 3)))
            if len(points):
                _, _, inside = bag._cells(points[:, :2]*1000)
                points = points[~inside]
                if len(points):
                    clouds.append((points, bag.camera/1000, .01, -1))
        if item is not None:
            jaw_long = abs(held.face_width-item.length) <= abs(held.face_width-item.width)
            across, depth = (item.length, item.width) if jaw_long else (item.width, item.length)
            center = np.array([0., item.height/2-held.grasp_height, -held.center_offset])/1000
            half = np.array([across, item.height, depth])/2000
            if abs(item.length-item.width) < 3.:
                angles, levels = np.meshgrid(np.linspace(0, 2*np.pi, 32, endpoint=False), [-1., 1.])
                vertices = center+np.c_[half[0]*np.cos(angles.ravel()), half[1]*levels.ravel(),
                                         half[2]*np.sin(angles.ravel())]
            else:
                vertices = center+np.array(np.meshgrid(*[[-1, 1]]*3)).reshape(3, -1).T*half
            if placed_pose is not None:
                vertices = vertices @ placed_pose[:3, :3].T+placed_pose[:3, 3]
            from scipy.spatial import ConvexHull
            meshes = [(0, [(vertices, ConvexHull(vertices).simplices)], vertices, np.array([0., 0., 2.]))]
        scene = PlanningScene(clouds, self.tf.tcp_camera, table=False, meshes=meshes, obstacles=obstacles)
        scene.table_geom = scene.model.geom('place_table').id
        return scene

    def clear(self, scene, q, carrying=False, placed=False):
        if not np.isfinite(q).all() or ((q < self.tf.lo) | (q > self.tf.hi)).any():
            return False
        distance, pairs = scene.arm(q, margin=.001, ignore=0 if scene.carried else None)
        # Existing gripper linkage contacts are handled by PlanningScene; no arm self contact is allowed.
        if distance[0] < .001 or pairs:
            self.last_contact = scene.contact_details()
            return False
        if carrying:
            tcp = self.tf.base_tcp(q) @ self.tf.pinch_controller
            if scene.carried_clearance(0, tcp, margin=.001) < .001:
                self.last_contact = scene.contact_details()
                return False
            moving = np.flatnonzero(scene.carried[0][1])
            grip = scene.gripper_bodies-{scene.model.body('arm_rg2_base_link').id}
            arm = np.flatnonzero(scene.arm_geoms & ~np.isin(scene.model.geom_bodyid, list(grip)))
            _, distances = scene.exact_pairs(moving, arm, .001)
            if len(distances) and distances.min() < .001:
                return False
        if placed and not scene.arm_target_clear(q, 0):
            self.last_contact = scene.contact_details()
            return False
        return True

    def edge(self, scene, a, b, carrying=False, placed=False):
        # Match the eased joint interpolation and also bound every checked step to two degrees.
        steps = max(2, int(np.ceil(abs(b-a).max()/np.radians(2))))
        return all(self.clear(scene, a+t*(b-a), carrying, placed) for t in np.linspace(0, 1, steps+1))

    def transit(self, scene, start, goal, carrying=False):
        """Shortest direct joint move, else deterministic bidirectional RRT around observed obstacles."""
        if not self.clear(scene, start, carrying) or not self.clear(scene, goal, carrying):
            return None
        if self.edge(scene, start, goal, carrying):
            return np.array([start, goal])
        rng = np.random.default_rng(0)
        trees = [([np.array(start)], [-1]), ([np.array(goal)], [-1])]
        low, high = np.maximum(self.tf.lo, np.minimum(start, goal)-np.pi/2), \
                    np.minimum(self.tf.hi, np.maximum(start, goal)+np.pi/2)

        def extend(tree, target):
            nodes, parents = tree
            k = int(np.argmin([np.linalg.norm(q-target) for q in nodes]))
            delta = target-nodes[k]
            q = nodes[k]+delta*min(1., .2/max(np.linalg.norm(delta), 1e-9))
            if not self.edge(scene, nodes[k], q, carrying):
                return None
            nodes.append(q)
            parents.append(k)
            return len(nodes)-1

        def trace(tree, k):
            path = []
            while k != -1:
                path.append(tree[0][k])
                k = tree[1][k]
            return path[::-1]

        for iteration in range(800):
            side = iteration % 2
            a, b = trees[side], trees[1-side]
            k = extend(a, b[0][0] if iteration % 5 == 0 else rng.uniform(low, high))
            if k is None:
                continue
            for _ in range(80):
                j = extend(b, a[0][k])
                if j is None:
                    break
                if np.linalg.norm(b[0][j]-a[0][k]) < 1e-7:
                    left, right = trace(a, k), trace(b, j)
                    path = left+right[-2::-1] if side == 0 else right+left[-2::-1]
                    # Remove detours only when the replacement is checked too.
                    out, k = [path[0]], 0
                    while k < len(path)-1:
                        j = len(path)-1
                        while j > k+1 and not self.edge(scene, path[k], path[j], carrying):
                            j -= 1
                        out.append(path[j])
                        k = j
                    return np.array(out)
        return None

    def line(self, start, pose):
        from vision_project.robot import solve_ik
        a = self.tf.base_tcp(start) @ self.tf.pinch_controller
        target = pose_matrix(*pose)
        target[:3, 3] /= 1000
        length = np.linalg.norm(target[:3, 3]-a[:3, 3])
        path, q = [start], np.array(start)
        for fraction in np.linspace(0, 1, max(2, int(np.ceil(length/.005)))+1)[1:]:
            tcp = target.copy()
            tcp[:3, 3] = a[:3, 3]+fraction*(target[:3, 3]-a[:3, 3])
            tcp = tcp @ np.linalg.inv(self.tf.pinch_controller)
            step, ok = solve_ik(self.tf.model, self.tf.data, self.tf.site, q, tcp[:3, 3], tcp[:3, :3], iters=100)
            if not ok or abs(step-q).max() > .3:
                return None
            path.append(step)
            q = step
        return np.array(path)

    def solutions(self, camera, start):
        azimuth = math.atan2(camera[1, 3], camera[0, 3])
        seeds = [start, np.radians(self.c.view_joints),
                 np.r_[azimuth, np.radians([0., 90., 0., 90., 90.])]]
        found = []
        for seed in seeds:
            for q in self.tf.solve(camera, seed, starts=8):
                turns = q+2*np.pi*(np.floor((start-q)/(2*np.pi))+np.array([[0.], [1.]]))
                cost = np.where((turns >= self.tf.lo) & (turns <= self.tf.hi), abs(turns-start), np.inf)
                q = turns[cost.argmin(0), np.arange(6)]
                if not any(abs(q-other).max() < .01 for other in found):
                    found.append(q)
        return sorted(found, key=lambda q: abs(q-start).sum())

    def checked(self, scene, path, carrying=False, placed=False):
        from vision_project.planning import spline_samples
        for part in self.parts(path):
            change = abs(np.diff(part, axis=0)).max() if len(part) > 1 else 0.
            samples = spline_samples(part, per_segment=max(12, int(np.ceil(change/np.radians(1)))))[0]
            # Include dense joint chords as well as the controller spline's clamped cubic.
            if not (all(self.edge(scene, a, b, carrying, placed) for a, b in zip(part[:-1], part[1:]))
                    and all(self.clear(scene, q, carrying, placed) for q in samples)):
                return False
        return True

    @staticmethod
    def parts(path):
        # The mock controller preserves at most 64 knots; the real controller accepts at most 100.
        return [path[k:k+60] for k in range(0, max(1, len(path)-1), 59)]

    def plan(self, bag, spot, item, held, start):
        self.last_contact = []
        scene = self.scene(bag, item, held)
        scene.open(held.face_width/1000)
        grid = bag.height_grid()
        tallest = float(np.nanmax(grid)) if np.isfinite(grid).any() else self.c.fill[-1]
        candidates = []
        for drop, pose in release_options(self.c, bag, spot, item, held):
            high = pose.copy()
            high[2] = max(pose[2]+self.c.approach, self.c.center[2]+max(tallest, getattr(self.c, 'wall_height', 0.))
                          +held.grasp_height+self.c.carry_clearance)
            camera = pose_matrix(*high)
            camera[:3, 3] /= 1000
            solutions = self.solutions(camera @ self.geometry.gripper_camera, start)
            # Different release directions compete on actual joint travel, not the first successful IK.
            for q in solutions:
                candidates.append((float(abs(q-start).sum())+drop/100., drop, pose, q))
        best, best_cost = None, float('inf')
        for lower_cost, drop, pose, q in sorted(candidates, key=lambda row: row[0]):
            if lower_cost >= best_cost:
                break
            # The vertical push into the bag (and the same line back up) is not collision checked; only the
            # transfer to the pose above the spot keeps clear of the bag and its contents.
            descent = self.line(q, pose)
            if descent is None:
                continue
            transfer = self.transit(scene, start, q, carrying=True)
            if transfer is None or not self.checked(scene, transfer, carrying=True):
                continue
            release = pose_matrix(*pose)
            release[:3, 3] /= 1000
            after = self.scene(bag, item, held, placed_pose=release)
            after.open(min(.11, (held.face_width+self.c.release_open)/1000))
            if not self.checked(after, transfer[::-1], placed=True):
                continue
            cost = float(abs(np.diff(transfer, axis=0)).sum()+abs(np.diff(descent, axis=0)).sum())+drop/100.
            if cost < best_cost:
                best_cost = cost
                best = SimpleNamespace(drop=drop, pose=pose, transfer=transfer, descent=descent)
        if best is not None:
            self.last_contact = []
        return best

    def execute(self, robot, path, speed=1.):
        """Keep the checked joint interpolation; do not ask controller IK to choose another branch."""
        if abs(np.radians(robot.joints())-path[0]).max() > .01:
            raise RuntimeError('Robot moved after place planning; request a fresh place plan')
        for part in self.parts(path):
            robot.move_path(part, speed)
        robot.reached(self.tf.controller_pose(self.tf.base_tcp(path[-1])), 3.)


class Place:
    def __init__(self, args):
        from rokey_interfaces.srv import PlaceItem, PreparePlace, RobotCommand
        self.args, self.config = args, load_config(args.config)
        if self.config.view_joints is None and not self.config.auto_locate:
            raise SystemExit(f'Bag view not taught: run `ros2 run vision_project place --teach view` ({USER_CONFIG})')
        if self.config.center is None and not self.config.auto_locate:
            raise SystemExit(f'Bag center not taught: use auto_locate=true or `place --teach center` ({USER_CONFIG})')
        self.products = products(args.products)
        self.node = rclpy.create_node('place')
        group = ReentrantCallbackGroup()
        self.executor = spin(self.node)
        self.robot = ObservationRobot(self.node, group, args.robot_namespace, args.motion_timeout, configure=False)
        self.RobotCommand = RobotCommand
        self.locate_client = self.node.create_client(RobotCommand, 'place/locate', callback_group=group)
        self.geometry = CameraGeometry(calibration.load())
        self.planner = PlacePlanner(self.config, self.geometry)
        self.camera = None  # Camera startup must not terminate the service while waiting for RGB-D.
        self.placed, self.reserved, self.lock, self.located = [], None, Lock(), False
        self.node.create_service(PreparePlace, 'place/prepare', self.prepare, callback_group=group)
        self.node.create_service(PlaceItem, 'place/item', self.place, callback_group=group)
        print(f'Place: /place/prepare, /place/item; bag center {self.config.center} size {self.config.size}', flush=True)
        print('Place: basket detection/search waits for an order', flush=True)

    def search_basket(self):
        """Only called by order preparation; stop at the first validated empty-floor detection."""
        self.move_search_start()
        errors = []
        for index, joints in enumerate(self.planner.basket_views(self.robot.joints())):
            if index:
                # Skip only a pose with no planned path; execution errors must abort the search.
                try:
                    self.move_empty(joints)
                except RuntimeError as error:
                    if str(error).startswith('No collision-free bag observation/home path:'):
                        errors.append(str(error))
                        continue
                    raise
            time.sleep(self.config.settle)
            try:
                self.locate_basket(current_view=True)
                return
            except ValueError as error:
                errors.append(str(error))
                print(f'Basket search view {index+1}: {error}', flush=True)
                if 'no SAM3 basket mask' not in str(error) and 'Basket not localized:' not in str(error):
                    raise  # Missing worker/controller is not a reason to move through more views.
        raise ValueError('Basket search failed: '+('; '.join(dict.fromkeys(errors))))

    def move_search_start(self):
        start = np.radians(self.robot.joints())
        self.robot.validate_model(self.planner.tf, start, self.robot.pose())
        transit, lift = self.planner.basket_start(start)
        # Both paths are checked before either is executed; detections begin only after the lift.
        self.planner.execute(self.robot, transit)
        self.planner.execute(self.robot, lift, float(getattr(self.config, 'basket_search_lift_speed', 2.5)))
        print(f'Basket search: HOME +{getattr(self.config, "basket_search_home_z_offset_mm", 150.):g} mm base Z',
              flush=True)

    def item(self, pid):
        if pid not in self.products:
            raise ValueError(f'{pid} is not in products.json')
        spec = self.products[pid]
        length, width, height = spec['size_mm']
        return Item(pid, float(spec['weight_g']), float(max(length, width)), float(min(length, width)), float(height),
                    bool(spec.get('fragile')))

    def prepare(self, request, response):
        with self.lock:
            bag = None
            try:
                if request.new_bag:
                    self.placed, self.reserved = [], None
                    self.located = False
                if self.config.auto_locate and not self.located and not self.placed:
                    self.search_basket()
                item, bag, spot = self.item(request.product_id), self.scan(), None
                for limit in self.config.fill:  # 평소 채움 높이, 없으면 최대 높이까지
                    bag.fill_limit = limit
                    spot = bag.find_spot(item)
                    if spot is not None:
                        break
                if spot is not None and self.reachable(bag, spot, item) is None:
                    raise ValueError(f'No collision-free place path for {request.product_id} at '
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
                self.move_empty(HOME_J, bag)
            except Exception as error:
                response.success, response.message = False, f'robot error: HOME_J failed: {error}'
            print(f'Prepare: {response.message}', flush=True)
        return response

    def scan(self):
        self.move_empty(self.config.view_joints)
        if self.camera is None:
            from vision_project.realsense import RosCamera
            self.camera = RosCamera()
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
        if self.config.auto_locate and not self.located:
            self.locate_basket()
        sampled = np.zeros(depth.shape, bool)
        sampled[::2, ::2] = True
        sampled &= np.isfinite(depth) & (depth > .15) & (depth < 2.)
        points = self.geometry.mask_to_base(depth, sampled, (k['fx'], k['fy'], k['ppx'], k['ppy']), pose)*1000
        bag = BasketMap(points, self.config, self.geometry.base_camera(pose)[:3, 3]*1000, self.placed)
        # Floors are already represented by the fixed table/bag geometry.
        bag.observed = points[points[:, 2] > self.config.center[2]+10.]/1000
        if not bag.points_inside:
            raise RuntimeError('Bag not visible from the view pose; reteach view/center')
        return bag

    def locate_basket(self, current_view=False):
        """Update the bag center (x, y, floor z) and yaw from the detected rectangle; the interior size is kept."""
        if not self.locate_client.wait_for_service(timeout_sec=5.):
            raise ValueError('Basket localization unavailable: worker /place/locate is not running')
        config = dict(vars(self.config))
        if current_view:
            config['view_joints'] = None
        request = self.RobotCommand.Request(command='locate_basket', payload=json.dumps(config))
        future = self.locate_client.call_async(request)
        deadline = time.monotonic()+self.args.motion_timeout
        while not future.done():
            if time.monotonic() > deadline:
                raise TimeoutError('Basket localization timed out')
            time.sleep(.02)
        response = future.result()
        if response is None or not response.accepted:
            raise ValueError(f'Basket localization failed: {response.message if response else "empty reply"}')
        found = json.loads(response.message)
        center = np.asarray(found['center'], float)
        yaw = float(found['yaw'])
        if center.shape != (3,) or not np.isfinite(center).all() or not math.isfinite(yaw):
            raise ValueError('Basket localization returned an invalid center/yaw')
        path = (USER_CONFIG.with_name('place_sim.json') if self.args.config is not None
                and Path(self.args.config).name == 'place_sim.json' else USER_CONFIG)
        saved = json.loads(path.read_text()) if path.exists() else {}
        view = None
        if current_view or self.config.view_joints is None:
            view = np.asarray(found['view_joints'], float)
            if view.shape != (6,) or not np.isfinite(view).all():
                raise ValueError('Basket localization returned invalid view joints')
            saved['view_joints'] = view.tolist()
        saved.update(center=center.tolist(), yaw=yaw, basket_detection=found)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(saved, indent=2, ensure_ascii=False)+'\n')
        temporary.replace(path)
        if view is not None:
            self.config.view_joints = view.tolist()
        self.config.center, self.config.yaw, self.located = center.tolist(), yaw, True
        print(f'Basket updated: center {self.config.center} mm, yaw {yaw:.1f} deg -> {path}', flush=True)

    def place(self, request, response):
        with self.lock:
            pid = request.product_id
            response.success, response.holding, response.at_home = False, True, True
            if self.reserved is None or self.reserved[0] != pid:
                response.message = f'No reserved bag spot for {pid}'
                return response
            _, spot, bag = self.reserved
            item = self.item(pid)
            try:
                joints = np.radians(self.robot.joints())
                self.robot.validate_model(self.planner.tf, joints, self.robot.pose())
                plan = self.reachable(bag, spot, item, request, joints)
                if plan is None:
                    response.message = f'No collision-free place path for {pid}'
                    print(f'{response.message}: {self.planner.last_contact[:1]}', flush=True)
                    return response
                print(f'Place plan {pid}: release {np.round(plan.pose[:3], 1).tolist()}, '
                      f'drop {plan.drop:.0f} mm, transfer {len(plan.transfer)} / descent {len(plan.descent)} waypoints, '
                      f'max transfer joint change {np.degrees(abs(np.diff(plan.transfer, axis=0))).max():.1f} deg',
                      flush=True)
                self.planner.execute(self.robot, plan.transfer)
                self.planner.execute(self.robot, plan.descent)
            except Exception as error:
                response.at_home = False
                response.message = f'Place motion failed, still holding {pid}: {error}'
                print(response.message, flush=True)
                return response
            try:
                self.release(request.face_width)
                response.holding = False
                self.placed.append(Placed(pid, spot.x, spot.y, spot.du, spot.dv, spot.base, spot.base+item.height,
                                          item.weight, item.fragile))
                self.reserved = None
                self.planner.execute(self.robot, plan.descent[::-1])
                self.planner.execute(self.robot, plan.transfer[::-1])
                response.success = True
                response.message = (f'{pid} placed at ({spot.x:.0f}, {spot.y:.0f})'
                                    + (f', dropped {plan.drop:.0f} mm' if plan.drop > 1 else ''))
            except Exception as error:
                response.at_home = False
                response.message = f'Place failed after reaching the bag: {error}'
            print(response.message, flush=True)
        return response

    def reachable(self, bag, spot, item, held=None, start=None):
        """Complete checked place/return plan; prepare evaluates it from HOME_J + 150 mm, where the worker carries
        the grasped item and item execution starts."""
        held = held or SimpleNamespace(approach=[spot.x, spot.y, 0.], center_offset=80.-item.width/2,
                                       grasp_height=item.height/2, face_width=item.width)
        return self.planner.plan(bag, spot, item, held, home_lift(self.planner.tf)[-1] if start is None else start)

    def move_empty(self, joints, bag=None):
        scene = self.planner.scene(bag)
        scene.open(.11)
        start, goal = np.radians(self.robot.joints()), np.radians(joints)
        self.robot.validate_model(self.planner.tf, start, self.robot.pose())
        path = self.planner.transit(scene, start, goal)
        if path is None or not self.planner.checked(scene, path):
            raise RuntimeError(f'No collision-free bag observation/home path: {self.planner.last_contact[:1]}')
        self.planner.execute(self.robot, path)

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
