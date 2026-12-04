"""place 노드: 봉투 넣을 자리 확인(/place/prepare)과 쥔 상품 넣기(/place/item) (pickplace_sam2 봉투 로직 포팅).

auto_locate이면 새 빈 바구니의 바닥 중심을 worker의 SAM3.1로 인식해 place.json에 저장합니다.
주문의 첫 prepare에서 HOME의 TCP를 base Z로 150 mm 올린 뒤 기존 고개 들기/좌우 탐색으로 빈 바구니를 찾습니다.
auto_locate=false이면 티칭한 고정 중심을 사용합니다 (resource/place.json, $ROS_HOME/vision_project/place.json이 덮어씀):
  ros2 run vision_project place --teach view     # 지금 관절 = 봉투 촬영 자세 (카메라가 봉투 바로 위에서 내려다봄)
  ros2 run vision_project place --teach center   # 지금 TCP = 봉투 바닥 중심 (TCP 끝을 바닥 가운데에)
prepare (HOME_J, 빈 그리퍼): 봉투 촬영 자세에서 깊이 -> 높이 지도 -> 넣는 방법(main bag_ways)마다 평소 채움 높이,
  없으면 최대 높이까지 자리 (자리가 없으면 안의 물건을 옮겨 자리를 만듦, 단단한 상자 제외) -> HOME_J.
  넣는 방법: upright = 세운 채 수평 그리퍼(손가락 끝~손목)가 입구 안에 다 들어갈 때 / lying = lay_down 상품(캔 음료,
  컵라면)을 그리퍼를 아래로 돌려 눕혀서 / drop = 수평 그대로, 그리퍼 몸통이 테두리(wall_height)를 넘으면 그 위에서 놓기.
  wall_height >= box_wall_min이면 단단한 상자: 놓는 자세에서 손이 벽과 box_hand_margin 이상 떨어진 자리만, 조금만 벌려 놓고,
  안의 물건은 옮기지 않음 (main box_walls). wall_height는 바구니 인식에서 잰 테두리 높이 (wall_from_detection).
item (HOME_J + 150 mm, 쥔 채): 자리 위 운반 높이(테두리 · 안 물건 위) -> 수직으로 내려 놓는 자세에서 RG2 열기 -> 위로 ->
  출발 자세 (HOME_J를 base Z로 150 mm 올린 자세, robot.home_lift). 자리 위까지의 운반과 복귀는 충돌 검사한 관절
  경로, 밀어 넣는 수직 구간은 검사하지 않음. 동작이 실패하면 그리퍼를 열지 않고 holding.
photo (/place/photo, RobotCommand, worker가 마지막 상품을 넣은 뒤 한 번): 바구니 중심 연직 상단에서 컬러 1장
  (충돌 경로 검사 없이 컨트롤러 IK로 move_joint. IK가 없으면 photo_min_height_mm까지 낮춤) ->
  봉투 부분만 자름 (봉투 사각형 투영, 실패하면 place.json center · size 기준 고정 크기. 화면 전체는 보내지 않음) ->
  JPEG -> /order_photo (sensor_msgs/CompressedImage, header.frame_id = 주문 번호, 웹 손님 화면 '담긴 모습') -> HOME_J.
  촬영 실패는 HOME 복귀 후 주문을 끝내고, 로봇 복귀 실패는 정지 상태로 알립니다. 확인용 images/bag_photo_last.jpg.
  설정은 PHOTO_DEFAULTS (place.json에 같은 이름이 있으면 그 값).
  바구니를 칸에 밀어 두면 /place/handoff (std_msgs/String JSON {"order_id", "slot": 칸 번호 1 · 2}) -> bridge가 웹으로.
  사진 뒤 HOME 전 (handoff=true): HOME +150 mm로 가서 카메라를 살짝 들어(handoff_look_deg) 테이블 끝을 보고
  (사진 자세의 깊이도 함께), handoff_slots = [1번, 2번] 우선순위(로봇 기준 left=+y · right=-y)로 빈칸 쪽을 고름:
  바구니를 옆(+-y)으로 테이블 끝까지 민 뒤 앞(+x)으로 테이블 끝까지 밀어 모서리에 둠. 구간마다 HOME +150 mm에서 출발해
  밀 위치 x, y 위(안 물건 위 높이)로 TCP를 아래로 향해 가고, 약간 떨어진 자리에서 미는 높이까지 내려온 뒤 테이블 축을
  따라 벌린 두 손가락(모서리에서 handoff_corner_mm 안쪽)으로 밂. 빈칸 = 밀어 둘 모서리 칸 ROI에 물체(바닥 위
  occupied_height 넘는 깊이 점 묶음의 bounding box)가 없음. 옆으로 미는 자세는 모두 IK가 있어야 하고, 앞으로 미는 구간은
  팔이 닿는 만큼만 밂 (forward_short_mm). 기준은 바구니 검출의 bounding box(basket_box)와 robot_table 끝
  (handoff_edge_margin_mm 남김), 손가락 두께는 RG2 충돌 형상. 밀어 둔 자리는 다음 바구니 인식에서 제외 (handoff_parked).
photo_cancel (/place/photo_cancel, worker가 사진 시간 초과 때): 같은 주문의 진행 중 사진 동작에 move_stop을 보내고
  다음 이동 시작을 막음. 실행 중 경로 내부의 구간별 취소 확인은 기존 구현 그대로입니다.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from threading import Event, Lock
import time
from dataclasses import replace
from types import SimpleNamespace
import warnings

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.utilities import remove_ros_args
from scipy.spatial.transform import Rotation

from vision_project import calibration
from vision_project.basket import BasketMap, Item, Placed
from vision_project.model_loader import package_resource, products
from vision_project.robot import (HOME_J, NORMAL_ACC, NORMAL_VELOCITY, CameraGeometry, ObservationRobot, home_lift,
                                  nearest_turn, pose_matrix, spin, task_pose)

USER_CONFIG = Path(os.environ.get('ROS_HOME', Path.home()/'.ros'))/'vision_project'/'place.json'
# 봉투 사진 (/place/photo) 기본값 — place.json (resource · $ROS_HOME · --config)에 같은 이름이 있으면 그 값을 씀
PHOTO_DEFAULTS = dict(
    photo=True,              # false: 사진 안 찍음
    photo_margin_mm=30.,     # 봉투 사각형 둘레 여유 (mm)
    photo_min_height_mm=350.,  # 연직 촬영이 basket_refine_height_mm에서 닿지 않으면 50 mm씩 낮춰 이 높이까지 시도
    photo_max_fraction=.8,   # 자른 사진은 영상 가로 · 세로의 이 비율 이하 (화면 전체는 보내지 않음)
    photo_max_side=1280,     # JPEG 긴 변 (px)
    photo_quality=80,        # JPEG 품질
    handoff=True,            # 사진 뒤 바구니를 테이블 좌우 끝 빈 칸으로 밀어 둠
    handoff_slots=['left', 'right'],  # 1번, 2번 칸 (우선순위 순, 로봇 기준 left = +y, right = -y)
    handoff_edge_margin_mm=20.,   # 민 바구니 바깥 면과 테이블 끝(robot_table) 사이 거리
    handoff_roi_margin_mm=0.,     # 칸 ROI = 민 바구니 자리 + 이 여유 (좌우 칸 ROI가 겹치지 않게 0)
    handoff_push_height_mm=30.,   # 미는 TCP 높이 (바구니 바닥 위)
    handoff_clearance_mm=60.,     # 내리기 전 · 구간 사이 TCP 높이: 테두리 · 잰 안 물건 꼭대기 위로 이만큼
    handoff_leave_mm=30.,         # 마지막으로 민 뒤 물러나서 이만큼만 들고 바로 HOME_J로
    handoff_standoff_mm=30.,      # 내리는 위치: bounding box 면과 손가락 바깥 면 사이
    handoff_retreat_mm=20.,       # 민 뒤 뒤로 물러날 거리
    handoff_open_mm=100.,         # 미는 동안 RG2 최대 벌림 (두 손가락으로 면을 밀어 회전 방지)
    handoff_corner_mm=40.,        # 벌린 손가락을 상자 모서리에서 이만큼 안쪽에 둠 (모서리를 누르지 않음)
    handoff_max_yaw_deg=15.,      # 바구니 면이 미는 방향과 이보다 더 틀어지면 밀지 않음
    handoff_look_deg=20.,         # 테이블 끝 칸을 볼 때 손목(J5)을 드는 각도 (바구니 탐색 basket_search_lift_deg와 따로)
    handoff_speed=2.,             # 밀기 시작 위 · HOME +150 mm 사이 이동 (시간 배율: 30 deg/s x s, 20 deg/s^2 x s^2)
    handoff_push_speed=1.,        # 내림 · 밀기 · 물러남 · 올림 직선 구간 (같은 배율, 약 150 mm/s)
    handoff_limit_margin_deg=10.,  # 밀기 경로의 관절각이 펜던트 제한에서 이만큼 안쪽
    handoff_min_bend_deg=15.,     # 팔꿈치(J3) · 손목(J5)이 이보다 펴지면 (특이점 근처) 그 해를 쓰지 않음
    handoff_max_step_deg=3.,      # 직선 구간 5 mm마다 관절 변화 한도 (넘으면 특이점 근처)
    handoff_max_retreat_mm=250.,  # 민 끝에서 팔이 닿지 않아 못 들어 올리면 미는 높이로 이만큼까지 더 물러난 뒤 올림
    handoff_min_points=40)        # 칸 ROI 안 바닥 위 점이 이 이상이면 물체 (깊이 2 px 간격)


def setting(c, key):
    """place.json 값이 있으면 그 값, 없으면 PHOTO_DEFAULTS"""
    return getattr(c, key, PHOTO_DEFAULTS[key])


def table_mm(c):
    from vision_project.environment import table_bounds
    return np.asarray(c.table_bounds_mm, float) if hasattr(c, 'table_bounds_mm') else table_bounds()*1000


def basket_box(c):
    """바구니 검출이 잰 바깥 bounding box -> (x, y, yaw, 긴 변, 짧은 변) mm. 없으면 center · yaw · size + 벽 두께"""
    box = getattr(c, 'basket_box', None)
    if box:
        return (*box['center'], box['yaw'], *box['size'])
    wall = 2*float(getattr(c, 'wall_thickness', 5.))
    return c.center[0], c.center[1], c.yaw, c.size[0]+wall, c.size[1]+wall


def box_extent(box, direction):
    """box 중심에서 수평 단위 방향 direction 쪽 끝까지 거리 (mm)"""
    a = math.radians(box[2])
    dx, dy = direction
    return box[3]/2*abs(math.cos(a)*dx+math.sin(a)*dy)+box[4]/2*abs(-math.sin(a)*dx+math.cos(a)*dy)


def face_length(box, axis):
    """테이블 축 axis로 밀 때 손가락이 닿는 면(법선이 axis에 가까운 변)의 길이 mm"""
    a = math.radians(box[2])
    return box[3] if abs(-math.sin(a)*axis[0]+math.cos(a)*axis[1]) >= abs(math.cos(a)*axis[0]+math.sin(a)*axis[1]) \
        else box[4]


def gripper_reach(tf, height):
    """RG2 충돌 형상 중 TCP에서 height mm 위까지가 controller TCP y(손가락 면에 수직 = 미는 방향)로 나온 거리 mm"""
    import mujoco
    m, d = tf.model, tf.data
    tcp = tf.base_tcp(np.zeros(6)) @ tf.pinch_controller
    reach = 0.
    for g in range(m.ngeom):
        if 'rg2_' not in m.body(m.geom_bodyid[g]).name or m.geom_group[g] == 2:  # group 2 = 표시용
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            start = m.mesh_vertadr[m.geom_dataid[g]]
            vertices = m.mesh_vert[start:start+m.mesh_vertnum[m.geom_dataid[g]]]
        else:
            vertices = np.array(np.meshgrid(*[[-1, 1]]*3)).reshape(3, -1).T*m.geom_size[g]
        local = (d.geom_xpos[g]+vertices @ d.geom_xmat[g].reshape(3, 3).T-tcp[:3, 3]) @ tcp[:3, :3]*1000
        low = local[local[:, 2] >= -height]
        if len(low):
            reach = max(reach, float(abs(low[:, 1]).max()))
    return reach


def push_leg(c, box, axis, table, finger, limit=None, top=None, leave=False):
    """box를 테이블 축 axis(+-y 또는 +x) 쪽 테이블 끝(robot_table, handoff_edge_margin_mm 남김)까지 미는 한 구간
    -> dict 또는 막힌 이유 문자열. TCP는 아래를 보고 손가락은 axis에 수직으로 벌림. box 뒤쪽 끝에서 약간 떨어진 위에서
    미는 높이까지 내려온 뒤 axis로 밂. limit: axis로 밀 최대 거리 (팔이 닿는 만큼). 위 높이 = 테두리와 top(잰 안 물건
    꼭대기, 바닥 위 mm; 없으면 채움 최대 높이) 중 높은 것 + handoff_clearance_mm. leave: 마지막 구간 — 물러난 뒤
    handoff_leave_mm만 듦 (곧바로 HOME_J로).
    dict: box(민 뒤), poses(위 · 내림 · 밀기 · 물러남 · 올림, 밀 필요 없으면 빈 목록), moved(mm), opening, axis"""
    axis = np.asarray(axis, float)
    side = np.array([-axis[1], axis[0]])
    xy = np.asarray(box[:2], float)
    front, back = xy @ axis+box_extent(box, axis), xy @ axis-box_extent(box, axis)
    end = max(float(np.array([table[i][0], table[j][1]]) @ axis) for i in (0, 1) for j in (0, 1))
    moved = end-setting(c, 'handoff_edge_margin_mm')-front
    moved = moved if limit is None else min(moved, limit)
    if moved < 10.:  # 이미 그쪽 끝에 있음 (또는 팔이 닿는 만큼 밀 수 없음)
        return dict(box=box, poses=[], moved=max(moved, 0.), opening=0., axis=tuple(axis))
    face = face_length(box, axis)
    opening = min(setting(c, 'handoff_open_mm'), face-2*setting(c, 'handoff_corner_mm'))
    if opening < 20.:
        return f'{face:.0f} mm face too short to keep the fingers off the corners'
    jaw = (math.degrees(math.atan2(side[1], side[0]))+90.) % 180.-90.
    floor = c.center[2]
    low = floor+setting(c, 'handoff_push_height_mm')
    high = floor+max(float(c.wall_height), max(c.fill) if top is None else top)+setting(c, 'handoff_clearance_mm')
    up = low+setting(c, 'handoff_leave_mm') if leave else high
    start = back-setting(c, 'handoff_standoff_mm')-finger
    stop = back+moved-finger
    retreat = stop-setting(c, 'handoff_retreat_mm')
    poses = [down_pose([*(axis*a+side*(xy @ side)), h], jaw)
             for a, h in ((start, high), (start, low), (stop, low), (retreat, low), (retreat, up))]
    return dict(box=(*(xy+axis*moved), *box[2:]), poses=poses, moved=moved, opening=opening, axis=tuple(axis))


def contents_top(c, box, points):
    """바구니 안 물건 꼭대기 (바닥 위 mm): box 안쪽(벽 두께 2배 뺌)에 든 깊이 점 높이의 98 백분위. 점이 20개보다 적으면
    채움 최대 높이 (max fill)"""
    a = math.radians(box[2])
    local = (points[:, :2]-np.asarray(box[:2], float)) @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    margin = 2*float(getattr(c, 'wall_thickness', 5.))
    inside = (abs(local[:, 0]) < box[3]/2-margin) & (abs(local[:, 1]) < box[4]/2-margin)
    if inside.sum() < 20:
        return float(max(c.fill))
    return max(float(np.percentile(points[inside, 2], 98))-float(c.center[2]), 0.)


def slot_object(c, box, points):
    """바구니를 밀어 둘 칸 ROI(box + handoff_roi_margin_mm) -> dict(roi=[x0, y0, x1, y1], object=물체 bounding box
    [x0, y0, x1, y1] 또는 None, points=ROI 깊이 점 수, high=바닥 위 occupied_height 넘는 점 수, height_mm=ROI 점의 바닥 위
    높이 5 · 50 · 95 백분위) (mm). high가 handoff_min_points 이상이면 물체."""
    margin = setting(c, 'handoff_roi_margin_mm')
    ex, ey = box_extent(box, (1., 0.))+margin, box_extent(box, (0., 1.))+margin
    roi = (abs(points[:, 0]-box[0]) < ex) & (abs(points[:, 1]-box[1]) < ey)
    high = roi & (points[:, 2] > c.center[2]+c.occupied_height)
    heights = np.percentile(points[roi, 2]-c.center[2], [5, 50, 95]).round(1).tolist() if roi.any() else None
    found = None
    if high.sum() >= setting(c, 'handoff_min_points'):
        xy = points[high, :2]
        found = np.round(np.r_[xy.min(0), xy.max(0)], 1).tolist()
    return dict(roi=np.round([box[0]-ex, box[1]-ey, box[0]+ex, box[1]+ey], 1).tolist(), object=found,
                points=int(roi.sum()), high=int(high.sum()), height_mm=heights)


def load_config(extra=None):
    """resource/place.json <- 티칭 값($ROS_HOME/vision_project/place.json) <- extra (예: resource/place_sim.json)"""
    config = json.loads(package_resource('place.json').read_text())
    for path in (USER_CONFIG, extra):
        if path and Path(path).exists():
            config.update(json.loads(Path(path).read_text()))
    return SimpleNamespace(**{key: value for key, value in config.items() if not key.startswith('_')})


def overhead_camera(c, height=None, xy=None, yaw=None):
    """바구니 중심(xy mm) 바로 위, 광축은 연직 아래, 영상 가로는 바구니 긴 변(yaw) 방향 (m).
    height: 바닥 위 카메라 높이 mm (기본 basket_refine_height_mm)."""
    a = math.radians(c.yaw if yaw is None else yaw)
    camera = np.eye(4)
    camera[:3, 0], camera[:3, 2] = [math.cos(a), math.sin(a), 0.], [0., 0., -1.]
    camera[:3, 1] = np.cross(camera[:3, 2], camera[:3, 0])
    height = c.basket_refine_height_mm if height is None else height
    x, y = c.center[:2] if xy is None else xy
    camera[:3, 3] = np.array([x, y, c.center[2]+height])/1000
    return camera


def level_pose(xyz, direction):
    """그리퍼가 수평 direction을 향하고 손가락이 수평으로 닫히는 controller 자세 (TCP x = 닫힘, y = 위, z = 접근)"""
    z = np.array([direction[0], direction[1], 0.])
    z /= np.linalg.norm(z)
    x = np.cross([0., 0., 1.], z)
    angles = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_euler('ZYZ', degrees=True)
    return [float(v) for v in xyz]+angles.tolist()


def down_pose(xyz, jaw_deg):
    """그리퍼가 아래를 향하고 손가락이 jaw_deg(base 수평 각도) 방향으로 닫히는 controller 자세 (TCP x = 닫힘, z = 아래)"""
    a = math.radians(jaw_deg)
    x, z = np.array([math.cos(a), math.sin(a), 0.]), np.array([0., 0., -1.])
    with warnings.catch_warnings():  # straight down is the ZYZ singularity; the angles still give this rotation
        warnings.simplefilter('ignore', UserWarning)
        angles = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_euler('ZYZ', degrees=True)
    return [float(v) for v in xyz]+angles.tolist()


def box_mode(c):
    """단단한 상자 (main BOX_WALL_HEIGHT > 0): 테두리가 box_wall_min 이상"""
    return getattr(c, 'wall_height', 0.) >= c.box_wall_min


def release_width(c, face_width):
    """놓을 때 벌리는 폭 (mm): 단단한 상자 안에서는 조금만 (다 벌리면 벽에 닿음)"""
    return min(110., face_width+(c.box_release_open if box_mode(c) else c.release_open))


def to_uv(c, xy):
    a = math.radians(c.yaw)
    d = np.asarray(xy, float).reshape(-1, 2)-np.asarray(c.center[:2])
    return np.stack([d[:, 0]*math.cos(a)+d[:, 1]*math.sin(a), -d[:, 0]*math.sin(a)+d[:, 1]*math.cos(a)], axis=1)


def footprint(c, tcp, d, width):
    """수평 그리퍼를 위에서 본 점들 (손가락 끝 ~ 플랜지 직사각형 + 손목 원), base mm (N, 2) (main gripper_points)"""
    half = max(c.gripper_half_width, width/2+15.)
    along, across = np.meshgrid(np.arange(-c.gripper_length, max(width/2, 15.)+.1, 10.), np.arange(-half, half+.1, 10.))
    ring = np.linspace(0, 2*math.pi, 24, endpoint=False)
    local = np.r_[np.c_[along.ravel(), across.ravel()],
                  np.c_[-c.gripper_length+c.wrist_radius*np.cos(ring), c.wrist_radius*np.sin(ring)],
                  np.c_[-c.gripper_length+c.wrist_radius/2*np.cos(ring), c.wrist_radius/2*np.sin(ring)]]
    side = np.array([-d[1], d[0]])
    return np.asarray(tcp, float)+local[:, :1]*d+local[:, 1:]*side


def in_opening(c, xy):
    """모든 점이 봉투 입구 안 (테두리에서 rim_margin)"""
    uv = to_uv(c, xy)
    return bool(((abs(uv[:, 0]) <= c.size[0]/2-c.rim_margin) & (abs(uv[:, 1]) <= c.size[1]/2-c.rim_margin)).all())


def upright_fits(c, item):
    """세운 채 수평 그리퍼가 입구 안에 다 들어가는 자리 · 방향이 빈 봉투에 하나라도 있는지 (main front_grasp.upright_fits)"""
    a = math.radians(c.yaw)
    for u in np.arange(-c.size[0]/2, c.size[0]/2+1, 20.):
        for v in np.arange(-c.size[1]/2, c.size[1]/2+1, 20.):
            tcp = np.asarray(c.center[:2])+[u*math.cos(a)-v*math.sin(a), u*math.sin(a)+v*math.cos(a)]
            for turn in a+np.radians(np.arange(0, 360, 45)):
                d = np.array([math.cos(turn), math.sin(turn)])
                if (c.wrist_reach[0] <= np.linalg.norm(tcp-c.gripper_length*d) <= c.wrist_reach[1]
                        and in_opening(c, footprint(c, tcp, d, item.width))):
                    return True
    return False


def release_options(c, bag, spot, item, held):
    """정면으로 쥔 상품을 수평 그대로 spot에 놓는 controller 자세 후보 [(떨어뜨리는 높이 mm, 자세)] — 덜 떨어뜨리는 순서
    (main front_grasp.bag_release). 상품 중심이 spot 중심, 바닥이 받침면 위 release_clearance가 되게 TCP를 두고,
    그리퍼 몸통(손가락 끝 ~ 플랜지 · 손목) 아래 봉투 안 물건(자기 자리 제외)보다 gripper_below + rim_margin 위로,
    몸통이 입구 밖으로 나가면(upright가 아니면) 테두리(wall_height) 위로 올림 (drop). 플랜지가 wrist_reach 밖인 방향은 뺌."""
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
    options = []
    for k, d in enumerate(dirs):
        tcp = np.array([spot.x, spot.y])+held.center_offset*d
        if not c.wrist_reach[0] <= np.linalg.norm(tcp-c.gripper_length*d) <= c.wrist_reach[1]:
            continue
        xy = footprint(c, tcp, d, held.face_width)
        uv, own = bag._to_uv(xy), bag._to_uv(np.array([[spot.x, spot.y]]))[0]
        outside = (abs(uv[:, 0]-own[0]) > spot.du/2) | (abs(uv[:, 1]-own[1]) > spot.dv/2)
        heights = bag.heights_at(xy[outside, 0], xy[outside, 1])
        heights = heights[np.isfinite(heights)]
        z = max(want, floor+(heights.max() if heights.size else 0.)+c.gripper_below+c.rim_margin)
        if not in_opening(c, xy):  # the gripper body crosses the rim
            z = max(z, floor+getattr(c, 'wall_height', 0.)+c.gripper_below+c.rim_margin)
        options.append((z-want, k, level_pose([tcp[0], tcp[1], z], d)))
    return [(drop, pose) for drop, _, pose in sorted(options)]


def held_sides(item, face_width):
    """(쥔 면 폭, 다가간 방향 길이) mm: 쥔 면이 상품 길이 쪽인지 폭 쪽인지는 잰 면 폭에 가까운 쪽 (worker held와 같음)"""
    jaw_long = abs(face_width-item.length) <= abs(face_width-item.width)
    return (item.length, item.width) if jaw_long else (item.width, item.length)


def assumed_held(item):
    """준비와 벽 검사가 공유하는 정면 중심 +20 mm 집기 (패드 중심을 controller TCP로 변환)."""
    from vision_project.planning import fingers
    _, _, _, gaps, (_, low, high) = fingers()
    order = np.argsort(gaps)
    contact = np.clip(item.width/1000, gaps.min(), gaps.max())
    pad_offset = (np.interp(contact, gaps[order], low[order])+np.interp(contact, gaps[order], high[order]))/2
    return SimpleNamespace(approach=[0., -1., 0.], center_offset=20.-pad_offset*1000,
                           grasp_height=item.height/2, face_width=item.width)


def held_release_width(c, item, held):
    """실제 잡은 변과 측정한 그리퍼 폭을 모두 포함한 놓기 폭 (mm)."""
    return release_width(c, max(held_sides(item, held.face_width)[0], getattr(held, 'grip_width', held.face_width)))


def lying_item(item, face_width=None):
    """그리퍼를 아래로 돌려 놓은 상품의 모양 (main lying_item 일반화): 바닥 면 = 상품 높이 x 쥔 면 폭, 세로 = 다가간 방향
    길이 (캔: 길이 = 캔 높이, 폭 · 높이 = 지름). 손가락이 위에서 둘레로 내려옴 (side_grasp=False)"""
    across, depth = held_sides(item, item.width if face_width is None else face_width)
    return Item(item.pid, item.weight, max(item.height, across), min(item.height, across), depth, item.fragile, False)


def droppable(c, item):
    """벽 위에서 떨어뜨려도 되는 상품 (feature/pickplaceLLM _box_droppable): 깨지지 않고 box_drop_max_g 이하, 키가 폭보다
    크지 않음 (넘어지지 않게)"""
    return not item.fragile and item.weight <= c.box_drop_max_g and item.height <= item.width


def above_rim(c, bag):
    """벽 위에서 떨어뜨릴 때 상품 바닥 높이 (base z): 벽 윗면 또는 벽보다 높이 쌓인 물건 위 + box_rim_clear"""
    grid = bag.height_grid()
    tallest = float(np.nanmax(grid)) if np.isfinite(grid).any() else 0.
    return c.center[2]+max(getattr(c, 'wall_height', 0.), tallest)+c.box_rim_clear


def lying_options(c, spot, item, held, support=None):
    """정면으로 쥔 상품을 그리퍼를 아래로 돌려 수직으로 놓는 controller 자세 [(떨어뜨리는 높이 mm, 자세)]
    (main front_grasp.lying_release를 상자 모양 상품까지 일반화): 수평으로 쥐었을 때 위(TCP y = 상품 높이 축)를 자리의
    긴 변(높이가 쥔 면 폭 이상일 때) 또는 짧은 변 방향으로, 다가간 방향 길이가 세로, 상품 바닥이 support(기본: 받침면 위
    release_clearance, 벽 위 떨어뜨리기: above_rim)에 오게. 쥔 위치(grasp_height, center_offset)만큼 TCP를 옮기고, TCP
    (손가락 끝)가 상품 바닥보다 아래로 나오면 올려 그만큼 떨어뜨림. 180도 돌린 자세와, 바닥 면이 정사각에 가까우면 90도
    돌린 자세도 (feature/pickplaceLLM _box_poses)."""
    across, depth = held_sides(item, held.face_width)
    a = math.radians(c.yaw+(90. if spot.rotated else 0.)+(0. if item.height >= across else 90.))
    nominal = c.center[2]+spot.base+c.release_clearance
    support = nominal+getattr(spot, 'lift', 0.) if support is None else support  # spot.lift: z 올림 (BasketMap)
    center = np.array([spot.x, spot.y, support+depth/2])
    options = []
    for turn in np.radians((0., 180.)+((90., 270.) if abs(item.height-across) < 3. else ())):
        axis = np.array([math.cos(a+turn), math.sin(a+turn), 0.])
        tcp = center-(item.height/2-held.grasp_height)*axis-[0., 0., held.center_offset]
        raised = max(support-tcp[2], 0.)
        tcp[2] += raised
        options.append((support-nominal+raised, down_pose(tcp, math.degrees(a+turn)+90.)))
    return options


def merge_depth(frames, min_valid=.5):
    """같은 자세에서 연속으로 찍은 깊이 여러 장 -> 한 장 (feature/pickplaceLLM merge_depth): 픽셀마다 읽힌 값들의
    가운뎃값, 읽힌 장이 min_valid 비율 미만이면 NaN (반사 구멍을 메우고 튀는 값은 버림)"""
    stack = np.stack([np.asarray(f, float) for f in frames])
    stack[~(np.isfinite(stack) & (stack > 0))] = np.nan
    with warnings.catch_warnings():  # pixels never read
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(stack, axis=0)
    need = max(int(np.ceil(min_valid*len(frames)-1e-9)), 1)
    return np.where(np.isfinite(stack).sum(0) >= need, median, np.nan)


class PlacePlanner:
    """Plan and check the complete place motion, including the held item and the open-hand return.

    Lengths are meters and joints radians here. Controller IK is never selected again during execution.
    """
    def __init__(self, config, geometry):
        from vision_project.robot import ModelKinematics
        self.c, self.geometry = config, geometry
        self.tf = ModelKinematics(geometry)
        self.last_contact = []
        self.failures = {}
        self.walls = None  # wall-only scene for hand_fits (rebuilt for every prepare)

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
        """Camera-up wrist tilt (up to 30 deg) and base pans (up to 45 deg) for a bag placed farther from the robot;
        every resulting transfer still needs planning."""
        start = np.radians(joints)
        tilt = math.radians(min(30., abs(getattr(self.c, 'basket_search_lift_deg', 8.))))
        options = [start.copy() for _ in range(3)]
        options[1][4] += tilt
        options[2][4] -= tilt
        options = [q for q in options if ((q >= self.tf.lo) & (q <= self.tf.hi)).all()]
        raised = max(options, key=lambda q: self.tf.base_camera(q)[2, 2])
        views = [start, raised]
        for pan in getattr(self.c, 'basket_search_pan_deg', [-15., 15.]):
            q = raised.copy()
            q[0] += math.radians(float(np.clip(pan, -45., 45.)))
            views.append(q)
        if self.c.view_joints is not None:
            views.append(np.radians(self.c.view_joints))
        unique = []
        for q in views:
            if ((q >= self.tf.lo) & (q <= self.tf.hi)).all() and not any(np.max(abs(q-old)) < 1e-6 for old in unique):
                unique.append(q)
        return [np.degrees(q) for q in unique]

    def scene(self, bag=None, item=None, held=None, placed_pose=None, walls_only=False, at=None, contents=0.):
        """at: 바구니를 (x, y, yaw) mm · deg 자리에 둠 (바구니 옮기기 중), contents: 안 물건을 바닥 위 이 높이(mm)까지
        꽉 찬 상자로"""
        from vision_project.environment import table_bounds
        from vision_project.planning import PlanningScene
        c = self.c
        bounds = np.asarray(c.table_bounds_mm)/1000 if hasattr(c, 'table_bounds_mm') else table_bounds()
        obstacles = [] if walls_only else [('place_table', bounds.mean(0), np.diff(bounds, axis=0)[0]/2, [1., 0., 0., 0.])]
        base = c.center if at is None or c.center is None else [at[0], at[1], c.center[2]]
        yaw = math.radians(c.yaw if at is None else at[2])
        quat = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        rotation = Rotation.from_euler('z', yaw).as_matrix()

        def box(name, offset, half):
            center = (np.asarray(base)+rotation @ np.asarray(offset))/1000
            obstacles.append((name, center, np.asarray(half)/1000, quat))

        length, width = c.size
        wall, thick = getattr(c, 'wall_height', 0.), getattr(c, 'wall_thickness', 5.)
        if base is not None and not walls_only:
            box('bag_floor', [0, 0, -thick/2], [length/2+thick, width/2+thick, thick/2])
        if base is not None and contents > 0:
            box('handoff_contents', [0, 0, contents/2], [length/2, width/2, contents/2])
        if base is not None and wall > 0:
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
        if not walls_only:
            scene.table_geom = scene.model.geom('place_table').id
        return scene

    def hand_fits(self, pose, width, held_width=None):
        """단단한 상자: 이 놓는 자세에서 그리퍼(RG2 손가락 · 몸통)가 벽과 box_hand_margin 이상 떨어지나 — 쥔 폭부터 벌린
        폭까지 (닫을수록 손가락이 앞으로 길어지므로 둘 다, main box_walls.hand_fits). 손목 카메라 · 브래킷은 넣는
        동안 벽 위로 지나가므로 보지 않음."""
        if self.walls is None:
            self.walls = self.scene(walls_only=True)
            model = self.walls.model
            self.camera_geoms = np.flatnonzero(np.isin(
                [model.body(b).name for b in model.geom_bodyid], ['hand_bracket', 'hand_wrist_camera_link']))
        tcp = pose_matrix(*pose)
        tcp[:3, 3] /= 1000
        tcp = tcp @ np.linalg.inv(self.tf.pinch_controller)
        margin = self.c.box_hand_margin/1000
        for w in (width, max(width-self.c.box_release_open, 0.) if held_width is None else held_width):
            self.walls.open(w/1000)
            self.walls.hand(tcp, margin)
            pairs, distances = self.walls.last_pairs, self.walls.last_distances
            gripper = ~np.isin(pairs, self.camera_geoms).any(1)
            if gripper.any() and distances[gripper].min() < margin-1e-6:
                return False
        return True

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
            # 쥔 상품과 RG2는 상대 자세가 고정됩니다. 카탈로그 근사 형상의 몸통 겹침은 운반 경로 거부 사유로 쓰지 않습니다.
            # 카메라·브래킷·손목·팔은 gripper_bodies 밖이므로 계속 검사합니다.
            grip = scene.gripper_bodies
            if not getattr(self.c, 'allow_held_gripper_contact', True):
                grip = grip-{scene.model.body('arm_rg2_base_link').id}
            arm = np.flatnonzero(scene.arm_geoms & ~np.isin(scene.model.geom_bodyid, list(grip)))
            contacts, distances = scene.exact_pairs(moving, arm, .001)
            if len(distances) and distances.min() < .001:
                self.last_contact = scene.contact_details(contacts, distances)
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
        seeds = [start]+([np.radians(self.c.view_joints)] if self.c.view_joints is not None else []) \
            + [np.r_[azimuth, np.radians([0., 90., 0., 90., 90.])]]
        found = []
        for seed in seeds:
            for q in self.tf.solve(camera, seed, starts=8):
                turns = q+2*np.pi*(np.floor((start-q)/(2*np.pi))+np.array([[0.], [1.]]))
                cost = np.where((turns >= self.tf.lo) & (turns <= self.tf.hi), abs(turns-start), np.inf)
                q = turns[cost.argmin(0), np.arange(6)]
                if not any(abs(q-other).max() < .01 for other in found):
                    found.append(q)
        return sorted(found, key=lambda q: abs(q-start).sum())

    def push_path(self, poses, start):
        """바구니 밀기 한 구간을 관절 공간에서: 밀기 시작 위(TCP 아래) 자세의 모델 IK 중 start에 가까운 해 (관절 한 바퀴
        차이까지 고름, 손목 뒤집힘 없음) -> 그 해에서 나머지 자세까지 직선을 5 mm IK 걸음으로 이음. 관절이 펜던트 제한에서
        handoff_limit_margin_deg 안쪽을 벗어나거나, |J3| · |J5|가 handoff_min_bend_deg보다 작거나 (특이점), 5 mm에
        handoff_max_step_deg 넘게 도는 해는 버림. 민 끝(테이블 먼 쪽)은 팔이 거의 펴져 그 자리에서 들어 올릴 수 없으므로,
        물러남 · 올림은 미는 높이로 20 mm씩 더 물러나 (handoff_max_retreat_mm까지) 올릴 수 있는 곳에서 올림.
        -> (위 자세 관절, [직선 구간 관절 경로]) 중 관절 이동 합이 가장 작은 것, 없으면 None (rad). 직선 구간은 손가락이
        바구니를 미는 것이므로 충돌 검사하지 않음."""
        margin = math.radians(setting(self.c, 'handoff_limit_margin_deg'))
        bend = math.radians(setting(self.c, 'handoff_min_bend_deg'))
        step = math.radians(setting(self.c, 'handoff_max_step_deg'))

        def safe(path):
            return path is not None and ((path >= self.tf.lo+margin) & (path <= self.tf.hi-margin)).all() \
                and (abs(path[:, [2, 4]]) >= bend).all() and (len(path) < 2 or abs(np.diff(path, axis=0)).max() <= step)
        def chain(q, targets):
            segments = []
            for pose in targets:
                path = self.line(segments[-1][-1] if segments else q, pose)
                if not safe(path):
                    return None
                segments.append(path)
            return segments
        axis = np.subtract(poses[2][:2], poses[1][:2])
        axis = axis/max(np.linalg.norm(axis), 1e-9)
        camera = pose_matrix(*poses[0])
        camera[:3, 3] /= 1000
        best = None
        for q in self.solutions(camera @ self.geometry.gripper_camera, start):
            if not safe(q[None]) or (push := chain(q, poses[1:3])) is None:
                continue
            for back in np.arange(0., setting(self.c, 'handoff_max_retreat_mm')+1., 20.):
                shift = np.r_[-back*axis, 0., 0., 0., 0.]
                tail = chain(push[-1][-1], [np.add(pose, shift).tolist() for pose in poses[3:]])
                if tail is not None:
                    segments = push+tail
                    cost = float(abs(q-start).sum()+sum(abs(np.diff(path, axis=0)).sum() for path in segments))
                    if best is None or cost < best[0]:
                        best = cost, q, segments
                    break
        return None if best is None else best[1:]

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

    def plan(self, bag, spot, item, held, start, mode='upright'):
        """mode upright/drop: 수평 그대로 (release_options), lying: 그리퍼를 아래로 돌려 수직으로 (lying_options),
        wall_drop: 수직 그대로 벽 위에서 (상자 안 자리가 없을 때). 자리 위 운반 높이 = 테두리 · 안 물건 위로 쥔 물건 ·
        그리퍼가 내려온 만큼 + carry_clearance."""
        self.last_contact, self.failures = [], {}
        bag.place_failures = self.failures
        scene = self.scene(bag, item, held)
        scene.open(getattr(held, 'grip_width', held.face_width)/1000)
        grid = bag.height_grid()
        tallest = float(np.nanmax(grid)) if np.isfinite(grid).any() else self.c.fill[-1]
        top = self.c.center[2]+max(tallest, getattr(self.c, 'wall_height', 0.))
        if mode in ('lying', 'wall_drop'):
            options = lying_options(self.c, spot, item, held, above_rim(self.c, bag) if mode == 'wall_drop' else None)
            hang = held_sides(item, held.face_width)[1]/2-held.center_offset
        else:
            options, hang = release_options(self.c, bag, spot, item, held), max(held.grasp_height, self.c.gripper_below)
        valid_options = []
        for drop, pose in options:
            if box_mode(self.c) and not self.hand_fits(pose, held_release_width(self.c, item, held),
                                                     getattr(held, 'grip_width', held.face_width)):
                self.failures['release_wall'] = self.failures.get('release_wall', 0)+1
                continue
            valid_options.append((drop, pose))
        best, best_cost, tested = None, float('inf'), set()
        # 기본 높이가 불가능할 때만 낮춰 재시도합니다. 테두리·쥔 물체 아래 carry_clearance와 실제 충돌 검사는 유지합니다.
        for clearance in dict.fromkeys((self.c.approach, min(self.c.approach, self.c.carry_clearance))):
            candidates = []
            for drop, pose in valid_options:
                high = pose.copy()
                high[2] = max(pose[2]+clearance, top+max(hang, 0.)+self.c.carry_clearance)
                key = tuple(np.round(pose, 5)), tuple(np.round(high, 5))
                if key in tested:
                    continue
                tested.add(key)
                camera = pose_matrix(*high)
                camera[:3, 3] /= 1000
                solutions = self.solutions(camera @ self.geometry.gripper_camera, start)
                if not solutions:
                    self.failures['approach_ik'] = self.failures.get('approach_ik', 0)+1
                for q in solutions:
                    candidates.append((float(abs(q-start).sum())+drop/100., drop, pose, q))
            for lower_cost, drop, pose, q in sorted(candidates, key=lambda row: row[0]):
                if lower_cost >= best_cost:
                    break
                # 밀어 넣는 수직 구간은 기존 정책대로 IK만 확인합니다.
                descent = self.line(q, pose)
                if descent is None:
                    self.failures['descent_ik'] = self.failures.get('descent_ik', 0)+1
                    continue
                transfer = self.transit(scene, start, q, carrying=True)
                if transfer is None or not self.checked(scene, transfer, carrying=True):
                    self.failures['carry_path'] = self.failures.get('carry_path', 0)+1
                    continue
                release = pose_matrix(*pose)
                release[:3, 3] /= 1000
                after = self.scene(bag, item, held, placed_pose=release)
                after.open(held_release_width(self.c, item, held)/1000)
                if not self.checked(after, transfer[::-1], placed=True):
                    self.failures['return_path'] = self.failures.get('return_path', 0)+1
                    continue
                cost = float(abs(np.diff(transfer, axis=0)).sum()+abs(np.diff(descent, axis=0)).sum())+drop/100.
                if cost < best_cost:
                    best_cost = cost
                    best = SimpleNamespace(drop=drop, pose=pose, transfer=transfer, descent=descent, mode=mode)
            if best is not None:
                break
        if best is not None:
            self.last_contact = []
        return best

    def failure_summary(self):
        return ', '.join(f'{reason}={count}' for reason, count in self.failures.items()) or 'no feasible candidate'

    def execute(self, robot, path, speed=1.):
        """Keep the checked joint interpolation; do not ask controller IK to choose another branch."""
        if abs(np.radians(robot.joints())-path[0]).max() > .01:
            raise RuntimeError('Robot moved after place planning; request a fresh place plan')
        robot.validate_model(self.tf, path[-1])
        target = task_pose(robot.forward(path[-1]))
        for part in self.parts(path):
            robot.move_path(part, speed)
        robot.reached(target, 3.)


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
        # 상품 운반 속도는 place에서 선택하고, 빈 손 탐색은 기본 속도를 사용합니다.
        self.robot = ObservationRobot(self.node, group, args.robot_namespace, args.motion_timeout,
                                      velocity=NORMAL_VELOCITY, acceleration=NORMAL_ACC, configure=False,
                                      emergency=args.emergency, role='place')
        self.RobotCommand = RobotCommand
        self.locate_client = self.node.create_client(RobotCommand, 'place/locate', callback_group=group)
        self.geometry = CameraGeometry(calibration.load())
        self.planner = PlacePlanner(self.config, self.geometry)
        self.camera = None  # Camera startup must not terminate the service while waiting for RGB-D.
        self.placed, self.reserved, self.lock, self.located = [], None, Lock(), False
        self.last_bag = None
        self.parked = []  # 테이블 끝으로 밀어 둔 바구니 중심 (mm), 바구니 인식에서 제외
        self.photo_view = None  # 이번 사진의 (깊이, TCP 자세): handoff 빈칸 확인에 함께 씀
        self.node.create_service(PreparePlace, 'place/prepare', self.prepare, callback_group=group)
        self.node.create_service(PlaceItem, 'place/item', self.place, callback_group=group)
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage
        self.CompressedImage = CompressedImage
        self.photo_publisher = self.node.create_publisher(
            CompressedImage, 'order_photo', QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
        from std_msgs.msg import String
        self.String = String
        # 바구니를 밀어 둔 칸 번호 -> bridge가 웹 /order_status의 slot으로 냄
        self.slot_publisher = self.node.create_publisher(
            String, 'place/handoff', QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.photo_abort = Event()  # place/photo_cancel이 켬 (photo가 self.lock을 잡고 있어도 받음)
        self.photo_lock, self.photo_order_id = Lock(), None
        self.node.create_service(RobotCommand, 'place/photo', self.photo, callback_group=group)
        self.node.create_service(RobotCommand, 'place/photo_cancel', self.cancel_photo, callback_group=group)
        print(f'Place: /place/prepare, /place/item, /place/photo(_cancel); bag center {self.config.center} '
              f'size {self.config.size}', flush=True)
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
            except ValueError as error:
                errors.append(str(error))
                print(f'Basket search view {index+1}: {error}', flush=True)
                if 'no SAM3 basket mask' not in str(error) and 'Basket not localized:' not in str(error):
                    raise  # Missing worker/controller is not a reason to move through more views.
                continue
            self.refine_basket()
            return
        raise ValueError('Basket search failed: '+('; '.join(dict.fromkeys(errors))))

    def refine_basket(self):
        """찾은 바구니 중심 바로 위로 올라가 (카메라 수직, 바닥에서 basket_refine_height_mm, 긴 변 = 영상 가로) 다시 재서
        중심 · yaw · 바닥 높이 · 벽 높이를 고침 (크기는 설정값). 그 자세가 이후 바구니 촬영 자세(view_joints)가 됨.
        그 자세로 못 가거나 다시 못 찾으면 처음 결과를 그대로 씀."""
        c = self.config
        camera = overhead_camera(c)
        try:
            for q in self.planner.solutions(camera, np.radians(self.robot.joints())):
                try:
                    self.move_empty(np.degrees(q))
                    break
                except RuntimeError as error:
                    if not str(error).startswith('No collision-free bag observation/home path:'):
                        raise
            else:
                raise ValueError('no collision-free view above the basket')
            time.sleep(c.settle)
            self.locate_basket(current_view=True)
            print(f'Basket re-measured from {c.basket_refine_height_mm:g} mm above its center', flush=True)
        except ValueError as error:
            print(f'Basket re-measure skipped ({error}); keeping the first detection', flush=True)

    def move_search_start(self):
        start = np.radians(self.robot.joints())
        self.robot.validate_model(self.planner.tf, start, self.robot.pose())
        transit, lift = self.planner.basket_start(start)
        # Both paths are checked before either is executed; detections begin only after the lift.
        self.planner.execute(self.robot, transit)
        self.planner.execute(self.robot, lift, float(getattr(self.config, 'basket_search_lift_speed', 1.25)))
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
                    self.last_bag = None
                    self.located = False
                if self.config.auto_locate and not self.located and not self.placed:
                    self.search_basket()
                item, bag = self.item(request.product_id), self.scan()
                self.planner.walls = None
                found, self.blocked = None, None
                ways = self.ways(item)
                for limit in self.config.fill:  # 모든 넣는 방법을 평소 채움 높이에서, 그다음 최대 높이에서
                    for mode, shape in ways:
                        got = self.try_way(bag, item, mode, shape, limit)
                        if got is None and mode == 'lying' and box_mode(self.config) and droppable(self.config, item):
                            mode, got = 'wall_drop', self.try_way(bag, item, 'wall_drop', shape, limit)
                        if got is not None:
                            bag, found = got[0], (mode, got[1])
                            if mode != ways[0][0]:
                                print(f'Prepare: no {ways[0][0]} spot for {item.pid}; placing it {mode}', flush=True)
                            break
                    if found:
                        break
                blocked = self.blocked
                if found is None and blocked is not None:
                    raise ValueError(f'No feasible place path for {request.product_id} at '
                                     f'({blocked.x:.0f}, {blocked.y:.0f}): {self.planner.failure_summary()}; '
                                     f'contacts={self.planner.last_contact[:1]}')
                response.success = found is not None
                if found is None:
                    response.message = f'No room in the bag for {request.product_id}'
                    self.record_place(request, bag, item, None, 'none', 'no_room')
                else:
                    mode, spot = found
                    self.reserved = request.product_id, spot, bag, mode
                    response.spot, response.mode = [spot.x, spot.y, self.config.center[2]+spot.base], mode
                    response.message = (f'{request.product_id} spot ({spot.x:.0f}, {spot.y:.0f}) {mode} on '
                                        f'{"floor" if spot.base == 0 else f"{spot.base:.0f} mm"}')
                    self.record_place(request, bag, item, spot, mode, 'reserved')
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

    def try_way(self, bag, item, mode, shape, limit):
        """이 넣는 방법 · 채움 높이로 팔이 닿는 자리 -> (bag, spot) 또는 None. 팔이 닿지 않는 자리는 빼고 다시 찾고
        (main _box_plan), 자리가 없어 안의 물건을 옮겼으면 다시 찍은 bag"""
        banned = []
        for _ in range(self.config.place_tries):
            bag.fill_limit = limit
            self.configure(bag, item, mode, banned)
            plan = bag.plan(shape)
            if plan.spot is None:
                return None
            spot = plan.spot
            if self.reachable(bag, spot, item, mode=mode) is None:
                self.blocked = self.blocked or spot
                banned.append((spot.x, spot.y, spot.rotated))
                continue
            if plan.moves:
                bag, spot = self.make_room(bag, plan, item, shape, mode)
                if self.reachable(bag, spot, item, mode=mode) is None:
                    raise ValueError(f'No feasible place path for {item.pid} at ({spot.x:.0f}, {spot.y:.0f}) '
                                     f'after making room: {self.planner.failure_summary()}')
            return bag, spot
        return None

    def ways(self, item):
        """넣는 방법 [(방법, 자리 계획에 쓸 모양)]. 단단한 상자: 그리퍼를 아래로 돌려 수직으로 상자 안까지 (lying, 모든
        상품, feature/pickplaceLLM 상자 담기) — 상자 안 자리가 없으면 droppable 상품만 벽 위에서 (wall_drop, prepare).
        봉투 (main bag_ways): 세운 채 수평 그리퍼가 입구에 들어가면 upright, 아니면 lay_down 상품은 lying, 그다음 수평
        그대로 테두리 위에서 놓기 (drop)"""
        if box_mode(self.config):
            return [('lying', lying_item(item))]
        if upright_fits(self.config, item):
            return [('upright', item)]
        return ([('lying', lying_item(item))] if item.pid in self.config.lay_down else [])+[('drop', item)]

    def configure(self, bag, item, mode, banned=(), held=None):
        """팔이 닿지 않았던 자리(banned)는 빼고, 단단한 상자면 손이 벽에 걸리지 않을 만큼 z를 올린 높이를 돌려줌
        (못 올리면 그 자리는 안 됨), 안의 물건은 옮기지 않음 (main _box_plan)"""
        box = box_mode(self.config)
        bag.allow_moves = self.config.basket_moves and not box
        checked = {}
        held = assumed_held(item) if held is None else held

        def fits(shape, spot):
            if any(math.hypot(spot.x-x, spot.y-y) < 12. and r == spot.rotated for x, y, r in banned):
                return None
            if not box:
                return spot.lift
            key = round(spot.x), round(spot.y), round(spot.base), spot.rotated, round(spot.lift)
            if key not in checked:
                highest = max(getattr(self.config, 'wall_height', 0.), bag.fill_limit)-spot.base
                checked[key] = self.wall_lift(bag, spot, item, held, mode, highest)
            return checked[key]
        bag.fits = fits if box or banned else None

    def wall_lift(self, bag, spot, item, held, mode, highest, step=10.):
        """손(RG2)이 벽과 box_hand_margin 이상 떨어지는 가장 낮은 z 올림 (spot.lift 이상, highest 이하,
        step mm 단위) 또는 None. 수평으로 놓는 방법(upright/drop)은 release_options가 이미 높이를 정하므로 그대로 검사."""
        width = held_release_width(self.config, item, held)
        grip = getattr(held, 'grip_width', held.face_width)
        if mode not in ('lying', 'wall_drop'):
            ok = any(self.planner.hand_fits(pose, width, grip)
                     for _, pose in release_options(self.config, bag, spot, item, held))
            return spot.lift if ok else None
        support = above_rim(self.config, bag) if mode == 'wall_drop' else None

        def clear(lift):
            raised = replace(spot, lift=lift)
            return any(self.planner.hand_fits(pose, width, grip)
                       for _, pose in lying_options(self.config, raised, item, held, support))
        low, high = spot.lift, max(spot.lift, highest)
        if clear(low):
            return low
        if mode == 'wall_drop' or not clear(high):
            return None
        while high-low > step:  # monotone in z: the hand only leaves the walls going up
            middle = (low+high)/2
            low, high = (low, middle) if clear(middle) else (middle, high)
        return high

    def make_room(self, bag, plan, item, shape, mode):
        """자리가 없어 안의 물건을 옮긴다 (main prepare_basket) -> 다시 찍은 (bag, spot)"""
        for move in plan.moves:
            o = move.obj
            print(f'Prepare: no room for {item.pid}; moving bag object #{o.index} ({o.x:.0f}, {o.y:.0f}, top {o.top:.0f} mm) '
                  f'-> ({move.dest_x:.0f}, {move.dest_y:.0f})', flush=True)
            self.move_object(bag, move)
            for p in self.placed:  # 우리가 넣었던 물건이면 기록 위치도 옮김
                if math.hypot(p.x-o.x, p.y-o.y) < min(p.du, p.dv)/2:
                    p.x, p.y = p.x+move.dest_x-o.x, p.y+move.dest_y-o.y
        if not self.config.rescan_after_move:
            return bag, plan.spot
        limit = bag.fill_limit
        bag = self.scan()
        bag.fill_limit = limit
        self.configure(bag, item, mode)
        bag.allow_moves = False
        again = bag.plan(shape)
        if again.spot is None:
            raise ValueError(f'No bag spot for {item.pid} after moving an object; check the bag')
        return bag, again.spot

    def move_object(self, bag, move):
        """봉투 안 물건을 위에서 짧은 변을 쥐어 바닥의 빈자리로 옮긴다. 두 자리 위까지의 이동은 충돌 검사, 쥐고 놓으러
        내려가는 수직 구간은 넣기처럼 검사하지 않음. 계획이 다 되어야 움직임."""
        c, o = self.config, move.obj
        floor = c.center[2]
        z = floor+max(o.top-c.basket_pick_depth, c.min_grasp_above_floor)
        grid = bag.height_grid()
        high = floor+max(float(np.nanmax(grid)) if np.isfinite(grid).any() else 0., c.wall_height)+(z-floor)
        scene = self.planner.scene(bag)
        scene.open(.11)
        q, legs = np.radians(self.robot.joints()), []
        for pose in (down_pose([o.x, o.y, z], o.yaw+90.), down_pose([move.dest_x, move.dest_y, z+c.place_clearance],
                                                                        o.yaw+90.)):
            above = list(pose)
            above[2] = max(pose[2]+c.approach, high+c.carry_clearance)
            camera = pose_matrix(*above)
            camera[:3, 3] /= 1000
            for goal in self.planner.solutions(camera @ self.geometry.gripper_camera, q):
                descent = self.planner.line(goal, pose)
                transit = None if descent is None else self.planner.transit(scene, q, goal)
                if transit is not None and self.planner.checked(scene, transit):
                    break
            else:
                raise ValueError(f'No collision-free path to move bag object #{o.index}: {self.planner.last_contact[:1]}')
            legs.append((transit, descent))
            q = goal
        (to_object, down), (to_spot, put) = legs
        self.gripper(min(110., o.width+30.))
        self.planner.execute(self.robot, to_object)
        self.planner.execute(self.robot, down)
        self.gripper(None)
        self.planner.execute(self.robot, down[::-1])
        self.planner.execute(self.robot, to_spot)
        self.planner.execute(self.robot, put)
        self.gripper(min(110., o.width+30.))
        self.planner.execute(self.robot, put[::-1])

    def scan(self):
        self.move_empty(self.config.view_joints)
        if self.camera is None:
            from vision_project.realsense import RosCamera
            self.camera = RosCamera()
        after = self.node.get_clock().now().nanoseconds+int(self.config.settle*1e9)
        deadline, frames = self.robot.gate.clock()+10., []
        while len(frames) < max(int(self.config.basket_frames), 1):  # 연속 basket_frames 장의 픽셀별 가운뎃값
            self.robot.gate.wait()
            try:
                _, stamp, (bgr, depth) = self.camera.read(timeout=1.)
                if stamp >= after:
                    frames.append(np.asarray(depth, float))
                    after = stamp+1
            except TimeoutError:
                pass
            if self.robot.gate.clock() > deadline:
                raise TimeoutError('No fresh RGB-D frames at the bag view pose')
        depth = merge_depth(frames, self.config.basket_min_valid) if len(frames) > 1 else frames[0]
        pose, k = self.robot.pose(), self.camera.intrinsics
        if self.config.auto_locate and not self.located:
            self.locate_basket()
        sampled = np.zeros(depth.shape, bool)
        sampled[::2, ::2] = True
        sampled &= np.isfinite(depth) & (depth > .15) & (depth < 2.)
        points = self.geometry.mask_to_base(depth, sampled, (k['fx'], k['fy'], k['ppx'], k['ppy']), pose)*1000
        bag = BasketMap(points, self.config, self.geometry.base_camera(pose)[:3, 3]*1000, self.placed)
        bag.visual_points = points/1000
        bag.capture = dict(bgr=bgr.copy(), base_camera=self.geometry.base_camera(pose),
                           intrinsics=(k['fx'], k['fy'], k['ppx'], k['ppy']), stamp_ns=stamp)
        # Floors are already represented by the fixed table/bag geometry.
        bag.observed = points[points[:, 2] > self.config.center[2]+10.]/1000
        if not bag.points_inside:
            raise RuntimeError('Bag not visible from the view pose; reteach view/center')
        if bag.shadow.any():
            print(f'Bag: {int(bag.shadow.sum())} floor cells hidden behind objects are treated as empty', flush=True)
        if bag.filled:
            print(f'Bag: {bag.filled} cells without depth are treated as empty (placed records keep their height)',
                  flush=True)
        for o in bag.objects:
            print(f'Bag object #{o.index}: ({o.x:.0f}, {o.y:.0f}) top {o.top:.0f} mm, {o.length:.0f}x{o.width:.0f} mm'
                  + ('' if o.movable else f' (not movable: {o.reason})'), flush=True)
        inner = ~(bag.edge | bag.side)
        full = float((bag.occupied & inner).sum())/max(int(inner.sum()), 1)
        if not self.placed and full > .1:
            print(f'Bag: {full:.0%} of the empty bag looks occupied by crumpled plastic; press the inside flat', flush=True)
        self.last_bag = bag
        return bag

    def locate_basket(self, current_view=False):
        """Update the bag center (x, y, floor z) and yaw from the detected rectangle, and the rim height as wall_height
        (wall_from_detection); the interior size is kept."""
        if not self.locate_client.wait_for_service(timeout_sec=5.):
            raise ValueError('Basket localization unavailable: worker /place/locate is not running')
        config = dict(vars(self.config))
        config['handoff_parked'] = list(getattr(self, 'parked', []))  # 앞 주문에서 테이블 끝으로 밀어 둔 바구니
        if current_view:
            config['view_joints'] = None
        request = self.RobotCommand.Request(command='locate_basket', payload=json.dumps(config))
        future = self.locate_client.call_async(request)
        self.robot.gate.wait()
        deadline = self.robot.gate.clock()+self.args.motion_timeout
        while not future.done():
            self.robot.gate.wait()
            if self.robot.gate.clock() > deadline:
                raise TimeoutError('Basket localization timed out')
            time.sleep(.02)
        self.robot.gate.wait()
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
        saved.update(center=center.tolist(), yaw=yaw, basket_detection=found, basket_box=found.get('box'))
        self.config.basket_box = found.get('box')  # 검출이 잰 바깥 bounding box (handoff 기준)
        wall = float(found.get('height_mm', float('nan')))
        if self.config.wall_from_detection and math.isfinite(wall):
            saved['wall_height'] = self.config.wall_height = round(max(wall, 0.), 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(saved, indent=2, ensure_ascii=False)+'\n')
        temporary.replace(path)
        if view is not None:
            self.config.view_joints = view.tolist()
        self.config.center, self.config.yaw, self.located = center.tolist(), yaw, True
        print(f'Basket updated: center {self.config.center} mm, yaw {yaw:.1f} deg, rim {self.config.wall_height:g} mm '
              f'({"rigid box" if box_mode(self.config) else "bag"}) -> {path}', flush=True)

    def place(self, request, response):
        with self.lock:
            pid = request.product_id
            response.success, response.holding, response.at_home = False, True, True
            if self.reserved is None or self.reserved[0] != pid:
                response.message = f'No reserved bag spot for {pid}'
                return response
            _, spot, bag, mode = self.reserved
            item = self.item(pid)
            plan, shape = None, item
            try:
                held = SimpleNamespace(approach=request.approach, center_offset=request.center_offset,
                                       grasp_height=request.grasp_height, face_width=request.face_width,
                                       grip_width=self.gripper_width())
                vertical = mode in ('lying', 'wall_drop')
                shape = lying_item(item, held.face_width) if vertical else item
                if vertical and shape != lying_item(item):  # 실제 잡은 변으로 자리와 벽 여유를 다시 계산합니다.
                    self.configure(bag, item, mode, held=held)
                    bag.fill_limit = self.config.fill[-1]
                    again = bag.find_spot(shape)
                    print(f'Place {pid}: held across {held_sides(item, held.face_width)[0]:.0f} mm, '
                          + (f'spot ({spot.x:.0f}, {spot.y:.0f}) -> ({again.x:.0f}, {again.y:.0f})' if again
                             else 'no spot for that shape; keeping the reserved one'), flush=True)
                    spot = again or spot
                if box_mode(self.config):
                    highest = max(self.config.wall_height, bag.fill_limit)-spot.base
                    lift = self.wall_lift(bag, spot, item, held, mode, highest)
                    if lift is None:
                        response.message = f'No wall-clear release pose for the actual grasp of {pid}'
                        self.record_place(request, bag, item, spot, mode, 'wall_blocked', shape=shape)
                        return response
                    spot = replace(spot, lift=lift)
                joints = np.radians(self.robot.joints())
                self.robot.validate_model(self.planner.tf, joints, self.robot.pose())
                plan = self.reachable(bag, spot, item, held, joints, mode)
                if plan is None:
                    response.message = f'No feasible place path for {pid}: {self.planner.failure_summary()}'
                    print(f'{response.message}: {self.planner.last_contact[:1]}', flush=True)
                    self.record_place(request, bag, item, spot, mode, 'no_path', shape=shape)
                    return response
                print(f'Place plan {pid} ({mode}): release {np.round(plan.pose[:3], 1).tolist()}, '
                      f'drop {plan.drop:.0f} mm, transfer {len(plan.transfer)} / descent {len(plan.descent)} waypoints, '
                      f'max transfer joint change {np.degrees(abs(np.diff(plan.transfer, axis=0))).max():.1f} deg',
                      flush=True)
                speed = self.config.fragile_place_speed if item.fragile else self.config.place_speed
                self.record_place(request, bag, item, spot, mode, 'planned', plan, shape)
                self.planner.execute(self.robot, plan.transfer, speed)
                self.planner.execute(self.robot, plan.descent, speed*self.config.place_descent_speed)
            except Exception as error:
                response.at_home = False
                response.message = f'Place motion failed, still holding {pid}: {error}'
                print(response.message, flush=True)
                self.record_place(request, bag, item, spot, mode, 'motion_failed', plan, shape)
                return response
            try:
                self.release(item, request.face_width, plan.pose, held_release_width(self.config, item, held))
                response.holding = False
                self.placed.append(Placed(pid, spot.x, spot.y, spot.du, spot.dv, spot.base, spot.base+shape.height,
                                          item.weight, item.fragile))
                self.reserved = None
                self.planner.execute(self.robot, plan.descent[::-1], speed)
                self.planner.execute(self.robot, plan.transfer[::-1], speed)
                response.success = True
                response.message = (f'{pid} placed {mode} at ({spot.x:.0f}, {spot.y:.0f})'
                                    + (f', released {plan.drop:.0f} mm above its support' if plan.drop > 1 else ''))
            except Exception as error:
                response.at_home = False
                response.message = f'Place failed after reaching the bag: {error}'
            self.record_place(request, bag, item, spot, mode,
                              'execution_complete' if response.success else 'execution_failed', plan, shape)
            print(response.message, flush=True)
        return response

    def record_place(self, request, bag, item, spot, mode, stage, plan=None, shape=None):
        """진단 저장 실패가 로봇 상태나 이미 완료된 배치의 결과를 바꾸지 않게 분리합니다."""
        try:
            from vision_project.visualization import save_place_report
            shape = shape or (lying_item(item) if mode in ('lying', 'wall_drop') else item)
            path = np.empty((0, 3))
            if plan is not None:
                path = np.array([(self.planner.tf.base_tcp(q)@self.planner.tf.pinch_controller)[:3, 3]
                                 for q in np.vstack((plan.transfer, plan.descent))])
            files = save_place_report(self.config, request, bag, shape, spot, mode, stage, plan, path)
            print(f'Place visualization ({stage}): {files["summary"]}', flush=True)
        except Exception as error:
            print(f'Could not save place visualization ({stage}): {error}', flush=True)

    def photo_setting(self, key):
        """사진 · 바구니 옮기기 설정: place.json (resource · $ROS_HOME 덮어쓰기 · --config)에 있으면 그 값, 없으면 PHOTO_DEFAULTS"""
        return setting(self.config, key)

    def move_above(self, xy=None, yaw=None):
        """xy(mm, 기본 바구니 중심) 바로 위 연직 카메라 자세로 컨트롤러 IK + move_joint (충돌 경로 검사 없음).
        basket_refine_height_mm에서 IK가 없으면 연직을 유지한 채 photo_min_height_mm까지 50 mm씩 낮춤 -> 카메라 높이 mm"""
        tf = self.planner.tf
        top = float(self.config.basket_refine_height_mm)
        low = min(top, float(self.photo_setting('photo_min_height_mm')))
        for height in np.arange(top, low-1., -50.):
            camera = overhead_camera(self.config, height, xy, yaw)
            q = self.robot.ik_nearest(tf.controller_pose(camera @ np.linalg.inv(tf.tcp_camera)))
            if q is not None:
                break
        else:
            x, y = camera[:2, 3]*1000
            raise ValueError(f'No controller IK for a vertical view above ({x:.0f}, {y:.0f}) mm '
                             f'({top:g}-{low:g} mm above the floor)')
        if self.photo_abort.is_set():
            raise RuntimeError('canceled before moving')
        self.robot.move(q)
        return round(float(height), 1)

    def fresh_frame(self):
        """settle 뒤의 새 RGB-D 한 장 -> (bgr, depth). 취소되면 중단"""
        if self.camera is None:
            from vision_project.realsense import RosCamera
            self.camera = RosCamera()
        after = self.node.get_clock().now().nanoseconds+int(self.config.settle*1e9)
        deadline = self.robot.gate.clock()+10.
        while True:
            self.robot.gate.wait()
            if self.photo_abort.is_set():
                raise RuntimeError('canceled')
            try:
                _, stamp, frame = self.camera.read(timeout=1.)
                if stamp >= after:
                    return frame
            except TimeoutError:
                pass
            if self.robot.gate.clock() > deadline:
                raise TimeoutError('No fresh RGB-D frame at the view pose')

    def view_points(self, depth, pose):
        """깊이 한 장 -> base 점 mm (2 px 간격). 손가락이 카메라 앞 약 230 mm에서 영상에 들어오므로, 손끝 높이 위의 손
        주변 점은 뺌"""
        k = self.camera.intrinsics
        valid = np.zeros(depth.shape, bool)
        valid[::2, ::2] = True
        valid &= np.isfinite(depth) & (depth > .15) & (depth < 2.)
        points = self.geometry.mask_to_base(depth, valid, (k['fx'], k['fy'], k['ppx'], k['ppy']), pose)*1000
        hand = (np.hypot(*(points[:, :2]-np.asarray(pose[:2])).T) < 90.) & (points[:, 2] > pose[2]-30.)
        return points[~hand]

    def handoff(self):
        """사진 뒤: HOME +150 mm에서 카메라를 살짝 들어 테이블 끝 칸을 보고, handoff_slots 순서로 칸 ROI에 물체(bounding
        box)가 없는 쪽으로 바구니를 옆(+-y)으로 민 뒤 앞(+x)으로 밀어 테이블 끝 모서리에 둠. 옆 밀기 끝에서 HOME +150 mm로
        돌아가지 않고 곧바로 앞 밀기 시작 위로 (높이 = 테두리 · 사진에서 잰 안 물건 꼭대기 위 handoff_clearance_mm), 마지막
        밀기 뒤에는 물러나 handoff_leave_mm만 들고 곧바로 HOME_J. 기준은 바구니 검출의 bounding box와 robot_table 끝, 손가락
        두께는 RG2 형상. 앞으로 미는 구간은 팔이 닿는 만큼만 밂."""
        c, tf = self.config, self.planner.tf
        box = basket_box(c)
        turned = abs((float(box[2])+45.) % 90.-45.)
        if turned > self.photo_setting('handoff_max_yaw_deg'):
            raise ValueError(f'basket turned {turned:.0f} deg from the table axes; not pushing it')
        table = table_mm(c)
        # 미는 동안 벽과 같은 높이에 있는 손 부분 (TCP ~ 테두리)
        finger = gripper_reach(tf, max(float(c.wall_height)-self.photo_setting('handoff_push_height_mm'), 0.)+10.)
        lift = nearest_turn(np.degrees(home_lift(tf, float(getattr(c, 'basket_search_home_z_offset_mm', 150.)))[-1]),
                            self.robot.joints())
        for joints in (lift, self.look_joints(lift)):
            if self.photo_abort.is_set():
                raise RuntimeError('canceled before moving')
            self.robot.move(joints)
        bgr, depth = self.fresh_frame()
        pose, k = self.robot.pose(), self.camera.intrinsics
        look_view = bgr, self.geometry.base_camera(pose), (k['fx'], k['fy'], k['ppx'], k['ppy'])
        points = [self.view_points(depth, pose)]
        if self.photo_view is not None and self.photo_view[0] is not None:  # 사진 자세(바구니 위)의 깊이도 함께 씀
            points.append(self.view_points(*self.photo_view))
        points = np.vstack(points)
        top = contents_top(c, box, points)
        print(f'Handoff: contents top {top:.0f} mm above the floor, rim {float(c.wall_height):.0f} mm', flush=True)
        # 모든 칸을 먼저 판정하고 시각화를 저장한 뒤 밂
        slots, plans = [], {}
        for label, side in enumerate(self.photo_setting('handoff_slots'), 1):
            slot = dict(label=label, side=side)
            legs = [push_leg(c, box, (0., {'left': 1., 'right': -1.}[side]), table, finger, top=top)]
            if not isinstance(legs[0], str):
                legs.append(push_leg(c, legs[0]['box'], (1., 0.), table, finger, top=top, leave=True))
            blocked = next((leg for leg in legs if isinstance(leg, str)), None)
            if blocked is None:
                slot.update(slot_object(c, legs[1]['box'], points), sideways_box=list(legs[0]['box']),
                            final_box=list(legs[1]['box']))
                if slot['object'] is not None:
                    blocked = f"object {slot['object']} mm in the slot ({slot['high']} of {slot['points']} depth points)"
            if blocked is None and legs[0]['poses']:
                # 옆 밀기는 지금 자세(고개 든 자세)에서 출발
                legs[0]['path'] = self.planner.push_path(legs[0]['poses'], np.radians(self.robot.joints()))
                if legs[0]['path'] is None:
                    blocked = 'no safe push path (reach, joint limits or singularity)'
            slot['status'] = blocked or 'free'
            slots.append(slot)
            if blocked is None:
                plans[label] = legs
        chosen = next((slot for slot in slots if slot['status'] == 'free'), None)
        if chosen is not None:
            legs = plans[chosen['label']]
            needed = legs[1]['moved']
            # 앞 밀기는 옆 밀기 끝 자세에서 곧바로 출발 (옆 밀기가 없으면 지금 자세), 안전한 경로가 나올 때까지 20 mm씩 줄임
            after = legs[0]['path'][1][-1][-1] if legs[0]['poses'] else np.radians(self.robot.joints())
            while legs[1]['poses']:
                legs[1]['path'] = self.planner.push_path(legs[1]['poses'], after)
                if legs[1]['path'] is not None:
                    break
                legs[1] = push_leg(c, legs[0]['box'], (1., 0.), table, finger, legs[1]['moved']-20., top=top,
                                   leave=True)
            if legs[0]['poses'] and not legs[1]['poses']:  # 옆 밀기가 마지막: 그 끝에서도 살짝만 들고 HOME_J로
                last = push_leg(c, box, legs[0]['axis'], table, finger, top=top, leave=True)
                last['path'] = self.planner.push_path(last['poses'], np.radians(self.robot.joints()))
                if last['path'] is not None:
                    legs[0] = last
            chosen.update(final_box=list(legs[1]['box']), forward_short_mm=round(needed-legs[1]['moved'], 1))
        self.record_handoff(box, points, slots, chosen, look_view)
        if chosen is None:
            raise ValueError('No free handoff slot: '+'; '.join(f"{s['label']} {s['side']}: {s['status']}"
                                                                 for s in slots))
        for leg, at in zip(legs, (box, legs[0]['box'])):
            if leg['poses']:
                scene = self.planner.scene(at=at, contents=top)  # 이 구간을 시작할 때의 바구니 자리 · 안 물건
                scene.open(.11)
                self.push(leg, scene)
        if any(leg['poses'] for leg in legs):
            self.leave_home(legs[1]['box'], next(leg for leg in legs[::-1] if leg['poses']))
        self.located = False  # 다음 주문은 새 바구니를 찾음
        self.parked = (self.parked+[[round(float(v), 1) for v in legs[1]['box'][:2]]])[-4:]
        return dict(slot=chosen['label'], side=chosen['side'], slot_depth_points=chosen['points'],
                    sideways_mm=round(legs[0]['moved'], 1), forward_mm=round(legs[1]['moved'], 1),
                    forward_short_mm=chosen['forward_short_mm'], finger_mm=round(finger, 1),
                    contents_top_mm=round(top, 1),
                    opening_mm=[round(leg['opening'], 1) for leg in legs])

    def record_handoff(self, box, points, slots, chosen, view):
        """진단 저장 실패가 바구니 옮기기를 막지 않게 분리합니다."""
        try:
            from vision_project.visualization import save_handoff_report
            files = save_handoff_report(self.config, table_mm(self.config), box, points, slots,
                                        None if chosen is None else chosen['label'], *view,
                                        order_id=self.photo_order_id)
            print(f'Handoff visualization: {files["summary"]}', flush=True)
        except Exception as error:
            print(f'Could not save handoff visualization: {error}', flush=True)

    def look_joints(self, lift):
        """HOME +150 mm에서 테이블 끝 칸을 보는 자세 (deg): 카메라가 위를 보는 쪽으로 손목(J5)을 handoff_look_deg
        (최대 30) 든 뒤, 같은 카메라 위치 · 광축에서 영상 가로가 수평이 되게 (광축 둘레 기울어짐 없음) 모델 IK. 해가 없거나
        멀면 든 자세 그대로"""
        tf = self.planner.tf
        tilt = min(30., abs(float(self.photo_setting('handoff_look_deg'))))
        tilted = max((np.radians(lift+np.r_[0., 0., 0., 0., s*tilt, 0.]) for s in (1., -1.)),
                     key=lambda q: tf.base_camera(q)[2, 2])
        camera = tf.base_camera(tilted)
        level = np.cross([0., 0., 1.], camera[:3, 2])
        if np.linalg.norm(level) < .1:
            return np.degrees(tilted)
        level *= np.sign(level @ camera[:3, 0])/np.linalg.norm(level)
        target = camera.copy()
        target[:3, 0], target[:3, 1] = level, np.cross(camera[:3, 2], level)
        for q in self.planner.solutions(target, tilted):
            if abs(q-tilted).max() < math.radians(30.):
                print(f'Handoff view: camera roll {math.degrees(math.asin(np.clip(camera[2, 0], -1., 1.))):.1f} deg '
                      'leveled', flush=True)
                return np.degrees(q)
        return np.degrees(tilted)

    def handoff_transit(self, scene, goal, label):
        """지금 관절에서 goal(rad)까지 충돌 검사한 관절 경로로 (handoff_speed)"""
        if self.photo_abort.is_set():
            raise RuntimeError('canceled before moving')
        path = self.planner.transit(scene, np.radians(self.robot.joints()), goal)
        if path is None or not self.planner.checked(scene, path):
            raise RuntimeError(f'No collision-free path {label}: {self.planner.last_contact[:1]}')
        self.planner.execute(self.robot, path, self.photo_setting('handoff_speed'))

    def push(self, leg, scene):
        """push_path로 계획한 밀기 한 구간: scene(이 구간 시작 때 바구니 자리 · 안 물건)에서 충돌 검사한 관절 경로로 밀기 시작
        위 -> RG2 opening mm 벌림 -> 내림 · 밀기 · 물러남 · 올림을 계획한 관절 경로(직선) 그대로. 컨트롤러 IK · 직선 이동을
        쓰지 않아 다른 해로 크게 도는 일이 없음. 도중 실패면 그 자리에서 곧게 들어 올리고 알림"""
        above, segments = leg['path']
        slow = self.photo_setting('handoff_push_speed')
        self.handoff_transit(scene, above, 'above the push start')
        self.gripper(leg['opening'])
        try:
            for path in segments:
                if self.photo_abort.is_set():
                    raise RuntimeError('canceled')
                self.planner.execute(self.robot, path, slow)
        except Exception:
            if not self.photo_abort.is_set():  # 취소면 멈춘 자리에 그대로 (worker가 정지를 확인)
                lift = list(self.robot.pose())
                lift[2] = leg['poses'][0][2]
                try:
                    up = self.planner.line(np.radians(self.robot.joints()), lift)
                    if up is None:
                        raise RuntimeError('no straight lift')
                    self.planner.execute(self.robot, up, slow)
                except Exception as error:
                    print(f'Handoff: lift after a failed push failed: {error}', flush=True)
            raise

    def leave_home(self, box, last):
        """마지막 밀기 뒤 (물러나 handoff_leave_mm만 든 자리)에서 곧바로 HOME_J로, 바구니는 box 자리에 벽만 둔 장면에서
        충돌 검사 (바구니에서 멀어지는 이동). 그 자리에서 경로가 없으면 위 높이까지 곧게 든 뒤 다시"""
        scene = self.planner.scene(at=box)
        scene.open(.11)
        try:
            self.handoff_transit(scene, np.radians(HOME_J), 'to HOME_J')
        except RuntimeError as error:
            if self.photo_abort.is_set() or not str(error).startswith('No collision-free path'):
                raise
            lift = list(self.robot.pose())
            lift[2] = last['poses'][0][2]
            up = self.planner.line(np.radians(self.robot.joints()), lift)
            if up is None:
                raise
            self.planner.execute(self.robot, up, self.photo_setting('handoff_push_speed'))
            self.handoff_transit(scene, np.radians(HOME_J), 'to HOME_J')

    def photo(self, request, response):
        """전체 place 뒤: 연직 상단 사진 -> /order_photo -> (handoff) 바구니를 테이블 끝 빈 칸으로 -> HOME_J.
        message의 at_home으로 이동 실패를 구분합니다."""
        with self.lock:
            response.accepted, response.message = False, ''
            info = dict(order_id=int(request.order_id), at_home=False)
            self.photo_view = None
            with self.photo_lock:
                self.photo_order_id = int(request.order_id)
                self.photo_abort.clear()
            try:
                if not self.photo_setting('photo'):
                    raise ValueError('photo disabled (place.json photo=false)')
                if self.config.center is None:
                    raise ValueError('bag center unknown')
                info['height_mm'] = self.move_above()
                bgr, depth = self.fresh_frame()
                pose = self.robot.pose()
                self.photo_view = depth, pose
                crop, how = self.bag_crop(bgr, pose, self.camera.intrinsics)
                jpeg = self.encode_photo(crop)
                message = self.CompressedImage(format='jpeg', data=jpeg)
                message.header.stamp = self.node.get_clock().now().to_msg()
                message.header.frame_id = str(int(request.order_id))
                self.photo_publisher.publish(message)
                response.accepted = True
                info.update(crop=how, bytes=len(jpeg), size=[int(crop.shape[1]), int(crop.shape[0])],
                            image=self.save_photo(jpeg))
            except Exception as error:
                info['error'] = f'photo failed: {error}'
            if self.photo_setting('handoff') and self.config.center is not None and not self.photo_abort.is_set():
                try:
                    info['handoff'] = self.handoff()
                    self.slot_publisher.publish(self.String(data=json.dumps(dict(
                        order_id=int(request.order_id), slot=int(info['handoff']['slot'])))))
                except Exception as error:
                    info['handoff_error'] = str(error)
            try:
                if self.photo_abort.is_set():  # 취소됨: 멈춘 자리에 그대로 (worker가 정지를 확인하고 옮김)
                    response.accepted = False
                    info['canceled'] = True
                else:
                    self.robot.move(HOME_J)
                    info['at_home'] = True
            except Exception as error:
                response.accepted = False
                info['robot_error'] = f'HOME_J failed: {error}'
            finally:
                with self.photo_lock:
                    self.photo_order_id = None
                    self.photo_abort.clear()
            response.message = json.dumps(info)
            print(f'Photo: {response.message}', flush=True)
        return response

    def cancel_photo(self, request, response):
        """/place/photo_cancel: 사진 동작 취소. self.lock을 잡지 않음 (photo가 잡고 있음). 플래그를 켜면 photo는 새 동작을
        시작하지 않고, 지금 동작은 move_stop으로 멈춤 (move_path가 예외로 끝남). 정지 확인은 worker가 함"""
        with self.photo_lock:
            if self.photo_order_id is None or self.photo_order_id != int(request.order_id):
                response.accepted, response.message = False, 'No active photo for this order'
                return response
            self.photo_abort.set()
            response.accepted = True
            try:
                self.robot.stop_motion()
                response.message = 'photo canceled; move_stop sent'
            except Exception as error:  # 움직이지 않을 때는 컨트롤러가 거절할 수 있음
                response.message = f'photo canceled; move_stop: {error}'
        print(f'Photo: {response.message}', flush=True)
        return response

    def bag_crop(self, bgr, pose, k):
        """봉투만 보이게 자르기 -> (BGR, 'box' | 'fixed'). 화면 전체는 보내지 않음 (어느 쪽이든 photo_max_fraction 이하).
        box: 봉투 사각형(center · size · yaw, 바닥과 테두리 wall_height)의 꼭짓점 8개 + photo_margin_mm를 영상에 투영한 범위
          (photo_max_fraction보다 크면 그 가운데 쪽만)
        fixed (투영 실패 · 화면 밖): place.json center를 투영한 점 (그것도 안 되면 영상 가운데 — view_joints는 봉투
          바로 위에서 내려다봄)을 중심으로, size 긴 변 + 여유를 basket_refine_height_mm 거리에서 본 고정 크기"""
        c = self.config
        h, w = bgr.shape[:2]
        fx, fy, cx, cy = k['fx'], k['fy'], k['ppx'], k['ppy']
        view = self.geometry.base_camera(pose)
        camera = np.linalg.inv(view)
        limit = np.array([w, h], float)*float(self.photo_setting('photo_max_fraction'))

        def pixel(point):
            q = camera[:3, :3] @ (np.asarray(point, float)/1000)+camera[:3, 3]
            if not np.all(np.isfinite(q)) or q[2] < .05:
                raise ValueError('point behind the camera')
            return np.array([q[0]/q[2]*fx+cx, q[1]/q[2]*fy+cy])
        margin = float(self.photo_setting('photo_margin_mm'))
        x, y, z = c.center
        a = math.radians(c.yaw)
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        length, width = np.asarray(c.size, float)+2*margin
        top = z+max(float(c.wall_height), 0.)
        try:
            corners = np.array([pixel([*(np.array([x, y])+su*u*length/2+sv*v*width/2), height])
                                for su in (-1, 1) for sv in (-1, 1) for height in (z, top)])
            low, high = np.maximum(corners.min(0), 0), np.minimum(corners.max(0), [w, h])
            if (high-low).min() < 32:
                raise ValueError(f'box {np.round(low).tolist()}..{np.round(high).tolist()} off-image')
            middle, half = (low+high)/2, np.minimum((high-low)/2, limit/2)  # 너무 크면 봉투 가운데 쪽만
            low, high = middle-half, middle+half
            how = 'box'
        except ValueError as error:
            print(f'Photo: bag box projection failed ({error}); fixed-size crop around the taught center', flush=True)
            try:
                middle = pixel([x, y, z])
                if not (0 <= middle[0] < w and 0 <= middle[1] < h):
                    raise ValueError('center off-image')
            except ValueError:
                middle = np.array([w/2, h/2])
            # 낮춘 연직 자세에서도 맞도록 실제 카메라 높이로 크기를 정합니다.
            half = (max(c.size)/2+margin)*np.array([fx, fy])/max(view[2, 3]*1000-z, 100.)
            half = np.minimum(half, limit/2)
            middle = np.clip(middle, half, np.array([w, h])-half)
            low, high = middle-half, middle+half
            how = 'fixed'
        (x0, y0), (x1, y1) = np.floor(low).astype(int), np.ceil(high).astype(int)
        return bgr[y0:y1, x0:x1], how

    def encode_photo(self, crop):
        """긴 변 photo_max_side 이하, JPEG photo_quality (웹이 한 번 더 줄이고 EXIF 없이 다시 인코딩)"""
        import cv2
        h, w = crop.shape[:2]
        scale = min(1., float(self.photo_setting('photo_max_side'))/max(h, w))
        if scale < 1:
            crop = cv2.resize(crop, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, int(self.photo_setting('photo_quality'))])
        if not ok:
            raise RuntimeError('JPEG encoding failed')
        return data.tobytes()

    @staticmethod
    def save_photo(jpeg):
        """확인용 images/bag_photo_last.jpg (basket_last.jpg 옆, git 제외). 실패해도 사진 전송에는 영향 없음"""
        try:
            from vision_project.visualization import image_directory
            path = image_directory('bag_photo_last.jpg')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jpeg)
            return str(path)
        except Exception:
            return 'save failed'

    def reachable(self, bag, spot, item, held=None, start=None, mode='upright'):
        """Complete checked place/return plan; prepare evaluates it from HOME_J + 150 mm, where the worker carries
        the grasped item and item execution starts. Before the grasp, assume pads
        20 mm beyond the frontal half-height center, with the RG2 pad/TCP offset.
        Actual execution uses the worker's registered/box-relative held geometry."""
        if held is None:
            held = assumed_held(item)
        return self.planner.plan(bag, spot, item, held, home_lift(self.planner.tf)[-1] if start is None else start, mode)

    def move_empty(self, joints, bag=None, abort=None):
        """abort (threading.Event, 사진 취소): 경로 계획이 끝난 뒤에도 켜져 있으면 움직이지 않음"""
        scene = self.planner.scene(bag)
        scene.open(.11)
        start, goal = np.radians(self.robot.joints()), np.radians(joints)
        self.robot.validate_model(self.planner.tf, start, self.robot.pose())
        path = self.planner.transit(scene, start, goal)
        if path is None or not self.planner.checked(scene, path):
            raise RuntimeError(f'No collision-free bag observation/home path: {self.planner.last_contact[:1]}')
        if abort is not None and abort.is_set():
            raise RuntimeError('canceled before moving')
        self.planner.execute(self.robot, path)

    def wait_rg(self, rg, timeout=5.):
        time.sleep(.5)
        deadline = self.robot.gate.clock()+timeout
        while True:
            self.robot.gate.wait()
            if not rg.status_word() & 1:
                return
            if self.robot.gate.clock() > deadline:
                raise TimeoutError('RG2 did not finish its command')
            time.sleep(.1)

    def gripper(self, width):
        """RG2 over Modbus: open to width (mm), None closes (no grip check; waits for the motion)"""
        from vision_project.onrobot import RG
        rg = RG('rg2', self.args.gripper_ip, self.args.gripper_port)
        try:
            with self.robot.gate.command():
                if width is None:
                    rg.close_gripper()
                else:
                    rg.move_gripper(int(min(rg.max_width, width*10)))
            self.wait_rg(rg)
        finally:
            rg.close_connection()

    def gripper_width(self):
        """놓기 경로를 계산하기 전에 실제 RG2 폭 (mm)을 읽습니다."""
        from vision_project.onrobot import RG
        rg = RG('rg2', self.args.gripper_ip, self.args.gripper_port)
        try:
            return float(rg.get_width_with_offset())
        finally:
            rg.close_connection()

    def release(self, item, face_width, pose=None, planned_width=None):
        """Open the RG2 over Modbus to the larger of the held product width (products.json side across the jaws)
        and the measured width (reg 275), plus the release margin: a face measured narrower than the held item would
        squeeze it instead of releasing. Opens fully if the width did not grow, and fails (still holding) if it still
        did not open."""
        from vision_project.onrobot import RG
        rg = RG('rg2', self.args.gripper_ip, self.args.gripper_port)
        try:
            held = rg.get_width_with_offset()
            target = min(rg.max_width/10, release_width(self.config, max(held, held_sides(item, face_width)[0])))
            if planned_width is not None and target > planned_width+.1 and box_mode(self.config):
                if not self.planner.hand_fits(pose, target, held):
                    raise RuntimeError('RG2 release width changed; no wall-clear opening at the release pose')
            with self.robot.gate.command():
                rg.move_gripper(int(target*10))
            self.wait_rg(rg)
            opened = rg.get_width_with_offset()
            if opened < min(held+2., target-3.):
                if pose is not None and box_mode(self.config) and not self.planner.hand_fits(pose, rg.max_width/10, opened):
                    raise RuntimeError('RG2 did not open; a full opening would contact the box walls')
                print(f'RG2 did not open to {target:.0f} mm ({held:.0f} -> {opened:.0f} mm); opening fully', flush=True)
                with self.robot.gate.command():
                    rg.open_gripper()
                self.wait_rg(rg)
                opened = rg.get_width_with_offset()
            if opened < min(held+2., target-3.):
                raise RuntimeError(f'RG2 did not open: {held:.0f} -> {opened:.0f} mm')
            print(f'RG2 released: {held:.0f} -> {opened:.0f} mm (face {face_width:.0f} mm)', flush=True)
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
    parser.add_argument('--emergency', action='store_true', help='Use the hand-monitor motion gate and pause-aware waits.')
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
