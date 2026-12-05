"""restock: 테이블에 눕혀 둔 상품을 가판대의 같은 상품 앞 빈자리에 진열합니다 (vision_with_ur5e sim/restock.py handover 기반).

통신은 pick_and_place와 같습니다:
  /supervisor/command (RobotCommand) command="restock", payload {"product_ids": [...]} (비우면 RESTOCK 전부)
  -> worker 액션 /restock (rokey_interfaces/PickPlace 형식 재사용: result picked = 진열한 상품, skipped/reasons, holding;
     feedback state/current/done/total/picked) -> supervisor /robot_state.

    ros2 run vision_project restock [--products cola pepsi pepero cup_ramen]   # supervisor idle 뒤 보내고 결과까지 표시
    ros2 launch vision_project restock.launch.py                                # supervisor·worker·emergency·클라이언트

worker (HOME_J에서 시작·종료, 추론 스레드가 restock_step으로 진행):
1. HOME_J -> TCP를 base Z로 150 mm 올림 (home_lift) -> base -x 50 mm, 그리퍼를 +x 쪽으로 10도 기울인 테이블 자세:
   SAM3.1 하위 범주(products.json sam3_prompts) 마스크로 상품별 개수.
2. 가판대의 같은 상품: inventory_check와 같은 상위 -> 하위 범주 탐지 (SCAN_J 상위 범주 -> 범주 시점 접근 -> 범주 영역 안
   SAM3.1 상품 프롬프트 정밀 검출, 같은 물리 개체는 하나로) -> 상품마다 y축 정렬 ROI (실측 가판대 깊이 300 mm, 앞 끝 =
   SCAN_J 선반 판 점군 +y 끝, 선반 앞면 법선 = planning.SHELF_NORMAL). 같은 상품이 선반에 없으면 판 위 빈자리 (empty_slot).
   같은 상품 앞에 자리가 없으면 맨 앞 개체를 정면에서 잡아 충돌 · 로봇 IK가 허락하는 가장 깊은 곳까지 밀어 넣음 (restock_make_room).
3. 레이블마다 그 상품을 다 정리한 뒤 다음 레이블: 테이블 자세 재촬영 -> 마스크 기반 FoundationPose 정합 (메쉬가 없거나
   정합 실패면 pick처럼 마스크 점군 상자, box_object: 스팸) -> 정합 점군 중심을
   위에서 수직으로, 패드는 중심보다 10 mm 깊게, 정합 단면 폭 - 15 mm까지 닫아 잡음 (손가락 끝 z >= 테이블 + 2 mm) ->
   들어 올림 -> HOME_J -> SCAN_J -> 같은 상품 앞 빈자리(또는 판 위 빈자리)에 세워 넣음 (손 수평, 판 위 25 mm 높이로 -y 진입, 판 위 5 mm까지
   빠르게, 그 아래는 공구 외력을 보며 이어서 내려 닿으면 멈추고 놓음) -> 빠짐. 물체는 모두 눕혀 둔 상태라고 가정합니다.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

RESTOCK = ('cola', 'pepsi', 'pepero', 'cup_ramen', 'spam_can')  # 실기 진열 대상 (스팸: 메쉬 없음 -> 마스크 점군 상자)
FLIP_UP = ('spam_can',)  # 휴리스틱: 실기에서 늘 위아래가 뒤집혀 진열되는 상품 -> 위(z)를 반대로 잡음 (앞면 · 카메라 위는 그대로)
SHELF_DEPTH = .30     # m, 실측 가판대 깊이 (앞면에서 -y로)
TABLE_CUT = .005      # m, 테이블 위 상품 점 = base z > 5 mm (테이블 면 점 제외)
FINGER_MARGIN = .002  # m, 손가락(패드) 끝 z 하한 = 테이블 윗면(base z=0) + 2 mm (닫는 목표 폭에서)
SLOT_GAP = .015       # m, 같은 상품 앞에 놓을 때 앞뒤 간격 (정합·잡기 오차로 기존 상품을 밀지 않게)
FRONT_OVERHANG = .25  # 놓은 상품 앞면이 선반 앞 끝 밖으로 나와도 되는 비율 (상품 깊이의 1/4; 3/4은 판 위)
PAD_DEPTH = .01       # m, 패드 중심 = 정합 중심에서 접근 방향으로 10 mm 더 (실기: 20 mm는 너무 깊었음)
OPEN_EXTRA = .015     # m, 그리퍼 여는 폭 = 패드 구간 단면 폭 + 15 mm (GRIPPER_MAX를 넘으면 GRIPPER_MAX로)
GRIPPER_MAX = .110    # m, RG2 최대 여는 폭 (onrobot max_width 1100)
GRIP_SQUEEZE = .015   # m, 닫는 폭 = 패드 구간 단면 폭 - 15 mm (끝까지 닫으면 빼빼로 상자가 찌그러짐; pick --grip-squeeze 방식)
INSERT = .12          # m, 선반 앞에서 들어가기 전 거리 (+y)
LIFT = .10            # m, 집은 뒤 위로 들어 올리는 높이
VIEW_BACK = .05       # m, 테이블 검출 자세: HOME_J + 150 mm에서 base -x로
VIEW_TILT = 10.       # deg, 테이블 검출 자세: 그리퍼를 +x 쪽으로 기울임 (TCP 둘레)
HOVER = .015          # m, 수평 진입 기준 높이: 상품 바닥과 판 사이
RAISE = .01           # m, 선반 앞 이동 · 수평 진입은 HOVER보다 이만큼 더 높게
CONTACT_ABOVE = .005  # m, 계산한 판 높이 위 이만큼까지는 빠르게 내리고, 그 아래는 힘을 보며 이어서 내림
PRESS = .008          # m, 닿음이 감지되지 않을 때 계산한 판 높이보다 더 내려가는 한도
CONTACT_FORCE = 3.    # N, 공구 외력 z가 내리기 직전 대비 이만큼 두 번 연속 바뀌면 판에 닿았다고 보고 멈춤
PUSH_STEP = .01       # m, 앞 개체를 밀어 넣는 깊이 탐색 간격
OUTSIDE_MARGIN = .03  # m, 선반 진입 · 후퇴 자세: 손과 잡은 상품의 가장 깊은 끝이 선반 앞 끝에서 이만큼 밖
CLEARANCE = .02       # m, 빈자리에 놓을 때 양옆 물체와의 최소 간격


def count_labels(labels):
    """[label, ...] -> {label: count}, 많은 상품부터 (같으면 이름순): 그 순서로 정리합니다."""
    counts = Counter(labels)
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def lane(copies, scene, depth=SHELF_DEPTH, side=.03, band=.01):
    """같은 상품이 놓인 가판대 줄의 y축 정렬 ROI (base, m).

    copies: 같은 상품 개체별 base 점군 [(N, 3)], scene: SCAN_J(1차 scan_pose)에서 본 가판대 base 점군.
    개체 범위 = 3~97 백분위 (마스크 경계 번짐 점 제외), 줄 x = 개체 중심 x 평균, 차 있는 앞쪽 = 개체 범위의 최대 y.
    받침 높이 = 개체 바닥 ±3 cm 안 줄 x 범위 점들의 z 히스토그램 최빈층 (선반 판 = 가장 넓은 수평면),
    앞 끝 = 그 높이 ±band 판 점의 98 백분위 y, 뒤 끝 = 앞 끝 - depth. 판 점이 없으면 None (앞 끝을 모르면 넣지 않음).
    """
    boxes = [(np.percentile(points, 3, axis=0), np.percentile(points, 97, axis=0)) for points in copies]
    x = float(np.mean([(low[0]+high[0])/2 for low, high in boxes]))
    width = float(max(high[0]-low[0] for low, high in boxes))
    guess = min(low[2] for low, _ in boxes)
    near = scene[(abs(scene[:, 0]-x) < width/2+side) & (abs(scene[:, 2]-guess) < .03)]
    if len(near) < 20:
        return None
    counts, edges = np.histogram(near[:, 2], bins=np.arange(guess-.03, guess+.0301, .004))
    support = float(edges[counts.argmax()]+.002)
    board = near[abs(near[:, 2]-support) < band]
    if len(board) < 20:
        return None
    front = float(np.percentile(board[:, 1], 98))
    return dict(x=x, width=width, support_z=support, front_y=front, back_y=front-depth,
                occupied_y=float(max(high[1] for _, high in boxes)),
                boxes=[(low.tolist(), high.tolist()) for low, high in boxes])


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


def slot_report(roi, size, gap=SLOT_GAP, overhang=FRONT_OVERHANG):
    """next_slot 판단 근거 (m): 줄 앞 끝, 차 있는 앞쪽, 새 상품 앞면이 와야 할 y, 허용 한계, 여유 (음수면 자리 없음)."""
    if roi is None:
        return None
    needed = roi['occupied_y']+gap+size[1]
    limit = roi['front_y']+overhang*size[1]
    return dict(front_y=roi['front_y'], occupied_y=roi['occupied_y'], needed_front_y=needed, limit_y=limit,
                spare=limit-needed, free_depth=roi['front_y']-roi['occupied_y'], product_depth=float(size[1]))


def draw_lanes(path, entries, scene, scale=1500.):
    """가판대를 위에서 본 진열 계획 (선반 앞 = 아래, 앞에서 본 좌우): 같은 상품 점군, 줄 ROI, 앞 끝·차 있는 앞쪽 선,
    놓을 자리 (초록: 가능, 빨강: 자리 없음 = 필요한 자리). entries: [dict(pid, roi, copies, size, note)]."""
    import cv2
    from vision_project.visualization import BACKGROUND, BOX, MEASURED, MUTED, TARGET, TEXT
    rows = [e for e in entries if e['copies'] or e['roi'] is not None]
    if not rows:
        return None
    corners = [c[:, :2] for e in rows for c in e['copies']]
    for e in rows:
        if e['roi'] is not None:
            r, d = e['roi'], e['size'][1]
            corners.append(np.array([[r['x']-r['width']/2-.03, r['back_y']], [r['x']+r['width']/2+.03, r['front_y']+d]]))
    xy = np.concatenate(corners)
    lo, hi = xy.min(0)-.05, xy.max(0)+.05
    lines = [('green: lane ROI (support board, depth 30 cm) | white: shelf front | cyan: shelf copies (3-97% box), occupied front | '
              'pink/red: planned slot (red = no slot)', MUTED)]
    for e in rows:
        report = slot_report(e['roi'], e['size'])
        lines.append((f'{e["pid"]}: {e.get("note", "")}', TEXT))
        lines.append(('  no board points at the copies\' support height' if report is None else
                      f'  x {e["roi"]["x"]*1000:.0f} mm, front y {report["front_y"]*1000:.0f}, occupied y '
                      f'{report["occupied_y"]*1000:.0f} (free {report["free_depth"]*1000:.0f}) vs product depth '
                      f'{report["product_depth"]*1000:.0f}, need front y {report["needed_front_y"]*1000:.0f} <= '
                      f'{report["limit_y"]*1000:.0f}, spare {report["spare"]*1000:.0f} mm', MUTED))
    font = cv2.FONT_HERSHEY_SIMPLEX
    plot = (np.ceil((hi-lo)*scale)).astype(int)+1
    top = 24*len(lines)+12
    width = max(plot[0], max(cv2.getTextSize(text, font, .5, 1)[0][0] for text, _ in lines)+16)
    left = (width-plot[0])//2
    image = np.full((plot[1]+top, width, 3), BACKGROUND, np.uint8)
    for k, (text, color) in enumerate(lines):
        cv2.putText(image, text, (8, 20+24*k), font, .5, color, 1, cv2.LINE_AA)

    def px(x, y):
        return int(round((hi[0]-x)*scale))+left, int(round((y-lo[1])*scale))+top

    def rect(x0, x1, y0, y1, color, thickness=2):
        cv2.rectangle(image, px(x0, y0), px(x1, y1), color, thickness)
    for e in rows:
        roi, size = e['roi'], e['size']
        if roi is not None and len(scene):
            board = scene[(abs(scene[:, 2]-roi['support_z']) < .008) & (scene[:, 0] > lo[0]) & (scene[:, 0] < hi[0]) &
                          (scene[:, 1] > lo[1]) & (scene[:, 1] < hi[1])]
            for x, y in board[::3, :2]:
                cv2.circle(image, px(x, y), 1, MUTED, -1)
        for cloud in e['copies']:
            for x, y in cloud[::4, :2]:
                cv2.circle(image, px(x, y), 1, MEASURED, -1)
        if roi is None:
            continue
        for low, high in roi['boxes']:
            rect(low[0], high[0], low[1], high[1], MEASURED, 1)
        x0, x1 = roi['x']-roi['width']/2, roi['x']+roi['width']/2
        rect(x0-.03, x1+.03, roi['back_y'], roi['front_y'], BOX)
        cv2.line(image, px(x0-.05, roi['front_y']), px(x1+.05, roi['front_y']), TEXT, 2)          # 선반 앞 끝
        cv2.line(image, px(x0-.03, roi['occupied_y']), px(x1+.03, roi['occupied_y']), MEASURED, 1)  # 차 있는 앞쪽
        y = roi['occupied_y']+SLOT_GAP+size[1]/2
        color = TARGET if slot_report(roi, size)['spare'] >= 0 else (60, 60, 255)
        rect(roi['x']-size[0]/2, roi['x']+size[0]/2, y-size[1]/2, y+size[1]/2, color, 3)
        cv2.putText(image, e['pid'], px(x0-.03, roi['back_y']-.01), font, .5, TEXT, 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    return str(path)


def draw_views(directory, stamp, views, entries, geometry):
    """가판대 시점 RGB에 줄 ROI 상자와 놓을 자리 상자를 투영해 저장합니다 (views: [(bgr, intrinsics, pose)])."""
    import cv2
    from itertools import product
    from vision_project.visualization import BOX, EDGES, MEASURED, TARGET, TEXT
    saved = []

    def box(low, high):
        return np.array(list(product(*zip(low, high))))
    for index, (bgr, intrinsics, pose) in enumerate(views):
        image = bgr.copy()
        camera = np.linalg.inv(geometry.base_camera(pose))
        fx, fy, cx, cy = intrinsics

        def project(points):
            local = np.asarray(points)@camera[:3, :3].T+camera[:3, 3]
            if (local[:, 2] <= .05).any():
                return None
            return np.rint(local[:, :2]/local[:, 2:]*[fx, fy]+[cx, cy]).astype(int)
        for e in entries:
            roi, size = e['roi'], e['size']
            if roi is None:
                continue
            z, x0, x1 = roi['support_z'], roi['x']-roi['width']/2-.03, roi['x']+roi['width']/2+.03
            y = roi['occupied_y']+SLOT_GAP+size[1]/2
            spare = slot_report(roi, size)['spare']
            shapes = [(box([x0, roi['back_y'], z], [x1, roi['front_y'], z]), BOX, e['pid'])]  # 판 위 줄 ROI (납작)
            shapes += [(box(low, high), MEASURED, '') for low, high in roi['boxes']]        # 선반 개체 범위
            shapes.append((box([roi['x']-size[0]/2, y-size[1]/2, z], [roi['x']+size[0]/2, y+size[1]/2, z+size[2]]),
                           TARGET if spare >= 0 else (60, 60, 255), 'slot' if spare >= 0 else 'no slot'))
            for corners, color, label in shapes:
                uv = project(corners)
                if uv is None:
                    continue
                for i, j in EDGES:
                    cv2.line(image, tuple(uv[i]), tuple(uv[j]), color, 2, cv2.LINE_AA)
                if label:
                    cv2.putText(image, label, tuple(uv.min(0)), cv2.FONT_HERSHEY_SIMPLEX, .6, TEXT, 2, cv2.LINE_AA)
            front = project([[x0-.03, roi['front_y'], z], [x1+.03, roi['front_y'], z]])
            if front is not None:  # 측정한 선반 앞 끝
                cv2.line(image, tuple(front[0]), tuple(front[1]), TEXT, 3, cv2.LINE_AA)
        path = Path(directory)/f'{stamp}_view{index}.jpg'
        cv2.imwrite(str(path), image)
        saved.append(str(path))
    return saved


def shelf_board(scene, camera_z):
    """SCAN_J 점군에서 가판대 판 (높이 z, 앞 끝 y): 테이블 3 cm 위 ~ 카메라 5 cm 아래(보이는 판 윗면) 수평면 중 가장 넓은 층
    (z 4 mm 히스토그램 최빈), 앞 끝 = 그 층 ±1 cm 점의 98 백분위 y. 점이 모자라면 None."""
    top = camera_z-.05
    points = scene[(scene[:, 2] > .03) & (scene[:, 2] < top)]
    if len(points) < 50:
        return None
    counts, edges = np.histogram(points[:, 2], np.arange(.03, top, .004))
    z = float(edges[counts.argmax()]+.002)
    return z, float(np.percentile(points[abs(points[:, 2]-z) < .01, 1], 98))


def empty_slot(scene, size, levels, placed=(), clearance=CLEARANCE, depth=SHELF_DEPTH):
    """같은 상품이 선반에 없을 때 판 위 빈자리 -> (상품 중심 (x, y, z), 판 z, 앞 끝 y, 양옆 여유) 또는 None.

    levels: [(판 높이 z, 앞 끝 y)]. 판 x 범위 = 판 높이 ±1 cm 점의 1~99 백분위. 막힌 곳 = 판 위 1.5 cm ~ 상품 높이 + 2 cm,
    뒤 3 cm(뒷벽)를 뺀 깊이의 점이 5 mm 칸에 3개 이상인 x, 그리고 이번에 빈자리에 놓은 상품(placed: [(x0, x1, 바닥 z)]).
    막힌 곳과 clearance, 판 끝과 1 cm 넘게 떨어진 x 중 여유가 가장 큰 곳에, 상품 앞면을 앞 끝에서 SLOT_GAP 안쪽에 둡니다.
    """
    best = None
    for z, front in levels:
        near = scene[(scene[:, 1] > front-depth) & (scene[:, 1] < front+.02)]
        board = near[abs(near[:, 2]-z) < .01]
        if len(board) < 20:
            continue
        lo, hi = np.percentile(board[:, 0], [1, 99])
        above = near[(near[:, 2] > z+.015) & (near[:, 2] < z+size[2]+.02) & (near[:, 1] > front-depth+.03)]
        edges = np.arange(lo, hi+.005, .005)
        centers = (edges[:-1]+edges[1:])/2
        blocked = np.r_[centers[np.histogram(above[:, 0], edges)[0] >= 3],
                        [x for x0, x1, bottom in placed if abs(bottom-z) < .02 for x in np.arange(x0, x1+.005, .005)]]
        for x in centers:
            room = min(np.abs(blocked-x).min()-size[0]/2-clearance if len(blocked) else np.inf,
                       min(x-lo, hi-x)-size[0]/2-.01)
            if room >= 0 and (best is None or room > best[3]):
                best = np.array([x, front-SLOT_GAP-size[1]/2, z+size[2]/2]), z, front, room
    return best


def occupy(roi, slot, size):
    """놓은 상품만큼 줄의 차 있는 앞쪽을 갱신 (다음 같은 상품은 그 앞에)."""
    roi = dict(roi)
    roi['occupied_y'] = float(slot[1]+size[1]/2)
    roi['boxes'] = roi['boxes']+[((np.asarray(slot)-np.asarray(size)/2).tolist(), (np.asarray(slot)+np.asarray(size)/2).tolist())]
    return roi


def trim_copy(points, size, margin=.01):
    """선반 개체 점군에서 마스크 번짐 · 시점 간 어긋남으로 시선을 따라 뒤(위)로 끌린 점을 뺌 (진열 자세 size: x 폭, y 깊이,
    z 높이): 앞면(97 백분위 y)에서 상품 깊이 + margin, x 중앙값 ± 폭/2 + margin, 바닥(3 백분위 z)에서 높이 + margin 안만.
    남는 점이 30개 미만이면 그대로."""
    front, x, bottom = np.percentile(points[:, 1], 97), np.median(points[:, 0]), np.percentile(points[:, 2], 3)
    keep = (points[:, 1] > front-size[1]-margin) & (abs(points[:, 0]-x) < size[0]/2+margin) & \
        (points[:, 2] < bottom+size[2]+margin)
    return points[keep] if keep.sum() >= 30 else points


def outside_pose(tcp, front, deepest=None, insert=INSERT, margin=OUTSIDE_MARGIN):
    """선반 밖 자세: tcp에서 +y로 insert 이상, 그리고 손(TCP)과 잡은 상품의 가장 깊은(-y) 끝(deepest, tcp 자세 기준 y)이 선반
    앞 끝(front) + margin보다 밖이 될 때까지. 안쪽 깊이로 바로 관절 이동하면 다른 물체와 부딪히므로, 여기까지만 관절 이동하고
    선반 안은 수평 직선으로 드나듦."""
    out = tcp.copy()
    deepest = tcp[1, 3] if deepest is None else min(tcp[1, 3], deepest)
    out[1, 3] = max(tcp[1, 3]+insert, tcp[1, 3]+front+margin-deepest)
    return out


def front_grasp(low, high, size, support):
    """선반에 서 있는 상품(개체 범위 low/high, 진열 크기 size)을 정면(+y)에서 수평으로 잡는 TCP와 여는 · 닫는 폭 (m).
    패드 중심 = (개체 x 중심, 앞면 - 깊이/2, 바닥 + 높이/2), 손 x = 위 (카메라 위, pick 정면 진입과 같은 손 자세), 닫는 방향 = base x,
    접근 = -y, TCP = 패드 중심 - 그 폭의 패드 오프셋 (planning.fingers)."""
    from vision_project.planning import fingers
    _, _, _, gaps, (_, pad_low, pad_high) = fingers()
    order = np.argsort(gaps)
    contact = float(np.clip(size[0], gaps.min(), gaps.max()))
    offset = float((np.interp(contact, gaps[order], pad_low[order])+np.interp(contact, gaps[order], pad_high[order]))/2)
    approach = np.array([0., -1., 0.])
    tcp = np.eye(4)
    tcp[:3, :3] = np.column_stack(([0., 0., 1.], [-1., 0., 0.], approach))
    tcp[:3, 3] = np.array([(low[0]+high[0])/2, high[1]-size[1]/2, support+size[2]/2])-offset*approach
    return tcp, min(size[0]+OPEN_EXTRA, GRIPPER_MAX), max(0., size[0]-GRIP_SQUEEZE)


def push_depth(roi, index, size, scene, tcp, view=None, step=PUSH_STEP, gap=SLOT_GAP, wall=.03):
    """줄의 index 개체를 정면에서 잡아 -y로 밀 수 있는 가장 깊은 거리 (m, 로봇 IK 제외).
    물체 한계: 그 뒤의 같은 상품 개체 앞면, 그 x 띠(상품 폭 + 손가락 15 mm씩) · 판 위 1.5 cm ~ 상품 높이의 SCAN_J 점, 판 뒤 끝 + wall
    중 가장 앞 - gap (SCAN_J 점은 1 cm 조각에 10점 이상인 곳만). 손 한계: 경로를 step 간격으로 따라 손 고정부(planning.hand_cores
    구)가 그 개체 자신을 뺀 SCAN_J 점 3개 이상과 HAND_GAP 안으로 들어가기 직전까지. 개체 뒷면 = 앞면 - 상품 깊이 (보이는 점은 대개 앞면뿐).
    view (SCAN_J base<-카메라, (fx, fy, cx, cy), (높이, 너비)): 그 개체 실루엣(상자 투영 + 4 px) 안에 비치면서 개체보다 뒤인 점은
    가려져 믿을 수 없는 점(가장자리 번짐 · 시선 줄무늬)으로 보고 뺌. 개체 위로 보이는 뒤 물체는 실루엣 밖이라 남음."""
    from scipy.spatial import cKDTree
    from vision_project.planning import HAND_GAP, hand_cores
    low, high = (np.asarray(b) for b in roi['boxes'][index])
    z, back, x = roi['support_z'], high[1]-size[1], (low[0]+high[0])/2
    if view is not None and len(scene):
        import cv2
        from itertools import product
        camera, (fx, fy, cx, cy), shape = view
        inverse = np.linalg.inv(camera)

        def pixels(points):
            local = points@inverse[:3, :3].T+inverse[:3, 3]
            return np.rint(local[:, :2]/np.maximum(local[:, 2:], 1e-6)*[fx, fy]+[cx, cy]).astype(np.int32)
        corners = np.array(list(product((x-size[0]/2, x+size[0]/2), (back, high[1]), (z, z+size[2]))))
        silhouette = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(silhouette, cv2.convexHull(pixels(corners)), 1)
        silhouette = cv2.dilate(silhouette, np.ones((9, 9), np.uint8))
        uv = pixels(scene)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
        inside[inside] = silhouette[uv[inside, 1], uv[inside, 0]] > 0
        scene = scene[~(inside & (scene[:, 1] < back))]
    band = scene[(abs(scene[:, 0]-x) < size[0]/2+.015) & (scene[:, 2] > z+.015) & (scene[:, 2] < z+size[2]) &
                 (scene[:, 1] < back-.005), 1]
    edges = np.arange(band.min(), band.max()+.02, .01) if len(band) else np.zeros(1)
    solid = edges[1:][np.histogram(band, edges)[0] >= 10] if len(band) else []  # 1 cm 조각에 10점 이상 = 물체 (번짐 줄무늬 제외)
    behind = [h[1] for i, (_, h) in enumerate(roi['boxes']) if i != index and h[1] < back]
    depth = back-gap-max([roi['back_y']+wall, *solid, *behind])
    own = (abs(scene[:, 0]-x) < size[0]/2+.01) & (scene[:, 1] > back-.01) & (scene[:, 1] < high[1]+.01) & \
        (scene[:, 2] > z+.005)
    if depth < step or own.all():
        return max(depth, 0.)
    tree, (centers, radii) = cKDTree(scene[~own]), hand_cores()
    free = 0.
    for shift in np.arange(step, depth+1e-9, step):
        world = centers@tcp[:3, :3].T+tcp[:3, 3]-[0., shift, 0.]
        if (tree.query_ball_point(world, radii+HAND_GAP, return_length=True) >= 3).any():  # 드문 번짐 점은 무시
            break
        free = shift
    return free


def top_grasp(model_points, up=None, floor=FINGER_MARGIN, band=.012, depth=PAD_DEPTH):
    """정합 점군 중심을 위에서 수직으로 잡는 TCP(rg2_pinch, base<-TCP 4x4, m), 여는 폭, 닫는 폭 (m).

    닫는 방향 = 누운 상품(up: 상품 z = FoundationPose 자세의 위, base)이면 z에 수직인 수평 방향 (세워 넣을 때 z가 위로 섬;
    그 폭이 GRIPPER_MAX - 5 mm보다 넓으면 아래 방식), 아니면 점군 xy의 좁은 폭 방향. 폭 = 패드 구간(닫는 방향에 수직으로
    +-band) 단면의 폭. grasp.py 정면 진입처럼 패드 중심 = 정합 중심 + depth (접근 방향, 아래로 10 mm), TCP = 패드 중심 -
    그 폭에서의 패드 오프셋 (planning.fingers). 바닥 마진은 TCP가 아니라 실제 손가락 끝에: RG2 손가락은 호를 그려 벌릴수록
    끝이 올라가므로 (TCP = 다 닫았을 때의 끝), 닫는 목표 폭(단면 폭 - GRIP_SQUEEZE, 가장 낮아질 때)에서 패드 끝의 z가 floor보다
    낮으면 그만큼만 올립니다 (누운 빼빼로: TCP는 테이블 아래 가상점이어도 손가락은 2 mm 위).
    여는 폭 = 단면 폭 + OPEN_EXTRA (GRIPPER_MAX까지), 닫는 폭 = 단면 폭 - GRIP_SQUEEZE.
    """
    from vision_project.planning import fingers
    points = np.asarray(model_points, float)
    center = (points.min(0)+points.max(0))/2
    flat = points[:, :2]-center[:2]
    _, _, axes = np.linalg.svd(flat, full_matrices=False)
    approach = np.array([0., 0., -1.])

    def section_width(closing):
        across = flat@np.cross(closing, approach)[:2]
        section = flat[abs(across) < band]
        return float(np.ptp((section if len(section) > 8 else flat)@closing[:2]))
    closing = np.r_[axes[1], 0.]
    if up is not None and np.linalg.norm(up[:2]) > .5:  # 누운 상품: 상품 z에 수직으로 닫음
        lying = np.r_[-up[1], up[0], 0.]/np.linalg.norm(up[:2])
        closing = lying if section_width(lying) <= GRIPPER_MAX-.005 else closing
    rotation = np.column_stack((np.cross(closing, approach), closing, approach))
    width = section_width(closing)
    _, _, _, gaps, (_, low, high) = fingers()
    order = np.argsort(gaps)
    contact = float(np.clip(width, gaps.min(), gaps.max()))
    pad_offset = float((np.interp(contact, gaps[order], low[order])+np.interp(contact, gaps[order], high[order]))/2)
    pads = center+depth*approach
    pinch = np.eye(4)
    pinch[:3, :3], pinch[:3, 3] = rotation, pads-pad_offset*approach
    close = float(np.clip(width-GRIP_SQUEEZE, gaps.min(), gaps.max()))
    tip = pinch[2, 3]-np.interp(close, gaps[order], high[order])  # 닫는 목표 폭에서 손가락 끝의 base z
    if tip < floor:
        pinch[2, 3] += floor-tip  # 손가락 끝이 바닥에서 2 mm 위보다 깊게는 내려가지 않음
    return pinch, min(width+OPEN_EXTRA, GRIPPER_MAX), max(0., width-GRIP_SQUEEZE)


def box_object(points):
    """FoundationPose 정합이 없을 때 (메쉬 없음 · 정합 실패, pick의 axis_box 대체와 같은 방식): 테이블에 누운 상품의 마스크
    점군(윗면 · 옆면)을 테이블(z=0)까지 내린 상자로 봄 (축마다 2~98 백분위) -> (상자 점, base<-상품 자세, 크기 (x, y, z), m).
    진열 자세(놓을 때 손이 수평 -y): 앞(y) = 지금 윗면, x(닫는 방향) = 바닥의 두 축 중 그리퍼로 잡을 수 있는(GRIPPER_MAX
    - 5 mm 이하) 가장 넓은 축, 위(z) = 나머지 바닥 축 (긴 축을 잡을 수 있으면 짧은 축이 위: 더 넓은 바닥으로 섬).
    위 부호는 restock_one의 카메라 위 규칙이 집기 쪽을 뒤집어 맞춤."""
    from itertools import product
    flat = points[:, :2]
    _, _, axes = np.linalg.svd(flat-flat.mean(0), full_matrices=False)
    extents = np.ptp(np.percentile(flat@axes.T, (2, 98), axis=0), axis=0)
    k = 1 if extents[0] <= GRIPPER_MAX-.005 else 0  # 긴 축을 잡을 수 있으면 짧은 축이 위
    up, front = np.r_[axes[k], 0.], np.array([0., 0., 1.])
    rotation = np.column_stack((np.cross(front, up), front, up))
    low, high = np.percentile(points@rotation, (2, 98), axis=0)
    low[1], high[1] = 0., np.percentile(points[:, 2], 98)  # 앞(y) = base z: 테이블부터 윗면까지
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, rotation@((low+high)/2)
    size = high-low
    corners = np.array(list(product(*[np.linspace(-.5, .5, 5)]*3)))*size
    return corners@rotation.T+pose[:3, 3], pose, size


def release_pinch(pinch, object_pose, slot, rotational):
    """선반 자리에 세워 넣을 때의 집기 점 자세: 진열 자세(상품 위 = +z, 앞면 = +y)에서 손이 수평으로 -y(선반 안쪽)를 향하게.

    잡은 손과 상품의 관계(inv(pinch) @ object_pose)를 그대로 두고, 캔은 축 둘레 회전을 자유롭게, 상자는 앞뒤 180도 대칭
    둘 중 손 진입이 -y에 더 가까운 쪽을 고릅니다. 손이 -y에서 25도 넘게 벗어나면 None. 상품 바닥 = 계산한 판 높이.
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
        target[:3, :3], target[:3, 3] = rotation, np.asarray(slot)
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
        self.restock = dict(ids=wanted, queue=[], lanes={}, total=0, measured=False, views=[], scene=[], placed=[],
                            copies={}, scene_cloud=np.empty((0, 3)), stamp=time.strftime('%Y%m%d_%H%M%S'))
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
        """그 상품 메쉬만으로 마스크 기반 FoundationPose 정합 -> 결과 (model_points, object_pose, asset, fit), 메쉬가 없으면 None."""
        rgb, depth, intrinsics, pose = view
        pipeline = self.engine.pipeline
        meshes = [key for key, entry in pipeline.config['objects'].items() if pid in entry['products']]
        if not meshes:
            return None
        everything, pipeline.assets = pipeline.assets, [asset for asset in pipeline.assets if asset.key in meshes]
        try:
            camera = self.pipeline.geometry.base_camera(pose)
            pipeline.processor.camera = camera[:3, 3]
            pipeline.view, pipeline.depths = (rgb, mask, intrinsics, camera), [depth]
            return pipeline(points)
        finally:
            pipeline.assets = everything

    def restock_size(self, pid):
        """진열 자세 크기 (x 폭, y 깊이, z 높이, m) = 그 상품 메쉬의 표준 좌표계 범위, 메쉬가 없으면 선반 개체 상자, 없으면 None."""
        pipeline = self.engine.pipeline
        asset = next((a for a in pipeline.assets if pid in pipeline.config['objects'][a.key]['products']), None)
        if asset is not None:
            return np.ptp(np.asarray(asset.points), axis=0)
        roi = self.restock['lanes'].get(pid)
        return np.max([np.subtract(high, low) for low, high in roi['boxes']], axis=0) if roi and roi['boxes'] else None

    def restock_images(self, name, pids, size=None, rois=None):
        """images/restock/<시각>_<name>: 위에서 본 진열 계획과 가판대 시점 투영, 판단 근거 로그."""
        from vision_project.visualization import image_directory
        task = self.restock
        try:  # 시각화 실패로 진열을 멈추지 않음
            entries = []
            for pid in pids:
                roi = (rois or task['lanes']).get(pid)
                item_size = size if size is not None else self.restock_size(pid)
                if item_size is None:
                    continue
                report = slot_report(roi, item_size)
                note = 'no lane' if report is None else ('slot ok' if report['spare'] >= 0 else 'no slot')
                entries.append(dict(pid=pid, roi=roi, copies=task['copies'].get(pid, []), size=item_size, note=note))
                if report is not None:
                    print(f'Restock lane {pid}: x {roi["x"]*1000:.0f}, support z {roi["support_z"]*1000:.0f}, '
                          f'front y {report["front_y"]*1000:.0f}, occupied y {report["occupied_y"]*1000:.0f}, '
                          f'needed front y {report["needed_front_y"]*1000:.0f} <= limit {report["limit_y"]*1000:.0f} mm '
                          f'(spare {report["spare"]*1000:.0f} mm, {note})', flush=True)
            directory = image_directory('restock')
            stamp = f'{task["stamp"]}_{name}'
            plan = draw_lanes(directory/f'{stamp}_top.png', entries, task['scene_cloud'])
            views = draw_views(directory, stamp, task['views'], entries, self.pipeline.geometry)
            print(f'Restock images: {plan}, {len(views)} shelf view(s) in {directory}', flush=True)
        except Exception as error:
            print(f'Restock images failed: {error!r}', flush=True)

    def restock_empty(self, pid, size):
        """같은 상품이 선반에 없을 때 판 위 빈자리 -> (자리, 그림용 ROI) 또는 (None, None). 판 높이 · 앞 끝은 다른 상품 줄에서,
        줄이 하나도 없으면 SCAN_J 점군의 판 (카메라보다 아래 수평면 중 가장 넓은 층)에서 정합니다."""
        task = self.restock
        scene = task['scene_cloud']
        levels = [(roi['support_z'], roi['front_y']) for roi in task['lanes'].values() if roi]
        if not levels and len(scene):
            board = shelf_board(scene, task.get('scan_camera_z', 1.))
            levels = [board] if board is not None else []
        found = empty_slot(scene, size, levels, task['placed'])
        if found is None:
            print(f'Restock {pid}: no empty shelf space (levels {np.round(np.array(levels)*1000).tolist()} mm)', flush=True)
            return None, None
        slot, z, front, room = found
        print(f'Restock {pid}: not on the shelf; empty space x {slot[0]*1000:.0f} mm at board z {z*1000:.0f}, '
              f'side room {room*1000:.0f} mm, slot {np.round(slot*1000).tolist()} mm', flush=True)
        roi = dict(x=float(slot[0]), width=float(size[0]), support_z=z, front_y=front, back_y=front-SHELF_DEPTH,
                   occupied_y=float(slot[1]-size[1]/2-SLOT_GAP), boxes=[])
        return slot, roi

    def outside_validator(self, front):
        """범주 접근 자세(관절, rad) 검사: 손(TCP와 planning.hand_cores 구)의 가장 깊은 -y 끝이 가판대 앞 끝 + OUTSIDE_MARGIN 밖."""
        from vision_project.planning import hand_cores
        centers, radii = hand_cores()
        tf = self.engine.tf

        def outside(q):
            tcp = tf.base_tcp(q)
            hand = centers@tcp[:3, :3].T+tcp[:3, 3]
            return min(tcp[1, 3], float((hand[:, 1]-radii).min())) >= front+OUTSIDE_MARGIN
        return outside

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

    def move_table_view(self, straight=False):
        """테이블 물체 검출 · 정합 자세: HOME_J에서 TCP를 base Z로 150 mm 올린 자세(home_lift)에서 base -x로 VIEW_BACK,
        그리퍼를 TCP 기준 +x 쪽으로 VIEW_TILT도 기울임 (펜던트 조그처럼 TCP 둘레 회전). straight: HOME_J에서 곧게 올린 뒤
        옮김, 아니면 지금 자리에서 바로 (컨트롤러 IK 관절 이동)."""
        from vision_project.robot import home_lift
        path = home_lift(self.engine.tf)
        if straight:
            self.robot.move(np.degrees(path[0]))
            self.robot.move_path(path[1:])
        view = self.engine.tf.base_tcp(path[-1])
        view[0, 3] -= VIEW_BACK
        view[:3, :3] = Rotation.from_euler('y', -VIEW_TILT, degrees=True).as_matrix()@view[:3, :3]  # 접근축이 +x 쪽으로
        self.move_tcp(view, line=False)

    def move_tcp(self, pinch, line=True, speed=1.):
        """pinch(4x4 base, m)로 이동. line: 지금 관절에서 모델 IK로 5 mm 간격 직선 관절 경로를 만들어 관절 스플라인으로
        (pick · place와 같은 실행 방식; 컨트롤러 move_line은 응답 시간 초과가 나서 쓰지 않음). 아니면 컨트롤러 IK 관절 이동."""
        if not line:
            return self.robot.move_pose(self.engine.tf.controller_pose(pinch))
        path = self.line_path(pinch)
        if path is None:
            raise RuntimeError(f'No straight joint path to TCP {np.round(pinch[:3, 3]*1000, 1).tolist()} mm')
        self.robot.move_path(path, speed)

    def lower_until_contact(self, contact):
        """contact(상품 바닥이 계산한 판 높이에 닿는 집기 자세) CONTACT_ABOVE 위까지 2배 속도로 내린 뒤, contact보다 PRESS 아래까지
        0.5배 속도로 멈추지 않고 내리면서 공구 외력 z(aux_control/get_tool_force, base)를 계속 읽어, 내리기 직전 대비
        CONTACT_FORCE 넘게 두 번 연속 바뀌면 그 자리에서 정지 -> 멈춘 높이의 집기 자세 (계획한 자세, z만 실측)."""
        request = self.robot.srv.GetToolForce.Request(ref=0)

        def force_z():
            return float(self.robot.call('aux_control/get_tool_force', request).tool_force[2])
        start, bottom = contact.copy(), contact.copy()
        start[2, 3] += CONTACT_ABOVE
        bottom[2, 3] -= PRESS
        self.move_tcp(start, speed=2.)
        path = self.line_path(bottom)
        if path is None:
            raise RuntimeError(f'No straight joint path to TCP {np.round(bottom[:3, 3]*1000, 1).tolist()} mm')
        baseline = float(np.mean([force_z() for _ in range(3)]))
        future, hits, change = self.robot.start_spline(path, .5), 0, 0.
        while not future.done():
            change = force_z()-baseline
            hits = hits+1 if abs(change) >= CONTACT_FORCE else 0
            if hits >= 2:
                self.robot.stop_motion()
                break
            time.sleep(.01)
        deadline = time.monotonic()+10.
        while not future.done() and time.monotonic() < deadline:
            time.sleep(.01)
        try:
            self.robot.finish_spline(future)
        except RuntimeError:  # 닿아서 멈춘 경우: 관절 목표 전에 섰다는 오류는 정상
            if hits < 2:
                raise
        stopped = contact.copy()
        stopped[2, 3] = self.engine.tf.base_tcp(np.radians(self.robot.joints()))[2, 3]
        print(f'Restock release: bottom {(stopped[2, 3]-contact[2, 3])*1000:+.0f} mm from the planned board height, '
              f'tool force z change {change:+.1f} N ({"contact" if hits >= 2 else "no contact"})', flush=True)
        return stopped

    def line_path(self, pinch):
        """지금 관절에서 pinch까지 모델 IK 5 mm 간격 직선 관절 경로 (rad), 한 걸음 0.3 rad 넘거나 수렴하지 않으면 None."""
        from vision_project.robot import solve_ik
        tf = self.engine.tf
        path = [np.radians(self.robot.joints())]
        start = tf.base_tcp(path[0])[:3, 3]
        steps = min(max(2, int(np.ceil(np.linalg.norm(pinch[:3, 3]-start)/.005))), 99)  # 스플라인 100점 한도
        for fraction in np.linspace(0, 1, steps+1)[1:]:
            q, ok = solve_ik(tf.model, tf.data, tf.site, path[-1], start+fraction*(pinch[:3, 3]-start), pinch[:3, :3],
                             iters=100)
            if not ok or abs(q-path[-1]).max() > .3:
                return None
            path.append(q)
        return np.array(path)

    def restock_make_room(self, job, pid, size):
        """같은 상품 줄 앞에 자리가 없을 때: 맨 앞 개체를 정면에서 잡아 살짝 들고, 물체 · 손 충돌(push_depth)과 로봇 직선
        IK가 허락하는 가장 깊은 곳까지 밀어 넣고 내려놓음. 그만큼 밀어도 새 상품 자리가 안 생기면 밀지 않음.
        -> 자리가 생겼으면 True (같은 상품을 다시 촬영부터), 아니면 False (줄이 찬 것으로 봄)."""
        task = self.restock
        roi, scene = task['lanes'][pid], task['scene_cloud']
        index = int(np.argmax([high[1] for _, high in roi['boxes']]))
        low, high = (np.asarray(b) for b in roi['boxes'][index])
        tcp, opened, closed = front_grasp(low, high, size, roi['support_z'])
        view = None
        if task['views']:  # 첫 사진 = SCAN_J: 그 시점에서 개체 뒤에 가려진 점을 뺌
            bgr, intrinsics, pose = task['views'][0]
            view = self.pipeline.geometry.base_camera(pose), intrinsics, bgr.shape[:2]
        depth = push_depth(roi, index, size, scene, tcp, view)

        def moved(d):
            boxes = [b if i != index else ((low-[0., d, 0.]).tolist(), (high-[0., d, 0.]).tolist())
                     for i, b in enumerate(roi['boxes'])]
            return dict(roi, boxes=boxes, occupied_y=float(max(h[1] for _, h in boxes)))
        print(f'Restock {pid}: no slot in front; front copy {index} at y {high[1]*1000:.0f} mm can go '
              f'{depth*1000:.0f} mm deeper (objects behind, hand vs SCAN_J points)', flush=True)
        if depth < PUSH_STEP or next_slot(moved(depth), size) is None:
            return False
        self.restock_feedback(job, 'making_room')
        self.robot.gate.set_phase('place', int(job.goal.order_id))
        outside = outside_pose(tcp, roi['front_y'], high[1]-size[1])
        lifted = tcp.copy(); lifted[2, 3] += HOVER/2
        self.grip(opened*1000)
        self.move_tcp(outside, line=False)
        self.move_tcp(tcp, speed=1.5)  # 앞 개체 쪽으로 수평 진입
        self.grip(closed*1000, hold=True)
        self.move_tcp(lifted)
        target = lifted
        while depth >= PUSH_STEP:  # 직선 IK가 되는 가장 깊은 곳
            candidate = lifted.copy(); candidate[1, 3] -= depth
            path = self.line_path(candidate)
            if path is not None:
                self.robot.move_path(path, .75)  # 밀어 넣기
                target = candidate
                break
            depth -= PUSH_STEP
        else:
            depth = 0.
        down = target.copy()
        down[2, 3] -= HOVER/2
        self.move_tcp(down)
        self.robot.gate.set_phase('place', int(job.goal.order_id))  # grip(hold)이 바꾼 carrying -> 놓기
        self.grip(opened*1000, hold=False)
        self.move_tcp(outside_pose(down, roi['front_y']), speed=3.75)  # 놓은 뒤 선반 밖까지 후퇴 (빈 손)
        # 민 개체: 줄 상자 · 점군을 옮기고, SCAN_J 점군에서 옛 자리를 지움 (다음 판단에서 빈 곳)
        stale = (abs(scene[:, 0]-(low[0]+high[0])/2) < size[0]/2+.01) & (scene[:, 1] > high[1]-size[1]-.01) & \
            (scene[:, 1] < high[1]+.01) & (scene[:, 2] > roi['support_z']+.005)
        task['scene_cloud'] = scene[~stale]
        if index < len(task['copies'].get(pid, [])):
            task['copies'][pid][index] = task['copies'][pid][index]-[0., depth, 0.]
        task['lanes'][pid] = moved(depth)
        print(f'Restock {pid}: pushed the front copy {depth*1000:.0f} mm deeper', flush=True)
        return next_slot(task['lanes'][pid], size) is not None

    def restock_shelf(self, job, frame):
        """가판대 탐지 단계: inventory_step을 진행하며 SCAN_J 선반 점군(앞 끝 · 판 높이용)과 시점 사진을 모으고,
        끝나면 범주 시점에서 찾은 같은 상품 점군으로 상품별 ROI를 만듭니다."""
        task = self.restock
        if self.state in ('inventory_scan', 'inventory_count') and self.source.stamp_ns >= self.fresh_after_ns:
            depth, intrinsics, pose = frame[1], self.camera_intrinsics(), self.robot.pose()
            if not task['scene']:  # 첫 정착 프레임 = SCAN_J (1차 scan_pose): 가판대 앞 끝은 이 시점으로만 정함
                from vision_project.planning import voxelize
                cloud = self.pipeline.geometry.mask_to_base(depth, depth > 0, intrinsics, pose)
                task['scene'].append(voxelize(cloud, .005))
                task['scan_camera_z'] = float(self.pipeline.geometry.base_camera(pose)[2, 3])
                board = shelf_board(task['scene'][0], task['scan_camera_z'])
                if board is not None:  # 2차 검출(범주 접근) 자세도 손이 가판대 앞 끝 밖인 것만
                    self.inventory_approach = self.outside_validator(board[1])
                    print(f'Restock: category approaches keep the hand {OUTSIDE_MARGIN*1000:.0f} mm outside the shelf '
                          f'front y {board[1]*1000:.0f} mm', flush=True)
            task['views'].append((frame[0].copy(), intrinsics, pose))  # 진열 계획 시각화용 (SCAN_J + 범주 시점)
        overlay, status = self.inventory_step(frame)
        if self.state != 'inventory_done':
            return overlay, status
        copies = {}
        for row in self.inventory_objects.objects:
            if row['winner'] is not None:
                # 첫 점군은 SCAN_J 상위 범주 마스크(먼 시점, 이웃과 붙을 수 있음): 접근 시점 점군이 있으면 그것만 씀
                clouds = row['clouds'][1:] if len(row['clouds']) > 1 else row['clouds']
                copies.setdefault(row['winner']['item'], []).append(np.concatenate(clouds))
        for pid, clouds in copies.items():  # 시선을 따라 뒤로 끌린 점을 상품 크기로 잘라냄 (메쉬 있는 상품)
            size = self.restock_size(pid)
            if size is not None:
                copies[pid] = [trim_copy(cloud, size) for cloud in clouds]
        scene = np.concatenate(task['scene']) if task['scene'] else np.empty((0, 3))
        task['lanes'] = {pid: lane(copies[pid], scene) for pid in dict.fromkeys(task['queue']) if pid in copies}
        task['copies'], task['scene_cloud'] = copies, scene
        print(f'Restock shelf lanes: {sorted(pid for pid, roi in task["lanes"].items() if roi)} '
              f'(shelf copies {dict((pid, len(c)) for pid, c in copies.items())}; '
              f'not on the shelf: {sorted(set(task["queue"])-set(copies))})', flush=True)
        self.restock_images('plan', list(task['lanes']))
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
            self.move_table_view(straight=True)
            self.settle_after_motion('restock_count')
            return bgr, 'Restock: table view; waiting for a fresh settled frame'
        if self.state == 'restock_next':
            job.cancel = job.cancel or job.handle.is_cancel_requested  # 취소는 상품 사이에서만
            if job.cancel or not task['queue']:
                return bgr, self.complete(job, success=not job.cancel, canceled=job.cancel,
                                          message='canceled' if job.cancel else 'restock complete')
            pid = task['queue'][0]
            if pid in task['lanes'] and task['lanes'][pid] is None:  # 줄이 찼거나 판을 못 잼 (없는 상품은 빈자리로)
                return bgr, self.restock_skip(job, 'no free slot in the same product lane')
            self.restock_feedback(job, 'picking')
            self.robot.gate.set_phase('pick', int(job.goal.order_id))
            self.move_table_view()
            self.settle_after_motion('restock_pick')
            return bgr, f'Restock {pid}: table view'
        view = self.restock_frame(frame)
        if view is None:
            return bgr, 'Waiting for a fresh settled RGB-D frame'
        if self.state == 'restock_count':
            table = self.restock_detect(view, lambda points: points[:, 2] > TABLE_CUT)
            counts = count_labels([pid for pid, _, _ in table])
            task['queue'] = [pid for pid, count in counts.items() for _ in range(count)]
            task['total'] = len(task['queue'])
            print(f'Restock table counts: {counts}', flush=True)
            self.restock_feedback(job, 'scanning_shelf')
            task['scene'], task['views'] = [], []
            self.start_inventory(list(counts))  # inventory_check의 상위 -> 하위 범주 탐지를 그대로 씀
            return bgr, f'Restock table: {counts}'
        if self.state == 'restock_pick':
            return bgr, self.restock_one(job, view)
        return bgr, f'Restock: unknown state {self.state}'

    def restock_one(self, job, view):
        """테이블의 다음 상품 하나를 잡아 같은 상품 앞 빈자리 (선반에 같은 상품이 없으면 판 위 빈자리)에 세워 넣습니다.
        앞에 자리가 없으면 먼저 맨 앞 개체를 밀어 넣고 같은 상품을 다시 촬영부터 진행합니다."""
        task = self.restock
        pid = task['queue'][0]
        items = [item for item in self.restock_detect(view, lambda points: points[:, 2] > TABLE_CUT)
                 if item[0] == pid]
        if not items:
            return self.restock_skip(job, 'not found on the table')
        _, mask, points = min(items, key=lambda item: np.linalg.norm(item[2].mean(0)[:2]))
        result = self.restock_register(view, pid, mask, points)
        if result is not None and result.fit.get('registration_accepted', False):
            model_points, object_pose = result.model_points, result.object_pose
            size = np.ptp(np.asarray(result.asset.points), axis=0)  # 진열 자세 크기 (표준 좌표계)
            rotational = result.asset.shape_class == 'rotational'
        else:  # 메쉬가 없거나(스팸) 정합 실패: pick처럼 마스크 점군 상자로 잡고 넣음
            from vision_project.grasp import main_surface
            _, depth, intrinsics, pose = view
            cloud = self.pipeline.geometry.mask_to_base(depth, main_surface(depth, mask & np.isfinite(depth) & (depth > 0)),
                                                        intrinsics, pose)
            cloud = cloud[cloud[:, 2] > TABLE_CUT] if len(cloud) else cloud
            model_points, object_pose, size = box_object(cloud if len(cloud) >= 30 else points)
            rotational = False
            print(f'Restock {pid}: {"no mesh" if result is None else "registration not accepted"}; '
                  f'box from the mask cloud {np.round(size*1000).tolist()} mm (width, depth, height when shelved)',
                  flush=True)
        if pid not in task['lanes']:  # 선반에 같은 상품이 없음: 판 위 빈자리에
            slot, roi = self.restock_empty(pid, size)
            if slot is None:
                return self.restock_skip(job, 'no empty space on the shelf')
            self.restock_images(f'empty_{pid}', [pid], size, {pid: roi})
        else:
            slot = next_slot(task['lanes'][pid], size)
        if slot is None and pid in task['lanes'] and self.restock_make_room(job, pid, size):
            self.state = 'restock_next'  # 같은 상품을 다시 촬영 · 정합부터 (앞에 자리가 생김)
            return f'{pid}: pushed the front copy deeper; retrying'
        if slot is None:
            self.restock_images(f'noslot_{pid}', [pid], size)
            task['lanes'][pid] = None  # 같은 상품 줄이 찼음: 남은 같은 상품은 건너뜀
            return self.restock_skip(job, 'no free slot in front of the same product')
        if pid in FLIP_UP:  # 앞(y)은 두고 위(z) · x를 반대로: 카메라 위 규칙이 집기를 180도 돌려 반대쪽 끝이 위로 서게 놓음
            object_pose = object_pose.copy()
            object_pose[:3, [0, 2]] *= -1
        pinch, width, close = top_grasp(model_points, object_pose[:3, 2])  # 상품 z에 수직으로 닫음
        # 위에서 잡기는 접근축 둘레 180도가 같은 집기: 카메라 쪽(집기 점 좌표계에서 접근축에 수직인 카메라 위치)이 상품 위
        # (표준 +z)를 향하는 쪽을 골라, 세워 넣을 때 카메라가 위에 오게 함 (손목이 뒤집힌 채 넣지 않음)
        side = self.engine.tf.tcp_camera[:3, 3]*[1., 1., 0.]
        if (pinch[:3, :3]@side)@object_pose[:3, 2] < 0:
            pinch[:3, :2] *= -1
        release = release_pinch(pinch, object_pose, slot, rotational)
        if release is None:
            return self.restock_skip(job, 'no level shelf entry for this grasp')
        print(f'Restock {pid}: grasp {np.round(pinch[:3, 3]*1000, 1).tolist()} mm, open {width*1000:.0f} mm, '
              f'close {close*1000:.0f} mm, '
              f'slot {np.round(slot*1000, 1).tolist()} mm', flush=True)
        above = pinch.copy(); above[2, 3] += LIFT
        hover = release.copy(); hover[2, 3] += HOVER+RAISE  # 판 위 HOVER + RAISE 높이로 수평 진입
        front = (task['lanes'][pid] if pid in task['lanes'] else roi)['front_y']
        outside = outside_pose(hover, front, slot[1]-size[1]/2)  # 손 · 상품이 선반 앞 끝 밖인 곳까지만 관절 이동
        self.grip(width*1000)
        self.move_tcp(above, line=False)
        self.move_tcp(pinch, speed=1.5)
        self.grip(close*1000, hold=True)  # 정합 폭 - 15 mm까지만 닫음; 여기부터 실패하면 holding
        self.move_tcp(above, speed=1.5)
        from vision_project.robot import HOME_J, SCAN_J
        self.robot.move(HOME_J)  # 집은 뒤 HOME_J -> SCAN_J를 거쳐 선반으로
        self.robot.move(SCAN_J)
        self.restock_feedback(job, 'placing')
        self.robot.gate.set_phase('place', int(job.goal.order_id))
        self.move_tcp(outside, line=False)
        self.move_tcp(hover, speed=1.5)  # 수평 진입
        down = self.lower_until_contact(release)  # 힘을 보며 내려 판에 닿으면 멈추고 놓음
        self.grip(width*1000, hold=False)
        self.move_tcp(outside_pose(down, front), speed=3.75)  # 놓은 뒤 선반 밖까지 후퇴 (빈 손)
        if pid in task['lanes']:
            task['lanes'][pid] = occupy(task['lanes'][pid], slot, size)
        else:  # 빈자리에 놓은 것: 다음 빈자리 탐색에서 막힌 곳
            task['placed'].append((slot[0]-size[0]/2, slot[0]+size[0]/2, slot[2]-size[2]/2))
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
