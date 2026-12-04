"""장치와 GUI 없이 상품 정합·바운딩 박스·배치 계획을 PNG/JSON으로 저장합니다 (base m)."""
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np

from vision_project.model_loader import model_directory, package_resource

BACKGROUND, PANEL = (18, 23, 32), (29, 36, 48)
TEXT, MUTED = (236, 239, 244), (159, 174, 192)
MEASURED, MODEL, BOX, TARGET = (230, 205, 75), (60, 176, 255), (139, 222, 106), (218, 120, 244)
EDGES = [(i, j) for i in range(8) for j in range(i+1, 8) if (i ^ j) in (1, 2, 4)]


def image_directory(kind):
    root = model_directory().parent
    if not (root/'package.xml').is_file():
        root = package_resource('mesh_grasp.json').parents[1]
    return root/'images'/kind


def slug(value):
    return re.sub(r'[^A-Za-z0-9_-]+', '-', str(value or 'unknown')).strip('-')[:96] or 'unknown'


def points(value):
    cloud = np.asarray(value if value is not None else [], float).reshape(-1, 3)
    return cloud[np.isfinite(cloud).all(1)]


def bounds_box(cloud):
    cloud = points(cloud)
    return np.array(list(product(*zip(cloud.min(0), cloud.max(0))))) if len(cloud) else np.empty((0, 3))


def text(image, message, xy, size=.5, color=TEXT):
    cv2.putText(image, str(message), xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def segment(image, a, b, color, thickness=1):
    if np.isfinite([a, b]).all():
        a, b = [tuple(np.rint(np.clip(p, -1e6, 1e6)).astype(int)) for p in (a, b)]
        visible, a, b = cv2.clipLine((0, 0, image.shape[1], image.shape[0]), a, b)
        if visible:
            cv2.line(image, a, b, color, thickness, cv2.LINE_AA)


def preview(bgr, camera, intrinsics, cloud, model, boxes, markers, path):
    from vision_project.grasp_recording import project
    if bgr is None or camera is None or intrinsics is None:
        image = np.full((360, 700, 3), PANEL, np.uint8)
        text(image, 'RGB view unavailable - geometry views remain valid', (24, 185), .5, MUTED)
        return image
    image = bgr.copy()
    for data, color in ((cloud, MEASURED), (model, MODEL)):
        pixels = project(data[::max(1, len(data)//5000)], camera, intrinsics)
        keep = (np.isfinite(pixels).all(1) & (pixels[:, 0] >= 0) & (pixels[:, 0] < image.shape[1]) &
                (pixels[:, 1] >= 0) & (pixels[:, 1] < image.shape[0]))
        xy = np.rint(pixels[keep]).astype(int)
        xy = xy[(xy[:, 0] < image.shape[1]) & (xy[:, 1] < image.shape[0])]
        layer = image.copy()
        layer[xy[:, 1], xy[:, 0]] = color
        image = cv2.addWeighted(image, .35, layer, .65, 0)
    for box, color in boxes:
        if len(box) == 8:
            pixels = project(box, camera, intrinsics)
            for i, j in EDGES:
                segment(image, pixels[i], pixels[j], color, 2)
    projected = project(path, camera, intrinsics)
    for a, b in zip(projected[:-1], projected[1:]):
        segment(image, a, b, TARGET, 2)
    for index, (label, point) in enumerate(markers):
        pixel = project([point], camera, intrinsics)[0]
        if np.isfinite(pixel).all() and (pixel >= 0).all() and (pixel < image.shape[1::-1]).all():
            xy = tuple(np.rint(pixel).astype(int))
            cv2.drawMarker(image, xy, TARGET, cv2.MARKER_CROSS, 16, 2)
            text(image, label, (xy[0]+8, xy[1]-22+index*17), .4, TARGET)
    scale = min(700/image.shape[1], 360/image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))))
    panel = np.full((360, 700, 3), PANEL, np.uint8)
    x, y = (700-resized.shape[1])//2, (360-resized.shape[0])//2
    panel[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    return panel


def geometry_views(cloud, model, boxes, markers=(), path=()):
    path = points(path)
    all_points = np.vstack([cloud, model, path]+[points(box) for box, _ in boxes]+
                           [points([point]) for _, point in markers])
    canvas = np.full((420, 1440, 3), BACKGROUND, np.uint8)
    if not len(all_points):
        text(canvas, 'No valid geometry', (28, 100))
        return canvas
    center, span = (all_points.min(0)+all_points.max(0))/2, np.ptp(all_points, axis=0)
    scale = 290/max(float(span.max()), .04)
    for column, (axes, title) in enumerate((((0, 2), 'FRONT / XZ'), ((1, 2), 'SIDE / YZ'), ((0, 1), 'TOP / XY'))):
        panel = canvas[:, column*480:(column+1)*480]
        cv2.rectangle(panel, (10, 8), (470, 408), PANEL, -1)
        text(panel, title, (28, 37), .6)
        text(panel, 'Robot base coordinates / mm', (28, 60), .4, MUTED)
        for offset in range(-2, 3):
            cv2.line(panel, (35, 245+offset*55), (445, 245+offset*55), (43, 51, 63), 1)
            cv2.line(panel, (240+offset*70, 90), (240+offset*70, 386), (43, 51, 63), 1)
        def uv(data):
            return (np.asarray(data)[:, axes]-center[list(axes)])*scale*[1, -1]+[240, 240]
        for data, color in ((model, MODEL), (cloud, MEASURED)):
            pixels = np.rint(uv(data[::max(1, len(data)//7000)])).astype(int)
            keep = (pixels[:, 0] >= 16) & (pixels[:, 0] < 464) & (pixels[:, 1] >= 80) & (pixels[:, 1] < 390)
            panel[pixels[keep, 1], pixels[keep, 0]] = color
        for box, color in boxes:
            if len(box) == 8:
                pixels = uv(box)
                for i, j in EDGES:
                    segment(panel, pixels[i], pixels[j], color, 2)
        for a, b in zip(uv(path)[:-1], uv(path)[1:]):
            segment(panel, a, b, TARGET, 2)
        for index, (label, point) in enumerate(markers):
            xy = tuple(np.rint(uv([point])[0]).astype(int))
            cv2.drawMarker(panel, xy, TARGET, cv2.MARKER_CROSS, 13, 2)
            text(panel, label, (xy[0]+8, xy[1]-22+index*17), .35, TARGET)
        bar = min(.05, 100/scale)
        end = 38+round(bar*scale)
        cv2.line(panel, (38, 387), (end, 387), TEXT, 2)
        text(panel, f'{bar*1000:.0f} mm', (38, 375), .4, MUTED)
    return canvas


def save_report(folder, title, subtitle, lines, cloud, model, boxes, markers, path, metadata,
                bgr=None, camera=None, intrinsics=None):
    from vision_project.grasp_recording import json_value
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    canvas = np.full((940, 1440, 3), BACKGROUND, np.uint8)
    text(canvas, title[:90], (24, 37), .85)
    text(canvas, subtitle[:160], (24, 66), .45, MUTED)
    canvas[85:445, 20:720] = preview(bgr, camera, intrinsics, cloud, model, boxes, markers, path)
    cv2.rectangle(canvas, (740, 85), (1420, 445), PANEL, -1)
    for i, line in enumerate(lines[:12]):
        text(canvas, str(line)[:88], (760, 112+i*27), .48, TEXT if i else BOX)
    for i, (color, caption) in enumerate(((MEASURED, 'Measured cloud'), (MODEL, 'Registered / fitted cloud'),
                                         (BOX, 'Planning bounding box'), (TARGET, 'Target / TCP path'))):
        x = 24+i*350
        cv2.circle(canvas, (x, 471), 5, color, -1)
        text(canvas, caption, (x+14, 476), .43, MUTED)
    canvas[495:915] = geometry_views(cloud, model, boxes, markers, path)
    text(canvas, 'Geometry is in the robot base frame. Planned targets do not verify the final physical landing.',
         (24, 933), .4, MUTED)
    files = {name: str((folder/f'{name}{suffix}').resolve()) for name, suffix in
             (('summary', '.png'), ('metadata', '.json'), ('geometry', '.npz'))}
    if not cv2.imwrite(files['summary'], canvas):
        raise OSError(f'Could not save visualization: {files["summary"]}')
    np.savez_compressed(files['geometry'], measured_base_m=cloud, model_base_m=model,
                        box_corners_base_m=np.asarray([box for box, _ in boxes]), tcp_path_base_m=path,
                        marker_names=np.asarray([name for name, _ in markers]),
                        marker_points_base_m=points([point for _, point in markers]))
    metadata.update(files=files, frame='robot_base', units='m', timestamp_utc=datetime.now(timezone.utc).isoformat())
    Path(files['metadata']).write_text(json.dumps(json_value(metadata), indent=2, allow_nan=False), encoding='utf-8')
    return files


def save_object_report(folder, product_id, label, prediction, registration, plan, bgr, camera, intrinsics,
                       order_id=None, stage=None):
    cloud = points(prediction.points)
    model = points(getattr(registration if registration is not None else prediction, 'completed', None))
    fit = getattr(registration if registration is not None else prediction, 'fit', {})
    accepted = registration is not None and fit.get('registration_accepted', True)
    if accepted and getattr(registration, 'mesh_parts', None):
        bounds = np.concatenate([vertices for vertices, _ in registration.mesh_parts])
        source = 'registered_mesh_base_bounds'
    else:
        bounds, source = cloud, 'measured_base_bounds'
    box = np.asarray(getattr(prediction, 'fit', {}).get('obb_corners', bounds_box(bounds)))
    center = box.mean(0) if len(box) else None
    markers = [('BBox center', center)] if center is not None else []
    if plan is not None:
        if plan.terms.get('pick_allowed', True):
            markers.append(('Grasp', plan.center))
        markers.append(('TCP' if plan.terms.get('pick_allowed', True) else 'Observation TCP', plan.tcp[:3, 3]))
    status = 'ACCEPTED' if accepted else 'REJECTED / BBOX FALLBACK' if registration is not None else 'MEASURED BBOX'
    lines = [f'Geometry: {status}', f'Instance: {label} | measured points: {len(cloud)}',
             f'Box source: {source}']
    if center is not None:
        lines += [f'Box center XYZ: {np.round(center*1000, 1).tolist()} mm',
                  f'Box size XYZ: {np.round(np.ptp(box, axis=0)*1000, 1).tolist()} mm']
    lines += [f'Asset: {fit.get("asset", "none")} | similarity: {fit.get("similarity", "n/a")}',
              f'Registration margin: {fit.get("similarity_margin", "n/a")}']
    ranking = fit.get('ranking') or []
    if ranking:
        lines += [f'RMSE: {ranking[0].get("rmse_m", 0)*1000:.2f} mm | '
                  f'inliers: {ranking[0].get("inlier_ratio", 0):.1%}']
    if plan is not None:
        lines += ['Plan: executable grasp' if plan.terms.get('pick_allowed', True) else 'Plan: observation only']
        lines += [f'TCP XYZ: {np.round(plan.tcp[:3, 3]*1000, 1).tolist()} mm',
                  f'Center source: {plan.terms.get("center_source", "planner")}']
        diagnostic = plan.terms.get('registration') or {}
        if diagnostic.get('error'):
            lines.append('Registration: '+diagnostic['error'])
    metadata = dict(product_id=product_id, order_id=order_id, label=label, stage=stage,
                    registration=fit, registration_accepted=accepted, bbox_source=source,
                    bbox_corners_base_m=box, bbox_center_base_m=center,
                    grasp_terms=plan.terms if plan is not None else None)
    return save_report(folder, f'{product_id or label} / OBJECT GEOMETRY', stage or 'grasp planning', lines,
                       cloud, model, [(box, BOX)], markers, np.empty((0, 3)), metadata, bgr, camera, intrinsics)


def save_place_report(config, request, bag, item, spot, mode, stage, plan=None, path=(), directory=None):
    floor, yaw = config.center[2]/1000, np.radians(config.yaw)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    container = np.array(list(product((-config.size[0]/2000, config.size[0]/2000),
                                     (-config.size[1]/2000, config.size[1]/2000), (0, config.wall_height/1000))))
    container = container@rotation.T+np.asarray(config.center)/1000
    boxes, markers = [(container, MUTED)], []
    target = np.empty((0, 3))
    lines = [f'Stage: {stage} | mode: {mode}', f'Product: {item.pid} | fragile: {item.fragile}',
             f'Basket XYZ: {np.round(config.center, 1).tolist()} mm',
             f'Interior: {config.size[0]:g} x {config.size[1]:g} mm | rim: {config.wall_height:g} mm']
    failures = getattr(bag, 'place_failures', {})
    if failures:
        lines.append('Candidate rejections: '+', '.join(f'{key}={count}' for key,count in failures.items()))
    if spot is not None:
        length, width = (item.width, item.length) if spot.rotated else (item.length, item.width)
        center = np.array([spot.x/1000, spot.y/1000, floor+(spot.base+item.height/2)/1000])
        target = np.array(list(product((-length/2000, length/2000), (-width/2000, width/2000),
                                       (-item.height/2000, item.height/2000))))@rotation.T+center
        boxes.append((target, BOX))
        markers.append(('Target', center))
        lines += [f'Target XY: {[round(spot.x, 1), round(spot.y, 1)]} mm',
                  f'Support Z: {config.center[2]+spot.base:.1f} mm | extra lift: {spot.lift:.1f} mm']
    if plan is not None:
        markers.append(('Release TCP', np.asarray(plan.pose[:3])/1000))
        lines += [f'Release TCP: {np.round(plan.pose[:3], 1).tolist()} mm', f'Release above support: {plan.drop:.1f} mm']
    capture = getattr(bag, 'capture', {})
    cloud = points(getattr(bag, 'visual_points', getattr(bag, 'observed', None)))
    metadata = dict(product_id=item.pid, order_id=getattr(request, 'order_id', None), stage=stage, mode=mode,
                    basket_center_base_m=np.asarray(config.center)/1000, basket_yaw_deg=config.yaw,
                    target_corners_base_m=target, support_z_m=(floor+spot.base/1000) if spot is not None else None,
                    release_pose_mm_deg=plan.pose if plan is not None else None,
                    release_drop_mm=plan.drop if plan is not None else None, physical_landing_verified=False,
                    capture_stamp_ns=capture.get('stamp_ns'), candidate_rejections=failures)
    root = Path(directory) if directory is not None else image_directory('place')
    folder = root/slug(getattr(request, 'order_id', None))/slug(item.pid)/(
        f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%fZ}_{slug(stage)}_{uuid4().hex[:6]}')
    return save_report(folder, f'{item.pid} / PLACE TARGET', f'{stage} | {mode} | planned geometry', lines,
                       cloud, np.empty((0, 3)), boxes, markers, points(path), metadata,
                       capture.get('bgr'), capture.get('base_camera'), capture.get('intrinsics'))


def save_handoff_report(config, table, box, cloud, slots, chosen, bgr=None, camera=None, intrinsics=None,
                        order_id=None, directory=None):
    """바구니 옮기기 판정 -> images/handoff/<주문>/<시각>/summary.png · metadata.json · points.npz (mm).
    왼쪽: 위에서 본 관측 점(회색 = 테이블 높이, 색 = 바닥 위 occupied_height 넘는 점, 높을수록 붉음), robot_table,
    바구니 bounding box, 칸 ROI(초록 = 비어 있음, 빨강 = 물체, 노랑 = 다른 이유로 못 씀)와 물체 bounding box, 고른 칸의
    옆 · 앞 밀기 경로와 놓을 자리(보라). 오른쪽: 고개 든 RGB에 칸 ROI · 물체 점 · 바구니를 겹친 그림과 판정 내용."""
    from vision_project.grasp_recording import json_value, project
    cloud = np.asarray(cloud, float).reshape(-1, 3)
    floor, high = float(config.center[2]), float(config.center[2])+float(config.occupied_height)
    x0, x1 = table[1][0]-900., table[1][0]+40.
    y0, y1 = table[0][1]-40., table[1][1]+40.
    top = np.full((int(x1-x0), int(y1-y0), 3), BACKGROUND, np.uint8)

    def pixel(x, y):  # +x 위, +y 왼쪽: 로봇이 그림 아래에서 앞을 보는 방향
        return int(round(y1-y)), int(round(x1-x))

    # 모든 점을 바닥 위 높이로 칠함 (-20 mm 파랑 ~ 100 mm 빨강), 물체로 센 점(occupied_height 초과)은 굵게
    u, v = np.rint(y1-cloud[:, 1]).astype(int), np.rint(x1-cloud[:, 0]).astype(int)
    raised = cloud[:, 2] > high
    heat = cv2.applyColorMap(np.clip((cloud[:, 2]-floor+20.)/120.*255., 0, 255).astype(np.uint8)[:, None],
                             cv2.COLORMAP_TURBO)[:, 0]
    for du, dv, chosen_points in ((0, 0, np.ones(len(cloud), bool)), (1, 0, raised), (0, 1, raised), (1, 1, raised)):
        uu, vv = u+du, v+dv
        ok = chosen_points & (uu >= 0) & (vv >= 0) & (uu < top.shape[1]) & (vv < top.shape[0])
        top[vv[ok], uu[ok]] = heat[ok]

    def outline(target, image, to_pixel, color, thickness=2):
        a = np.radians(target[2])
        axes = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        corners = [np.asarray(target[:2], float)+su*axes[0]*target[3]/2+sv*axes[1]*target[4]/2
                   for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        polygon = [to_pixel(*p) for p in corners]
        if all(p is not None for p in polygon):
            cv2.polylines(image, [np.array(polygon, np.int32)], True, color, thickness, cv2.LINE_AA)

    free, taken, other = (106, 222, 139), (70, 70, 235), (60, 200, 240)
    cv2.rectangle(top, pixel(table[1][0], table[1][1]), pixel(table[0][0], table[0][1]), TEXT, 1)
    outline(box, top, pixel, BOX)
    for slot in slots:
        color = free if slot['status'] == 'free' else taken if slot.get('object') else other
        if slot.get('roi'):
            rx0, ry0, rx1, ry1 = slot['roi']
            cv2.rectangle(top, pixel(rx1, ry1), pixel(rx0, ry0), color, 3 if slot['label'] == chosen else 1)
            text(top, f"{slot['label']} {slot['side']}", (pixel(rx1, ry1)[0]+4, pixel(rx1, ry1)[1]+16), .5, color)
            text(top, f"{slot.get('points', 0)} pts / {slot.get('high', 0)} high",
                 (pixel(rx1, ry1)[0]+4, pixel(rx1, ry1)[1]+34), .4, color)
        if slot.get('object'):
            ox0, oy0, ox1, oy1 = slot['object']
            cv2.rectangle(top, pixel(ox1, oy1), pixel(ox0, oy0), taken, 2)
        if slot['label'] == chosen:
            stops = [box[:2], slot['sideways_box'][:2], slot['final_box'][:2]]
            for a, b in zip(stops, stops[1:]):
                if np.hypot(*np.subtract(b, a)) > 1.:
                    cv2.arrowedLine(top, pixel(*a), pixel(*b), TARGET, 2, cv2.LINE_AA, tipLength=.08)
            outline(slot['final_box'], top, pixel, TARGET)
    text(top, 'ROBOT', (top.shape[1]//2-28, top.shape[0]-10), .5, MUTED)

    view = np.full((360, 640, 3), PANEL, np.uint8)
    if bgr is not None and camera is not None and intrinsics is not None:
        view = bgr.copy()
        k = np.asarray(intrinsics, float)

        def project_mm(x, y, z=floor):
            p = project(np.array([[x, y, z]])/1000, camera, k)[0]
            return None if not np.isfinite(p).all() else tuple(np.rint(np.clip(p, -1e5, 1e5)).astype(int))
        for slot in slots:
            if slot.get('roi'):
                rx0, ry0, rx1, ry1 = slot['roi']
                corners = [project_mm(x, y) for x, y in ((rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1))]
                color = free if slot['status'] == 'free' else taken if slot.get('object') else other
                if all(p is not None for p in corners):
                    cv2.polylines(view, [np.array(corners, np.int32)], True, color, 2, cv2.LINE_AA)
        outline(box, view, project_mm, BOX)
        dots = project(cloud[raised][::3]/1000, camera, k)
        for p in dots[np.isfinite(dots).all(1)].astype(int):
            if 0 <= p[0] < view.shape[1] and 0 <= p[1] < view.shape[0]:
                view[p[1], p[0]] = taken
    else:
        text(view, 'RGB view unavailable', (24, 185), .5, MUTED)
    view = cv2.resize(view, (640, round(view.shape[0]*640/view.shape[1])))

    lines = [f'Chosen slot: {chosen if chosen is not None else "none"}',
             f'Basket box: center {np.round(box[:2], 1).tolist()} mm, yaw {box[2]:.1f} deg, '
             f'{box[3]:.0f} x {box[4]:.0f} mm',
             f'Floor z {floor:.1f} mm, object above {high:.1f} mm (occupied_height), '
             f'min points {getattr(config, "handoff_min_points", 40)}',
             'Top view color: height above floor, -20 mm blue .. 100 mm red; thick dots = counted as object']
    for slot in slots:
        lines.append(f"{slot['label']} {slot['side']}: {slot['status']}"[:96])
        if slot.get('roi'):
            lines.append(f"   ROI {np.round(slot['roi'], 0).tolist()} mm, {slot['points']} pts, {slot['high']} high, "
                         f"height p5/p50/p95 {slot['height_mm']} mm")
    panel = np.full((max(300, 30+24*len(lines)), 640, 3), PANEL, np.uint8)
    for i, line in enumerate(lines):
        text(panel, line[:100], (12, 26+i*24), .42, TEXT if i else TARGET)
    right = np.vstack([view, panel])
    height = max(top.shape[0], right.shape[0])
    canvas = np.full((height+50, top.shape[1]+right.shape[1]+30, 3), BACKGROUND, np.uint8)
    text(canvas, 'BASKET HANDOFF / slot decision (top view: +x up, robot left = image left)', (10, 30), .6)
    canvas[50:50+top.shape[0], 10:10+top.shape[1]] = top
    canvas[50:50+right.shape[0], top.shape[1]+20:top.shape[1]+20+right.shape[1]] = right

    root = Path(directory) if directory is not None else image_directory('handoff')
    folder = root/slug(order_id)/f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%fZ}_{uuid4().hex[:6]}'
    folder.mkdir(parents=True, exist_ok=True)
    files = {name: str((folder/f'{name}{suffix}').resolve()) for name, suffix in
             (('summary', '.png'), ('metadata', '.json'), ('points', '.npz'))}
    if not cv2.imwrite(files['summary'], canvas):
        raise OSError(f'Could not save visualization: {files["summary"]}')
    np.savez_compressed(files['points'], points_base_mm=cloud)
    metadata = dict(order_id=order_id, chosen=chosen, basket_box_mm_deg=list(box), floor_mm=floor,
                    object_above_mm=high, table_bounds_mm=table, slots=slots, files=files, frame='robot_base',
                    units='mm', timestamp_utc=datetime.now(timezone.utc).isoformat())
    Path(files['metadata']).write_text(json.dumps(json_value(metadata), indent=2, allow_nan=False), encoding='utf-8')
    return files
