"""재고 확인: resource/inventory.json의 품목을 선반에서 셉니다 (vision_with_ur5e vision/inventory.py 로직).

home -> scan pose -> 선택한 모델의 상위 범주 스캔 (detection --scan과 같은 지도) -> 품목이 있는 관측된 범주마다
scan pose를 거쳐 그 범주의 관측 개체를 모두 담는 controller IK 시점으로 접근(robot.approach) -> 범주의 3D 영역에서
2차 검출(DetectionPipeline.fine; 영역은 사방 MARGIN, scan 카메라 수평 방향으로 REAR만큼 넓혀 뒤쪽 복제품 포함) ->
범주의 품목마다 instruction으로 선택한 개체 수가 그 품목의 개수:
  sam2/fastsam  DINO 세부 그룹의 평균 CLIP 이미지 임베딩과 품목 prompts 평균 텍스트 임베딩의 cosine,
                --min-score 이상이고 최고 그룹 대비 --margin 이내 (2차 선택과 같은 규칙)
  sam3          품목 sam3_prompts의 영역 내 native 검출; 겹치는 검출(IoU >= SAME)은 한 개체
두 품목이 고른 개체는 점수가 높은 품목으로 셉니다. 결과(count null: 도달 가능한 시점 없음)와 개체별 상세는
카테고리 지도 옆 inventory.json($ROS_HOME/vision_project/<model>/)과 inventory_check/result 토픽으로 냅니다.
instruction 입력(터미널·/vision_project/instruction) 또는 /inventory_check 요청이 오면 scan pose부터 다시 셉니다.

    ros2 run vision_project inventory_check [--model sam3] [--headless]
"""
from collections import Counter
import json
from pathlib import Path
from queue import Empty
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String
from std_srvs.srv import Trigger

from vision_project.detection import GraspDetector
from vision_project.model_loader import package_resource
from vision_project.perception import DetectionResult, boxes_of, create_parser, empty_payload
from vision_project.robot import HOME_J, SCAN_J

MARGIN = .06  # m: 계수 영역을 사방으로 넓힘 (grasp .03) — 옆으로 비켜 선 뒤쪽 복제품
REAR = .30    # m: scan 카메라의 수평 방향(선반 안쪽)으로 영역을 늘림
SAME = .5     # 같은 개체로 보는 SAM3 검출 IoU


def load_items(path, catalog):
    """재고 품목: 각 품목의 category는 상위 범주 label이어야 함."""
    items = json.loads(Path(path).read_text())
    labels = [category['label'] for category in catalog['categories']]
    unknown = {name: item.get('category') for name, item in items.items() if item.get('category') not in labels}
    if unknown:
        raise ValueError(f'{path}: unknown upper category {unknown}; use one of {labels}')
    return items


def iou(a, b):
    return (a & b).sum()/max((a | b).sum(), 1)


class InventoryCheck(GraspDetector):
    """start -> scan -> (visit -> count) x 범주 -> done. 모든 이동은 추론 스레드 하나가 수행."""

    def __init__(self, args):
        super().__init__(args)
        self.items = load_items(args.inventory_file, self.pipeline.hierarchy.catalog)
        self.report = Path(args.category_map).with_name('inventory.json')
        self.result_publisher = self.node.create_publisher(String, 'inventory_check/result', 1)
        self.services.append(self.node.create_service(
            Trigger, 'inventory_check', lambda request, response: self.queue('inventory', response),
            callback_group=self.callback_group))
        self.visits, self.views, self.text_centers, self.visited = [], [], {}, False
        self.status = 'Inventory: starting'

    def queue(self, command, response):
        if command not in ('scan', 'inventory'):  # home_pose 등 다른 이동 요청은 받지 않음
            response.success, response.message = False, f'{command} is disabled in inventory_check'
            return response
        self.commands.put(command)
        response.success, response.message = True, 'inventory check queued'
        return response

    def set_instruction(self, text):
        if text:  # 입력된 줄은 대상이 아니라 재확인 요청
            self.commands.put('inventory')

    def process(self, frame):
        bgr, depth = frame
        try:
            try:
                while True:
                    self.commands.get_nowait()
                    self.state = 'rescan' if self.state != 'start' else 'start'
            except Empty:
                pass
            if self.state in ('start', 'rescan'):
                if self.state == 'start':
                    self.publish(bgr, empty_payload('moving_home'))
                    self.robot.move(HOME_J)
                self.publish(bgr, empty_payload('moving_scan'))
                self.robot.move(SCAN_J)
                self.settle_after_motion('scan')
                return bgr, 'Inventory: moving to the scan pose'
            if self.state in ('done', 'error'):
                return bgr, self.status
            if self.source.stamp_ns < self.fresh_after_ns:
                return bgr, 'Waiting for a fresh settled RGB-D frame'
            pose, intrinsics = self.robot.pose(), self.camera_intrinsics()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if self.state == 'scan':
                result = self.pipeline.scan(rgb, depth, intrinsics, pose)
                self.prepare(pose)
                self.publish(self.pipeline.render(bgr, result),
                             dict(self.pipeline.payload(result, depth, intrinsics, pose), state='inventory_scan'))
                self.state = 'visit'
            if self.state == 'visit':
                return self.next_view(bgr)
            return self.count(bgr, rgb, depth, intrinsics, pose)
        except Exception as error:
            self.state, self.status = 'error', f'Inventory check failed: {error}'
            self.publish(bgr, dict(empty_payload('inventory_error'), error=str(error)))
            print(self.status, flush=True)
            return bgr, self.status

    def prepare(self, pose):
        """scan 지도에서 품목이 있는 범주마다 방문 계획(범주 개체 점, 시점용 모서리, 계수 영역)을 만듦."""
        hierarchy = self.pipeline.hierarchy
        self.items, self.text_centers = load_items(self.args.inventory_file, hierarchy.catalog), {}  # 확인 사이 수정 반영
        camera = self.pipeline.geometry.base_camera(pose)
        away = camera[:3, 2]*(1, 1, 0)  # 뒤쪽 복제품은 같은 높이에 서 있음
        away = away/np.linalg.norm(away) if np.linalg.norm(away) > 1e-3 else camera[:3, 2]
        self.visits, self.views, self.visited = [], [], False
        for row in json.loads(hierarchy.path.read_text())['categories']:
            names = [name for name, item in self.items.items() if item['category'] == row['label']]
            if not names:
                continue
            visit = dict(category=row['label'], id=row['id'], items=names, status='not observed', instances=[])
            self.visits.append(visit)
            if not row['observed']:
                print(f'Inventory: {row["label"]} not observed at the scan pose; {", ".join(names)} counted 0',
                      flush=True)
                continue
            low, high = np.percentile(hierarchy.location(row['id']), (2, 98), axis=0)
            region = low-MARGIN+np.minimum(away*REAR, 0), high+MARGIN+np.maximum(away*REAR, 0)
            self.views.append((visit, hierarchy.location(row['id'], fit=True), region))
        print(f'Inventory: {len(self.views)} category view(s) to visit: '
              + ', '.join(visit['category'] for visit, *_ in self.views), flush=True)

    def next_view(self, bgr):
        """scan pose를 거쳐 다음 범주 시점으로; 마지막 뒤에는 scan pose로 돌아와 결과를 씀."""
        if self.visited:
            self.robot.move(SCAN_J)  # 모든 범주 시점은 scan pose에서 계획
        if not self.views:
            return self.finish(bgr)
        self.visit, corners, self.pipeline.region = self.views.pop(0)
        self.pipeline.parent, self.visited = self.visit['id'], True
        self.publish(bgr, dict(empty_payload('approaching_category'), category=self.visit['category']))
        try:
            distance = self.robot.approach(corners, self.camera_intrinsics(), self.pipeline.geometry)
        except RuntimeError as error:
            self.visit['status'] = 'unreachable'
            print(f'Inventory: {self.visit["category"]} unreachable ({error}); '
                  f'{", ".join(self.visit["items"])} left uncounted', flush=True)
            return bgr, f'Inventory: {self.visit["category"]} unreachable'
        self.visit.update(status='visited', distance_m=float(distance))
        print(f'Inventory: approached {self.visit["category"]} ({distance:.2f} m) for '
              f'{", ".join(self.visit["items"])}', flush=True)
        self.settle_after_motion('count')
        return bgr, f'Inventory: approached {self.visit["category"]}'

    def count(self, bgr, rgb, depth, intrinsics, pose):
        """방문한 범주 영역의 2차 검출 후 품목별 instruction 선택 수를 셈 (두 품목이 고르면 높은 점수 쪽)."""
        visit, names = self.visit, self.visit['items']
        if self.args.model == 'sam3':
            masks, scores = self.sam3_scores(rgb, depth, intrinsics, pose, names)
            picked = scores > 0
        else:
            self.pipeline.instruction = None  # 영역의 모든 개체와 DINO 세부 그룹
            result = self.pipeline.fine(rgb, depth, intrinsics, pose)
            masks = result.masks
            scores, picked = self.clip_scores(rgb, result, names)
        best = np.where(picked, scores, -np.inf).argmax(1) if len(masks) else np.empty(0, int)
        for k, mask in enumerate(masks):
            name = names[best[k]] if picked[k].any() else None
            points = self.pipeline.geometry.mask_to_base(depth, mask, intrinsics, pose)
            visit['instances'].append(dict(
                item=name, counted=name is not None, score=None if name is None else float(scores[k, best[k]]),
                selected_by=[n for n, hit in zip(names, picked[k]) if hit],
                scores=dict(zip(names, np.round(scores[k], 4).tolist())),
                position_base_m=np.median(points, axis=0).round(4).tolist() if len(points) else None))
        counted = Counter(row['item'] for row in visit['instances'] if row['counted'])
        visit.update(status='counted', counts={name: counted[name] for name in names})
        print(f'Inventory {visit["category"]}: ' + ', '.join(f'"{name}" -> {counted[name]}' for name in names)
              + f' ({len(masks)} object(s) in the region, {len(masks)-sum(counted.values())} selected by no item)',
              flush=True)
        shown = np.flatnonzero(picked.any(1)) if len(masks) else np.empty(0, int)
        valid = [mask & (depth > 0) for mask in masks[shown]]
        result = DetectionResult(masks[shown], boxes_of(masks[shown]), best[shown],
                                 [f'{names[best[k]]} {scores[k, best[k]]:.2f}' for k in shown],
                                 np.array([np.median(depth[m]) if m.any() else 0. for m in valid]),
                                 scores[shown, best[shown]] if len(shown) else np.empty(0), 'inventory')
        self.publish(self.pipeline.render(bgr, result),
                     dict(self.pipeline.payload(result, depth, intrinsics, pose), state='inventory_counted',
                          category=visit['category'], counts=visit['counts']))
        self.state = 'visit'
        return bgr, f'Inventory {visit["category"]}: ' + ', '.join(f'{n} {counted[n]}' for n in names)

    def sam3_scores(self, rgb, depth, intrinsics, pose, names):
        """품목 sam3_prompts마다 영역 2차 검출 -> 겹치는 검출(IoU >= SAME)을 한 개체로 묶은 (masks, 품목별 최고 점수)."""
        found = []
        for k, name in enumerate(names):
            item = self.items[name]
            for prompt in item.get('sam3_prompts', item['prompts']):
                self.pipeline.instruction = prompt  # fine()의 SAM3 ROI 질의 (같은 crop의 인코딩은 재사용)
                result = self.pipeline.fine(rgb, depth, intrinsics, pose)
                found += [(float(score), k, mask) for mask, score in zip(result.masks, result.scores)]
        self.pipeline.instruction = None
        objects, scores = [], []
        for score, k, mask in sorted(found, key=lambda row: -row[0]):
            overlap = [iou(mask, other) for other in objects]
            if not overlap or max(overlap) < SAME:
                objects.append(mask)
                scores.append(np.zeros(len(names)))
                index = -1
            else:
                index = int(np.argmax(overlap))
            scores[index][k] = max(scores[index][k], score)
        return (np.array(objects, bool).reshape(-1, *depth.shape),
                np.array(scores).reshape(-1, len(names)))

    def clip_scores(self, rgb, result, names):
        """품목마다 DINO 그룹 평균 CLIP 이미지 임베딩과 품목 prompts 평균 텍스트 임베딩의 cosine, 선택 여부."""
        scores = np.zeros((len(result.masks), len(names)))
        if not len(result.masks):
            return scores, scores > 0
        selector = self.pipeline.selector
        images = selector.embed(rgb, result.masks, result.boxes)
        for k, name in enumerate(names):
            if name not in self.text_centers:
                center = selector.encode_texts(self.items[name]['prompts']).mean(0)
                self.text_centers[name] = center/np.linalg.norm(center)
            for group in np.unique(result.groups):
                hit = result.groups == group
                center = images[hit].mean(0)
                scores[hit, k] = center@self.text_centers[name]/np.linalg.norm(center)
        picked = (scores >= self.args.min_score) & (scores >= scores.max(0)-self.args.margin)
        return scores, picked

    def finish(self, bgr):
        """품목별 개수(null: 도달 못 한 범주)와 개체별 상세를 저장·발행."""
        counts = {name: 0 for name in self.items}
        for visit in self.visits:
            for name in visit['items']:
                counts[name] = None if visit['status'] == 'unreachable' else visit.get('counts', {}).get(name, 0)
        stamp = time.time()
        self.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.report.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(stamp_unix=stamp, model=self.args.model,
                                             items_file=str(self.args.inventory_file), counts=counts,
                                             visits=self.visits), indent=2, ensure_ascii=False)+'\n')
        temporary.replace(self.report)
        self.result_publisher.publish(String(data=json.dumps(dict(stamp_unix=stamp, counts=counts))))
        width = max(map(len, counts), default=0)
        print(f'Inventory counts (details {self.report}):\n'
              + '\n'.join(f'  {name:<{width}}  {"-" if count is None else count}' for name, count in counts.items()),
              flush=True)
        self.state = 'done'
        self.status = 'Inventory: ' + ', '.join(f'{n} {"-" if c is None else c}' for n, c in counts.items())
        self.publish(bgr, dict(empty_payload('inventory_done'), counts=counts))
        return bgr, self.status


def main():
    parser = create_parser()
    parser.description = 'Inventory check: count resource/inventory.json items in every observed upper category.'
    parser.add_argument('--inventory-file', type=Path, default=package_resource('inventory.json'),
                        help='Items to count: name -> upper category label, CLIP prompts, SAM3 prompts.')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    args.scan, args.grasp, args.pick, args.instruction = True, False, False, None
    rclpy.init()
    try:
        InventoryCheck(args).run()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
