"""재고 확인 흐름 (worker의 inventory_check 액션): SCAN_J에서 화면 전체를 SAM3.1로 한 번 검출해 상품마다 개수를 셉니다.

상품마다 resource/products.json의 sam3_prompts로 한 번에 질의하고, 겹치는 검출(IoU >= SAME)은 점수가 높은 상품의
개체 하나로 셉니다. 상위 범주 · CLIP · 범주 시점 접근 · 2차 검출은 쓰지 않습니다. 결과는 액션 결과와
카테고리 지도 옆 inventory.json($ROS_HOME/vision_project/<model>/)으로 냅니다. HOME_J 복귀는 worker가 합니다.
"""
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np

from vision_project.perception import DetectionResult, boxes_of, empty_payload
from vision_project.robot import SCAN_J

SAME = .5  # 같은 개체로 보는 검출 IoU


def iou(a, b):
    return (a & b).sum()/max((a | b).sum(), 1)


class InventoryCheck:
    """Worker mixin: inventory_start(SCAN_J 이동) -> inventory_count(검출 · 계수) -> inventory_done."""

    def start_inventory(self, product_ids):
        self.items = {pid: row for pid, row in self.products.items() if not product_ids or pid in product_ids}
        self.counts, self.state = None, 'inventory_start'

    def inventory_step(self, frame):
        bgr, depth = frame
        if self.state == 'inventory_start':
            self.publish(bgr, empty_payload('moving_scan'))
            self.robot.move(SCAN_J)
            self.settle_after_motion('inventory_count')
            return bgr, 'Inventory: moving to the scan pose'
        if self.source.stamp_ns < self.fresh_after_ns:
            return bgr, 'Waiting for a fresh settled RGB-D frame'
        pose, intrinsics = self.robot.pose(), self.camera_intrinsics()
        names, prompts, owners = list(self.items), [], []
        for k, name in enumerate(names):
            for prompt in self.items[name]['sam3_prompts']:
                prompts.append(prompt)
                owners.append(k)
        raw = self.pipeline.foreground(self.pipeline.segmenter.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), prompts),
                                       depth, intrinsics, pose)
        kept = []
        for i in np.argsort(-raw.scores, kind='stable'):  # 겹치면 점수가 높은 상품의 개체 하나
            if all(iou(raw.masks[i], raw.masks[j]) < SAME for j in kept):
                kept.append(int(i))
        owner = [names[owners[raw.prompts[i]]] for i in kept]
        counted = Counter(owner)
        self.counts = {name: counted[name] for name in names}
        instances = []
        for i, name in zip(kept, owner):
            points = self.pipeline.geometry.mask_to_base(depth, raw.masks[i], intrinsics, pose)
            instances.append(dict(item=name, score=round(float(raw.scores[i]), 4),
                                  position_base_m=np.median(points, 0).round(4).tolist() if len(points) else None))
        report = Path(self.args.category_map).with_name('inventory.json')
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(dict(stamp_unix=time.time(), model=self.args.model, counts=self.counts,
                                          instances=instances), indent=2, ensure_ascii=False)+'\n')
        masks = raw.masks[kept].reshape(-1, *depth.shape)
        result = DetectionResult(masks, boxes_of(masks), np.array([names.index(n) for n in owner], int),
                                 [f'{n} {raw.scores[i]:.2f}' for i, n in zip(kept, owner)],
                                 np.array([np.median(depth[m & (depth > 0)]) if (m & (depth > 0)).any() else 0.
                                           for m in masks]), raw.scores[kept], 'inventory')
        self.status = 'Inventory: ' + ', '.join(f'{n} {c}' for n, c in self.counts.items())
        self.publish(self.pipeline.render(bgr, result), dict(empty_payload('inventory_done'), counts=self.counts))
        print(f'{self.status} (details {report})', flush=True)
        self.state = 'inventory_done'
        return bgr, self.status
