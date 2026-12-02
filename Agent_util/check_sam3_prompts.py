"""Raw SAM3.1 detections (count, scores, mask pixels) of instruction prompts on the saved scan RGB.

    ~/miniconda3/envs/ur_vision/bin/python Agent_util/check_sam3_prompts.py [--rgb PATH] [--confidence .5] prompt ...
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.sam3.runtime import Sam3Detector  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--rgb', type=Path, default=ROOT / 'pointcloud/m0609/sam3/categories.rgb.png')
parser.add_argument('--confidence', type=float, default=.5)
parser.add_argument('--low', type=float, default=.1, help='Also report detections above this lower threshold.')
parser.add_argument('--save', type=Path, help='Directory for one overlay per prompt (masks above --confidence).')
parser.add_argument('prompts', nargs='+')
args = parser.parse_args()
rgb = cv2.cvtColor(cv2.imread(str(args.rgb)), cv2.COLOR_BGR2RGB)
detector = Sam3Detector(confidence=args.low)
for prompt in args.prompts:
    result = detector.detect(rgb, [prompt])
    kept = result.scores > args.confidence
    print(f'{prompt!r:32} > {args.confidence}: {kept.sum()} | > {args.low}: {len(result.scores)} '
          f'scores {np.round(np.sort(result.scores)[::-1], 2).tolist()} '
          f'areas {[int(m.sum()) for m in result.masks[np.argsort(-result.scores)]]}', flush=True)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for mask, box, score in zip(result.masks[kept], result.boxes[kept], result.scores[kept]):
            overlay[mask] = overlay[mask] * .5 + np.array((0, 255, 0)) * .5
            cv2.putText(overlay, f'{score:.2f}', (int(box[0]), int(box[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, .5,
                        (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(args.save / (prompt.replace(' ', '_') + '.jpg')), overlay)
