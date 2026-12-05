"""RealSense 저장 프레임의 상품별 가시 영역 정답을 사람이 그려 확정합니다."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


def read_rgb(dataset, frame):
    if frame.get('rgb_format') == 'npz_rgb':
        with np.load(Path(dataset) / frame['rgb'], allow_pickle=False) as saved:
            return saved['rgb'].copy()
    return np.asarray(Image.open(Path(dataset) / frame['rgb']).convert('RGB'))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(dataset):
    dataset = Path(dataset).resolve()
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if manifest.get('schema') != 'vision_project_scan_benchmark_v1' or not manifest.get('frames'):
        raise ValueError('A captured SCAN benchmark manifest with at least one frame is required')
    if len(manifest['frames']) > 20 or len({row['id'] for row in manifest['frames']}) != len(manifest['frames']):
        raise ValueError('Dataset must contain 1-20 uniquely identified frames')
    for row in manifest['frames']:
        if not isinstance(row['id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]+', row['id']):
            raise ValueError('Frame IDs must be safe directory names')
        for key in ('rgb', 'depth'):
            path = (dataset / row[key]).resolve()
            if not path.is_relative_to(dataset) or not path.is_file():
                raise ValueError(f'Invalid dataset path: {row[key]}')
        if digest(dataset / row['rgb']) != row['rgb_sha256']:
            raise ValueError(f'Captured RGB changed: {row["id"]}')
    return manifest


def load_truth(dataset, frame, products, shape):
    folder = Path(dataset) / Path(frame['rgb']).parent
    review = json.loads((folder / 'gt.json').read_text())
    if review.get('reviewed') is not True or review.get('rgb_sha256') != frame['rgb_sha256']:
        raise ValueError(f'{frame["id"]}: human-reviewed GT for this exact RGB is required; run annotate first')
    with np.load(folder / 'gt.npz', allow_pickle=False) as saved:
        labels = saved['labels'].copy()
    if labels.shape != tuple(shape) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f'{frame["id"]}: GT label shape/dtype does not match RGB')
    objects = review['objects']
    ids = [obj['id'] for obj in objects]
    if (any(not isinstance(index, int) or index <= 0 for index in ids) or len(ids) != len(set(ids)) or
            set(np.unique(labels)) - {0} != set(ids) or any(obj['product_id'] not in products for obj in objects)):
        raise ValueError(f'{frame["id"]}: GT instance IDs or product labels are inconsistent')
    counts = Counter(obj['product_id'] for obj in objects)
    if review['counts'] != {product: counts[product] for product in products}:
        raise ValueError(f'{frame["id"]}: reviewed counts must agree with visible GT instances')
    return labels, objects


def overlay(rgb, masks, labels):
    import cv2
    view = rgb.copy()
    for index, (mask, label) in enumerate(zip(masks, labels)):
        color = tuple(int(value) for value in np.random.default_rng(index + 13).integers(65, 240, 3))
        view[mask] = (.5 * view[mask] + .5 * np.asarray(color)).astype(np.uint8)
        y, x = np.nonzero(mask)
        if len(x):
            cv2.putText(view, label, (int(x.min()), max(15, int(y.min()))),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
    return view


def annotate(dataset):
    """Click polygon vertices; Enter=add, N/P=SKU, U=remove instance, C=copy previous, S=confirm, Q=quit."""
    import cv2
    from PIL import Image
    manifest = load_manifest(dataset)
    products = list(manifest['products'])
    previous = None
    window = 'SCAN benchmark GT | visible surfaces only'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        for frame in manifest['frames']:
            rgb = np.asarray(Image.open(Path(dataset) / frame['rgb']).convert('RGB'))
            folder = Path(dataset) / Path(frame['rgb']).parent
            labels, objects = np.zeros(rgb.shape[:2], np.uint16), []
            if (folder / 'gt.json').exists():
                labels, objects = load_truth(dataset, frame, products, rgb.shape[:2])
            vertices, selected, message = [], 0, 'Draw every visible instance; S confirms masks and counts'
            def click(event, x, y, flags, parameter):
                if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]:
                    vertices.append((x, y))
            cv2.setMouseCallback(window, click)
            while True:
                masks = [labels == obj['id'] for obj in objects]
                rendered = overlay(rgb, masks, [f'{obj["id"]}:{obj["product_id"]}' for obj in objects])
                view = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
                if vertices:
                    cv2.polylines(view, [np.asarray(vertices, np.int32)], False, (0, 255, 255), 1)
                hud = np.zeros((110, view.shape[1], 3), np.uint8)
                counts = Counter(obj['product_id'] for obj in objects)
                lines = [f'{frame["id"]} | SKU: {products[selected]} | objects={len(objects)}',
                         'Click=vertex Enter=add N/P=SKU U=undo C=copy S=confirm Q=quit',
                         ' '.join(f'{name}:{counts[name]}' for name in products[:4]),
                         ' '.join(f'{name}:{counts[name]}' for name in products[4:]), message]
                for line, text in enumerate(lines):
                    cv2.putText(hud, text, (5, 18 + line * 21), cv2.FONT_HERSHEY_SIMPLEX, .4,
                                (230, 230, 230), 1, cv2.LINE_AA)
                cv2.imshow(window, np.vstack([view, hud]))
                key = cv2.waitKey(30) & 0xff
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1 or key in (ord('q'), 27):
                    return False
                if key in (ord('n'), ord('p')):
                    selected = (selected + (1 if key == ord('n') else -1)) % len(products)
                elif key in (8, 127) and vertices:
                    vertices.pop()
                elif key in (10, 13) and len(vertices) >= 3:
                    mask = np.zeros(labels.shape, np.uint8)
                    cv2.fillPoly(mask, [np.asarray(vertices, np.int32)], 1)
                    if np.any((mask > 0) & (labels > 0)):
                        message = 'GT visible masks must not overlap; Backspace edits the polygon'
                        continue
                    if not mask.any():
                        continue
                    instance = max((obj['id'] for obj in objects), default=0) + 1
                    labels[mask > 0] = instance
                    objects.append(dict(id=instance, product_id=products[selected]))
                    vertices.clear()
                    message = 'Instance added'
                elif key == ord('u') and objects:
                    labels[labels == objects.pop()['id']] = 0
                elif key == ord('c') and previous is not None:
                    if previous[0].shape == labels.shape:
                        labels, objects = previous[0].copy(), [dict(obj) for obj in previous[1]]
                        vertices.clear()
                        message = 'Copied previous masks; review this frame before S'
                elif key == ord('s'):
                    if vertices:
                        message = 'Finish the current polygon with Enter, or remove vertices with Backspace'
                        continue
                    np.savez_compressed(folder / 'gt.npz', labels=labels)
                    write_json(folder / 'gt.json', dict(reviewed=True, rgb_sha256=frame['rgb_sha256'],
                        objects=objects, counts={name: counts[name] for name in products},
                        scope='Human-confirmed visible instance masks; fully occluded objects are not GT instances'))
                    Image.fromarray(rendered).save(folder / 'gt_overlay.png')
                    previous = labels.copy(), [dict(obj) for obj in objects]
                    print(f'Confirmed {frame["id"]}: {dict(counts)}', flush=True)
                    break
    finally:
        cv2.destroyAllWindows()
    return True
