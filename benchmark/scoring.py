"""사람이 확정한 가시 영역 마스크와 상품별 일대일 instance/pixel 평가."""
import numpy as np


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def rates(tp, fp, fn):
    return dict(tp=int(tp), fp=int(fp), fn=int(fn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn))


def pairwise_iou(predicted, truth):
    predicted, truth = np.asarray(predicted, bool), np.asarray(truth, bool)
    if predicted.ndim != 3 or truth.ndim != 3 or predicted.shape[1:] != truth.shape[1:]:
        raise ValueError('Prediction and GT masks must have shapes (N,H,W) and (M,H,W)')
    intersections = np.zeros((len(predicted), len(truth)), np.int64)
    for index, mask in enumerate(truth):
        intersections[:, index] = np.count_nonzero(predicted & mask, axis=(1, 2))
    union = predicted.sum((1, 2))[:, None] + truth.sum((1, 2))[None] - intersections
    return np.divide(intersections, union, out=np.zeros_like(intersections, float), where=union > 0)


def match_instances(predicted, scores, truth, threshold):
    """참조 benchmark와 같은 confidence 순서 매칭. 하나의 마스크는 한 물체만 검출한 것으로 셉니다."""
    overlaps = pairwise_iou(predicted, truth)
    matched, used = [], set()
    for prediction in np.argsort(-np.asarray(scores), kind='stable'):
        candidates = [index for index in range(len(truth)) if index not in used]
        if not candidates:
            break
        target = max(candidates, key=lambda index: overlaps[prediction, index])
        if overlaps[prediction, target] >= threshold:
            matched.append(dict(prediction_index=int(prediction), truth_index=target,
                                iou=float(overlaps[prediction, target])))
            used.add(target)
    return matched


def box(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else None


def evaluate(masks, product_ids, scores, gt_labels, objects, products, threshold=.5):
    masks, scores, gt_labels = np.asarray(masks, bool), np.asarray(scores, float), np.asarray(gt_labels)
    if masks.ndim != 3 or gt_labels.ndim != 2 or masks.shape[1:] != gt_labels.shape:
        raise ValueError('Prediction masks and GT labels must share the original image resolution')
    if len(masks) != len(product_ids) or scores.shape != (len(masks),) or not np.isfinite(scores).all():
        raise ValueError('Masks, finite scores and product labels must have matching lengths')
    known = set(products)
    if set(product_ids) - known or any(obj['product_id'] not in known for obj in objects):
        raise ValueError('Prediction/GT contains an unknown product ID')
    object_ids = [obj['id'] for obj in objects]
    present = set(np.unique(gt_labels)) - {0}
    if len(set(object_ids)) != len(object_ids) or present != set(object_ids):
        raise ValueError('Every GT instance must have one nonempty mask and one unique object ID')
    rows = []
    for product in products:
        indices = [index for index, label in enumerate(product_ids) if label == product]
        instances = [obj for obj in objects if obj['product_id'] == product]
        predicted = masks[indices]
        truth = np.asarray([gt_labels == obj['id'] for obj in instances], bool).reshape(-1, *gt_labels.shape)
        matches = match_instances(predicted, scores[indices], truth, threshold)
        hit = {row['truth_index'] for row in matches}
        selected = {row['prediction_index'] for row in matches}
        prediction_union = predicted.any(0)
        truth_union = truth.any(0)
        pixel_tp = int(np.count_nonzero(prediction_union & truth_union))
        pixel_fp = int(np.count_nonzero(prediction_union & ~truth_union))
        pixel_fn = int(np.count_nonzero(~prediction_union & truth_union))
        counts = rates(len(matches), len(predicted) - len(matches), len(truth) - len(matches))
        rows.append(dict(product_id=product, gt_count=len(truth), predicted_count=len(predicted), **counts,
                         count_correct=len(predicted) == len(truth),
                         masks_correct=counts['fp'] == counts['fn'] == 0,
                         pixel=rates(pixel_tp, pixel_fp, pixel_fn),
                         pixel_iou=ratio(pixel_tp, pixel_tp + pixel_fp + pixel_fn),
                         matches=[dict(prediction_index=indices[row['prediction_index']],
                                       gt_instance_id=instances[row['truth_index']]['id'], iou=row['iou'])
                                  for row in matches],
                         missed=[dict(instance_id=obj['id'], product_id=product, bbox_xyxy=box(truth[index]))
                                 for index, obj in enumerate(instances) if index not in hit],
                         false_positives=[dict(prediction_index=indices[index], bbox_xyxy=box(mask),
                                               score=float(scores[indices[index]]))
                                          for index, mask in enumerate(predicted) if index not in selected]))
    total = rates(*(sum(row[key] for row in rows) for key in ('tp', 'fp', 'fn')))
    pixel = rates(*(sum(row['pixel'][key] for row in rows) for key in ('tp', 'fp', 'fn')))
    return dict(iou_threshold=threshold, **total, pixel=pixel, products=rows,
                missed=[obj for row in rows for obj in row['missed']],
                all_counts_correct=all(row['count_correct'] for row in rows),
                all_masks_correct=all(row['masks_correct'] for row in rows))
