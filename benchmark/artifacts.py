"""모델/step별 원본 마스크·라벨·시각화 저장. 저장 작업은 추론 타이머 밖에서 실행합니다."""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from annotations import overlay, write_json
from scoring import box


LAYOUT = 'model_steps_v2'


def dataset_directory(output, config):
    dataset = Path(config['dataset'])
    return dataset if dataset.is_absolute() else (Path(output) / dataset).resolve()


def dataset_reference(dataset, output):
    try:
        return str(Path(dataset).resolve().relative_to(Path(output).resolve()))
    except ValueError:
        return str(Path(dataset).resolve())


def model_directory(output, model, config):
    return Path(output) if config.get('model_subdirectory') is False else Path(output) / model


def step_directory(output, model, frame, step, config):
    # 이전 results/<model>/<frame_id> 형식의 데이터도 그대로 재평가할 수 있습니다.
    name = f'step_{step:03d}' if config.get('layout') == LAYOUT else frame['id']
    return model_directory(output, model, config) / name


def save_step(destination, rgb, masks, product_ids, scores, frame, model, step, products, source_rgb):
    masks, scores = np.asarray(masks, bool), np.asarray(scores, float)
    if (masks.shape != (len(product_ids), *rgb.shape[:2]) or scores.shape != (len(product_ids),) or
            not np.isfinite(scores).all() or any(label not in products for label in product_ids)):
        raise ValueError('Mask arrays, product labels and finite scores must agree with RGB/catalog')
    if len(masks) > 65535:
        raise ValueError('16-bit instance PNG supports at most 65535 instances per step')
    destination = Path(destination)
    destination.mkdir()
    (destination / 'masks').mkdir()
    ids = np.arange(1, len(masks) + 1, dtype=np.uint16)
    np.savez_compressed(destination / 'masks.npz', masks=masks, scores=scores,
                        product_ids=np.asarray(product_ids, dtype=str), instance_ids=ids)
    instance_map = np.zeros(rgb.shape[:2], np.uint16)
    for index in np.argsort(-scores, kind='stable'):
        instance_map[masks[index] & (instance_map == 0)] = ids[index]
    Image.fromarray(instance_map).save(destination / 'instance_map.png')
    instances = []
    for index, (mask, product, score) in enumerate(zip(masks, product_ids, scores)):
        mask_file = f'masks/mask_{index + 1:04d}.png'
        Image.fromarray(mask.astype(np.uint8) * 255).save(destination / mask_file)
        instances.append(dict(instance_id=index + 1, mask_index=index, product_id=product,
            label=products[product].get('name', product), score=float(score),
            bbox_xyxy=box(mask), area_pixels=int(mask.sum()),
            preview_pixels=int(np.count_nonzero(instance_map == index + 1)), mask_file=mask_file))
    labels = dict(schema='scan_step_labels_v1', model=model, step=step, frame_id=frame['id'],
        rgb_file=Path(os.path.relpath(Path(source_rgb).resolve(), destination.resolve())).as_posix(),
        rgb_sha256=frame['rgb_sha256'],
        width=rgb.shape[1], height=rgb.shape[0], bbox_format='xyxy_inclusive_pixels',
        instance_id_scope='Local to this model and step; 0 is background', instances=instances,
        overlap_policy='PNG previews use the highest-score instance at overlaps; NPZ/binary masks retain all pixels')
    write_json(destination / 'labels.json', labels)
    display_masks = np.asarray([instance_map == index for index in ids], bool).reshape(-1, *rgb.shape[:2])
    captions = [f'#{index + 1} {product} {score:.2f}' for index, (product, score) in enumerate(zip(product_ids, scores))]
    for filename, base in (('overlay.png', rgb), ('mask_preview.png', np.zeros_like(rgb))):
        image = Image.new('RGB', (rgb.shape[1], rgb.shape[0] + 24), (20, 20, 20))
        image.paste(Image.fromarray(overlay(base, display_masks, captions)), (0, 24))
        draw = ImageDraw.Draw(image)
        draw.text((4, 4), f'{model} | step {step:03d} | {frame["id"]} | masks={len(masks)}', fill='white')
        image.save(destination / filename)
    return dict(mask_archive='masks.npz', labels='labels.json', instance_map='instance_map.png',
                overlay='overlay.png', mask_preview='mask_preview.png', binary_masks='masks/')
