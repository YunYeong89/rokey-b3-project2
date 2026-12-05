"""Full-frame product prompts: native SAM3.1, FastSAM internal CLIP, SAM2.1 + the same CLIP.

No DINOv3, category clustering, Grounding DINO, GT boxes, tracking or category ROI.
FastSAM's internal CLIP normally returns the best mask per text. Here its full
similarity matrix is used to retain multiple instances of the same product.
SAM2 uses exactly the same internal CLIP adapter, crops, prompts and thresholds.
"""
from pathlib import Path
import shutil
import sys
import time
from urllib.request import urlopen

import numpy as np
from PIL import Image


MODELS = ('sam3.1', 'fastsam', 'sam2.1-tiny', 'sam2.1-small')


def sam2_checkpoint(info):
    """Match the package SAM2 evaluator: download missing official weights during loading, outside timing."""
    checkpoint = info.checkpoint_path
    if checkpoint.is_file():
        return checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix('.pt.download')
    print(f'Downloading SAM2 checkpoint: {info.checkpoint_url}', flush=True)
    try:
        with urlopen(info.checkpoint_url, timeout=120) as source, temporary.open('wb') as target:
            shutil.copyfileobj(source, target)
        if temporary.stat().st_size == 0:
            raise RuntimeError('Downloaded SAM2 checkpoint is empty')
        temporary.replace(checkpoint)
    finally:
        temporary.unlink(missing_ok=True)
    return checkpoint


def synchronize(torch, device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)
    elif str(device).startswith('mps'):
        torch.mps.synchronize()


def timed(torch, device, function):
    synchronize(torch, device)
    start = time.perf_counter()
    value = function()
    synchronize(torch, device)
    return value, (time.perf_counter() - start) * 1000


def select_products(similarity, owners, product_count, minimum, margin):
    """Each proposal receives at most one SKU. No per-SKU top-one restriction."""
    similarity = np.asarray(similarity, float)
    if similarity.ndim != 2 or similarity.shape[0] != len(owners) or not np.isfinite(similarity).all():
        raise ValueError('CLIP must return finite (prompts, masks) similarities')
    per_product = np.stack([similarity[np.asarray(owners) == index].max(0)
                            for index in range(product_count)])
    winner = per_product.argmax(0)
    score = per_product[winner, np.arange(similarity.shape[1])]
    runner_up = np.sort(per_product, axis=0)[-2] if product_count > 1 else np.full(len(score), -1.)
    keep = (score >= minimum) & (score - runner_up >= margin)
    return np.flatnonzero(keep), winner[keep], score[keep]


def suppress(masks, scores, threshold):
    kept = []
    for index in np.argsort(-np.asarray(scores), kind='stable'):
        if masks[index].any() and all(
                np.count_nonzero(masks[index] & masks[other]) /
                max(1, np.count_nonzero(masks[index] | masks[other])) < threshold for other in kept):
            kept.append(int(index))
    return np.asarray(kept, int)


class ProductPrompts:
    def __init__(self, products):
        self.products, self.prompts, self.owners = list(products), [], []
        for index, row in enumerate(products.values()):
            for prompt in row['sam3_prompts']:
                self.prompts.append(prompt)
                self.owners.append(index)


class Sam31(ProductPrompts):
    def __init__(self, config, products, device):
        super().__init__(products)
        from vision_project.model_loader import load_sam3
        self.model = load_sam3().Sam3Detector(Path(config['sam3_checkpoint']), device, config['sam3_confidence'])
        self.metadata = dict(text_backend='SAM3.1 native product text', checkpoint=config['sam3_checkpoint'],
                             segmentation_ms_includes_native_text_grounding=True,
                             precision='Package SAM3 runtime: CUDA bfloat16 autocast, otherwise float32')

    def predict(self, rgb):
        # Repeated/similar RGB frames must still incur the full independent model cost.
        self.model._image_key = self.model._state = None
        self.model._predictions.clear()
        result = self.model.detect(rgb, self.prompts)
        return result.masks, [self.products[self.owners[int(index)]] for index in result.prompts], result.scores


class ProposalsWithClip(ProductPrompts):
    def __init__(self, name, config, products, device):
        super().__init__(products)
        import torch
        model_dir = Path(config['model_dir'])
        sys.path.insert(0, str(model_dir / 'CLIP'))  # Use the package's vendored CLIP dependency when needed.
        from ultralytics.models.fastsam import FastSAMPredictor
        # Only FastSAM's own text prompting component; no FastSAM segmentation network is loaded for SAM2.
        self.clip = FastSAMPredictor(overrides=dict(device=device, verbose=False))
        self.clip.device = torch.device(device)
        if not hasattr(self.clip, '_clip_inference'):
            raise RuntimeError('This Ultralytics version lacks FastSAMPredictor._clip_inference')
        self.config, self.device, self.name = config, device, name
        if name == 'fastsam':
            from ultralytics import FastSAM
            checkpoint = model_dir / 'fastsam/checkpoints' / (config['fastsam_variant'] + '.pt')
            if not checkpoint.is_file():
                raise FileNotFoundError(f'FastSAM weight required: {checkpoint}')
            self.segmenter = FastSAM(str(checkpoint))
        else:
            sys.path.insert(0, str(model_dir / 'sam2'))
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.model_info import get_model_info
            info = get_model_info(name.replace('-', '_'))
            checkpoint = sam2_checkpoint(info)
            model = build_sam2(info.config_name, str(checkpoint), device=device)
            self.segmenter = SAM2AutomaticMaskGenerator(model, points_per_side=config['points_per_side'],
                points_per_batch=16, pred_iou_thresh=.8, stability_score_thresh=.95)
        self.clip._clip_inference([Image.new('RGB', (224, 224))], self.prompts)
        self.metadata = dict(text_backend='FastSAMPredictor._clip_inference',
            clip_class=type(self.clip.clip).__name__, checkpoint=str(checkpoint),
            multiple_instances='Per-mask SKU classification; all qualifying masks retained',
            minimum_clip_similarity=config['clip_min_score'], minimum_sku_margin=config['clip_margin'])
        self.metadata['precision'] = 'Package SAM2/FastSAM defaults; internal CLIP precision is device-dependent'

    def proposals(self, rgb):
        if self.name == 'fastsam':
            result = self.segmenter(rgb[:, :, ::-1].copy(), device=self.device, imgsz=640,
                conf=.4, iou=.9, retina_masks=True, verbose=False)[0]
            if result.masks is None:
                return np.empty((0, *rgb.shape[:2]), bool)
            return result.masks.data.cpu().numpy().astype(bool)
        rows = self.segmenter.generate(rgb)
        return np.asarray([row['segmentation'] for row in rows], bool).reshape(-1, *rgb.shape[:2])

    def classify(self, rgb, raw):
        area = raw.mean((1, 2))
        keep = np.flatnonzero((area > self.config['min_mask_area']) & (area < self.config['max_mask_area']))
        crops = []
        for index in keep:
            y, x = np.nonzero(raw[index])
            left, right, top, bottom = x.min(), x.max() + 1, y.min(), y.max() + 1
            crop = rgb[top:bottom, left:right].copy()
            crop[~raw[index, top:bottom, left:right]] = 0  # Same black-background crop as FastSAM text prompting.
            crops.append(Image.fromarray(crop))
        if not crops:
            return raw[:0], [], np.empty(0)
        # _clip_inference returns the full normalized text/image similarity matrix.
        similarity = self.clip._clip_inference(crops, self.prompts).detach().float().cpu().numpy()
        indices, owners, scores = select_products(similarity, self.owners, len(self.products),
            self.config['clip_min_score'], self.config['clip_margin'])
        return raw[keep[indices]], [self.products[int(owner)] for owner in owners], scores


def create_backend(name, config, products, device):
    return Sam31(config, products, device) if name == 'sam3.1' else ProposalsWithClip(name, config, products, device)


def infer(backend, rgb, config, torch, device):
    def request():
        if isinstance(backend, Sam31):
            (masks, labels, scores), segmentation_ms = timed(torch, device, lambda: backend.predict(rgb))
            raw_count, clip_ms = len(masks), 0.
        else:
            raw, segmentation_ms = timed(torch, device, lambda: backend.proposals(rgb))
            if raw.shape[1:] != rgb.shape[:2]:
                raise ValueError('Segmentation must return masks at original RGB resolution')
            raw_count = len(raw)
            (masks, labels, scores), clip_ms = timed(torch, device, lambda: backend.classify(rgb, raw))
        def postprocess():
            area = masks.mean((1, 2))
            eligible = np.flatnonzero((area > config['min_mask_area']) & (area < config['max_mask_area']))
            return eligible[suppress(masks[eligible], scores[eligible], config['mask_nms_iou'])]
        kept, postprocess_ms = timed(torch, device, postprocess)
        return dict(masks=masks[kept], product_ids=[labels[int(index)] for index in kept], scores=scores[kept],
                    raw_masks=raw_count, segmentation_ms=segmentation_ms, clip_ms=clip_ms,
                    postprocess_ms=postprocess_ms)
    result, inference_ms = timed(torch, device, request)
    result['inference_ms'] = inference_ms
    return result
