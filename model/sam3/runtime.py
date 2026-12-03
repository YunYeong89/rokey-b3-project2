"""Local SAM3.1 text-prompt detector, with one shared image encoding per RGB frame."""
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
from threading import RLock

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / 'checkpoints/sam3.1_multiplex.pt'


@dataclass
class Detection:
    masks: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
    prompts: np.ndarray


class Sam3Detector:
    """SAM3-native grounding; no external CLIP selector or DINO model is constructed."""

    def __init__(self, checkpoint=CHECKPOINT, device='cuda', confidence=.5):
        self.device = device
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f'SAM3 checkpoint not found: {self.checkpoint}')
        os.environ.setdefault('USE_PERFLIB', '0')
        sys.path.insert(0, str(ROOT))
        from sam3 import model_builder as b
        from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
        from sam3.model.vl_combiner import SAM3VLBackboneTri
        from sam3.model.sam3_image_processor import Sam3Processor
        tokenizer = str(ROOT / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz')
        detector = Sam3MultiplexDetector(
            num_feature_levels=1,
            backbone=SAM3VLBackboneTri(scalp=0, visual=b._create_multiplex_tri_backbone(),
                                       text=b._create_text_encoder(tokenizer)),
            transformer=b._create_sam3_transformer(), segmentation_head=b._create_segmentation_head(),
            semantic_segmentation_head=None, input_geometry_encoder=b._create_geometry_encoder(),
            use_early_fusion=True, use_dot_prod_scoring=True, dot_prod_scoring=b._create_dot_product_scoring(),
            supervise_joint_box_scores=True, is_multiplex=True)
        weights = torch.load(self.checkpoint, map_location='cpu', weights_only=True, mmap=True)
        state = {key.removeprefix('detector.'): value for key, value in weights.items() if key.startswith('detector.')}
        if not state:
            raise ValueError('Expected a SAM3.1 multiplex checkpoint with detector.* tensors.')
        detector.load_state_dict(state, strict=True)
        detector = detector.eval().requires_grad_(False).to(self.device)
        detector.transformer.decoder.compilable_cord_cache = None
        detector.transformer.decoder.coord_cache.clear()
        self.model = detector
        self.processor = Sam3Processor(detector, device=self.device, confidence_threshold=confidence)
        self.confidence, self.instruction = confidence, None
        self._image_key, self._state = None, None
        self._predictions = {}
        self.image_encodings = 0
        self._lock = RLock()
        print(f'SAM3.1 multiplex: {self.checkpoint.name} | {self.device} | score > {confidence}', flush=True)

    @torch.inference_mode()
    def detect(self, rgb, prompts, confidence=None):
        # The worker's read-only basket service shares this model with its inference thread.
        with self._lock:
            if confidence is None:
                return self._detect(rgb, prompts)
            threshold = float(confidence)
            if not 0. <= threshold <= 1.:
                raise ValueError('SAM3 confidence must be between 0 and 1')
            previous = self.processor.confidence_threshold
            self.processor.set_confidence_threshold(threshold)
            self._predictions.clear()
            try:
                return self._detect(rgb, prompts)
            finally:
                self.processor.set_confidence_threshold(previous)
                self._predictions.clear()

    def _detect(self, rgb, prompts):
        """RGB HWC -> original-pixel masks / inclusive XYXY boxes / native scores / prompt indices."""
        prompts = list(prompts)
        key = (rgb.shape, hashlib.blake2b(np.ascontiguousarray(rgb).tobytes(), digest_size=16).digest())
        if self._image_key != key:
            # PIL avoids the upstream processor's CHW interpretation of NumPy shape.
            with self.precision():
                self._state = self.processor.set_image(Image.fromarray(rgb))
            self._predictions.clear(); self._image_key = key; self.image_encodings += 1
        masks, boxes, scores, ids = [], [], [], []
        for index, prompt in enumerate(prompts):
            if prompt not in self._predictions:
                self.processor.reset_all_prompts(self._state)
                with self.precision():
                    result = self.processor.set_text_prompt(prompt, self._state)
                if not torch.isfinite(result['masks_logits']).all():
                    raise RuntimeError('Nonfinite SAM3 mask probabilities')
                m = result['masks'].detach().cpu().numpy().reshape(-1, *rgb.shape[:2]).astype(bool)
                s = result['scores'].detach().float().cpu().numpy().reshape(-1)
                if not np.isfinite(s).all():
                    raise RuntimeError('Nonfinite SAM3 confidence scores')
                keep = np.flatnonzero(m.any((1, 2)))
                m, s = m[keep], s[keep]
                b = np.array([[np.nonzero(mask)[1].min(), np.nonzero(mask)[0].min(),
                               np.nonzero(mask)[1].max(), np.nonzero(mask)[0].max()] for mask in m], np.float32).reshape(-1, 4)
                self._predictions[prompt] = m, b, s
            m, b, s = self._predictions[prompt]
            masks.extend(m); boxes.extend(b); scores.extend(s); ids.extend([index] * len(m))
        m = np.asarray(masks, bool).reshape(-1, *rgb.shape[:2])
        b = np.asarray(boxes, np.float32).reshape(-1, 4)
        s, p = np.asarray(scores, np.float32), np.asarray(ids, int)
        # One physical mask per overlapping prompt prediction, selected by native confidence.
        keep = []
        for i in np.argsort(-s, kind='stable'):
            if all((m[i] & m[j]).sum() / max(1, (m[i] | m[j]).sum()) < .8 for j in keep):
                keep.append(int(i))
        keep = np.asarray(keep, int)
        return Detection(m[keep], b[keep], s[keep], p[keep])

    def precision(self):
        """CUDA: bfloat16 autocast like the upstream SAM3 inference (parts of the model cast to bfloat16 and fail
        against float32 weights without it: 'mat1 and mat2 must have the same dtype'). cpu (debug only): float32."""
        return torch.autocast('cuda', dtype=torch.bfloat16) if str(self.device).startswith('cuda') else nullcontext()

    def __call__(self, rgb):
        if not self.instruction:
            return np.empty((0, *rgb.shape[:2]), bool), np.empty((0, 4), np.float32)
        result = self.detect(rgb, [self.instruction])
        return result.masks, result.boxes
