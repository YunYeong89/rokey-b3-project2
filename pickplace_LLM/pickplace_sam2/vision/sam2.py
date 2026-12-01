"""SAM2 — 상자(또는 점)를 주면 그 물건의 테두리(마스크)를 그려 줌. 글자는 못 알아들으므로 상자는 Grounding DINO 가 찾는다.

  매대 인식(vision/sam2_dinov3.py)과 봉투 인식(vision/bag.py)이 같이 씀. 모델은 처음 쓸 때 한 번만 부름 (config.SAM2_MODEL, 승인 불필요)
"""
import cv2
import numpy as np

import config


SIZE = 1024                                                                   # SAM2 입력 크기
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def device():
    if config.DEVICE != "auto":
        return config.DEVICE
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class Sam2:
    def __init__(self):
        self.model = None

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import Sam2Model
        self.torch, self.device = torch, device()
        print(f"    [sam2] SAM2 불러오는 중 ({config.SAM2_MODEL}, {self.device}) ...")
        self.model = Sam2Model.from_pretrained(config.SAM2_MODEL).to(self.device).eval()

    def _run(self, bgr, boxes=None, points=None):
        """boxes [[x1, y1, x2, y2]] 또는 points [[[u, v], ...]] (픽셀) → (마스크 (n, 3, H, W) bool, 점수 (n, 3)) — 상자마다 후보 3개.
        (전처리를 직접 함 — transformers 의 Sam2Processor 는 torchvision 이 있어야 해서)"""
        self.load()
        torch, (h, w) = self.torch, bgr.shape[:2]
        x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None].copy()).float().to(self.device)
        scale = np.array([SIZE / w, SIZE / h], np.float32)
        kw = {}
        if boxes is not None:
            kw["input_boxes"] = torch.from_numpy(np.asarray(boxes, np.float32) * np.r_[scale, scale])[None].to(self.device)
        else:
            p = torch.from_numpy(np.asarray(points, np.float32) * scale)[None].to(self.device)
            kw.update(input_points=p, input_labels=torch.ones(p.shape[:3], dtype=torch.int64, device=self.device))
        with torch.no_grad():
            o = self.model(pixel_values=x, multimask_output=True, **kw)
            m = torch.nn.functional.interpolate(o.pred_masks[0].float(), (h, w), mode="bilinear", align_corners=False) > 0
        return m.cpu().numpy(), o.iou_scores[0].float().cpu().numpy()

    def boxes(self, bgr, boxes, batch=16):
        """상자마다 가장 점수 높은 마스크 → [(SAM2 점수, 마스크)] (boxes 와 같은 순서)"""
        out = []
        for k in range(0, len(boxes), batch):
            ms, sc = self._run(bgr, boxes=boxes[k:k + batch])
            out += [(float(s.max()), m[int(s.argmax())]) for m, s in zip(ms, sc)]
        return out

    def candidates(self, bgr, box=None, points=None):
        """상자 하나 또는 점 묶음 하나 → 후보 [(점수, 마스크)] 점수 높은 순"""
        ms, sc = self._run(bgr, boxes=[box]) if box is not None else self._run(bgr, points=[points])
        return sorted(((float(s), m) for s, m in zip(sc[0], ms[0])), key=lambda t: -t[0])
