"""Score YOLO fire proposals with a shared DINOv2 crop/whole classifier."""

import os

import numpy as np
import torch
from PIL import Image
from torch import nn

os.environ['YOLO_OFFLINE'] = 'true'
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['XFORMERS_DISABLED'] = '1'

CROP = 336  # DINOv2 input side
MIN_CONTEXT = 64  # smallest crop side, in source pixels, around a detection
IMGSZ = 1920  # detector input; small flames keep more pixels than at 1280


def tensor(image):
    # Scale to fit the canvas in both directions, so a small detection is enlarged instead of floating in grey.
    s = CROP / max(image.size)
    image = image.resize((max(1, round(image.width * s)), max(1, round(image.height * s))), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (CROP, CROP), (114, 114, 114))
    canvas.paste(image, ((CROP - image.width) // 2, (CROP - image.height) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255
    arr -= (0.485, 0.456, 0.406)
    arr /= (0.229, 0.224, 0.225)
    return torch.from_numpy(arr).permute(2, 0, 1)


def expand(box, size):
    # Twice the box in each direction, and at least MIN_CONTEXT pixels, centred on the detection.
    x0, y0, x1, y1 = box
    w, h = size
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = max(x1 - x0, MIN_CONTEXT / 2), max(y1 - y0, MIN_CONTEXT / 2)
    r = (max(0, int(cx - hx)), max(0, int(cy - hy)), min(w, int(np.ceil(cx + hx))), min(h, int(np.ceil(cy + hy))))
    if r[0] >= r[2] or r[1] >= r[3]:
        raise ValueError(f'invalid detected region: {box}')
    return r


class SharedEncoder:
    def __init__(self, weights, device):
        from dinov2.hub.backbones import dinov2_vitb14

        self.device = device
        self.backbone = dinov2_vitb14(pretrained=False)
        self.backbone.load_state_dict(torch.load(weights / 'dinov2_vitb14_pretrain.pth', map_location='cpu', weights_only=True))
        self.backbone.eval().requires_grad_(False).to(device)

    @torch.no_grad()
    def features(self, image, boxes):
        whole = self.backbone(tensor(image)[None].to(self.device))
        crops = torch.stack([tensor(image.crop(expand(box, image.size))) for box in boxes]).to(self.device)
        c = self.backbone(crops); w = whole.expand_as(c)
        return torch.cat((c, w, (c - w).abs(), c * w), dim=1)


class DetectorBranch:
    def __init__(self, weights, device):
        from ultralytics import YOLO

        model = weights / 'fire_yolo.pt'
        if not model.is_file():
            raise FileNotFoundError(model)
        self.detector = YOLO(str(model), task='detect')
        if self.detector.names != {0: 'fire'}:
            raise ValueError(f'unexpected detector classes: {self.detector.names}')
        self.device = device
        self.encoder = SharedEncoder(weights, device)
        self.head = nn.Linear(3072, 1).to(device)
        self.head.load_state_dict(torch.load(weights / 'rechecker.pt', map_location='cpu', weights_only=True))
        self.head.eval().requires_grad_(False)

    @torch.inference_mode()
    def scores(self, image):
        # Pass pixels, never a filename. The model evaluates exactly one image per call.
        from ultralytics.engine.results import Results

        results = self.detector.predict(source=image, device=str(self.device), imgsz=IMGSZ, batch=1, rect=False,
                                        conf=0.005, iou=0.7, max_det=16, end2end=False, half=False, augment=False,
                                        stream=False, save=False, verbose=False)
        if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], Results):
            raise ValueError('expected exactly one detector result')
        detected = results[0].boxes
        if detected is None:
            raise ValueError('detector returned no Boxes object')
        if len(detected) == 0:
            return (0.0,)
        boxes = detected.xyxy.tolist()
        conf = torch.as_tensor(detected.conf, device=self.device)
        q = self.head(self.encoder.features(image, boxes)).squeeze(1).sigmoid()
        return (float((conf.sqrt() * q).amax()),)
