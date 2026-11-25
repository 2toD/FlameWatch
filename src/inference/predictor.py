"""Finals predictor. Only raw pixels and frozen model parameters enter the decision."""

import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAPPER = HERE.parent          # src/ in the repository, 01-代码/ in the package
PROJECT_ROOT = WRAPPER.parent  # repository root, or the finals package root
# Inference lives in src/inference or in 01-代码/inference; the vendored backbones
# sit next to whichever one is running, so one expression covers both layouts.
VENDOR = WRAPPER / 'vendor'
FEATURES = ('c1920', 'global1920', 'zoom', 'lora', 'lora_tile', 'lora_tile6x4', 'siglip_crop', 'siglip_whole', 'detector')


def default_paths():
    """Use the submission layout when packaged, otherwise the repository layout."""
    packaged = PROJECT_ROOT / '02-权重'
    if packaged.is_dir():
        return packaged, packaged
    return PROJECT_ROOT / 'config', PROJECT_ROOT / 'dist' / 'weights'


def resolve_path(value, fallback):
    return Path(value).expanduser().resolve() if value else fallback


def configure():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',
                      XFORMERS_DISABLED='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sys.path.insert(0, str(VENDOR))
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('this package requires one CUDA GPU with native BF16 support')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    return torch.device('cuda:0')


class Branches:
    def __init__(self, weights, config_dir):
        device = configure()
        from detector_branch import DetectorBranch
        from siglip_branch import SigLIPBranch
        from vitl_branch import ViTLBranch

        self.branches = (ViTLBranch(weights, device),
                         SigLIPBranch(weights, device, config_dir),
                         DetectorBranch(weights, device))

    def scores(self, image):
        values = tuple(x for branch in self.branches for x in branch.scores(image))
        if len(values) != len(FEATURES) or not all(map(math.isfinite, values)):
            raise ValueError('missing or non-finite branch output')
        return values


class Detector:
    def __init__(self, config_dir=None, weights_dir=None):
        default_config, default_weights = default_paths()
        config_dir = resolve_path(config_dir or os.environ.get('FLAMEWATCH_CONFIG_DIR'), default_config)
        weights_dir = resolve_path(weights_dir or os.environ.get('FLAMEWATCH_WEIGHTS_DIR'), default_weights)
        config = json.loads((config_dir / 'fusion.json').read_text(encoding='utf-8'))
        if config['features'] != list(FEATURES):
            raise ValueError('fusion feature order differs')
        self.coef = tuple(config['coef'])
        self.bias = config['bias']; self.threshold = config['threshold']
        if len(self.coef) != len(FEATURES) or not all(map(math.isfinite, (*self.coef, self.bias, self.threshold))):
            raise ValueError('invalid frozen fusion parameters')
        self.branches = Branches(weights_dir, config_dir)

    def predict(self, path):
        from image_views import decode

        values = self.branches.scores(decode(path))
        score = math.fsum([self.bias, *(a * b for a, b in zip(self.coef, values, strict=True))])
        return int(score >= self.threshold)
