"""SigLIP base/16 branch: a frozen vision tower and one shared patch head.

Each image yields five kinds of view: the whole image and the fixed corner
windows of `image_views.windows`. Every view is stretched to the backbone input
size, its final-norm patch tokens go through the same standardised MLP, and
a view scores its highest patch logit. `scores` returns
(siglip_crop, siglip_whole): the best window logit and the whole-view logit.

Small JSON configuration is versioned with the code and read from the config
directory (config/ in the repository, 02-权重/ in the finals package):
  siglip/config.json, siglip/preprocessor_config.json
      structure and preprocessing of the public SigLIP base/16 vision tower;
large tensors are read from the weights directory (02-权重 or dist/weights):
  siglip/model.safetensors
      public SigLIP base/16 vision weights, loaded offline;
  siglip_heads.pt
      supervised patch head fitted on the training split.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from image_views import windows

SCHEMA = "flamewatch.finals.siglip-heads.v1"
BACKBONE_DIR = "siglip"
HEADS_FILE = "siglip_heads.pt"
BACKBONE_FILES = ("config.json", "model.safetensors", "preprocessor_config.json")
CONFIG_FILES = ("config.json", "preprocessor_config.json")  # JSON read from the config directory
PATCH = 16


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Preprocess:
    """Resize, rescale and normalise exactly as preprocessor_config.json declares."""

    def __init__(self, path: Path):
        config = json.loads(path.read_text(encoding="utf-8"))
        for key in ("do_resize", "do_rescale", "do_normalize"):
            require(config.get(key) is True, f"{path}: {key} must be true")
        size = config["size"]
        self.size = (int(size["width"]), int(size["height"]))
        self.resample = Image.Resampling(int(config["resample"]))
        self.scale = float(config["rescale_factor"])
        self.mean = torch.tensor(config["image_mean"], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(config["image_std"], dtype=torch.float32).view(3, 1, 1)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        require(image.mode == "RGB", f"expected an RGB view, got {image.mode}")
        array = np.asarray(image.resize(self.size, self.resample), dtype=np.float32) * self.scale
        return (torch.from_numpy(array).permute(2, 0, 1) - self.mean) / self.std


def load_backbone(directory: Path, config_directory: Path, device: torch.device):
    """Frozen SigLIP vision tower in float32, with JSON config separated from the weights.

    Only the location of the JSON files changed; the loading path is the one the
    finals package was validated with: the published SigLIP config is parsed by
    Transformers itself and the weights still go through `from_pretrained`, so the
    checkpoint's own key naming (prefixed or not) keeps being handled by
    Transformers instead of being asserted here.
    """
    from transformers.models.siglip.configuration_siglip import SiglipVisionConfig
    from transformers.models.siglip.modeling_siglip import SiglipVisionModel

    require((directory / "model.safetensors").is_file(),
            f"missing SigLIP weights: {directory / 'model.safetensors'}")
    # The weights live in `directory` (checked above); only the JSON files must sit in the config directory,
    # which is config/siglip in the repository and the same folder as the weights in the package.
    for name in CONFIG_FILES:
        require((config_directory / name).is_file(), f"missing SigLIP file: {config_directory / name}")

    full_config = json.loads((config_directory / "config.json").read_text(encoding="utf-8"))
    vision_config = SiglipVisionConfig.from_dict(full_config.get("vision_config", full_config))
    try:
        model = SiglipVisionModel.from_pretrained(directory, config=vision_config, local_files_only=True,
                                                 use_safetensors=True, torch_dtype=torch.float32,
                                                 attn_implementation="eager")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot load SigLIP weights from {directory}: {exc}") from exc
    model.eval().requires_grad_(False).to(device)
    config = model.config
    require(config.patch_size == PATCH, f"expected SigLIP base/16, got patch {config.patch_size}")
    require(config.image_size % config.patch_size == 0, "image size is not a whole number of patches")
    preprocess = Preprocess(config_directory / "preprocessor_config.json")
    require(preprocess.size == (config.image_size, config.image_size),
            f"preprocessor size {preprocess.size} differs from model image size {config.image_size}")
    return model, preprocess, config.image_size // config.patch_size


def patch_tokens(model, pixels: torch.Tensor, grid: int) -> torch.Tensor:
    """Final-norm patch tokens, shape [views, grid * grid, hidden]."""
    tokens = model(pixel_values=pixels).last_hidden_state
    require(tokens.shape[1] == grid * grid, f"token count {tokens.shape[1]} differs from the {grid}x{grid} grid")
    return tokens


def view_regions(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The whole image followed by the fixed corner windows, as integer xyxy boxes."""
    corners = [tuple(int(v) for v in box) for box in windows(width, height)]
    require(len(corners) > 0, f"no windows for a {width}x{height} image")
    for left, top, right, bottom in corners:
        require(0 <= left < right <= width and 0 <= top < bottom <= height, f"bad window {corners}")
    return [(0, 0, width, height), *corners]


def view_image(image: Image.Image, region: tuple[int, int, int, int]) -> Image.Image:
    return image if region == (0, 0, *image.size) else image.crop(region)


class PatchHead(nn.Module):
    """Standardised patch token -> MLP -> one fire logit per patch."""

    def __init__(self, features: int, hidden: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("std", torch.ones(features))
        self.layers = nn.Sequential(nn.Linear(features, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp_min(1e-6))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.layers((tokens - self.mean) / self.std).squeeze(-1)


class SigLIPBranch:
    def __init__(self, weights: Path, device: torch.device, config_dir: Path):
        weights = Path(weights)
        config_dir = Path(config_dir) / BACKBONE_DIR
        self.device = device
        backbone = weights / BACKBONE_DIR
        self.model, self.preprocess, self.grid = load_backbone(backbone, config_dir, device)
        checkpoint = torch.load(weights / HEADS_FILE, map_location="cpu", weights_only=True)
        require(checkpoint.get("schema") == SCHEMA, f"{weights / HEADS_FILE}: unexpected schema")
        require(checkpoint["backbone_sha256"] == sha256_file(backbone / "model.safetensors"),
                "siglip_heads.pt was trained on a different SigLIP model.safetensors")
        require(checkpoint["grid"] == self.grid, f"head grid {checkpoint['grid']} differs from backbone {self.grid}")
        require(checkpoint["features"] == self.model.config.hidden_size, "head width differs from SigLIP hidden size")
        self.head = PatchHead(checkpoint["features"], checkpoint["hidden"])
        self.head.load_state_dict(checkpoint["head"], strict=True)
        self.head.eval().requires_grad_(False).to(device)

    @torch.inference_mode()
    def scores(self, image: Image.Image) -> tuple[float, float]:
        require(image.mode == "RGB", f"expected an RGB image, got {image.mode}")
        regions = view_regions(*image.size)
        pixels = torch.stack([self.preprocess(view_image(image, region)) for region in regions]).to(self.device)
        per_view = self.head(patch_tokens(self.model, pixels, self.grid)).amax(dim=1).cpu()
        crop, whole = float(per_view[1:].max()), float(per_view[0])
        require(math.isfinite(crop) and math.isfinite(whole), f"non-finite SigLIP scores {crop}, {whole}")
        return crop, whole
