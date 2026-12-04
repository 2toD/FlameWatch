"""The finals branches, extended to keep the per-patch logits the heatmaps need.

Each class subclasses the module in src/inference, so weights, preprocessing and view
geometry are the finals code itself. `analyze(image)` returns `(scores, extras)`;
the scores are the values the finals `scores()` computes. Only the autocast device
changes, so one code path serves CUDA, Apple GPUs (MPS) and the CPU.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .runtime import check_cancelled, prepare_environment

prepare_environment()

# Flat finals modules, importable once prepare_environment() has put src/inference on sys.path.
import detector_branch
import siglip_branch
import vitl_branch
from image_views import tiles, windows

GRID = vitl_branch.SIZE // 16


def _grids(logits: torch.Tensor) -> list[np.ndarray]:
    """[views, GRID*GRID] -> list of [GRID, GRID] float32 arrays (row-major patch order)."""
    return [g.reshape(GRID, GRID) for g in logits.float().cpu().numpy()]


class ViTLView(vitl_branch.ViTLBranch):
    """Six DINOv3 scores plus the logit grid of every view."""

    def __init__(self, weights, runtime):
        super().__init__(weights, runtime.device)
        self.runtime = runtime
        if runtime.kind == "mps":
            # Autocast casts these frozen projections to BF16 on every pass; store that cast once.
            # Residuals, normalisation, RoPE and the fitted heads keep their precision.
            for module in (self.model, self.tail):
                for layer in module.modules():
                    if isinstance(layer, (nn.Linear, nn.Conv2d)):
                        layer.to(dtype=torch.bfloat16)

    def full(self, image, cap):
        size = vitl_branch.scaled_size(image, cap)
        x = vitl_branch.pixels(image, size).unsqueeze(0).to(self.device)
        with self.runtime.autocast():
            y = self.model.forward_features(x)
        patch = y["x_norm_patchtokens"][0].float()
        whole = torch.cat((y["x_norm_clstoken"][0].float(), patch.mean(0)))
        return patch, whole, (size[0] // 16, size[1] // 16)

    def prefix(self, x):
        with self.runtime.autocast():
            tokens, hw = self.model.prepare_tokens_with_masks(x, None)
            rope = self.model.rope_embed(H=hw[0], W=hw[1])
            for block in self.model.blocks[:16]:
                tokens = block([tokens], [rope])[0]
        return tokens, rope

    def finish(self, tokens, rope, adapted):
        with self.runtime.autocast():
            for block in self.tail if adapted else self.model.blocks[16:]:
                tokens = block([tokens], [rope])[0]
            return self.model.norm(tokens[:, 1 + self.model.n_storage_tokens:]).float()

    @torch.inference_mode()
    def analyze(self, image, *, cancelled=None):
        patches, whole, (gw, gh) = self.full(image, 1920)
        full_map = self.heads["large"](patches)
        values = [full_map.amax(), self.heads["global"](whole)]
        extras = {"full": full_map.float().cpu().numpy().reshape(gh, gw)}

        check_cancelled(cancelled)
        window_boxes = windows(*image.size)
        crops = torch.stack([vitl_branch.pixels(image.crop(box), (vitl_branch.SIZE,) * 2)
                             for box in window_boxes]).to(self.device)
        x, rope = self.prefix(crops)
        for adapted, key, name in [(False, "large", "zoom"), (True, "lora", "lora")]:
            logits = self.heads[key](self.finish(x, rope, adapted))
            values.append(logits.amax())
            extras[name] = list(zip(window_boxes, _grids(logits)))

        for cols, rows in vitl_branch.TILE_GRIDS:
            boxes = tiles(*image.size, cols, rows)
            best, grids = [], []
            for i in range(0, len(boxes), vitl_branch.TILE_BATCH):
                check_cancelled(cancelled)
                crops = torch.stack([vitl_branch.pixels(image.crop(b), (vitl_branch.SIZE,) * 2)
                                     for b in boxes[i:i + vitl_branch.TILE_BATCH]]).to(self.device)
                x, rope = self.prefix(crops)
                logits = self.heads["lora"](self.finish(x, rope, True))
                best.append(logits.amax())
                grids.extend(_grids(logits))
            values.append(torch.stack(best).amax())
            extras[f"tiles{cols}x{rows}"] = list(zip(boxes, grids))
        return tuple(torch.stack(values).tolist()), extras


class SigLIPView(siglip_branch.SigLIPBranch):
    """(siglip_crop, siglip_whole) plus the whole-image and corner-window grids."""

    def __init__(self, weights, runtime, config_dir):
        super().__init__(weights, runtime.device, config_dir)

    @torch.inference_mode()
    def analyze(self, image):
        siglip_branch.require(image.mode == "RGB", f"expected an RGB image, got {image.mode}")
        regions = siglip_branch.view_regions(*image.size)
        pixels = torch.stack([self.preprocess(siglip_branch.view_image(image, region))
                              for region in regions]).to(self.device)
        logits = self.head(siglip_branch.patch_tokens(self.model, pixels, self.grid))
        grids = logits.float().cpu().numpy().reshape(len(regions), self.grid, self.grid)
        crop, whole = float(grids[1:].max()), float(grids[0].max())
        siglip_branch.require(np.isfinite(crop) and np.isfinite(whole), f"non-finite SigLIP scores {crop}, {whole}")
        return (crop, whole), {"whole": grids[0], "windows": list(zip(regions[1:], grids[1:]))}


class DetectorView(detector_branch.DetectorBranch):
    """The detector score plus every YOLO box with its confidence, recheck probability and combined score."""

    def __init__(self, weights, runtime):
        super().__init__(weights, runtime.device)

    @torch.inference_mode()
    def analyze(self, image):
        from ultralytics.engine.results import Results

        results = self.detector.predict(source=image, device=str(self.device), imgsz=detector_branch.IMGSZ, batch=1,
                                        rect=False, conf=0.005, iou=0.7, max_det=16, end2end=False, half=False,
                                        augment=False, stream=False, save=False, verbose=False)
        if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], Results):
            raise ValueError("expected exactly one detector result")
        detected = results[0].boxes
        if detected is None:
            raise ValueError("detector returned no Boxes object")
        if len(detected) == 0:
            return (0.0,), []
        boxes = detected.xyxy.tolist()
        conf = torch.as_tensor(detected.conf, device=self.device)
        q = self.head(self.encoder.features(image, boxes)).squeeze(1).sigmoid()
        combined = conf.sqrt() * q
        rows = [{"box": [float(v) for v in box], "conf": float(c), "recheck": float(r), "score": float(s)}
                for box, c, r, s in zip(boxes, conf.tolist(), q.tolist(), combined.tolist())]
        rows.sort(key=lambda row: row["score"], reverse=True)
        return (float(combined.amax()),), rows
