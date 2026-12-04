"""Turn branch internals into heatmaps and fire hot spots.

Every branch score is a maximum over patch logits (or over detection boxes), so
each score has a spatial counterpart. Pasting each view's logit grid back onto
the image (max over overlapping views) gives one map per feature, and applying
the frozen fusion weights pixel-wise gives the *fusion map*:

    fusion(x) = bias + sum_i coef_i * feature_map_i(x)

Its maximum is a lower bound of the image score (the per-feature maxima may sit
at different places), and the region where ``fusion(x) >= threshold`` is where
the model, read locally, already calls fire. Nothing here influences the
decision; it only explains it.
"""

from __future__ import annotations

import base64
import math

import numpy as np
from PIL import Image

LONG_SIDE = 384  # resolution of the transmitted heatmaps


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


class Canvas:
    """A low-resolution raster aligned with the source image."""

    def __init__(self, width: int, height: int, long_side: int = LONG_SIDE):
        s = min(1.0, long_side / max(width, height))
        self.src = (width, height)
        self.width, self.height = max(1, round(width * s)), max(1, round(height * s))
        self.sx, self.sy = self.width / width, self.height / height

    def region(self, box):
        x0, y0, x1, y1 = box
        a = min(self.width - 1, max(0, int(math.floor(x0 * self.sx))))
        b = min(self.height - 1, max(0, int(math.floor(y0 * self.sy))))
        c = max(a + 1, min(self.width, int(math.ceil(x1 * self.sx))))
        d = max(b + 1, min(self.height, int(math.ceil(y1 * self.sy))))
        return a, b, c, d

    def paste_max(self, pieces, fill=-np.inf):
        """pieces: iterable of (box, 2-D logit grid). Bilinear-resample each onto its box, keep the max."""
        out = np.full((self.height, self.width), fill, dtype=np.float32)
        for box, grid in pieces:
            a, b, c, d = self.region(box)
            patch = np.asarray(Image.fromarray(np.ascontiguousarray(grid, dtype=np.float32))
                               .resize((c - a, d - b), Image.Resampling.BILINEAR), dtype=np.float32)
            np.maximum(out[b:d, a:c], patch, out=out[b:d, a:c])
        if not np.isfinite(out).all():  # cannot happen with the fixed views, but never emit -inf
            finite = out[np.isfinite(out)]
            out[~np.isfinite(out)] = finite.min() if finite.size else 0.0
        return out

    def boxes_max(self, boxes_values):
        out = np.zeros((self.height, self.width), dtype=np.float32)
        for box, value in boxes_values:
            a, b, c, d = self.region(box)
            np.maximum(out[b:d, a:c], value, out=out[b:d, a:c])
        return out

    def to_source(self, x, y):
        return (x + 0.5) / self.sx, (y + 0.5) / self.sy


def encode(prob: np.ndarray) -> str:
    """[0, 1] float map -> base64 of row-major uint8."""
    q = np.clip(np.rint(prob * 255), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def feature_maps(canvas: Canvas, values: dict, extras: dict) -> dict[str, np.ndarray | float]:
    vitl, siglip, detections = extras["vitl"], extras["siglip"], extras["detector"]
    w, h = canvas.src
    return {
        "c1920": canvas.paste_max([((0, 0, w, h), vitl["full"])]),
        "global1920": float(values["global1920"]),
        "zoom": canvas.paste_max(vitl["zoom"]),
        "lora": canvas.paste_max(vitl["lora"]),
        "lora_tile": canvas.paste_max(vitl["tiles4x3"]),
        "lora_tile6x4": canvas.paste_max(vitl["tiles6x4"]),
        "siglip_crop": canvas.paste_max(siglip["windows"]),
        "siglip_whole": canvas.paste_max([((0, 0, w, h), siglip["whole"])]),
        "detector": canvas.boxes_max([(d["box"], d["score"]) for d in detections]),
    }


def hotspots(canvas: Canvas, fusion: np.ndarray, threshold: float, is_fire: bool, limit: int = 8):
    """Connected regions where the fusion map crosses the threshold, centred on their peaks."""
    import cv2

    mask = (fusion >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    spots = []
    for label in range(1, count):
        region = labels == label
        values = np.where(region, fusion, -np.inf)
        y, x = np.unravel_index(int(np.argmax(values)), values.shape)
        bw, bh = stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]
        spots.append((float(fusion[y, x]), x, y, bw, bh))
    if not spots and is_fire:  # fire by the image score, but no single place carries it alone: show the peak
        y, x = np.unravel_index(int(np.argmax(fusion)), fusion.shape)
        spots.append((float(fusion[y, x]), x, y, 2, 2))
    spots.sort(reverse=True)
    out = []
    for peak, x, y, bw, bh in spots[:limit]:
        cx, cy = canvas.to_source(x, y)
        radius = 0.55 * max(bw / canvas.sx, bh / canvas.sy)
        radius = max(radius, 0.028 * max(canvas.src))
        out.append({"x": cx, "y": cy, "r": radius, "source": "heatmap",
                    "logit": peak, "margin": peak - threshold, "confidence": float(sigmoid(peak - threshold))})
    return out


def build_explanation(width, height, values: dict, extras: dict, fusion_params: dict, is_fire: bool) -> dict:
    canvas = Canvas(width, height)
    maps = feature_maps(canvas, values, extras)
    coef = dict(zip(fusion_params["features"], fusion_params["coef"]))
    fusion = np.full((canvas.height, canvas.width), fusion_params["bias"], dtype=np.float64)
    for name, value in maps.items():
        fusion = fusion + coef[name] * np.asarray(value, dtype=np.float64)
    threshold = fusion_params["threshold"]

    vitl, siglip = extras["vitl"], extras["siglip"]
    layers = [
        ("fusion", "综合融合图", "九路特征按冻结融合权重逐像素合成，相对判火阈值", sigmoid(fusion - threshold)),
        ("vitl_full", "DINOv3 全图", "长边 1920 整图的逐 patch 火焰概率 (c1920)", sigmoid(maps["c1920"])),
        ("vitl_windows", "DINOv3 角窗 LoRA", "四个 60% 角窗，适配尾部的逐 patch 概率 (lora)", sigmoid(maps["lora"])),
        ("vitl_tiles", "DINOv3 细分块", "4×3 与 6×4 重叠细块的最大逐 patch 概率", sigmoid(np.maximum(maps["lora_tile"], maps["lora_tile6x4"]))),
        ("siglip", "SigLIP", "整图与角窗的逐 patch 概率", sigmoid(np.maximum(maps["siglip_crop"], maps["siglip_whole"]))),
        ("detector", "YOLO + 复核", "检测框内的 √置信度 × 复核概率", np.clip(maps["detector"], 0, 1)),
    ]

    views = {
        "windows": [
            {"box": list(box), "zoom": float(np.max(gz)), "lora": float(np.max(gl)), "siglip": float(np.max(gs))}
            for (box, gz), (_, gl), (_, gs) in zip(vitl["zoom"], vitl["lora"], siglip["windows"])
        ],
        "tiles4x3": [{"box": list(box), "lora": float(np.max(g))} for box, g in vitl["tiles4x3"]],
        "tiles6x4": [{"box": list(box), "lora": float(np.max(g))} for box, g in vitl["tiles6x4"]],
        "whole": {"c1920": float(values["c1920"]), "global1920": float(values["global1920"]),
                  "siglip_whole": float(values["siglip_whole"])},
    }
    return {
        "heatmaps": {
            "width": canvas.width, "height": canvas.height, "encoding": "uint8-base64",
            "layers": [{"key": k, "name": n, "description": d, "data": encode(m),
                        "max": float(np.max(m)), "mean": float(np.mean(m))} for k, n, d, m in layers],
        },
        "fusion_map": {"max_logit": float(fusion.max()), "area_ratio": float((fusion >= threshold).mean())},
        "hotspots": hotspots(canvas, fusion, threshold, is_fire),
        "views": views,
    }
