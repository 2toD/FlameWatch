"""One analysis per image: the finals decision plus everything the WebUI draws.

The decision is the finals rule, unchanged:

    score = bias + sum_i coef[i] * feature[i]        fire  <=>  score >= threshold

Paths follow src/inference/predictor.py: config/ and dist/weights/ in the repository,
overridable with FLAMEWATCH_CONFIG_DIR / FLAMEWATCH_WEIGHTS_DIR.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from .runtime import check_cancelled, prepare_environment, select_runtime

prepare_environment()

from predictor import FEATURES, default_paths, resolve_path  # finals module, flat import

WEIGHT_FILES = ("dinov2_vitb14_pretrain.pth", "dinov3_vitl16.pth", "fire_yolo.pt", "rechecker.pt",
                "siglip/model.safetensors", "siglip_heads.pt", "vitl_heads.pt")

FEATURE_INFO = {
    "c1920": ("DINOv3 全图 patch", "vitl", "长边 1920 整图，最高 patch 火焰 logit"),
    "global1920": ("DINOv3 全图全局", "vitl", "CLS + 平均 patch 的整图 logit"),
    "zoom": ("DINOv3 角窗", "vitl", "四个 60% 角窗，原始尾部的最高 patch logit"),
    "lora": ("DINOv3 角窗 LoRA", "vitl", "四个角窗，LoRA 适配尾部的最高 patch logit"),
    "lora_tile": ("DINOv3 细块 4×3", "vitl", "4×3 重叠细块，LoRA 尾部的最高 patch logit"),
    "lora_tile6x4": ("DINOv3 细块 6×4", "vitl", "6×4 重叠细块，LoRA 尾部的最高 patch logit"),
    "siglip_crop": ("SigLIP 角窗", "siglip", "角窗中最高 patch logit"),
    "siglip_whole": ("SigLIP 整图", "siglip", "整图最高 patch logit"),
    "detector": ("YOLO + DINOv2 复核", "detector", "max √检测置信度 × 复核概率"),
}


def load_fusion(config_dir: Path) -> dict:
    config = json.loads((config_dir / "fusion.json").read_text(encoding="utf-8"))
    if config["features"] != list(FEATURES):
        raise ValueError("fusion feature order differs")
    values = (*config["coef"], config["bias"], config["threshold"])
    if len(config["coef"]) != len(FEATURES) or not all(map(math.isfinite, values)):
        raise ValueError("invalid frozen fusion parameters")
    return config


def _display_image(image: Image.Image, long_side: int = 1600) -> tuple[str, int, int]:
    view = image.copy()
    view.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    view.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"), view.width, view.height


class Analyzer:
    """Load once, then call :meth:`analyze` for a JSON-serialisable report. Thread-safe."""

    def __init__(self, config_dir=None, weights_dir=None, device: str | None = None, progress=None):
        default_config, default_weights = default_paths()
        self.config_dir = resolve_path(config_dir or os.environ.get("FLAMEWATCH_CONFIG_DIR"), default_config)
        self.weights_dir = resolve_path(weights_dir or os.environ.get("FLAMEWATCH_WEIGHTS_DIR"), default_weights)
        missing = [name for name in WEIGHT_FILES if not (self.weights_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"missing weights in {self.weights_dir}: {', '.join(missing)}")
        self.fusion = load_fusion(self.config_dir)
        self.coef = tuple(self.fusion["coef"])
        self.bias = self.fusion["bias"]
        self.threshold = self.fusion["threshold"]
        self.runtime = select_runtime(device)
        self._lock = threading.Lock()
        report = progress or (lambda message: None)

        from .branches import DetectorView, SigLIPView, ViTLView

        report("加载 DINOv3 ViT-L 分支")
        self.vitl = ViTLView(self.weights_dir, self.runtime)
        report("加载 SigLIP 分支")
        self.siglip = SigLIPView(self.weights_dir, self.runtime, self.config_dir)
        report("加载 YOLO + DINOv2 复核分支")
        self.detector = DetectorView(self.weights_dir, self.runtime)
        report("模型就绪")

    @property
    def device(self) -> str:
        return self.runtime.describe()

    def fuse(self, values) -> float:
        return math.fsum([self.bias, *(a * b for a, b in zip(self.coef, values, strict=True))])

    def _run(self, image: Image.Image, *, on_preview=None, cancelled=None):
        timings, extras = {}, {}

        def run(name, analyze, **kwargs):
            check_cancelled(cancelled)
            start = time.perf_counter()
            scores, extras[name] = analyze(image, **kwargs)
            timings[name] = (time.perf_counter() - start) * 1000
            return scores

        with self._lock:
            self.runtime.apply_threads()
            detector = run("detector", self.detector.analyze)
            if on_preview is not None:
                check_cancelled(cancelled)
                on_preview(extras["detector"])
            # Ultralytics resets the CPU thread count when it first selects CPU or MPS.
            self.runtime.apply_threads()
            vitl = run("vitl", self.vitl.analyze, cancelled=cancelled)
            siglip = run("siglip", self.siglip.analyze)
        check_cancelled(cancelled)
        values = (*vitl, *siglip, *detector)  # frozen fusion order, independent of execution order
        if len(values) != len(FEATURES) or not all(map(math.isfinite, values)):
            raise ValueError("missing or non-finite branch output")
        return values, extras, timings

    def analyze(self, image: Image.Image, *, filename: str | None = None, explain: bool = True,
                include_image: bool = True, on_preview: Callable[[list[dict]], None] | None = None,
                cancelled: Callable[[], bool] | None = None) -> dict:
        """Analyze once. on_preview receives provisional boxes on the worker thread; return promptly."""
        from .explain import build_explanation, sigmoid

        start = time.perf_counter()
        values, extras, timings = self._run(image, on_preview=on_preview, cancelled=cancelled)
        score = self.fuse(values)
        is_fire = score >= self.threshold
        named = dict(zip(FEATURES, values))
        report = {
            "filename": filename,
            "width": image.width,
            "height": image.height,
            "device": self.device,
            "decision": {
                "fire": bool(is_fire),
                "label": int(is_fire),
                "score": score,
                "threshold": self.threshold,
                "margin": score - self.threshold,
                "probability": float(sigmoid(score)),
                "confidence": float(sigmoid(score - self.threshold)),
            },
            "fusion": {"bias": self.bias},
            "features": [
                {"key": k, "name": FEATURE_INFO[k][0], "branch": FEATURE_INFO[k][1], "description": FEATURE_INFO[k][2],
                 "value": v, "coef": c, "contribution": c * v}
                for k, v, c in zip(FEATURES, values, self.coef)
            ],
            "detections": extras["detector"],
        }
        if explain:
            t = time.perf_counter()
            report.update(build_explanation(image.width, image.height, named, extras, self.fusion, is_fire))
            timings["explain"] = (time.perf_counter() - t) * 1000
        if include_image:
            report["image"], report["image_width"], report["image_height"] = _display_image(image)
        timings["total"] = (time.perf_counter() - start) * 1000
        report["timings_ms"] = timings
        return report
