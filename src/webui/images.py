"""Decoding for the WebUI: uploads may also be WEBP or BMP. EXIF-rotated RGB, like src/inference."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageOps

SUFFIXES = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP", ".bmp": "BMP"}
FORMATS = set(SUFFIXES.values())
MAX_PIXELS = 80_000_000


def _finish(image: Image.Image) -> Image.Image:
    if image.width * image.height > MAX_PIXELS:
        raise ValueError(f"image too large: {image.width}x{image.height}")
    image.load()
    ImageOps.exif_transpose(image, in_place=True)
    return image.convert("RGB")


def decode(path: Path) -> Image.Image:
    """Decode a file, requiring the extension to match the actual format."""
    path = Path(path)
    expected = SUFFIXES.get(path.suffix.lower())
    if expected is None:
        raise ValueError(f"unsupported image type: {path.name}")
    with Image.open(path) as image:
        if image.format != expected:
            raise ValueError(f"{path}: expected {expected}, decoded {image.format}")
        return _finish(image)


def decode_bytes(data: bytes) -> Image.Image:
    """Decode uploaded bytes of any supported format."""
    try:
        image = Image.open(io.BytesIO(data))
    except Exception as exc:  # PIL raises several types for garbage input
        raise ValueError("cannot decode image") from exc
    with image:
        if image.format not in FORMATS:
            raise ValueError(f"unsupported image format: {image.format}")
        return _finish(image)
