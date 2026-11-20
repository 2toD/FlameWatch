"""Geometry depends only on this image's displayed dimensions."""

from pathlib import Path

from PIL import Image, ImageOps


def windows(width, height):
    if width < 1 or height < 1:
        raise ValueError("image has no pixels")
    w, h = (3 * width + 4) // 5, (3 * height + 4) // 5
    return [(x, y, x + w, y + h) for y in dict.fromkeys((0, height - h))
            for x in dict.fromkeys((0, width - w))]


def decode(path: Path):
    with Image.open(path) as image:
        expected = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}[path.suffix.lower()]
        if image.format != expected:
            raise ValueError(f"{path}: expected {expected}, decoded {image.format}")
        image.load()
        ImageOps.exif_transpose(image, in_place=True)
        return image.convert("RGB")
