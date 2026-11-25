"""Geometry depends only on this image's displayed dimensions."""

from pathlib import Path

from PIL import Image, ImageOps


def windows(width, height):
    if width < 1 or height < 1:
        raise ValueError("image has no pixels")
    w, h = (3 * width + 4) // 5, (3 * height + 4) // 5
    return [(x, y, x + w, y + h) for y in dict.fromkeys((0, height - h))
            for x in dict.fromkeys((0, width - w))]


def tiles(width, height, cols=4, rows=3):
    """Overlapping fine tiles: cols x rows on a landscape image (rows x cols on a portrait one), each 1.2/n of a side."""
    if width < 1 or height < 1:
        raise ValueError("image has no pixels")
    if width < height:
        cols, rows = rows, cols
    w, h = max(1, (6 * width) // (5 * cols)), max(1, (6 * height) // (5 * rows))
    xs = [round(i * (width - w) / (cols - 1)) for i in range(cols)]
    ys = [round(j * (height - h) / (rows - 1)) for j in range(rows)]
    return [(x, y, x + w, y + h) for y in ys for x in xs]


def decode(path: Path):
    with Image.open(path) as image:
        expected = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}[path.suffix.lower()]
        if image.format != expected:
            raise ValueError(f"{path}: expected {expected}, decoded {image.format}")
        image.load()
        ImageOps.exif_transpose(image, in_place=True)
        return image.convert("RGB")
