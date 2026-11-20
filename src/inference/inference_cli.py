"""File discovery, relative prediction keys, and atomic UTF-8 JSON output."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

SUFFIXES = {".jpg", ".jpeg", ".png"}


def image_files(root):
    if not root.is_dir():
        raise ValueError(f"input directory does not exist: {root}")
    for path in sorted(root.iterdir()):
        if path.is_symlink() and (path.is_dir() or path.suffix.lower() in SUFFIXES):
            raise ValueError(f"linked image or directory is not supported: {path}")
        if path.is_dir():
            yield from image_files(path)
        elif path.suffix.lower() in SUFFIXES:
            if not path.is_file():
                raise ValueError(f"not an image file: {path}")
            yield path


def save(output, predictions):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump({"predictions": predictions}, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            os.link(tmp, output)
        finally:
            tmp.unlink(missing_ok=True)


def run(directory):
    parser = argparse.ArgumentParser(description="逐图识别火情，输出 UTF-8 JSON（1=火情，0=安全）。")
    parser.add_argument("--input", type=Path, required=True, help="图片目录" if directory else "单张 JPG/JPEG/PNG 图片")
    parser.add_argument("--output", type=Path, required=True, help="预测 JSON 路径")
    if not directory:
        parser.add_argument("--root", type=Path, help="输出键的相对根目录；默认使用图片所在目录")
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".json":
            raise ValueError(f"output must have a .json suffix: {args.output}")
        if os.path.lexists(args.output):
            raise FileExistsError(f"output already exists: {args.output}")
        if args.input.is_symlink():
            raise ValueError(f"input must be a real file or directory: {args.input}")
        source = args.input.resolve(strict=True)
        if directory:
            root = source
            files = list(image_files(root))
            if not files:
                raise ValueError(f"directory contains no JPG/JPEG/PNG images: {root}")
        else:
            if not source.is_file() or source.suffix.lower() not in SUFFIXES:
                raise ValueError(f"expected a JPG/JPEG/PNG file: {source}")
            root = args.root.resolve(strict=True) if args.root else source.parent
            if not root.is_dir() or not source.is_relative_to(root):
                raise ValueError(f"input image is outside --root: {source}")
            files = [source]

        from predictor import Detector

        detector = Detector()
        predictions = {}
        for image in files:
            try:
                predictions[image.relative_to(root).as_posix()] = detector.predict(image)
            except Exception as exc:
                raise RuntimeError(f"cannot predict {image}: {exc}") from exc
        save(args.output, predictions)
    except Exception as exc:
        print(f"inference failed: {exc}", file=sys.stderr)
        return 1
    return 0
