"""Stage 200 old contest images exclusively for the finals reproduction check."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

COUNT = 200
SEED = b"flamewatch-finals-selftest-20261118\0"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage(source, out):
    # Filename hashes choose the reproduction inputs only. No model or scores are loaded.
    candidates = []
    for path in source.iterdir():
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected an original JPEG file: {path}")
        candidates.append((hashlib.sha256(SEED + path.name.encode("utf-8")).digest(), path))
    candidates.sort()
    members = []
    seen = set()
    for _, path in candidates:
        digest = sha256(path)
        if digest in seen:
            continue
        seen.add(digest)
        name = f"selftest_{len(members) + 1:03d}.jpg"
        shutil.copyfile(path, out / name)
        if sha256(out / name) != digest:
            raise ValueError(f"copy checksum mismatch: {path.name}")
        members.append({"original": path.name, "staged": name, "sha256": digest})
        if len(members) == COUNT:
            break
    if len(members) != COUNT:
        raise ValueError(f"only {len(members)} distinct JPEGs found; need {COUNT}")
    (out / "source.json").write_text(json.dumps(members, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def materialize(source, out, png):
    # Byte copies only. The separately licensed PNG exercises native PNG/grayscale decoding.
    if png is None or sha256(png) != "b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a":
        raise ValueError("expected scikit-image v0.25.2 camera.png (Lav Varshney, CC0)")
    members = json.loads((source / "source.json").read_text(encoding="utf-8"))
    expected = [f"selftest_{i:03d}.jpg" for i in range(1, COUNT + 1)]
    if [row["staged"] for row in members] != expected or len({row["sha256"] for row in members}) != COUNT:
        raise ValueError("invalid reproduction source manifest")
    shutil.copyfile(png, out / "selftest_001.png")
    for row in members[1:]:
        src = source / row["staged"]
        if src.is_symlink() or sha256(src) != row["sha256"]:
            raise ValueError(f"source checksum mismatch: {src.name}")
        shutil.copyfile(src, out / src.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("stage", "materialize"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--png", type=Path, help="original CC0 camera.png for materialize")
    args = parser.parse_args()
    target = args.output.absolute()
    if os.path.lexists(target):
        parser.exit(2, f"refusing to replace {target}\n")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        new = Path(temp) / "images"
        new.mkdir()
        if args.operation == "stage":
            stage(args.source, new)
        else:
            materialize(args.source, new, args.png)
        new.rename(target)


if __name__ == "__main__":
    main()
