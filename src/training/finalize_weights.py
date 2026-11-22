"""Freeze one training run into dist/weights and record everything it depends on.

`finals_fit.py` writes into a fresh run directory (it refuses to overwrite), so the
promotion step is deliberate: this script copies the seven tensors to `dist/weights/`
and writes `MANIFEST.json` that binds them to the repository commit, the frozen
configuration and the supervised row manifest. `package_submission.py` refuses to
build a package whose MANIFEST.json no longer matches `config/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from _paths import ROOT

SCHEMA = "flamewatch.weights.v1"
WEIGHT_FILES = ("dinov2_vitb14_pretrain.pth", "dinov3_vitl16.pth", "siglip/model.safetensors",
                "siglip_heads.pt", "vitl_heads.pt", "fire_yolo.pt", "rechecker.pt")
CONFIG_FILES = ("fusion.json", "siglip/config.json", "siglip/preprocessor_config.json")
ROWS_SHA = "f3be1c822c0a29c8a4857727f1953adaa42d620f04626d31dbf5d7422907ab7d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", type=Path,
                        help="run weights folder written by finals_fit.py; default is --to itself")
    parser.add_argument("--to", dest="target", type=Path, default=ROOT / "dist" / "weights")
    parser.add_argument("--config", type=Path, default=ROOT / "config")
    parser.add_argument("--rows", type=Path, default=ROOT / "data" / "dataset" / "rows.json")
    parser.add_argument("--tag", default="")
    parser.add_argument("--force", action="store_true", help="replace an existing dist/weights")
    args = parser.parse_args()

    source = args.source.resolve() if args.source else args.target.resolve()
    target = args.target.resolve()
    missing = [name for name in WEIGHT_FILES if not (source / name).is_file()]
    if missing:
        raise SystemExit(f"incomplete run: {source} lacks {missing}")
    if target.exists() and any(target.iterdir()) and not args.force:
        raise SystemExit(f"{target} already holds a frozen version; pass --force to replace it")

    rows_sha = sha256(args.rows) if args.rows.is_file() else ROWS_SHA
    if rows_sha != ROWS_SHA:
        raise SystemExit(f"{args.rows} is not the supervised row manifest the tools expect")
    config_sha = {}
    for name in CONFIG_FILES:
        candidate = args.config / name
        if not candidate.is_file():
            raise SystemExit(f"missing configuration: {candidate}")
        config_sha[name] = sha256(candidate)

    manifest = {
        "schema": SCHEMA,
        "tag": args.tag or git("describe", "--tags", "--always") or "unknown",
        "commit": git("rev-parse", "HEAD"),
        "config_sha256": config_sha,
        "files": {name: sha256(source / name) for name in WEIGHT_FILES},
        "training": {"rows_sha256": rows_sha, "seed": 20261118, "select": "all"},
    }

    target.mkdir(parents=True, exist_ok=True)
    for name in WEIGHT_FILES:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        # A run folder may hold hard links to the files already in place (cp -al); copying onto itself fails.
        if source != target and not (destination.exists() and destination.samefile(source / name)):
            shutil.copy2(source / name, destination)
        if sha256(destination) != manifest["files"][name]:
            raise SystemExit(f"checksum mismatch for {name}")
    (target / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    print(json.dumps({"target": str(target), "tag": manifest["tag"], "commit": manifest["commit"],
                      "files": len(manifest["files"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
