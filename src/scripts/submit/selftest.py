"""Run on AutoDL, offline, with an unmodified finals package and 200 licensed images."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from datetime import datetime, timezone
from pathlib import Path


CODE = "01-代码"
INFERENCE = f"{CODE}/inference"
WEIGHTS = "02-权重"
SELFTEST = "04-自测数据与结果"
IMAGES = f"{SELFTEST}/images"
SUFFIXES = {".jpg", ".jpeg", ".png"}


def require_directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError(f"not a real directory: {path}")


def require_file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"not an unlinked regular file: {path}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hashes(root, *, images=False):
    hashes = {}
    names = set()
    suffixes = set()

    def walk(directory):
        require_directory(directory)
        for path in sorted(directory.iterdir()):
            if stat.S_ISDIR(path.lstat().st_mode):
                walk(path)
                continue
            require_file(path)
            if images:
                suffix = path.suffix.lower()
                if suffix not in SUFFIXES:
                    raise ValueError(f"unexpected non-image file: {path}")
                name = path.name.casefold()
                if name in names:
                    raise ValueError(f"duplicate image filename: {path}")
                names.add(name)
                suffixes.add(suffix)
            hashes[path.relative_to(root).as_posix()] = sha256(path)

    walk(root)
    if images and (len(hashes) != 200 or not {".jpg", ".png"} <= suffixes):
        raise ValueError(f"expected exactly 200 images including JPG and PNG; got {len(hashes)}, {sorted(suffixes)}")
    if not hashes:
        raise ValueError(f"empty input tree: {root}")
    return hashes


def snapshot(package):
    require_directory(package)
    require_directory(package / SELFTEST)
    return {key: tree_hashes(package / key, images=key == IMAGES) for key in (CODE, WEIGHTS, IMAGES)}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def predictions(path, expected):
    require_file(path)
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(obj, dict) or obj.keys() != {"predictions"}:
        raise ValueError(f"invalid predictions envelope: {path}")
    rows = obj["predictions"]
    if not isinstance(rows, dict) or rows.keys() != expected:
        raise ValueError(f"prediction paths differ from the input paths: {path}")
    for key, value in rows.items():
        if type(value) is not int or value not in (0, 1):
            raise ValueError(f"expected integer 0 or 1 for {key!r}")
    return rows


def invoke(python, entry, arguments, expected, stage, *, keep=None):
    with tempfile.TemporaryDirectory(prefix="child-", dir=stage) as work:
        output = Path(work) / "prediction.json"
        start = time.perf_counter()
        subprocess.run([python, "-B", entry, *arguments, "--output", output],
                       check=True, cwd=work, stdin=subprocess.DEVNULL)
        elapsed = time.perf_counter() - start
        rows = predictions(output, expected)
        if keep is not None:
            output.rename(stage / keep)  # Preserve the directory CLI's original bytes.
    return rows, elapsed


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def require_clean(directory, allowed):
    require_directory(directory)
    extras = sorted(path.name for path in directory.iterdir() if path.name not in allowed)
    if extras:
        raise ValueError(f"refusing to mix or overwrite results; use a clean {directory}: {extras}")


def reproduce(package, python):
    from offline_exec import verify_isolation

    verify_isolation()
    package = package.absolute()
    require_directory(package)
    base = package / SELFTEST
    images = package / IMAGES
    code = package / INFERENCE
    require_clean(base, {"images", "image_manifest.sha256"})
    before = snapshot(package)
    manifest_path = base / "image_manifest.sha256"
    require_file(manifest_path)
    expected_manifest = "".join(f"{digest}  images/{name}\n" for name, digest in sorted(before[IMAGES].items()))
    if manifest_path.read_text(encoding="utf-8") != expected_manifest:
        raise ValueError("self-test bytes differ from image_manifest.sha256")
    for entry in ("infer_single.py", "infer_directory.py"):
        if f"inference/{entry}" not in before[CODE]:
            raise ValueError(f"missing entry: {code / entry}")

    # A crash may leave a hidden staging directory, never a partially published results/.
    # A subsequent run refuses ALL existing extras (including an interrupted stage).
    with tempfile.TemporaryDirectory(prefix=".selftest-", dir=base) as tmp:
        stage = Path(tmp)
        started = datetime.now(timezone.utc).isoformat()
        singles = {}
        single_seconds = 0.0
        single_start = time.perf_counter()
        keys = iter(sorted(before[IMAGES]))

        def single(key):
            return invoke(python, code / "infer_single.py", ["--input", images / key, "--root", images], {key}, stage)

        # Separate interpreters, model instances and output directories; at most four are resident.
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {pool.submit(single, key) for key in islice(keys, 4)}
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    row, seconds = future.result()
                    singles.update(row)
                    single_seconds += seconds
                pending.update(pool.submit(single, key) for key in islice(keys, len(finished)))
        single_wall = time.perf_counter() - single_start
        directory_name = "directory_predictions.json"
        directory, directory_seconds = invoke(python, code / "infer_directory.py", ["--input", images],
                                              before[IMAGES].keys(), stage, keep=directory_name)
        if singles != directory:
            key = next(key for key in singles if singles[key] != directory[key])
            raise ValueError(f"single and directory predictions disagree on {key!r}")
        if snapshot(package) != before or manifest_path.read_text(encoding="utf-8") != expected_manifest:
            raise ValueError("code, weights or self-test images changed during reproduction")

        fires = sum(singles.values())
        write_json(stage / "single_predictions.json", {"predictions": singles})
        write_json(stage / "counts.json", {"total": len(singles), "fire_1": fires, "safe_0": len(singles) - fires})
        (stage / "run.log").write_text(
            f"started_utc={started}\nfinished_utc={datetime.now(timezone.utc).isoformat()}\n"
            "network=kernel_denied_ipv4_ipv6\n"
            f"single_processes=200 max_concurrent=4 single_wall_seconds={single_wall:.6f} "
            f"single_process_seconds_sum={single_seconds:.6f}\n"
            f"directory_processes=1 directory_wall_seconds={directory_seconds:.6f}\n"
            f"matched=200/200 fire_1={fires} safe_0={200 - fires}\ninput_sha256_before_after=identical\n",
            encoding="utf-8",
        )
        write_json(stage / "manifest.json", {
            "algorithm": "sha256", "inputs": before,
            "results": {path.name: sha256(path) for path in stage.iterdir()},
        })
        require_clean(base, {"images", "image_manifest.sha256", stage.name})
        stage.rename(base / "results")  # Single same-filesystem directory rename; never merge files.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="finals package root")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for both inference CLIs")
    args = parser.parse_args()
    python = shutil.which(args.python)
    if python is None:
        parser.error(f"Python interpreter not found: {args.python}")
    try:
        reproduce(args.package, os.path.abspath(python))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"self-test failed: {exc}\n")
    print(args.package / SELFTEST / "results")


if __name__ == "__main__":
    main()
