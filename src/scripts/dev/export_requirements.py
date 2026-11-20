"""Regenerate requirements.txt / requirements-train.txt from uv.lock.

`uv.lock` is the development source of truth and resolves torch from the PyTorch
CUDA index, so it pins the local version `2.8.0+cu128`. A machine that only has
plain `pip` cannot install a `+cu128` local version, while PyPI's `torch==2.8.0`
wheel for Linux *is* the CUDA 12.8 build (it pulls `nvidia-*-cu12==12.8.x`).
These two flat lists are therefore exported from the lock and stripped of local
version labels, so `pip install -r requirements.txt` works everywhere.

    python src/scripts/dev/export_requirements.py            # rewrite the files
    python src/scripts/dev/export_requirements.py --check     # CI: fail on drift
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HEADER = ("# 由 uv.lock 自动生成，请勿手工修改：\n"
          "#   python src/scripts/dev/export_requirements.py\n"
          "# 已去掉 +cu128 等本地版本号；PyPI 的 torch==2.8.0 就是 CUDA 12.8 构建。\n")
TARGETS = {"requirements.txt": [], "requirements-train.txt": ["--extra", "train"]}
LOCAL_VERSION = re.compile(r"^(?P<name>[^=;\s]+)==(?P<version>[^;\s]+)\+(?P<local>[^;\s]+)(?P<rest>.*)$")


def exported(extra_args: list[str]) -> str:
    command = ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", "--no-annotate",
               "--format", "requirements-txt", *extra_args]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{' '.join(command)} failed:\n{result.stderr}")
    lines = []
    for line in result.stdout.replace("\r\n", "\n").splitlines():
        if line.startswith("#"):
            continue
        match = LOCAL_VERSION.match(line)
        # torch/torchvision keep the same pinned upstream release without the local label.
        lines.append(f"{match['name']}=={match['version']}{match['rest']}" if match else line)
    return HEADER + "\n".join(lines).strip("\n") + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="do not write, fail when a file is stale")
    args = parser.parse_args()
    stale = []
    for name, extra_args in TARGETS.items():
        content = exported(extra_args)
        path = ROOT / name
        if args.check:
            current = path.read_text(encoding="utf-8").replace("\r\n", "\n") if path.is_file() else ""
            if current != content:
                stale.append(name)
        else:
            path.write_text(content, encoding="utf-8")
            print(f"wrote {name} ({content.count(chr(10))} lines)")
    if stale:
        print("stale, rerun export_requirements.py: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
