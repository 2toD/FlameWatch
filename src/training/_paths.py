"""Path resolution shared by the finals training tools.

The repository keeps inference code in ``src/inference``, the frozen JSON
configuration in ``config/`` and the trained or public weights in
``dist/weights/``. A competition package instead holds ``01-代码/inference`` and
``02-权重``. The same tools must run against both, so ``--package`` keeps the
packaged layout working while ``--code/--weights/--config`` make the repository
layout the default.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repository root
CODE_SUFFIX = Path("01-代码") / "inference"
WEIGHTS_SUFFIX = Path("02-权重")


def resolve_layout(package=None, code=None, weights=None, config=None):
    """Return the absolute (code, weights, config) folders for either layout."""
    if package is not None:
        root = Path(package).resolve()
        code = code or root / CODE_SUFFIX
        weights = weights or root / WEIGHTS_SUFFIX
        config = config or root / WEIGHTS_SUFFIX
    return (Path(code or ROOT / "src" / "inference").resolve(),
            Path(weights or ROOT / "dist" / "weights").resolve(),
            Path(config or ROOT / "config").resolve())


def add_source_paths(code: Path) -> None:
    """Import the inference modules and their vendored backbones from `code`."""
    for folder in (Path(code), Path(code).parent / "vendor"):
        text = str(folder)
        if text not in sys.path:
            sys.path.insert(0, text)
