"""WebUI runtime: offline flags, import paths for the finals code, device selection.

Unlike src/inference/predictor.py (CUDA only, as the finals require), the WebUI also
runs on Apple GPUs (MPS) and the CPU. Nothing here updates parameters.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
INFERENCE = SRC / "inference"  # finals branches, imported flat as in the package
VENDOR = SRC / "vendor"

_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "YOLO_OFFLINE": "true",
    "YOLO_AUTOINSTALL": "false",
    "XFORMERS_DISABLED": "1",  # vendored DINO layers check this at import time
}


def check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise CancelledError("analysis cancelled")


def prepare_environment() -> None:
    """Must run before torch / transformers / ultralytics / vendored DINO are imported."""
    for key, value in _OFFLINE_ENV.items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    warnings.filterwarnings("ignore", message=r"xFormers is (disabled|not available)")
    for path in (VENDOR, INFERENCE):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


@dataclass(frozen=True)
class Runtime:
    device: "object"  # torch.device
    threads: int = 4

    def apply_threads(self) -> None:
        """torch's intra-op thread count can be per OS thread; call from whichever thread runs inference."""
        import torch

        if torch.get_num_threads() != self.threads:
            torch.set_num_threads(self.threads)

    @property
    def kind(self) -> str:
        return self.device.type

    def autocast(self):
        """Use the BF16 precision of the reference ViT-L backbone."""
        import torch

        return torch.autocast(self.device.type, dtype=torch.bfloat16)

    def describe(self) -> str:
        import torch

        if self.device.type == "cuda":
            return f"cuda ({torch.cuda.get_device_name(self.device)})"
        if self.device.type == "mps":
            return "mps (Apple GPU)"
        return f"cpu ({self.threads} threads)"


def select_runtime(preference: str | None = None) -> Runtime:
    """Prefer a BF16-capable CUDA GPU, then Metal on macOS 14+, then CPU."""
    prepare_environment()
    import torch

    pref = (preference or os.environ.get("FLAMEWATCH_DEVICE") or "auto").lower()
    # The older pinned stack materialises the quadratic attention matrix for a 1920px view.
    mps_ready = (torch.backends.mps.is_available() and torch.backends.mps.is_macos_or_newer(14, 0)
                 and torch.__version__ >= (2, 15))
    if pref == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            pref = "cuda"
        else:
            pref = "mps" if mps_ready else "cpu"
    device = torch.device("cuda:0" if pref == "cuda" else pref)

    threads = 4
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("this GPU lacks native BF16 support; run with --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    elif device.type == "mps":
        if not mps_ready:
            raise RuntimeError("MPS needs a Metal GPU, macOS 14+ and the PyTorch 2.15+ build; run with --device cpu")
    elif device.type == "cpu":
        threads = max(1, int(os.environ.get("FLAMEWATCH_THREADS") or os.cpu_count() or 4))
    else:
        raise ValueError(f"unsupported device: {pref}")
    runtime = Runtime(device, threads)
    runtime.apply_threads()
    return runtime
