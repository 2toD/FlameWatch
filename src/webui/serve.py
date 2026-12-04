"""Start the FlameWatch WebUI from the repository root:

    uv sync --extra webui
    uv run python src/webui/serve.py            # http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Run as a file: replace this directory on sys.path with src/, so `webui` imports as a package.
sys.path[0] = str(Path(__file__).resolve().parents[1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="FlameWatch WebUI：候选框预览、热力图与火点标注")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default=None,
                        help="默认 auto：依次选择支持 BF16 的 CUDA、MPS、CPU")
    parser.add_argument("--weights", type=Path, help="权重目录（默认 $FLAMEWATCH_WEIGHTS_DIR 或 dist/weights）")
    parser.add_argument("--config", type=Path, help="配置目录（默认 $FLAMEWATCH_CONFIG_DIR 或 config）")
    parser.add_argument("--examples", type=Path, help="示例图片目录（默认 dist/selftest/images）")
    parser.add_argument("--reference", type=Path, help='示例参考标签 JSON：{"predictions": {"a.jpg": 1}}')
    parser.add_argument("--max-upload-mb", type=float, default=40)
    args = parser.parse_args(argv)

    import uvicorn

    from webui.server import create_app

    app = create_app(config_dir=args.config, weights_dir=args.weights, device=args.device,
                     examples_dir=args.examples, reference_path=args.reference, max_upload_mb=args.max_upload_mb)
    print(f"FlameWatch WebUI: http://{args.host}:{args.port}", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
