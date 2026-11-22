"""Assemble the six-directory competition package from the repository and dist/.

The mapping below is the single source of truth for what ships: CI and
tests/test_package_layout.py check the same constants, so a file that is added to
one side and forgotten on the other fails loudly instead of silently leaking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # src/scripts/dev/ -> repository root

TOP_LEVEL = ("01-代码", "02-权重", "03-运行说明", "04-自测数据与结果", "05-承诺书", "06-信息核对表")

# 仓库路径 -> 包内路径（唯一映射表）
CODE_TREES = (("src/inference", "01-代码/inference"),
              ("src/vendor", "01-代码/vendor"))
CONFIG_FILES = (("config/fusion.json", "02-权重/fusion.json"),
                ("config/siglip/config.json", "02-权重/siglip/config.json"),
                ("config/siglip/preprocessor_config.json", "02-权重/siglip/preprocessor_config.json"))
PACKAGED_SCRIPTS = ("selftest.py", "offline_exec.py", "network_guard.py", "check_runtime.py")
METADATA_FILES = ("来源与使用范围.md", "自测图片来源.json", "runtime_audit.json")
LICENSE_FILES = ("Apache-2.0.txt", "DINOv3.md", "Ultralytics-AGPL-3.0.txt",
                 "uv-LICENSE-APACHE.txt", "uv-LICENSE-MIT.txt")
WEIGHT_FILES = ("dinov2_vitb14_pretrain.pth", "dinov3_vitl16.pth", "siglip/model.safetensors",
                "siglip_heads.pt", "vitl_heads.pt", "fire_yolo.pt", "rechecker.pt")
PLEDGE = "承诺书.pdf"
TEAM_SHEET = "信息核对表.xlsx"
PLACEHOLDERS = ("{{SHA256SUMS}}", "{{WEIGHTS}}", "{{RUNTIME}}", "{{SELFTEST}}")
TEXT_SUFFIXES = {".py", ".json", ".md", ".txt", ".toml", ".lock", ".yml", ".yaml", ".svg", ".cfg", ".ini"}


class PackagingError(RuntimeError):
    """Raised when the inputs cannot form a correct package."""


# ── 基础工具 ──────────────────────────────────────────────────────────────
def ignored(path: Path) -> bool:
    """Build leftovers must never reach the submission package."""
    return path.name in {"__pycache__", ".DS_Store", ".pytest_cache"} or path.suffix in {".pyc", ".pyo"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_tree(source: Path, target: Path) -> bool:
    if not source.is_dir():
        return False
    copied = False
    for item in sorted(source.iterdir()):
        if ignored(item):
            continue
        destination = target / item.name
        if item.is_dir():
            copied = copy_tree(item, destination) or copied
        else:
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
            copied = True
    return copied


def copy_file(source: Path, target: Path, required: bool) -> bool:
    if not source.is_file():
        if required:
            raise PackagingError(f"required file is missing: {source}")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return True


def pledge_pages(path: Path) -> int | None:
    """Page count of the signed scan, when pypdf happens to be installed."""
    try:
        from pypdf import PdfReader            # optional: uv run --no-project --with pypdf
    except ImportError:
        return None
    try:
        return len(PdfReader(str(path)).pages)
    except Exception as exc:                   # noqa: BLE001 - a broken PDF must not pass silently
        raise PackagingError(f"cannot read {path.name}: {exc}") from exc


def one_file(folder: Path, suffix: str) -> Path | None:
    """The optional signed PDF / filled table: exactly one, fixed name."""
    candidates = sorted(p for p in folder.glob(f"*{suffix}") if p.is_file())
    if len(candidates) > 1:
        raise PackagingError(f"expected at most one {suffix} in {folder}: {[p.name for p in candidates]}")
    return candidates[0] if candidates else None


# ── 权重与冻结链 ──────────────────────────────────────────────────────────
def verify_manifest(weights: Path) -> dict | None:
    """Check dist/weights/MANIFEST.json against the bytes and against config/."""
    path = weights / "MANIFEST.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "flamewatch.weights.v1":
        raise PackagingError(f"{path}: unexpected schema")
    for name, digest in manifest.get("files", {}).items():
        candidate = weights / name
        if not candidate.is_file():
            raise PackagingError(f"{path} lists a missing weight: {name}")
        if sha256(candidate) != digest:
            raise PackagingError(f"{name} does not match MANIFEST.json")
    for name, digest in manifest.get("config_sha256", {}).items():
        candidate = ROOT / "config" / name
        if not candidate.is_file() or sha256(candidate) != digest:
            raise PackagingError(f"config/{name} changed since the weights were frozen")
    return manifest


def copy_weights(weights: Path, target: Path, required: bool) -> bool:
    present = [name for name in WEIGHT_FILES if (weights / name).is_file()]
    if not present:
        if required:
            raise PackagingError(f"no weights in {weights}; run finalize_weights.py first")
        print("warning: no weights found; 02-权重 will contain configuration only", file=sys.stderr)
        return False
    missing = [name for name in WEIGHT_FILES if name not in present]
    if missing:
        raise PackagingError(f"incomplete weights in {weights}: missing {missing}")
    for name in WEIGHT_FILES:
        copy_file(weights / name, target / name, required=True)
    copy_file(weights / "MANIFEST.json", target / "MANIFEST.json", required=True)
    return True


def weights_rows(weights: Path) -> list[dict]:
    rows = []
    links = {}
    link_file = weights.parent / "weights-links.json"
    if link_file.is_file():
        links = json.loads(link_file.read_text(encoding="utf-8"))
    for name in WEIGHT_FILES:
        candidate = weights / name
        if not candidate.is_file():
            continue
        entry = links.get(name, {})
        rows.append({"name": name, "bytes": candidate.stat().st_size, "sha256": sha256(candidate),
                     "url": entry.get("url", ""), "code": entry.get("code", "")})
    return rows


# ── README 渲染 ───────────────────────────────────────────────────────────
def render_readme(template: Path, package: Path, weights: Path, weights_present: bool) -> str:
    text = template.read_text(encoding="utf-8")
    missing = [token for token in PLACEHOLDERS if token not in text]
    if missing:
        raise PackagingError(f"{template} lacks placeholders: {missing}")

    skip = {"03-运行说明/README.md", "03-运行说明/SHA256SUMS"}
    sums = "\n".join(f"{sha256(p)}  {p.relative_to(package).as_posix()}"
                     for p in sorted(package.rglob("*"))
                     if p.is_file() and p.relative_to(package).as_posix() not in skip)
    text = text.replace("{{SHA256SUMS}}", "```text\n" + sums + "\n```")

    if weights_present:
        rows = weights_rows(weights)
        table = ["| 文件（相对 `02-权重/`） | 大小 | SHA-256 | 下载 |", "| --- | --- | --- | --- |"]
        for row in rows:
            where = f"[链接]({row['url']})" + (f" 提取码 `{row['code']}`" if row["code"] else "") if row["url"] else "**待填**"
            table.append(f"| `{row['name']}` | {row['bytes']:,} B | `{row['sha256']}` | {where} |")
        text = text.replace("{{WEIGHTS}}", "\n".join(table))
    else:
        text = text.replace("{{WEIGHTS}}", "本次产物不含权重（结构测试包），正式交付请补齐 `02-权重/` 的 7 个文件。")

    audit = ROOT / "dist" / "metadata" / "runtime_audit.json"
    if audit.is_file():
        data = json.loads(audit.read_text(encoding="utf-8"))
        text = text.replace("{{RUNTIME}}", "\n".join([
            f"- 操作系统：{data.get('os', '未知')}",
            f"- Python：{data.get('python', '未知')}",
            f"- 框架：{data.get('framework', '未知')}（CUDA {data.get('cuda', '未知')}）",
            f"- GPU：{data.get('gpu', '未知')}，{data.get('gpu_total_bytes', 0) / 2**30:.0f} GiB",
            f"- 实测峰值：CUDA reserved {data.get('two_image_peak_cuda_reserved_bytes', 0) / 2**30:.1f} GiB，"
            f"进程 RSS {data.get('two_image_peak_process_rss_bytes', 0) / 2**30:.1f} GiB",
        ]))
    else:
        text = text.replace("{{RUNTIME}}", "- 见 `runtime_audit.json`（缺失）")

    counts = ROOT / "dist" / "selftest" / "results" / "counts.json"
    log = ROOT / "dist" / "selftest" / "results" / "run.log"
    if counts.is_file():
        data = json.loads(counts.read_text(encoding="utf-8"))
        lines = [f"- 共 {data.get('total', 0)} 张：判火 {data.get('fire_1', 0)} 张，判安全 {data.get('safe_0', 0)} 张",
                 "- 单图入口 200 次与目录入口 1 次逐键一致"]
        if log.is_file():
            lines.append("- " + " ".join(log.read_text(encoding="utf-8").split())[:400])
        text = text.replace("{{SELFTEST}}", "\n".join(lines))
    else:
        text = text.replace("{{SELFTEST}}", "- 尚无自测结果，必须在冻结权重后运行 selftest.py")
    return text


def write_checksums(package: Path) -> None:
    output = package / "03-运行说明" / "SHA256SUMS"
    rows, crlf = [], []
    for path in sorted(package.rglob("*")):
        if path.is_file() and path != output:
            rows.append(f"{sha256(path)}  {path.relative_to(package).as_posix()}")
            if path.suffix.lower() in TEXT_SUFFIXES and b"\r\n" in path.read_bytes()[:65536]:
                crlf.append(path.relative_to(package).as_posix())
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    if crlf:
        print(f"warning: {len(crlf)} text files use CRLF (first: {crlf[0]}); hashes will differ from "
              f"a package assembled on Linux", file=sys.stderr)


def selftest_manifest_matches(package: Path) -> bool:
    manifest = package / "04-自测数据与结果" / "results" / "manifest.json"
    if not manifest.is_file():
        return False
    data = json.loads(manifest.read_text(encoding="utf-8"))
    inputs = data.get("inputs", {})
    for key, folder in (("01-代码", package / "01-代码"), ("02-权重", package / "02-权重")):
        recorded = inputs.get(key)
        if not isinstance(recorded, dict):
            return False
        current = {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(folder.rglob("*")) if p.is_file()}
        if recorded != current:
            return False
    return True


# ── 组装 ──────────────────────────────────────────────────────────────────
def write_package_dockerfile(package: Path) -> None:
    dockerfile = ('FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04\n'
                  'ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \\\n'
                  '    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false\n'
                  'RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv '
                  'libgl1 libglib2.0-0 \\\n    && rm -rf /var/lib/apt/lists/*\n'
                  'COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /uvx /bin/\n'
                  'WORKDIR /app\n'
                  'COPY 03-运行说明/requirements.txt /tmp/flamewatch/\n'
                  'RUN uv venv /opt/flamewatch-venv && VIRTUAL_ENV=/opt/flamewatch-venv '
                  'uv pip install --no-cache -r /tmp/flamewatch/requirements.txt\n'
                  'ENV VIRTUAL_ENV=/opt/flamewatch-venv PATH="/opt/flamewatch-venv/bin:$PATH"\n'
                  'COPY 01-代码 ./01-代码\nCOPY 02-权重 ./02-权重\n'
                  'ENTRYPOINT ["python"]\n')
    (package / "03-运行说明" / "Dockerfile").write_text(dockerfile, encoding="utf-8")


def verify_layout(package: Path) -> None:
    """The committee requires exactly six top-level directories and nothing else."""
    entries = sorted(path.name for path in package.iterdir())
    if entries != sorted(TOP_LEVEL):
        raise PackagingError(f"unexpected package layout: {entries}")
    for name in TOP_LEVEL:
        if not (package / name).is_dir():
            raise PackagingError(f"package entry is not a directory: {package / name}")
    if not (package / "03-运行说明" / "SHA256SUMS").is_file():
        raise PackagingError("03-运行说明/SHA256SUMS is missing")
    for entry in ("inference/infer_single.py", "inference/infer_directory.py"):
        if not (package / "01-代码" / entry).is_file():
            raise PackagingError(f"missing entry point: 01-代码/{entry}")
    for forbidden in ("src", "training", "tests", "data", "runs", "out"):
        if (package / "01-代码" / forbidden).exists():
            raise PackagingError(f"non-inference tree leaked into 01-代码: {forbidden}")


def assemble(output: Path, *, require_weights: bool, require_forms: bool, require_selftest: bool = False) -> dict:
    if output.exists():
        raise PackagingError(f"output already exists: {output}")
    if not (ROOT / "src" / "inference").is_dir():
        raise PackagingError("src/inference is missing")
    if not (ROOT / "config" / "fusion.json").is_file():
        raise PackagingError("config/fusion.json is missing")

    output.mkdir(parents=True)
    for name in TOP_LEVEL:
        (output / name).mkdir()

    for source, target in CODE_TREES:
        if not copy_tree(ROOT / source, output / target):
            raise PackagingError(f"required tree is empty or missing: {source}")
    for source, target in CONFIG_FILES:
        copy_file(ROOT / source, output / target, required=True)

    weights = ROOT / "dist" / "weights"
    manifest = verify_manifest(weights) if weights.is_dir() else None
    weights_present = copy_weights(weights, output / "02-权重", require_weights)

    docs = output / "03-运行说明"
    copy_file(ROOT / "requirements.txt", docs / "requirements.txt", required=True)
    write_package_dockerfile(output)
    for name in PACKAGED_SCRIPTS:
        copy_file(ROOT / "src" / "scripts" / "submit" / name, docs / name, required=True)
    for name in LICENSE_FILES:
        copy_file(ROOT / "docs" / "licenses" / name, docs / "licenses" / name, required=True)
    metadata_present = False
    for name in METADATA_FILES:
        metadata_present = copy_file(ROOT / "dist" / "metadata" / name, docs / name, required=False) or metadata_present
    if not metadata_present:
        print("warning: dist/metadata has none of the expected files", file=sys.stderr)

    copy_tree(ROOT / "dist" / "selftest", output / "04-自测数据与结果")
    if not (output / "04-自测数据与结果" / "images").is_dir():
        # Like the weights, the 200 self-test images are not in Git; a checkout without them
        # (CI) still assembles the layout, a release passes --require-selftest.
        if require_selftest:
            raise PackagingError("dist/selftest/images is missing")
        print("warning: dist/selftest/images is missing; 04-自测数据与结果 holds no self-test images", file=sys.stderr)

    forms_missing = []
    pledge = one_file(ROOT / "dist", ".pdf")
    if pledge is None:
        forms_missing.append("dist/承诺书.pdf")
    else:
        copy_file(pledge, output / "05-承诺书" / PLEDGE, required=True)
        pages = pledge_pages(pledge)
        if pages is None:
            print("warning: pypdf is not installed, the 1-page rule for 承诺书 was not verified "
                  "(run with --with pypdf==6.1.1 to check)", file=sys.stderr)
        elif pages != 1:
            raise PackagingError(f"承诺书 must be a single page, {pledge.name} has {pages}")
    sheet = one_file(ROOT / "dist", ".xlsx")
    if sheet is None:
        forms_missing.append("dist/信息核对表.xlsx")
    else:
        copy_file(sheet, output / "06-信息核对表" / TEAM_SHEET, required=True)
    if forms_missing:
        if require_forms:
            raise PackagingError("signed forms are missing: " + ", ".join(forms_missing))
        print("warning: signed forms missing, 05-承诺书 and 06-信息核对表 stay empty: "
              + ", ".join(forms_missing), file=sys.stderr)

    readme = render_readme(ROOT / "docs" / "submission.md", output, weights, (output / "02-权重" / "MANIFEST.json").is_file())
    (docs / "README.md").write_text(readme, encoding="utf-8")
    write_checksums(output)
    verify_layout(output)
    if not selftest_manifest_matches(output):
        print("warning: 04-自测数据与结果/results/manifest.json does not match the packaged code and "
              "weights; re-run selftest.py after freezing and copy the results back into dist/selftest",
              file=sys.stderr)
    return {"weights": weights_present, "manifest": manifest is not None,
            "forms_missing": forms_missing, "metadata": metadata_present}


def archive(source: Path, destination: Path) -> None:
    if destination.exists():
        raise PackagingError(f"archive already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as bundle:
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source).as_posix()
            if path.is_dir():
                bundle.writestr(relative.rstrip("/") + "/", "")
            elif path.is_file():
                bundle.write(path, relative)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "out" / "submission")
    parser.add_argument("--archive", type=Path, help="also write a ZIP containing the package")
    parser.add_argument("--require-weights", action="store_true", help="fail when 02-权重 lacks the 7 tensors")
    parser.add_argument("--require-forms", action="store_true", help="fail when the signed PDF or the table is missing")
    parser.add_argument("--require-selftest", action="store_true", help="fail when dist/selftest/images is missing")
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        info = assemble(output, require_weights=args.require_weights, require_forms=args.require_forms,
                        require_selftest=args.require_selftest)
        if args.archive:
            archive(output, args.archive.resolve())
            print(f"archived {args.archive.resolve()}")
        print(f"assembled {output}")
        print(f"weights={'present' if info['weights'] else 'missing'} "
              f"manifest={'present' if info['manifest'] else 'missing'} "
              f"forms={'complete' if not info['forms_missing'] else 'missing'}")
    except (OSError, PackagingError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        print(f"packaging failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
