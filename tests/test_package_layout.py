"""The packaging mapping is the single source of truth; keep the tree honest.

Pure standard library: these tests run on a CPU-only runner without torch.
"""

from __future__ import annotations

import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INFERENCE = ROOT / "src" / "inference"
EXPECTED_MODULES = {"predictor.py", "detector_branch.py", "siglip_branch.py", "vitl_branch.py",
                    "image_views.py", "inference_cli.py", "infer_single.py", "infer_directory.py"}
FORBIDDEN_IMPORTS = {"scipy", "_paths", "package_submission", "selftest", "offline_exec",
                     "network_guard", "check_runtime", "torch.optim"}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PackagingMapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packager = load(ROOT / "src" / "scripts" / "dev" / "package_submission.py", "package_submission")

    def test_six_top_level_directories(self):
        self.assertEqual(len(self.packager.TOP_LEVEL), 6)
        self.assertEqual(sorted(self.packager.TOP_LEVEL),
                         sorted(["01-代码", "02-权重", "03-运行说明", "04-自测数据与结果",
                                 "05-承诺书", "06-信息核对表"]))

    def test_code_tree_is_inference_plus_vendor(self):
        self.assertEqual(self.packager.CODE_TREES,
                         (("src/inference", "01-代码/inference"), ("src/vendor", "01-代码/vendor")))

    def test_inference_tree_holds_exactly_the_eight_modules(self):
        found = {p.name for p in INFERENCE.glob("*.py")}
        self.assertEqual(found, EXPECTED_MODULES)
        self.assertFalse((INFERENCE / "__init__.py").exists(), "flat imports; no package __init__")
        self.assertFalse((INFERENCE / "vendor").exists(), "vendor is shared, not nested")
        self.assertFalse((INFERENCE / "training").exists(), "training must never ship")

    def test_inference_imports_only_its_own_modules_and_runtime_deps(self):
        allowed_third_party = {"numpy", "torch", "torchvision", "PIL", "transformers", "safetensors",
                               "ultralytics", "cv2", "packaging", "psutil"}
        for path in sorted(INFERENCE.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            for match in re.finditer(r"^(?:from|import)\s+([A-Za-z_][\w.]*)", source, re.M):
                name = match.group(1).split(".")[0]
                self.assertNotIn(name, FORBIDDEN_IMPORTS, f"{path.name} imports {name}")
                if name in {"predictor", "detector_branch", "siglip_branch", "vitl_branch",
                            "image_views", "inference_cli"}:
                    continue
                if name in {"json", "math", "os", "sys", "argparse", "tempfile", "pathlib", "copy",
                            "hashlib", "__future__", "dataclasses", "typing", "itertools", "functools",
                            "collections", "time", "contextlib", "io", "re", "subprocess", "shutil"}:
                    continue
                self.assertIn(name, allowed_third_party, f"{path.name} imports unexpected {name}")

    def test_readme_template_keeps_its_placeholders(self):
        template = (ROOT / "docs" / "submission.md").read_text(encoding="utf-8")
        for token in self.packager.PLACEHOLDERS:
            self.assertIn(token, template, f"docs/submission.md lost {token}")

    def test_packaged_scripts_exist(self):
        for name in self.packager.PACKAGED_SCRIPTS:
            self.assertTrue((ROOT / "src" / "scripts" / "submit" / name).is_file(), name)

    def test_requirements_are_pinned(self):
        for name in ("requirements.txt", "requirements-train.txt"):
            lines = [line.strip() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.startswith("#")]
            self.assertTrue(lines, f"{name} is empty")
            for line in lines:
                spec = line.split(";", 1)[0]  # environment markers may compare platform releases with >=
                self.assertNotIn(">=", spec, f"{name}: floating specifier {line}")
                self.assertNotIn("+cu128", line, f"{name}: local version label breaks plain pip")
                self.assertRegex(line, r"^[A-Za-z0-9_.\-]+==", f"{name}: unpinned line {line}")
        train = (ROOT / "requirements-train.txt").read_text(encoding="utf-8")
        self.assertIn("scipy==", train)

    def test_big_inputs_are_gitignored(self):
        """Ask git, not the file text: an inline `#` comment silently disables a pattern."""
        import subprocess
        probes = ["data/dataset/rows.json", "runs/x/weights/a.pt", "out/submission/x.py",
                  "dist/weights/dinov3_vitl16.pth", "dist/selftest/images/selftest_001.png",
                  "flamewatch/tools/finals_fit.py"]
        for probe in probes:
            result = subprocess.run(["git", "check-ignore", "-q", "--no-index", probe], cwd=ROOT)
            self.assertEqual(result.returncode, 0, f"{probe} is not ignored")
        for probe in ("src/inference/predictor.py", "dist/metadata/runtime_audit.json", "dist/.gitkeep"):
            result = subprocess.run(["git", "check-ignore", "-q", "--no-index", probe], cwd=ROOT)
            self.assertEqual(result.returncode, 1, f"{probe} must stay tracked")


if __name__ == "__main__":
    unittest.main()
