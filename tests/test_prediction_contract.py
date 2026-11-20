"""The prediction envelope is a contract with the committee: keep it byte-exact.

Pure standard library: importing these modules must not pull torch.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selftest = load(ROOT / "src" / "scripts" / "submit" / "selftest.py", "selftest")
cli = load(ROOT / "src" / "inference" / "inference_cli.py", "inference_cli")


class PredictionEnvelope(unittest.TestCase):
    def write(self, folder: Path, payload) -> Path:
        path = folder / "pred.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_valid_envelope_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(Path(tmp), {"predictions": {"a.jpg": 1, "b.png": 0}})
            rows = selftest.predictions(path, {"a.jpg": 1, "b.png": 0}.keys())
            self.assertEqual(rows, {"a.jpg": 1, "b.png": 0})

    def test_key_set_must_match_the_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(Path(tmp), {"predictions": {"a.jpg": 1}})
            with self.assertRaises(ValueError):
                selftest.predictions(path, {"a.jpg": 1, "b.png": 0}.keys())

    def test_duplicate_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.json"
            path.write_text('{"predictions": {"a.jpg": 1, "a.jpg": 0}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                selftest.predictions(path, ["a.jpg"])

    def test_only_integers_zero_and_one_are_allowed(self):
        for bad in (True, "1", 1.0, 2, None):
            with tempfile.TemporaryDirectory() as tmp:
                path = self.write(Path(tmp), {"predictions": {"a.jpg": bad}})
                with self.assertRaises(ValueError, msg=repr(bad)):
                    selftest.predictions(path, ["a.jpg"])

    def test_extra_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(Path(tmp), {"predictions": {"a.jpg": 1}, "scores": {}})
            with self.assertRaises(ValueError):
                selftest.predictions(path, ["a.jpg"])


class CliOutput(unittest.TestCase):
    def test_save_writes_the_envelope_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "pred.json"
            cli.save(out, {"a.jpg": 1})
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), {"predictions": {"a.jpg": 1}})
            with self.assertRaises(FileExistsError):
                cli.save(out, {"a.jpg": 0})

    def test_image_suffixes_are_case_insensitive_and_recursive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            for name in ("a.JPG", "sub/b.png", "sub/c.jpeg"):
                (root / name).write_bytes(b"x")
            (root / "notes.txt").write_text("skip me", encoding="utf-8")
            found = sorted(p.relative_to(root).as_posix() for p in cli.image_files(root))
            self.assertEqual(found, ["a.JPG", "sub/b.png", "sub/c.jpeg"])


if __name__ == "__main__":
    unittest.main()
