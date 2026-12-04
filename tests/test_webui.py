"""WebUI transport and analysis order, with fake branches (no weights, no GPU).

Skipped where the webui extra is not installed: `uv sync --extra webui`.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from fastapi.testclient import TestClient
    from PIL import Image
except ImportError as exc:  # the CPU-only CI job installs no third-party packages
    raise unittest.SkipTest(f"webui extra not installed: {exc}")

from webui.analyzer import Analyzer
from webui.server import create_app


class FakePredictor:
    device = "fake"
    threshold = 0.0

    def __init__(self):
        self.detections = [{"box": [2, 3, 10, 15], "score": 0.7, "conf": 0.8, "recheck": 0.9}]

    def analyze(self, image, filename=None, *, on_preview=None, cancelled=None):
        if on_preview is not None:
            on_preview(self.detections)
        return {"filename": filename, "width": image.width, "height": image.height,
                "decision": {"fire": True, "label": 1}}


def png_bytes(size=(32, 24)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 80, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


def stream_records(case, response):
    case.assertEqual(response.status_code, 200, response.text)
    case.assertEqual(response.headers["content-type"].split(";")[0], "application/x-ndjson")
    case.assertTrue(response.content.endswith(b"\n"))
    return [json.loads(line) for line in response.content.decode("utf-8").splitlines()]


class Server(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        examples = tmp / "images"
        examples.mkdir()
        (examples / "a.png").write_bytes(png_bytes())
        (tmp / "results").mkdir()  # the self-test layout: dist/selftest/{images,results}
        (tmp / "results" / "directory_predictions.json").write_text('{"predictions": {"a.png": 1}}', encoding="utf-8")
        app = create_app(examples_dir=examples, predictor_factory=lambda progress: FakePredictor(), max_upload_mb=1)
        self.client = self.enterContext(TestClient(app))
        for _ in range(100):
            if self.client.get("/api/status").json()["state"] == "ready":
                break
            time.sleep(0.02)
        self.predictor = self.client.app.state.model.predictor

    def test_index_status_and_static(self):
        self.assertIn("FlameWatch", self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        status = self.client.get("/api/status").json()
        self.assertEqual((status["state"], status["device"], status["examples"]), ("ready", "fake", 1))

    def test_upload_json_and_stream(self):
        body = self.client.post("/api/analyze", files={"file": ("x.png", png_bytes(), "image/png")}).json()
        self.assertTrue(body["width"] == 32 and body["decision"]["label"] == 1 and body["id"])
        preview, result = stream_records(self, self.client.post(
            "/api/analyze?stream=true", files={"file": ("x.png", png_bytes(), "image/png")}))
        self.assertEqual(preview, {"type": "preview", "width": 32, "height": 24, "detections": self.predictor.detections})
        self.assertEqual(result["type"], "result")
        self.assertEqual(result["report"]["filename"], "x.png")

    def test_bad_uploads_fail_before_the_stream_starts(self):
        for suffix in ("", "?stream=true"):
            for data, status in [(b"garbage", 415), (b"", 400), (b"0" * (1024 * 1024 + 10), 413)]:
                response = self.client.post("/api/analyze" + suffix, files={"file": ("x.png", data, "image/png")})
                self.assertEqual(response.status_code, status, (suffix, status))
                self.assertTrue(response.json()["detail"])

    def test_examples_carry_self_test_reference_labels(self):
        self.assertEqual(self.client.get("/api/examples").json()["items"], [{"name": "a.png", "reference_label": 1}])
        self.assertEqual(self.client.get("/api/examples/a.png?thumb=1").headers["content-type"], "image/jpeg")
        self.assertEqual(self.client.get("/api/examples/../secret").status_code, 404)
        self.predictor.detections = []
        preview, result = stream_records(self, self.client.post("/api/examples/a.png/analyze?stream=true"))
        self.assertEqual(preview["detections"], [])
        self.assertEqual(result["report"]["reference_label"], 1)
        self.assertEqual(self.client.post("/api/examples/missing.png/analyze?stream=true").status_code, 404)

    def test_stream_failure_is_safe_and_terminal(self):
        def fail(image, *, on_preview, **kwargs):
            on_preview([])
            raise RuntimeError("private diagnostic")

        url = "/api/examples/a.png/analyze?stream=true"
        self.predictor.analyze = fail
        preview, error = stream_records(self, self.client.post(url))
        self.assertEqual((preview["type"], error["type"]), ("preview", "error"))
        self.assertNotIn("private diagnostic", json.dumps(error))
        self.assertNotIn("report", error)
        del self.predictor.analyze
        self.assertEqual(stream_records(self, self.client.post(url))[-1]["type"], "result")

    def test_disconnect_after_preview_cancels_the_rest(self):
        # TestClient buffers streams; drive ASGI directly so the client leaves between branches.
        resume, observed_cancel = threading.Event(), threading.Event()

        def analyze(image, *, on_preview, cancelled, **kwargs):
            on_preview([])
            if resume.wait(3) and cancelled():
                observed_cancel.set()
            return {}

        self.predictor.analyze = analyze
        path = "/api/examples/a.png/analyze"
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
                 "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
                 "query_string": b"stream=true", "headers": []}

        async def run():
            disconnect = asyncio.Event()

            async def receive():
                await disconnect.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.body":
                    self.assertEqual(json.loads(message["body"])["type"], "preview")
                    disconnect.set()
                    try:
                        await asyncio.Event().wait()  # the client stopped reading
                    finally:
                        resume.set()

            await asyncio.wait_for(self.client.app(scope, receive, send), timeout=5)

        asyncio.run(run())
        self.assertTrue(observed_cancel.is_set())

    def test_not_ready_returns_503(self):
        app = create_app(examples_dir=ROOT, predictor_factory=lambda p: FakePredictor(), autoload=False)
        with TestClient(app) as client:
            for suffix in ("", "?stream=true"):
                response = client.post("/api/analyze" + suffix, files={"file": ("x.png", png_bytes(), "image/png")})
                self.assertEqual(response.status_code, 503)


class AnalysisOrder(unittest.TestCase):
    def setUp(self):
        analyzer = Analyzer.__new__(Analyzer)
        analyzer._lock = threading.Lock()
        analyzer.runtime = SimpleNamespace(apply_threads=lambda: None, describe=lambda: "cpu")
        analyzer.bias, analyzer.threshold, analyzer.coef = -1.0, 0.0, (1.0,) + (0.0,) * 8
        analyzer.detector = SimpleNamespace(analyze=lambda image: ((0.0,), []))
        analyzer.vitl = SimpleNamespace(analyze=lambda image, *, cancelled: ((4.0, 0, 0, 0, 0, 0), {}))
        analyzer.siglip = SimpleNamespace(analyze=lambda image: ((0.0, 0.0), {}))
        self.analyzer = analyzer

    def test_full_image_can_find_fire_after_an_empty_preview(self):
        previews = []
        report = self.analyzer.analyze(Image.new("RGB", (16, 16)), on_preview=previews.append,
                                       explain=False, include_image=False)
        self.assertEqual(previews, [[]])
        self.assertTrue(report["decision"]["fire"])
        self.assertEqual(report["decision"]["score"], 3.0)

    def test_cancel_at_preview_skips_the_full_image_and_releases_the_lock(self):
        stopped = threading.Event()
        vitl = self.analyzer.vitl
        self.analyzer.vitl = SimpleNamespace(analyze=lambda *a, **kw: self.fail("cancelled pass started"))
        with self.assertRaises(CancelledError):
            self.analyzer.analyze(Image.new("RGB", (16, 16)), on_preview=lambda boxes: stopped.set(),
                                  cancelled=stopped.is_set)
        self.analyzer.vitl = vitl
        report = self.analyzer.analyze(Image.new("RGB", (16, 16)), explain=False, include_image=False)
        self.assertEqual(report["decision"]["label"], 1)


if __name__ == "__main__":
    unittest.main()
