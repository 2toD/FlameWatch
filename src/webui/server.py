"""FastAPI backend for the FlameWatch WebUI. Not part of the finals package.

Routes
  GET  /                         single-page UI
  GET  /api/status               model state, device, fusion threshold
  POST /api/analyze              multipart field ``file`` -> analysis report
  GET  /api/examples             example images (with reference labels if available)
  GET  /api/examples/{name}      original example bytes        (?thumb=1 for a thumbnail)
  POST /api/examples/{name}/analyze
"""

from __future__ import annotations

import io
import json
import logging
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Callable

import anyio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .images import SUFFIXES, decode, decode_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXAMPLES = REPO_ROOT / "dist" / "selftest" / "images"
STATIC = Path(__file__).resolve().parent / "static"
_ANALYSIS_RESPONSES = {200: {"content": {"application/x-ndjson": {"schema": {"type": "string"}}}}}


class ModelHolder:
    """Loads the predictor in a background thread so the UI is reachable immediately."""

    def __init__(self, factory: Callable[[Callable[[str], None]], object]):
        self.factory = factory
        self.predictor = None
        self.state = "idle"
        self.message = ""
        self.error = None
        self.started = None
        self.loaded_seconds = None

    def start(self):
        if self.state in ("loading", "ready"):
            return
        self.state, self.error, self.started = "loading", None, time.time()
        threading.Thread(target=self._load, daemon=True, name="flamewatch-loader").start()

    def _progress(self, message):
        self.message = message

    def _load(self):
        try:
            self.predictor = self.factory(self._progress)
            self.state, self.loaded_seconds = "ready", time.time() - self.started
        except Exception as exc:
            traceback.print_exc()
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"

    def require(self):
        if self.state != "ready":
            detail = self.error if self.state == "error" else f"模型尚未就绪（{self.message or self.state}）"
            raise HTTPException(status_code=503, detail=detail)
        return self.predictor


class _AnalysisStream(StreamingResponse):
    def __init__(self, analyze, size):
        self._analyze = analyze
        self._width, self._height = size
        # Room for the whole protocol, even if the network stops reading.
        self._sender, receiver = anyio.create_memory_object_stream(2)
        super().__init__(receiver, media_type="application/x-ndjson",
                         headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    async def __call__(self, scope, receive, send):
        stopped = threading.Event()

        def preview(detections):
            if not stopped.is_set():
                record = {"type": "preview", "width": self._width, "height": self._height,
                          "detections": detections}
                anyio.from_thread.run_sync(self._sender.send_nowait, JSONResponse(record).body + b"\n")

        def infer():
            try:
                report = self._analyze(on_preview=preview, cancelled=stopped.is_set)
                if not stopped.is_set():
                    return JSONResponse({"type": "result", "report": report}).body + b"\n"
            except Exception as exc:
                if not stopped.is_set():
                    logging.getLogger(__name__).error("Analysis stream failed: %s", type(exc).__name__)
                    return JSONResponse({"type": "error", "detail": "图片分析失败，请重试。"}).body + b"\n"

        async def produce():
            with self._sender:
                terminal = await run_in_threadpool(infer)
                if terminal is not None:
                    self._sender.send_nowait(terminal)

        with self.body_iterator:
            async with anyio.create_task_group() as tasks:
                async def watch_disconnect():
                    # ASGI 2.4+ may report a failed send, but there is no send
                    # during a model branch. Listen for a disconnect as well.
                    await self.listen_for_disconnect(receive)
                    stopped.set()
                    tasks.cancel_scope.cancel()

                tasks.start_soon(watch_disconnect)
                tasks.start_soon(produce)
                try:
                    await self.stream_response(send)
                except OSError:
                    pass  # ASGI send on a closed connection
                finally:
                    stopped.set()
                    tasks.cancel_scope.cancel()
        if self.background is not None:
            await self.background()


def _reference_labels(examples: Path | None, reference_path: Path | None) -> dict:
    """{"predictions": {...}} from an explicit file, the self-test results, or expected_predictions.json."""
    candidates = [reference_path] if reference_path else []
    if examples is not None:
        candidates += [examples.parent / "results" / "directory_predictions.json",
                       examples.parent / "expected_predictions.json"]
    for path in candidates:
        if path is not None and Path(path).is_file():
            return json.loads(Path(path).read_text(encoding="utf-8")).get("predictions", {})
    return {}


def create_app(*, config_dir=None, weights_dir=None, device=None, examples_dir=None, reference_path=None,
               max_upload_mb=40.0, predictor_factory=None, autoload=True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        if autoload:
            holder.start()
        yield

    app = FastAPI(title="FlameWatch WebUI", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
    max_bytes = int(max_upload_mb * 1024 * 1024)

    if predictor_factory is None:
        def predictor_factory(progress):
            from .analyzer import Analyzer

            return Analyzer(config_dir, weights_dir, device, progress=progress)

    holder = ModelHolder(predictor_factory)
    app.state.model = holder

    examples = Path(examples_dir) if examples_dir else (DEFAULT_EXAMPLES if DEFAULT_EXAMPLES.is_dir() else None)
    reference = _reference_labels(examples, reference_path)

    def example_names():
        if examples is None or not examples.is_dir():
            return []
        return sorted(p.name for p in examples.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)

    def example_path(name: str) -> Path:
        if name not in set(example_names()):
            raise HTTPException(status_code=404, detail="no such example")
        return examples / name

    @lru_cache(maxsize=512)
    def thumbnail(name: str) -> bytes:
        image = decode(example_path(name))
        image.thumbnail((320, 320))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=80)
        return buffer.getvalue()

    async def run_analysis(image, filename, stream):
        predictor = holder.require()

        def analyze(**options):
            report = predictor.analyze(image, filename=filename, **options)
            report["id"] = uuid.uuid4().hex[:12]
            if filename in reference:
                report["reference_label"] = reference[filename]
            return report

        if stream:
            return _AnalysisStream(analyze, image.size)
        return JSONResponse(await run_in_threadpool(analyze))

    @app.get("/api/status")
    async def status():
        info = {"state": holder.state, "message": holder.message, "error": holder.error,
                "max_upload_mb": max_upload_mb, "examples": len(example_names())}
        if holder.state == "ready":
            p = holder.predictor
            info.update(device=getattr(p, "device", "?"), threshold=getattr(p, "threshold", None),
                        load_seconds=holder.loaded_seconds)
        return info

    @app.post("/api/reload")
    async def reload():
        if holder.state == "error":
            holder.start()
        return {"state": holder.state}

    @app.post("/api/analyze", responses=_ANALYSIS_RESPONSES)
    async def analyze(file: UploadFile = File(...), stream: bool = False):
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(status_code=413, detail=f"文件超过 {max_upload_mb:g} MB 上限")
        if not data:
            raise HTTPException(status_code=400, detail="空文件")
        try:
            image = await run_in_threadpool(decode_bytes, data)
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=f"无法解析图片：{exc}") from exc
        return await run_analysis(image, file.filename or "upload", stream)

    @app.get("/api/examples")
    async def list_examples():
        return {"items": [{"name": n, "reference_label": reference.get(n)} for n in example_names()]}

    @app.get("/api/examples/{name}")
    async def get_example(name: str, thumb: bool = False):
        if thumb:
            return Response(await run_in_threadpool(thumbnail, name), media_type="image/jpeg",
                            headers={"Cache-Control": "public, max-age=86400"})
        return FileResponse(example_path(name))

    @app.post("/api/examples/{name}/analyze", responses=_ANALYSIS_RESPONSES)
    async def analyze_example(name: str, stream: bool = False):
        image = await run_in_threadpool(decode, example_path(name))
        return await run_analysis(image, name, stream)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
