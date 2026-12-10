#!/usr/bin/env python3
"""Launch the local Vision Workbench dashboard."""

import argparse
import json
import math
import tempfile
import threading
import time
from collections import Counter, deque
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import plate_poc
from plate_poc import Box
from plate_review import CPUReader, PlateReview
from latest import LatestFrames
from measured_plate_replay import install_replay

WEB = Path(__file__).resolve().parent / "web"
MAX_UPLOAD = 250 * 1024 * 1024
MAX_UPLOAD_STORAGE = 1024 * 1024 * 1024
MAX_UPLOAD_FILES = 32
MAX_ANALYSIS_FRAMES = 3_600
MAX_ANALYSIS_SECONDS = 120
MAX_ANALYSIS_WALL_SECONDS = 180
MAX_ANALYSIS_PIXELS = 1_920 * 1_080


@dataclass
class Source:
    kind: str
    value: str | int | None
    name: str
    loop: bool = True


def live_source(value):
    if value.isdecimal():
        return int(value)
    parsed = urlsplit(value)
    if parsed.scheme in {"rtsp", "rtsps", "http", "https"} and parsed.hostname:
        return value
    raise ValueError("Enter a camera index (such as 0) or an RTSP/HTTP stream URL.")


class Workbench:
    def __init__(self, args, uploads):
        self.args = args
        self.uploads = uploads
        self.upload_lock = threading.Lock()
        self.capture_paths = {}
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.source_change = threading.Event()
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.plate_model = None
        self.feed = None
        self.layer_snapshot = {}
        self.layer_stats = {}
        self.errors = {}
        self.events = deque(maxlen=200)
        self.plate_reviews = deque(maxlen=18)
        self.recent_raw = deque(maxlen=18)
        self.pinned = None
        self.latest = None
        self.stats = {}
        self.frame_id = 0
        self.last_frame_at = None
        self.session = 0
        self.source = Source("demo", None, "Synthetic plate demo")
        self.status = "Starting"
        self.message = ""
        if args.video:
            self.source = Source("video", str(args.video.resolve()), args.video.name)
        elif args.camera is not None:
            self.source = Source("live", live_source(args.camera), "Live camera")
        self.plate_review = (
            PlateReview(lambda: CPUReader(args.ocr_model),
                        lambda session: not self.interrupted(session), self.publish_plate_review)
            if args.background_plate_review else None
        )

    def set_source(self, source):
        with self.lock:
            if self.feed is not None:
                self.feed.close(cancel=True)
            if self.source.kind == "analysis" and self.session not in self.capture_paths:
                Path(self.source.value).unlink(missing_ok=True)
            self.source = source
            self.session += 1
            self.status = "Starting"
            self.message = ""
            self.events.clear()
            self.plate_reviews.clear()
            self.recent_raw.clear()
            self.pinned = self.latest = None
            self.last_frame_at = None
            self.stats = {}
            self.layer_snapshot = {}
            self.layer_stats = {}
            self.errors.clear()
            self.source_change.set()

    def state(self):
        with self.lock:
            events = list(self.events)[-18:]
            if self.plate_reviews:
                events = sorted([*events, *self.plate_reviews], key=lambda event: event["at"])[-18:]
            if self.source.kind == "demo":
                ocr_status = "off"
            elif "plates" in self.errors:
                ocr_status = "unavailable"
            else:
                ocr_status = "ready" if self.plate_model is not None else "loading"
            return {"ocr_status": ocr_status, "source": self.source.name, "kind": self.source.kind, "session": self.session,
                    "status": self.status, "message": self.message, "stats": dict(self.stats),
                    "layer_errors": dict(self.errors), "events": events, "device": self.args.device}

    def frame(self):
        with self.lock:
            return self.latest

    def pin(self, frame_id, session=None):
        with self.lock:
            if not self.recent_raw or (session is not None and self.session != session):
                raise ValueError("Wait for a frame from the current source.")
            selected = next((frame for frame in reversed(self.recent_raw) if frame[0] == frame_id), None)
            if selected is None:
                raise ValueError("This frame is no longer available. Freeze a newer preview.")
            self.pinned = selected
            return self.pinned[0]

    def event(self, session, kind, **fields):
        with self.lock:
            if session == self.session:
                now = time.time()
                self.events.append({"kind": kind, "at": now, **fields})

    def publish_plate_review(self, session, track_id, value, score):
        with self.lock:
            if not self.interrupted(session):
                self.plate_reviews.append({
                    "kind": "plate_review", "status": "needs_review", "at": time.time(),
                    "session": session, "plate_track_id": track_id,
                    "recovery_candidate": value, "recovery_score": round(score, 3),
                })

    def health(self):
        with self.lock:
            age = None if self.last_frame_at is None else time.monotonic() - self.last_frame_at
            finished = self.status == "Finished" and self.source.kind in ("video", "analysis")
            ready = self.worker.is_alive() and (
                finished or (self.status == "Running" and age is not None and age < 5)
            )
            return {"ready": ready, "source_status": self.status,
                    "frame_age_seconds": None if age is None else round(age, 2),
                    "layer_errors": sorted(self.errors)}

    def run(self):
        cv2.setNumThreads(1)
        failures = 0
        last_session = None
        while not self.shutdown.is_set():
            with self.lock:
                session, source = self.session, self.source
                self.source_change.clear()
            if session != last_session:
                failures = 0
                last_session = session
            try:
                self.run_source(source, session)
                if source.kind == "live" and not self.interrupted(session):
                    raise RuntimeError("Live camera disconnected.")
            except Exception as error:
                with self.lock:
                    if self.interrupted(session):
                        continue
                    if source.kind == "live":
                        # A reconnect begins a fresh tracking session.
                        if self.last_frame_at is not None:
                            failures = 0
                        failures += 1
                        self.set_source(source)
                        self.source_change.clear()
                        self.status = "Reconnecting"
                        self.message = "Camera disconnected. Tracking restarts on reconnection."
                    elif source.kind == "analysis" and self.status == "Cancelling":
                        self.status = "Cancelled"
                    else:
                        self.status = "Source error"
                        self.message = str(error)
                if source.kind == "live":
                    last_session = session + 1
                    self.source_change.wait(min(15, 2 ** min(failures - 1, 4)))
                    continue
            else:
                with self.lock:
                    if not self.interrupted(session) and source.kind != "analysis":
                        self.status = "Finished"
            if not self.interrupted(session):
                self.source_change.wait()

    def interrupted(self, session):
        return self.shutdown.is_set() or self.session != session

    def frames(self, source, session):
        if source.kind == "live":
            with plate_poc.LiveFrames(source.value) as live:
                for index, now, stamp, frame in live:
                    if self.interrupted(session):
                        return
                    yield index, now, stamp, live.t0, frame
            return
        capture = None
        index = 0
        try:
            if source.kind == "video":
                capture = cv2.VideoCapture(str(source.value))
                if not capture.isOpened():
                    raise RuntimeError("Could not open the video file. Try an H.264 MP4.")
            fps = capture.get(cv2.CAP_PROP_FPS) if capture is not None else 24.0
            if not math.isfinite(fps) or fps <= 0 or fps > 120:
                fps = 24.0
            next_frame = time.perf_counter()
            while not self.interrupted(session):
                if capture is None:
                    frame = demo_frame(index)
                else:
                    ok, frame = capture.read()
                    if not ok and source.loop and index > 0:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = capture.read()
                    if not ok:
                        if index == 0:
                            raise RuntimeError("The video contained no decodable frames.")
                        return
                delay = next_frame - time.perf_counter()
                if delay > 0 and self.source_change.wait(delay):
                    return
                stamp = time.perf_counter()
                yield index, index / fps, stamp, None, frame
                next_frame = max(next_frame + 1 / fps, stamp)
                index += 1
        finally:
            if capture is not None:
                capture.release()

    def capture(self, source, session, feed):
        with self.lock:
            if self.interrupted(session):
                feed.close(cancel=True)
                return
            if source.kind == "video":
                self.capture_paths[session] = Path(source.value)
        try:
            with closing(self.frames(source, session)) as packets:
                for packet in packets:
                    if feed.done:
                        break
                    feed.put(packet)
        except Exception as error:
            feed.close(error)
        finally:
            with self.lock:
                self.capture_paths.pop(session, None)
            feed.close()

    def run_source(self, source, session):
        if source.kind == "analysis":
            self.run_analysis(source, session)
            return
        feed = LatestFrames()
        with self.lock:
            if self.interrupted(session):
                return
            self.feed = feed
        plate_args = self.prepare_ocr(session) if source.kind != "demo" else None
        if self.interrupted(session):
            return
        workers = [
            threading.Thread(target=self.capture, args=(source, session, feed), daemon=True),
            threading.Thread(target=self.preview, args=(session, feed), daemon=True),
        ]
        for worker in workers:
            worker.start()
        try:
            if plate_args is not None:
                self.run_plates(session, feed, plate_args)
            workers[1].join()
            if feed.error is not None:
                raise feed.error
        finally:
            if self.interrupted(session):
                feed.close(cancel=True)
            for worker in workers[1:]:
                worker.join(timeout=0.5)

    def cancel_analysis(self, session):
        with self.lock:
            if (self.interrupted(session) or self.source.kind != "analysis"
                    or self.status not in {"Starting", "Running"}):
                return False
            self.status = "Cancelling"
            self.message = "Waiting for the current decode or inference call to return."
            self.events.clear()
            return True

    def analysis_stopped(self, session):
        with self.lock:
            return self.interrupted(session) or self.status == "Cancelling"

    def run_analysis(self, source, session):
        path = Path(source.value)
        with self.lock:
            if self.interrupted(session):
                return
            self.capture_paths[session] = path
        status, message = "Cancelled", "Analysis stopped."
        try:
            if not self.analysis_stopped(session):
                status, message = self.analyze_file(path, session)
        finally:
            with self.lock:
                self.capture_paths.pop(session, None)
                path.unlink(missing_ok=True)
        with self.lock:
            if self.interrupted(session):
                return
            if self.status == "Cancelling":
                self.status, self.message = "Cancelled", "Analysis stopped. Partial decisions were discarded."
            else:
                self.status, self.message = status, message

    def analyze_file(self, path, session):
        started = time.monotonic()
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                return "Source error", "Could not open the video file. Try an H.264 MP4."
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                fps = 30
            total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            expected = int(total) if math.isfinite(total) and total >= 1 else None
            args = self.prepare_ocr(session)
            if args is None:
                return "Model unavailable", "The plate detector or OCR could not start."
            args.vote_evidence = True

            def emit_plate(event):
                with self.lock:
                    if not self.analysis_stopped(session):
                        self.event(session, "plate", session_id=session, **event)

            pipeline = plate_poc.Pipeline(args, self.plate_model, emit_plate)
            self.set_status(session, "Running")
            last = None
            last_preview = 0.0
            with closing(plate_poc.read_video(capture, fps)) as frames:
                while not self.analysis_stopped(session):
                    packet = next(frames, None)
                    if packet is None or self.analysis_stopped(session):
                        break
                    index, now, stamp, frame = packet
                    elapsed = 0 if last is None else now - first_time
                    if (index >= MAX_ANALYSIS_FRAMES or elapsed >= MAX_ANALYSIS_SECONDS
                            or index / fps >= MAX_ANALYSIS_SECONDS
                            or time.monotonic() - started >= MAX_ANALYSIS_WALL_SECONDS
                            or frame.shape[0] * frame.shape[1] > MAX_ANALYSIS_PIXELS):
                        return "Limit reached", "Analysis is incomplete. The clip exceeded a frame, time or image size limit."
                    if last is None:
                        first_time = now
                    last = now, index, stamp, None
                    pipeline.step(frame, *last)
                    with self.lock:
                        if self.analysis_stopped(session):
                            break
                        self.stats.update(frame=index + 1, source_frame=index, estimated_total=expected)
                    if stamp - last_preview >= 0.15:
                        last_preview = stamp
                        boxes = plate_overlay(pipeline, now)
                        self.publish_preview(session, frame, index, stamp, index + 1,
                                             boxes, {"plate_count": len(boxes)})
            if self.analysis_stopped(session):
                return "Cancelled", "Analysis stopped."
            if last is None:
                return "Source error", "The video contained no decodable frames."
            if expected is not None and last[1] + 1 < expected:
                return "Incomplete", "Decoding stopped before the estimated end of the clip."
            pipeline.flush(*last)
            return "Finished", "All frames delivered by the decoder were analyzed."
        finally:
            capture.release()

    def publish_layer(self, session, name, stamp, overlay, stats):
        with self.lock:
            if session == self.session:
                self.layer_snapshot[name] = stamp, overlay
                self.layer_stats[name] = stats

    def prepare_ocr(self, session):
        plate_args = plate_poc.parse_args([
            "--check-models", "--device", self.args.device, "--plates-only",
            "--threads", str(self.args.threads), "--layout", self.args.plate_layout,
            "--plate-model", self.args.plate_model, "--ocr-model", self.args.ocr_model,
        ])
        if self.plate_model is None:
            try:
                self.plate_model = plate_poc.Models(plate_args)
            except Exception as error:
                self.layer_error(session, "plates", error)
                return

        return plate_args

    def run_plates(self, session, feed, plate_args):
        def emit_plate(event):
            self.event(session, "plate", session_id=session, **event)

        def defer_recovery(track_id, crops):
            self.plate_review.submit(session, track_id, crops, plate_args.layout, plate_args.min_confidence)

        pipeline = plate_poc.Pipeline(plate_args, self.plate_model, emit_plate,
                                      defer_recovery if self.plate_review else None)
        last = None
        for index, now, stamp, origin, frame in feed.frames():
            if self.interrupted(session):
                return
            start = time.perf_counter()
            last = now, index, stamp, origin
            try:
                pipeline.step(frame, *last)
            except Exception as error:
                self.layer_error(session, "plates", error)
                return
            overlay = plate_overlay(pipeline, now)
            self.publish_layer(session, "plates", stamp, overlay, {
                "plate_count": len(overlay), "ocr_step_ms": round(1000 * (time.perf_counter() - start), 1),
            })
        if last is not None and not self.interrupted(session):
            pipeline.flush(*last)

    def preview(self, session, feed):
        count = 0
        last_published = 0
        for index, _, stamp, _, frame in feed.frames():
            if self.interrupted(session):
                return
            if stamp - last_published < 1 / 30:
                continue
            last_published = stamp
            with self.lock:
                timing, boxes = self.layer_snapshot.get("plates", (0, ()))
                stats = self.layer_stats.get("plates", {})
            if abs(stamp - timing) > 0.30:
                boxes, stats = (), {}
            if self.publish_preview(session, frame, index, stamp, count + 1, boxes, stats):
                count += 1

    def publish_preview(self, session, frame, index, stamp, count, boxes, stats):
        start = time.perf_counter()
        h, w = frame.shape[:2]
        width = min(w, 960)
        preview = cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
        annotated = preview.copy()
        for box, label in boxes:
            draw(annotated, box, label, preview.shape[1] / w, preview.shape[0] / h)
        ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 83])
        if not ok:
            return False
        with self.lock:
            if self.interrupted(session) or self.status == "Cancelling":
                return False
            self.frame_id += 1
            self.recent_raw.append((self.frame_id, preview))
            self.latest = self.frame_id, jpeg.tobytes()
            self.last_frame_at = time.monotonic()
            if self.status in {"Starting", "Reconnecting"}:
                self.status = "Running"
                self.message = ""
            if self.source.kind != "analysis":
                self.stats.clear()
            self.stats.update(stats, frame=count, source_frame=index,
                              source_to_preview_ms=round(1000 * (self.last_frame_at - stamp), 1),
                              preview_ms=round(1000 * (self.last_frame_at - start), 1))
            return True

    def set_status(self, session, message):
        with self.lock:
            if session == self.session and self.status != "Cancelling":
                self.status = message

    def layer_error(self, session, layer, error):
        with self.lock:
            if session == self.session:
                self.errors[layer] = str(error)


def plate_overlay(pipeline, now):
    return tuple((track.detection.box, track.result or
                  ("Unreadable" if track.emitted else "Reading plate"))
                 for track in pipeline.plates.tracks.values() if now - track.last < 0.20)


def demo_frame(index):
    frame = np.full((360, 640, 3), (30, 38, 42), dtype=np.uint8)
    x = 16 + index * 3 % 370
    cv2.rectangle(frame, (x, 122), (x + 246, 253), (65, 99, 110), -1)
    cv2.rectangle(frame, (x + 66, 177), (x + 180, 221), (226, 232, 230), -1)
    cv2.putText(frame, "DEMO 00", (x + 72, 205), cv2.FONT_HERSHEY_SIMPLEX, .7, (21, 25, 26), 2, cv2.LINE_AA)
    cv2.putText(frame, "SYNTHETIC PREVIEW / OCR OFF", (22, 38),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (230, 235, 235), 1, cv2.LINE_AA)
    return frame


def draw(frame, box, label, sx, sy):
    h, w = frame.shape[:2]
    b = Box(round(box.x1 * sx), round(box.y1 * sy),
            round(box.x2 * sx), round(box.y2 * sy)).clip(w, h)
    if b.width <= 0 or b.height <= 0:
        return
    color = (120, 225, 156)
    cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = label.encode("ascii", "replace").decode("ascii")
    tw, th = cv2.getTextSize(text, font, 0.43, 1)[0]
    x = max(0, min(b.x1, w - tw - 8))
    y = min(h - 1, max(th + 8, b.y1))
    cv2.rectangle(frame, (x, y - th - 8), (x + tw + 8, y), color, -1)
    cv2.putText(frame, text, (x + 4, y - 4), font, 0.43, (18, 21, 24), 1, cv2.LINE_AA)


class SourceForm(BaseModel):
    mode: str
    value: str = Field(default="", max_length=2048)


class FrameSelection(BaseModel):
    frame: int
    session: int | None = None


def create_app(args):
    if getattr(args, "replay_only", False):
        app = FastAPI(title="Vision Workbench", docs_url=None, redoc_url=None, openapi_url=None)
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
        install_replay(app, args.measured_plate_replay, WEB, replay_only=True)
        return app

    @asynccontextmanager
    async def lifespan(app):
        with tempfile.TemporaryDirectory(prefix="vision-workbench-") as directory:
            studio = Workbench(args, Path(directory))
            app.state.studio = studio
            studio.worker.start()
            try:
                yield
            finally:
                studio.shutdown.set()
                studio.source_change.set()
                if studio.feed is not None:
                    studio.feed.close(cancel=True)
                studio.worker.join(timeout=2)
                if studio.plate_review:
                    studio.plate_review.close()

    app = FastAPI(title="Vision Workbench", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")
    if args.measured_plate_replay is not None:
        install_replay(app, args.measured_plate_replay, WEB)

    @app.middleware("http")
    async def limit_browser_writes(request: Request, next_handler):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
            # The browser uses the published port, which may differ from the
            # server's port inside a container. TrustedHost validates the hostname.
            if origin != f"{request.url.scheme}://{request.url.netloc}":
                return JSONResponse({"detail": "Open the local dashboard to change settings."},
                                    status_code=403)
        return await next_handler(request)

    @app.get("/")
    def home():
        if args.measured_plate_replay is None:
            return FileResponse(WEB / "index.html")
        page = (WEB / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(page.replace("<!-- measured-replay-entry -->",
                                         '<a class="button" href="/measured-plate-replay">Measured plate replay</a>'))

    @app.get("/api/state")
    def state():
        return app.state.studio.state()

    @app.get("/health/live")
    def liveness():
        alive = app.state.studio.worker.is_alive()
        return JSONResponse({"alive": alive}, status_code=200 if alive else 503)

    @app.get("/health/ready")
    def readiness():
        health = app.state.studio.health()
        return JSONResponse(health, status_code=200 if health["ready"] else 503)

    @app.get("/api/frame")
    def current_frame(after: int = -1):
        latest = app.state.studio.frame()
        if latest is None or after == latest[0]:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        frame_id, jpeg = latest
        return Response(jpeg, media_type="image/jpeg",
                        headers={"X-Frame-Id": str(frame_id), "Cache-Control": "no-store"})

    @app.post("/api/source")
    def switch_source(form: SourceForm):
        studio = app.state.studio
        if form.mode == "demo":
            studio.set_source(Source("demo", None, "Synthetic plate demo"))
        elif form.mode == "camera":
            try:
                camera = live_source(form.value.strip())
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
            studio.set_source(Source("live", camera, "Live camera"))
        else:
            raise HTTPException(400, "Choose the demo, a camera, or a video file.")
        return studio.state()

    @app.post("/api/upload")
    def upload_video(file: UploadFile, loop: bool = False, analyze: bool = False):
        studio = app.state.studio
        if analyze and loop:
            raise HTTPException(400, "Analyze every frame runs once. Turn off looping.")
        name = Path(file.filename or "video.mp4").name
        suffix = Path(name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts"}:
            raise HTTPException(400, "Choose an MP4, MOV, MKV, AVI, WebM, M4V, or TS video.")
        if file.size and file.size > MAX_UPLOAD:
            raise HTTPException(413, "Use a video under 250 MiB.")
        quota_message = "Temporary clip storage is full. Clear inactive uploads."
        with studio.upload_lock:
            with studio.lock:
                clips = list(studio.uploads.iterdir())
                available = MAX_UPLOAD_STORAGE - sum(clip.stat().st_size for clip in clips)
            if len(clips) >= MAX_UPLOAD_FILES or (file.size is not None and file.size > available):
                raise HTTPException(507, quota_message)
            path = None
            try:
                with tempfile.NamedTemporaryFile(dir=studio.uploads, suffix=suffix, delete=False) as output:
                    path = Path(output.name)
                    total = 0
                    while chunk := file.file.read(1024 * 1024):
                        total += len(chunk)
                        if total > MAX_UPLOAD:
                            raise HTTPException(413, "Use a video under 250 MiB.")
                        if total > available:
                            raise HTTPException(507, quota_message)
                        output.write(chunk)
                    if total == 0:
                        raise HTTPException(400, "The selected video is empty.")
                studio.set_source(Source("analysis" if analyze else "video", str(path), name, loop))
            except BaseException:
                if path is not None:
                    path.unlink(missing_ok=True)
                raise
        return studio.state()

    @app.delete("/api/analysis")
    def cancel_analysis(session: int):
        studio = app.state.studio
        if not studio.cancel_analysis(session):
            raise HTTPException(409, "There is no running analysis for this source.")
        return studio.state()

    @app.delete("/api/uploads/inactive")
    def clear_inactive_uploads():
        studio = app.state.studio
        with studio.upload_lock, studio.lock:
            protected = set(studio.capture_paths.values())
            if studio.source.kind in ("video", "analysis"):
                protected.add(Path(studio.source.value))
            removed = 0
            for clip in studio.uploads.iterdir():
                if clip not in protected:
                    try:
                        clip.unlink()
                    except OSError as error:
                        raise HTTPException(500, f"Removed {removed} uploads before a storage error. Check disk permissions.") from error
                    removed += 1
        return {"removed": removed}

    @app.post("/api/freeze")
    def freeze_frame(form: FrameSelection):
        studio = app.state.studio
        try:
            frame_id = studio.pin(form.frame, form.session)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return {"frame": frame_id}

    @app.get("/api/frozen")
    def frozen_frame(frame: int):
        studio = app.state.studio
        with studio.lock:
            pinned = studio.pinned
        if pinned is None or pinned[0] != frame:
            raise HTTPException(409, "Freeze a fresh frame.")
        ok, jpeg = cv2.imencode(".jpg", pinned[1], [cv2.IMWRITE_JPEG_QUALITY, 91])
        if not ok:
            raise HTTPException(500, "Could not render the frozen frame.")
        return Response(jpeg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.delete("/api/freeze")
    def unfreeze_frame():
        studio = app.state.studio
        with studio.lock:
            studio.pinned = None
        return Response(status_code=204)

    @app.get("/api/events")
    def export_events():
        studio = app.state.studio
        with studio.lock:
            events = "\n".join(json.dumps(event, ensure_ascii=False) for event in studio.events)
        content = f"{events}\n" if events else ""
        return Response(content, media_type="application/x-ndjson",
                        headers={"Content-Disposition": 'attachment; filename="vision-events.jsonl"'})

    return app


def station_preflight(args):
    checks = {}

    def check(name, operation, remedy):
        try:
            checks[name] = {"ok": True, "detail": operation()}
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, StopIteration, cv2.error):
            checks[name] = {"ok": False, "detail": remedy}

    def provider():
        import onnxruntime as ort

        requested = plate_poc.CUDA if args.device == "cuda" else plate_poc.CPU
        if requested not in ort.get_available_providers():
            raise RuntimeError
        return f"{requested} is listed by ONNX Runtime."

    def source():
        if args.camera is not None:
            with plate_poc.LiveFrames(live_source(args.camera)) as live:
                next(iter(live))
        elif args.video is not None:
            capture = cv2.VideoCapture(str(args.video.resolve()))
            try:
                if not capture.isOpened():
                    raise RuntimeError
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError
            finally:
                capture.release()
        else:
            demo_frame(0)
        return "Decoded one frame." if args.camera is not None or args.video else "Generated demo frame."

    check("provider", provider,
          f"Check the ONNX Runtime installation for {args.device}. For CUDA, check the GPU runtime.")
    check("source", source, "Check that the camera is accessible, the stream is reachable, or the video can be decoded.")
    return checks


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--video", type=Path)
    sources.add_argument("--camera", help="USB camera index or RTSP/HTTP stream")
    parser.add_argument("--measured-plate-replay", type=Path, help="Serve a generated local measured replay bundle")
    parser.add_argument("--replay-only", action="store_true", help="Serve the local replay without starting a station")
    parser.add_argument("--preflight", action="store_true", help="Check local station setup and exit")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--background-plate-review", action="store_true",
                        help="Run unreadable-plate fusion on a bounded CPU review worker")
    parser.add_argument("--plate-layout", choices=("auto", "single", "double"), default="auto")
    parser.add_argument("--plate-model", default="yolo-v9-t-384-license-plate-end2end")
    parser.add_argument("--ocr-model", default="cct-s-v2-global-model")
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.replay_only:
        if args.measured_plate_replay is None:
            parser.error("--replay-only requires --measured-plate-replay.")
        if args.camera is not None or args.video is not None:
            parser.error("--replay-only cannot be combined with --camera or --video.")
        if args.host != "127.0.0.1":
            parser.error("--replay-only requires loopback (--host 127.0.0.1).")
        if args.preflight or args.background_plate_review:
            parser.error("--replay-only cannot be combined with --preflight or --background-plate-review.")
    if args.threads < 1 or not 1 <= args.port <= 65535:
        parser.error("Use positive thread counts and a port between 1 and 65535.")
    return args


if __name__ == "__main__":
    options = arguments()
    if options.preflight:
        checks = station_preflight(options)
        print(json.dumps(checks, indent=2))
        raise SystemExit(0 if all(item["ok"] for item in checks.values()) else 1)
    uvicorn.run(create_app(options), host=options.host, port=options.port, access_log=False)
