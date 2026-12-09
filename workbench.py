#!/usr/bin/env python3
"""Launch the local Vision Workbench dashboard."""

import argparse
import json
import math
import sqlite3
import tempfile
import threading
import time
from collections import Counter, deque
from contextlib import asynccontextmanager, closing
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile
from typing import Literal
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import plate_poc
from plate_poc import Box
from plate_review import CPUReader, PlateReview
from vision import COCO, GeneralDetector, ObjectTracker, Reference, factory_frame, resize_width
from compare import load_labels, run_comparison
from factory import CountingLine, FactoryPipeline
from latest import LatestFrames
from measured_plate_replay import install_replay
from profiles import Profile
from shift_totals import ShiftTotals
from visual_backend import VisualExamples

WEB = Path(__file__).resolve().parent / "web"
COLORS = {"general": (255, 170, 62), "focus": (103, 232, 117),
          "custom": (56, 219, 255), "plate": (255, 126, 229)}
MAX_UPLOAD = 250 * 1024 * 1024
MAX_UPLOAD_STORAGE = 1024 * 1024 * 1024
MAX_UPLOAD_FILES = 32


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
        self.profile = Profile(args.profile)
        self.totals = ShiftTotals(args.shift_db, ZoneInfo(args.shift_timezone)) if args.shift_db else None
        self.shift_camera = live_source(args.camera) if self.totals else None
        self.totals_error = None
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.source_change = threading.Event()
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.general_model = None
        self.plate_model = None
        self.settings = {"general": True, "plates": True, "custom": True, "other": True,
                         "focus": "", "custom_mode": "template"}
        self.feed = None
        self.layer_snapshot = {}
        self.layer_stats = {}
        self.comparison = {"status": "idle"}
        self.comparison_stop = threading.Event()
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
        self.source = Source("demo", None, "Factory demo")
        self.status = "Starting"
        self.message = ""
        if args.video:
            self.source = Source("video", str(args.video.resolve()), args.video.name)
        elif args.camera is not None:
            self.source = Source("live", live_source(args.camera), "Live camera")
        else:
            self.settings.update(general=False, plates=False)
        self.plate_review = (
            PlateReview(lambda: CPUReader(args.ocr_model),
                        lambda session: not self.interrupted(session), self.publish_plate_review)
            if args.background_plate_review else None
        )

    def set_source(self, source):
        with self.lock:
            if self.source.kind == "demo" and source.kind != "demo":
                self.settings.update(general=True, plates=True)
            if source.kind == "demo":
                self.settings.update(general=False, plates=False, custom=True)
            if self.feed is not None:
                self.feed.close(cancel=True)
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
            return {"source": self.source.name, "kind": self.source.kind, "session": self.session,
                    "status": self.status, "message": self.message, "settings": dict(self.settings),
                    "stats": dict(self.stats), "layer_errors": dict(self.errors),
                    "classes": self.profile.describe(),
                    "events": events,
                    "roi": self.profile.roi, "line": asdict(self.profile.line) if self.profile.line else None,
                    "visual_available": self.args.visual_python is not None, "device": self.args.device,
                    "comparison": self.comparison,
                    "shift_totals_enabled": self.totals is not None, "shift_totals_error": self.totals_error}

    def frame(self):
        with self.lock:
            return self.latest

    def pin(self, frame_id, session=None):
        with self.lock:
            if not self.recent_raw or (session is not None and self.session != session):
                raise ValueError("Wait for a frame from the current source.")
            self.pinned = next((frame for frame in reversed(self.recent_raw) if frame[0] == frame_id),
                               self.recent_raw[-1])
            return self.pinned[0]

    def sample(self, name, frame_id, roi, negative=False):
        name = name.strip()
        if not name or len(name) > 40 or any(ord(char) < 32 for char in name):
            raise ValueError("Use a class name between 1 and 40 characters.")
        x1, y1, x2, y2 = roi
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Draw a rectangle on the camera image.")
        with self.lock:
            if self.pinned is None or self.pinned[0] != frame_id:
                raise ValueError("Freeze a frame before selecting an example.")
            image = self.pinned[1]
            h, w = image.shape[:2]
            left, top, right, bottom = round(x1 * w), round(y1 * h), round(x2 * w), round(y2 * h)
            crop = image[top:bottom, left:right]
            ch, cw = crop.shape[:2]
            if min(ch, cw) < 22 or ch * cw > 0.65 * h * w:
                raise ValueError("Draw tightly around one object, at least 22 pixels on each side.")
            if float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std()) < 6:
                raise ValueError("Choose an example with visible edges or texture.")
            context, prompt_box = None, None
            if not negative:
                scale = min(1.0, 960 / max(w, h))
                context = (cv2.resize(image, (round(w * scale), round(h * scale)),
                                      interpolation=cv2.INTER_AREA) if scale < 1 else image.copy())
                prompt_box = tuple(round(value * scale) for value in (left, top, right, bottom))
            self.profile.add(name, Reference(crop.copy(), w, context, prompt_box), negative)
            self.settings["custom"] = True
            self.pinned = None

    def start_comparison(self, max_frames, labels):
        with self.lock:
            if self.comparison["status"] == "running":
                raise ValueError("A comparison is already running.")
            if self.source.kind == "live":
                raise ValueError("Open a recorded clip before benchmarking, or try the factory demo.")
            video = self.source.value if self.source.kind == "video" else None
            groups = list(self.profile.groups.values())
            roi, line = self.profile.roi, self.profile.line
            if video and not any(group.references for group in groups):
                raise ValueError("Add an example class before comparing this clip.")
            self.comparison_stop.clear()
            self.comparison = {"status": "running", "source": self.source.name}

        def cancelled():
            return self.shutdown.is_set() or self.comparison_stop.is_set()

        def job():
            model = None
            try:
                try:
                    if self.args.visual_python:
                        model = VisualExamples(self.args.visual_python, self.args.visual_device or self.args.device,
                                               self.args.threads, self.args.visual_size, self.args.visual_weights,
                                               cancelled=cancelled)
                    result = run_comparison(video, labels, groups, roi, line, model, max_frames,
                                            self.args.custom_every, cancelled=cancelled)
                finally:
                    if model is not None:
                        model.close()
            except Exception as error:
                outcome = {"status": "error", "message": str(error)}
            else:
                outcome = {"status": "done", "results": result}
            with self.lock:
                self.comparison = {
                    "source": self.comparison["source"],
                    **({"status": "cancelled"} if cancelled() else outcome),
                }

        threading.Thread(target=job, daemon=True).start()

    def event(self, session, kind, **fields):
        with self.lock:
            if session == self.session:
                now = time.time()
                self.events.append({"kind": kind, "at": now, **fields})
                if (kind == "crossing" and self.totals and self.source.kind == "live"
                        and self.source.value == self.shift_camera):
                    try:
                        self.totals.crossing(now, fields["label"], fields["direction"])
                        self.totals_error = None
                    except sqlite3.Error:
                        self.totals_error = "A crossing could not be saved. Check disk space and database access."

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
            finished = self.status == "Finished" and self.source.kind == "video"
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
                        # Create a new tracking session after a gap. Never count a
                        # crossing using observations from opposite sides of a gap.
                        if self.last_frame_at is not None:
                            failures = 0
                        failures += 1
                        self.set_source(source)
                        self.source_change.clear()
                        self.status = "Reconnecting"
                        self.message = "Camera disconnected. Tracking and counts restart on reconnection."
                    else:
                        self.status = "Source error"
                        self.message = str(error)
                if source.kind == "live":
                    last_session = session + 1
                    self.source_change.wait(min(15, 2 ** min(failures - 1, 4)))
                    continue
            else:
                with self.lock:
                    if not self.interrupted(session):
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
                    frame = factory_frame(index)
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
        feed = LatestFrames()
        with self.lock:
            if self.interrupted(session):
                return
            self.feed = feed
        workers = [
            threading.Thread(target=self.capture, args=(source, session, feed), daemon=True),
            threading.Thread(target=self.preview, args=(session, feed), daemon=True),
            threading.Thread(target=self.run_custom, args=(session, feed), daemon=True),
        ]
        for worker in workers:
            worker.start()
        try:
            self.run_general_plates(session, feed)
            if feed.error is not None:
                raise feed.error
        finally:
            if self.interrupted(session):
                feed.close(cancel=True)
            for worker in workers[1:]:
                worker.join(timeout=0.5)

    def publish_layer(self, session, name, stamp, overlay, stats):
        with self.lock:
            if session == self.session:
                self.layer_snapshot[name] = stamp, overlay
                self.layer_stats[name] = stats

    def run_custom(self, session, feed):
        visual = None
        if self.args.visual_python:
            visual = VisualExamples(self.args.visual_python, self.args.visual_device or self.args.device,
                                    self.args.threads, self.args.visual_size, self.args.visual_weights,
                                    cancelled=lambda: self.interrupted(session))
        pipeline = FactoryPipeline(visual)
        next_frame = 0
        rejected_total = 0
        seen, latency = Counter(), deque(maxlen=90)
        prior_mode = None
        try:
            for index, now, stamp, _, frame in feed.frames():
                if self.interrupted(session):
                    break
                with self.lock:
                    comparing = self.comparison["status"] == "running"
                    enabled = self.settings["custom"] and "custom" not in self.errors and not comparing
                    mode = self.settings["custom_mode"]
                    revision, roi, line = self.profile.revision, self.profile.roi, self.profile.line
                    groups = list(self.profile.groups.values())
                if not enabled:
                    if comparing and visual is not None and visual.process is not None:
                        visual.close()
                    pipeline.tracker.tracks.clear()
                    pipeline.counter.last_side.clear()
                    self.publish_layer(session, "custom", stamp, (), {
                        "active_custom": {}, "crossings": dict(pipeline.counter.totals)})
                    continue
                if prior_mode != mode:
                    next_frame = index
                    prior_mode = mode
                    if mode == "template" and visual is not None:
                        visual.close()
                if index < next_frame:
                    continue
                next_frame = index + self.args.custom_every
                try:
                    start = time.perf_counter()
                    pipeline.configure(groups, revision, mode, roi, line)
                    entered, crossings, rejected = pipeline.step(frame, now)
                    latency.append(time.perf_counter() - start)
                except Exception as error:
                    self.layer_error(session, "custom", error)
                    continue
                rejected_total += rejected
                for track in entered:
                    seen[track.detection.label] += 1
                    self.event(session, "custom", label=track.detection.label, track_id=track.id,
                               frame=index, mode=mode, decode_to_confirmation_ms=round(
                                   1000 * (time.perf_counter() - stamp), 1))
                for track, flow, total in crossings:
                    self.event(session, "crossing", label=track.detection.label, track_id=track.id,
                               direction=flow, count=total, frame=index)
                visible = pipeline.tracker.visible(now)
                overlay = tuple((item.predicted(now), f"{item.detection.label} #{item.id}", "custom")
                                for item in visible)
                active = Counter(item.detection.label for item in visible)
                self.publish_layer(session, "custom", stamp, overlay, {
                    "active_custom": dict(active), "seen_custom": dict(seen),
                    "crossings": dict(pipeline.counter.totals), "review_rejected": rejected_total,
                    "custom_ms": round(1000 * sum(latency) / len(latency), 1),
                })
        finally:
            if visual is not None:
                visual.close()

    def run_general_plates(self, session, feed):
        general = ObjectTracker()
        plate_pipeline = None
        prior = None
        last_time = None
        next_plate_id = 1
        plate_args = plate_poc.parse_args([
            "--check-models", "--device", self.args.device, "--plates-only",
            "--threads", str(self.args.threads), "--layout", self.args.plate_layout,
            "--plate-model", self.args.plate_model, "--ocr-model", self.args.ocr_model,
        ])

        def emit_plate(event):
            if self.plate_review:
                event["session"] = session
            self.event(session, "plate", **event)

        def defer_recovery(track_id, crops):
            self.plate_review.submit(session, track_id, crops, plate_args.layout, plate_args.min_confidence)

        for index, now, stamp, origin, frame in feed.frames():
            if self.interrupted(session):
                break
            with self.lock:
                config, errors = dict(self.settings), dict(self.errors)
                comparing = self.comparison["status"] == "running"
            if comparing:
                continue
            warmed = self.load_layers(config, errors, plate_args, session)
            if self.interrupted(session):
                break
            if warmed:
                self.set_status(session, "Running")
                continue
            last_time = now, index, stamp, origin
            start = time.perf_counter()
            if config["general"] and "general" not in errors:
                if prior is None or index - prior >= self.args.general_every:
                    prior = index
                    try:
                        for obj in general.update(self.general_model.detect(frame), now):
                            self.event(session, "general", label=obj.detection.label, track_id=obj.id)
                    except Exception as error:
                        self.layer_error(session, "general", error)
                        general.tracks.clear()
            else:
                general.tracks.clear()
                prior = None

            if config["plates"] and "plates" not in errors:
                try:
                    if plate_pipeline is None:
                        plate_pipeline = plate_poc.Pipeline(
                            plate_args, self.plate_model, emit_plate,
                            defer_recovery if self.plate_review else None)
                        if self.plate_review:
                            plate_pipeline.plates.next_id = next_plate_id
                    try:
                        plate_pipeline.step(frame, now, index, stamp, origin)
                    finally:
                        next_plate_id = plate_pipeline.plates.next_id
                except Exception as error:
                    self.layer_error(session, "plates", error)
                    plate_pipeline = None
            else:
                plate_pipeline = None

            visible = general.visible(now)
            overlay = []
            for track in visible:
                label = track.detection.label
                selected = bool(config["focus"]) and label == config["focus"]
                if config["other"] or selected or not config["focus"]:
                    overlay.append((track.predicted(now), f"{label} #{track.id}",
                                    "focus" if selected else "general"))
            plate_count = 0
            if plate_pipeline is not None:
                for track in plate_pipeline.plates.tracks.values():
                    if now - track.last < 0.20:
                        plate_count += 1
                        label = track.result or ("Unreadable" if track.emitted else "Reading plate")
                        overlay.append((track.detection.box, label, "plate"))
            detected = Counter(item.detection.label for item in visible)
            self.publish_layer(session, "general", stamp, tuple(overlay), {
                "active_general": dict(detected), "plate_count": plate_count,
                "general_ms": round(1000 * (time.perf_counter() - start), 1),
            })
        if plate_pipeline is not None and last_time is not None and not self.interrupted(session):
            plate_pipeline.flush(*last_time)

    def preview(self, session, feed):
        count = 0
        last_published = 0
        for index, _, stamp, _, frame in feed.frames():
            if self.interrupted(session):
                return
            if stamp - last_published < 1 / 30:
                continue
            last_published = stamp
            start = time.perf_counter()
            with self.lock:
                snapshots = dict(self.layer_snapshot)
                overlay_stats = dict(self.layer_stats)
                roi, line = self.profile.roi, self.profile.line
            preview = resize_width(frame, 960)
            sx, sy = preview.shape[1] / frame.shape[1], preview.shape[0] / frame.shape[0]
            annotated = preview.copy()
            draw_guides(annotated, roi, line)
            stats = {}
            for layer in ("general", "custom"):
                timing, boxes = snapshots.get(layer, (0, ()))
                stats.update(overlay_stats.get(layer, {}))
                if abs(stamp - timing) <= 0.30:
                    for box, text, kind in boxes:
                        draw(annotated, box, text, kind, sx, sy)
                elif layer == "general":
                    stats.update(active_general={}, plate_count=0)
                else:
                    stats.update(active_custom={})
            ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 83])
            if not ok:
                continue
            count += 1
            with self.lock:
                if session != self.session:
                    return
                self.frame_id += 1
                self.recent_raw.append((self.frame_id, preview))
                self.latest = self.frame_id, jpeg.tobytes()
                self.last_frame_at = time.monotonic()
                if self.status in {"Starting", "Reconnecting"}:
                    self.status = "Running"
                    self.message = ""
                self.stats = {**stats, "frame": count, "source_frame": index,
                              "source_to_preview_ms": round(1000 * (self.last_frame_at - stamp), 1),
                              "preview_ms": round(1000 * (time.perf_counter() - start), 1)}

    def load_layers(self, config, errors, plate_args, session):
        attempted = False
        layers = (
            ("general", "general_model", "general detector",
             lambda: GeneralDetector(self.args.device, self.args.threads)),
            ("plates", "plate_model", "plate detector and OCR", lambda: plate_poc.Models(plate_args)),
        )
        for layer, attribute, subtitle, load in layers:
            if config[layer] and layer not in errors and getattr(self, attribute) is None:
                attempted = True
                self.set_status(session, f"Loading {subtitle}")
                try:
                    setattr(self, attribute, load())
                except Exception as error:
                    errors[layer] = str(error)
                    self.layer_error(session, layer, error)
                if self.interrupted(session):
                    break
        return attempted

    def set_status(self, session, message):
        with self.lock:
            if session == self.session:
                self.status = message

    def layer_error(self, session, layer, error):
        with self.lock:
            if session == self.session:
                self.errors[layer] = str(error)


def draw_guides(frame, roi, line):
    h, w = frame.shape[:2]
    if roi is not None:
        x1, y1, x2, y2 = roi
        cv2.rectangle(frame, (round(x1 * w), round(y1 * h)), (round(x2 * w), round(y2 * h)),
                      (110, 147, 151), 1)
    if line is not None:
        ax, ay = round(line.a[0] * w), round(line.a[1] * h)
        bx, by = round(line.b[0] * w), round(line.b[1] * h)
        color = (123, 224, 153)
        cv2.line(frame, (ax, ay), (bx, by), color, 2, cv2.LINE_AA)
        cv2.circle(frame, (ax, ay), 4, color, -1)
        cv2.circle(frame, (bx, by), 4, color, -1)
        cx, cy = (ax + bx) // 2, (ay + by) // 2
        norm = max(1, math.hypot(bx - ax, by - ay))
        nx, ny = round(-14 * (by - ay) / norm), round(14 * (bx - ax) / norm)
        cv2.putText(frame, "+", (cx + nx, cy + ny), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
        cv2.putText(frame, "-", (cx - nx, cy - ny), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)


def draw(frame, box, label, kind, sx, sy):
    h, w = frame.shape[:2]
    b = Box(round(box.x1 * sx), round(box.y1 * sy),
            round(box.x2 * sx), round(box.y2 * sy)).clip(w, h)
    if b.width <= 0 or b.height <= 0:
        return
    color = COLORS[kind]
    cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = label.encode("ascii", "replace").decode("ascii")
    tw, th = cv2.getTextSize(text, font, 0.43, 1)[0]
    x = max(0, min(b.x1, w - tw - 8))
    y = min(h - 1, max(th + 8, b.y1))
    cv2.rectangle(frame, (x, y - th - 8), (x + tw + 8, y), color, -1)
    cv2.putText(frame, text, (x + 4, y - 4), font, 0.43, (18, 21, 24), 1, cv2.LINE_AA)


class Settings(BaseModel):
    general: bool | None = None
    plates: bool | None = None
    custom: bool | None = None
    other: bool | None = None
    focus: str | None = None
    custom_mode: Literal["template", "visual"] | None = None


class SourceForm(BaseModel):
    mode: str
    value: str = Field(default="", max_length=2048)


class FrameSelection(BaseModel):
    frame: int
    session: int | None = None


class SampleForm(FrameSelection):
    name: str
    roi: tuple[float, float, float, float]
    negative: bool = False


class GeometryForm(FrameSelection):
    kind: Literal["roi", "line"]
    points: tuple[float, float, float, float]
    direction: Literal["both", "negative_to_positive", "positive_to_negative"] = "both"


class ComparisonForm(BaseModel):
    max_frames: int = Field(default=120, ge=12, le=1800)
    labels: dict | None = None


class Threshold(BaseModel):
    value: float = Field(ge=0.10, le=0.98)
    mode: Literal["template", "visual"] = "template"


def create_app(args):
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

    @app.get("/api/labels")
    def labels():
        return sorted(COCO)

    @app.get("/api/frame")
    def current_frame(after: int = -1):
        latest = app.state.studio.frame()
        if latest is None or after == latest[0]:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        frame_id, jpeg = latest
        return Response(jpeg, media_type="image/jpeg",
                        headers={"X-Frame-Id": str(frame_id), "Cache-Control": "no-store"})

    @app.patch("/api/settings")
    def edit_settings(changes: Settings):
        studio = app.state.studio
        provided = changes.model_dump(exclude_none=True)
        if provided.get("focus") not in (None, "", *COCO):
            raise HTTPException(400, "Choose a class from the built-in list.")
        if provided.get("custom_mode") == "visual" and studio.args.visual_python is None:
            raise HTTPException(400, "Start Workbench with --visual-python to enable visual examples.")
        with studio.lock:
            if provided.get("custom_mode", studio.settings["custom_mode"]) != studio.settings["custom_mode"]:
                studio.errors.pop("custom", None)
            for layer in ("general", "plates", "custom"):
                if provided.get(layer) and not studio.settings[layer]:
                    studio.errors.pop(layer, None)
            studio.settings.update(provided)
        return studio.state()

    @app.post("/api/source")
    def switch_source(form: SourceForm):
        studio = app.state.studio
        if form.mode == "demo":
            studio.set_source(Source("demo", None, "Factory demo"))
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
    def upload_video(file: UploadFile, loop: bool = True):
        studio = app.state.studio
        name = Path(file.filename or "video.mp4").name
        suffix = Path(name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts"}:
            raise HTTPException(400, "Choose an MP4, MOV, MKV, AVI, WebM, M4V, or TS video.")
        if file.size and file.size > MAX_UPLOAD:
            raise HTTPException(413, "Use a video under 250 MiB.")
        quota_message = "Temporary clip storage is full. Clear inactive uploads after any benchmark finishes."
        with studio.upload_lock:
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
                studio.set_source(Source("video", str(path), name, loop))
            except BaseException:
                if path is not None:
                    path.unlink(missing_ok=True)
                raise
        return studio.state()

    @app.delete("/api/uploads/inactive")
    def clear_inactive_uploads():
        studio = app.state.studio
        with studio.upload_lock, studio.lock:
            if studio.comparison["status"] == "running":
                raise HTTPException(409, "Wait for the benchmark to finish before clearing inactive uploads.")
            protected = set(studio.capture_paths.values())
            if studio.source.kind == "video":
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

    @app.post("/api/examples")
    def add_example(form: SampleForm):
        studio = app.state.studio
        try:
            studio.sample(form.name, form.frame, form.roi, form.negative)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return studio.state()

    @app.post("/api/geometry")
    def geometry(form: GeometryForm):
        studio = app.state.studio
        x1, y1, x2, y2 = form.points
        if not all(0 <= value <= 1 for value in form.points):
            raise HTTPException(400, "Draw on the preview.")
        with studio.lock:
            if studio.pinned is None or studio.pinned[0] != form.frame:
                raise HTTPException(409, "Freeze the preview before drawing.")
            roi, line = studio.profile.roi, studio.profile.line
            if form.kind == "line":
                if math.hypot(x2 - x1, y2 - y1) < 0.035:
                    raise HTTPException(400, "Draw a longer counting line.")
                line = CountingLine((x1, y1), (x2, y2), form.direction)
            else:
                if x2 - x1 < 0.035 or y2 - y1 < 0.035:
                    raise HTTPException(400, "Draw a larger search region.")
                roi = form.points
            studio.profile.save(studio.profile.groups, roi, line)
            studio.pinned = None
        return studio.state()

    @app.delete("/api/geometry/{kind}")
    def clear_geometry(kind: Literal["roi", "line"]):
        studio = app.state.studio
        with studio.lock:
            roi = None if kind == "roi" else studio.profile.roi
            line = None if kind == "line" else studio.profile.line
            studio.profile.save(studio.profile.groups, roi, line)
        return studio.state()

    @app.patch("/api/classes/{name:path}")
    def update_class(name: str, form: Threshold):
        studio = app.state.studio
        with studio.lock:
            if name not in studio.profile.groups:
                raise HTTPException(404, "Custom class no longer exists.")
            if form.mode == "template" and form.value < 0.55:
                raise HTTPException(400, "Use a template threshold from 0.55 to 0.98.")
            studio.profile.update_threshold(name, form.value, form.mode)
        return studio.state()

    @app.delete("/api/classes/{name:path}")
    def forget_class(name: str):
        studio = app.state.studio
        with studio.lock:
            if name not in studio.profile.groups:
                raise HTTPException(404, "Custom class no longer exists.")
            studio.profile.remove(name)
        return studio.state()

    @app.post("/api/benchmark")
    def benchmark(form: ComparisonForm):
        studio = app.state.studio
        try:
            studio.start_comparison(form.max_frames, load_labels(form.labels))
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return studio.state()

    @app.delete("/api/benchmark")
    def cancel_benchmark():
        studio = app.state.studio
        with studio.lock:
            if studio.comparison["status"] == "running":
                studio.comparison_stop.set()
                studio.comparison = {**studio.comparison, "cancelling": True}
        return studio.state()

    @app.get("/api/shifts.csv")
    def export_shifts():
        totals = app.state.studio.totals
        if totals is None:
            raise HTTPException(404, "Shift totals are disabled.")
        try:
            content = totals.csv()
        except sqlite3.Error as error:
            raise HTTPException(503, "Shift totals are temporarily unavailable.") from error
        return Response(content, media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="vision-shifts.csv"',
                                 "Cache-Control": "no-store"})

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

    def storage(path):
        with tempfile.NamedTemporaryFile(dir=path.parent) as probe:
            probe.write(b"workbench")
            probe.flush()
        if path.exists():
            with path.open("r+b"):
                pass
        return "Directory is writable."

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
            factory_frame(0)
        return "Decoded one frame." if args.camera is not None or args.video else "Generated demo frame."

    def profile_format():
        Profile(args.profile)
        return "Profile is readable or can be created."

    check("provider", provider,
          f"Check the ONNX Runtime installation for {args.device}. For CUDA, check the GPU runtime.")
    check("profile_storage", lambda: storage(args.profile), "Create a writable profile parent directory and check permissions on any existing profile.")
    check("profile_format", profile_format,
          "Check the saved profile format and read permissions.")
    if args.shift_db:
        check("shift_storage", lambda: storage(args.shift_db),
              "Create a writable shift database parent directory and check permissions on any existing database.")
    check("source", source, "Check that the camera is accessible, the stream is reachable, or the video can be decoded.")
    return checks


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--video", type=Path)
    sources.add_argument("--camera", help="USB camera index or RTSP/HTTP stream")
    parser.add_argument("--measured-plate-replay", type=Path, help="Serve a generated local measured replay bundle")
    parser.add_argument("--preflight", action="store_true", help="Check local station setup and exit")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--general-every", type=int, default=3)
    parser.add_argument("--custom-every", type=int, default=2)
    parser.add_argument("--shift-db", type=Path, help="Record aggregate totals for the camera set at launch")
    parser.add_argument("--shift-timezone", default="UTC", help="IANA timezone for 00:00, 08:00 and 16:00 shifts")
    parser.add_argument("--profile", type=Path, default=Path("workbench-profile.json"))
    parser.add_argument("--background-plate-review", action="store_true",
                        help="Run unreadable-plate fusion on a bounded CPU review worker")
    parser.add_argument("--plate-layout", choices=("auto", "single", "double"), default="auto")
    parser.add_argument("--plate-model", default="yolo-v9-t-384-license-plate-end2end")
    parser.add_argument("--ocr-model", default="cct-s-v2-global-model")
    parser.add_argument("--visual-python", type=Path, help="Python executable in the optional visual environment")
    parser.add_argument("--visual-device", choices=("cuda", "cpu"), help="Defaults to the dashboard device")
    parser.add_argument("--visual-size", type=int, default=640)
    parser.add_argument("--visual-weights", type=Path, help="Optional trusted YOLOE checkpoint")
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if min(args.threads, args.general_every, args.custom_every) < 1 or not 1 <= args.port <= 65535:
        parser.error("Use positive thread and frame intervals, and a port between 1 and 65535.")
    if args.visual_size < 320 or args.visual_size > 1280 or args.visual_size % 32:
        parser.error("--visual-size must be a multiple of 32 between 320 and 1280.")
    if args.shift_db:
        if args.camera is None:
            parser.error("--shift-db requires an explicit --camera")
        try:
            ZoneInfo(args.shift_timezone)
        except (ValueError, ZoneInfoNotFoundError):
            parser.error("--shift-timezone must be an available IANA timezone")
    return args


if __name__ == "__main__":
    options = arguments()
    if options.preflight:
        checks = station_preflight(options)
        print(json.dumps(checks, indent=2))
        raise SystemExit(0 if all(item["ok"] for item in checks.values()) else 1)
    uvicorn.run(create_app(options), host=options.host, port=options.port, access_log=False)
