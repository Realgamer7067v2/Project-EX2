#!/usr/bin/env python3
"""Local, single-lane automatic license plate recognition proof of concept."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

COCO_VEHICLES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLES = set(COCO_VEHICLES.values())
CPU = "CPUExecutionProvider"
MAX_VOTE_EVIDENCE = 32
CUDA = "CUDAExecutionProvider"


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def clip(self, width, height):
        return Box(max(0, self.x1), max(0, self.y1),
                   min(width, self.x2), min(height, self.y2))

    def iou(self, other):
        overlap = max(0, min(self.x2, other.x2) - max(self.x1, other.x1))
        overlap *= max(0, min(self.y2, other.y2) - max(self.y1, other.y1))
        return overlap / max(1, self.width * self.height + other.width * other.height - overlap)

    def contains(self, other):
        x, y = other.center
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass
class Detection:
    box: Box
    score: float
    label: str
    vehicle_id: int | None = None


def yolox_model_path():
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "gate-plate-poc"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "yolox_nano.onnx"
    expected_hash = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash:
        return path
    url = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
    with urlopen(url, timeout=30) as response:
        weights = response.read(5_000_000)
    if hashlib.sha256(weights).hexdigest() != expected_hash:
        raise RuntimeError("The downloaded YOLOX-Nano model failed its checksum.")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
        temp.write(weights)
        temp_path = Path(temp.name)
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


class YoloXNano:
    size = 416

    def __init__(self, ort, options, providers):
        self.model = ort.InferenceSession(str(yolox_model_path()), sess_options=options,
                                          providers=providers)
        self.input_name = self.model.get_inputs()[0].name
        grids = []
        strides = []
        for stride in (8, 16, 32):
            axis = np.arange(self.size // stride, dtype=np.float32)
            x, y = np.meshgrid(axis, axis)
            grids.append(np.stack((x.ravel(), y.ravel()), axis=1))
            strides.append(np.full((x.size, 1), stride, dtype=np.float32))
        self.grid = np.concatenate(grids)
        self.stride = np.concatenate(strides)
        self.categories = np.array(list(COCO_VEHICLES))

    def predict(self, frame, class_names=None):
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        image = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        resized = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
        image[:resized.shape[0], :resized.shape[1], :] = resized
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        prediction = self.model.run(None, {self.input_name: tensor})[0][0]
        # Select the best COCO class first so other objects cannot become vehicles.
        classes = np.argmax(prediction[:, 5:], axis=1)
        confidence = prediction[:, 4] * prediction[np.arange(len(classes)), classes + 5]
        keep = confidence >= 0.30
        if class_names is None:
            keep &= np.isin(classes, self.categories)
        if not keep.any():
            return []
        xy = (prediction[keep, :2] + self.grid[keep]) * self.stride[keep] / scale
        wh = np.exp(prediction[keep, 2:4]) * self.stride[keep] / scale
        boxes = np.concatenate((xy - wh / 2, wh), axis=1)
        scores = confidence[keep]
        labels = classes[keep]
        if class_names is None:
            selected = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.30, 0.45)
            class_names = COCO_VEHICLES
        else:
            selected = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores.tolist(),
                                               labels.tolist(), 0.30, 0.45)
        found = []
        for i in np.asarray(selected, dtype=int).ravel():
            x, y, width, height = boxes[i]
            box = Box(round(x), round(y), round(x + width), round(y + height)).clip(w, h)
            if box.width > 0 and box.height > 0:
                found.append(Detection(box, float(scores[i]), class_names[int(labels[i])]))
        return found


class Models:
    def __init__(self, args):
        import onnxruntime as ort
        from fast_plate_ocr import LicensePlateRecognizer
        from open_image_models import create_detector

        if args.device == "cuda":
            if CUDA not in ort.get_available_providers():
                raise RuntimeError("CUDA unavailable. Install the GPU runtime or use --device cpu.")
            ort.preload_dlls(directory="")
        requested = CUDA if args.device == "cuda" else CPU
        self.providers = [requested, CPU] if requested == CUDA else [CPU]
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.plate = create_detector(args.plate_model, conf_thresh=args.plate_detection,
                                     providers=self.providers, sess_options=options)
        self.vehicle = None
        if not args.plates_only:
            if args.vehicle_model == "yolox-nano":
                self.vehicle = YoloXNano(ort, options, self.providers)
            else:
                self.vehicle = create_detector(args.vehicle_model, conf_thresh=0.35,
                                               providers=self.providers, sess_options=options)
        ocr_providers = self.providers if args.ocr_device == "same" else [CPU]
        self.ocr = LicensePlateRecognizer(args.ocr_model, providers=ocr_providers,
                                          sess_options=options, onnx_model_path=args.ocr_onnx,
                                          plate_config_path=args.ocr_config)
        self.active_providers = {"ocr": self.ocr.model.get_providers()}
        for name, detector in (("plate", self.plate), ("vehicle", self.vehicle)):
            if detector is not None:
                # The pinned OpenImageModels release exposes the ORT session on the detector.
                session = detector.model
                self.active_providers[name] = session.get_providers()
                if requested not in self.active_providers[name]:
                    raise RuntimeError(f"{name} detector fell back to CPU. Check CUDA and cuDNN.")
        if ocr_providers[0] not in self.active_providers["ocr"]:
            raise RuntimeError("OCR execution provider failed to load.")

        warm_frame = np.zeros((384, 640, 3), np.uint8)
        self.detect(warm_frame, vehicles=False)
        if self.vehicle is not None:
            self.detect(warm_frame, vehicles=True)
        self.recognize([np.zeros((32, 144, 3), np.uint8)])

    def detect(self, frame, vehicles):
        detector = self.vehicle if vehicles else self.plate
        if isinstance(detector, YoloXNano):
            return detector.predict(frame)
        height, width = frame.shape[:2]
        results = []
        for detection in detector.predict(frame):
            if vehicles and detection.label not in VEHICLES:
                continue
            b = detection.bounding_box
            box = Box(b.x1, b.y1, b.x2, b.y2).clip(width, height)
            if box.width > 0 and box.height > 0:
                results.append(Detection(box, float(detection.confidence), detection.label))
        return results

    def recognize(self, crops):
        color = cv2.COLOR_BGR2GRAY if self.ocr.config.image_color_mode == "grayscale" else cv2.COLOR_BGR2RGB
        inputs = [cv2.cvtColor(crop, color) for crop in crops]
        return [
            (normalize_plate(p.plate), score(p.char_probs, len(p.plate)))
            for p in self.ocr.run(inputs, return_confidence=True)
        ]


def normalize_plate(value):
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def score(probabilities, count):
    if probabilities is None or not count:
        return 0.0
    values = np.asarray(probabilities).reshape(-1)[:count]
    if len(values) != count or not np.isfinite(values).all():
        return 0.0
    # The weakest character matters when the entire string must be exact.
    return float(0.55 * np.min(values) + 0.45 * np.mean(values))


def read_allowlist(path):
    if path is None:
        return None
    plates = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9 -]+", line.strip()):
            raise ValueError("Allowlist entries must contain ASCII letters, digits, spaces or hyphens.")
        value = normalize_plate(line)
        if not 3 <= len(value) <= 18:
            raise ValueError("Each allowlist entry must have 3 to 18 letters or digits.")
        plates.add(value)
    return plates


@dataclass
class Crop:
    image: np.ndarray
    quality: float
    region: Box | None = None


def plate_crop(frame, box, min_width, *, diagnostics=None):
    if box.width < min_width or box.height < 12:
        if diagnostics is not None:
            diagnostics["too_small"] += 1
        return None
    # A small inset for scoring avoids making a sharp bumper edge look like legible text.
    image = frame[box.y1:box.y2, box.x1:box.x2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inset_y = max(1, box.height // 10)
    inset_x = max(1, box.width // 14)
    center = gray[inset_y:-inset_y, inset_x:-inset_x]
    sample = cv2.resize(center, (min(160, center.shape[1]), min(64, center.shape[0])),
                        interpolation=cv2.INTER_AREA)
    sharpness = cv2.Laplacian(sample, cv2.CV_32F).var()
    contrast = float(np.percentile(sample, 90) - np.percentile(sample, 10))
    if contrast < 12 and sharpness < 18:
        if diagnostics is not None:
            diagnostics["rejected_quality"] += 1
        return None
    quality = math.log1p(sharpness) + 0.02 * contrast + math.log1p(box.width / 50)
    pad = max(1, round(box.height * 0.06))
    height, width = frame.shape[:2]
    region = Box(box.x1 - pad, box.y1 - pad, box.x2 + pad, box.y2 + pad).clip(width, height)
    crop = frame[region.y1:region.y2, region.x1:region.x2]
    if crop.shape[1] > 320:
        crop = cv2.resize(crop, (320, round(320 * crop.shape[0] / crop.shape[1])),
                          interpolation=cv2.INTER_AREA)
    return Crop(crop.copy(), quality, region)


def crop_pixel_sha256(image):
    """Hash the decoded BGR pixels in row-major order."""
    return hashlib.sha256(image.tobytes(order="C")).hexdigest()


def split_rows(image, layout):
    height, width = image.shape[:2]
    if layout == "single" or (layout == "auto" and width / height > 2.9) or height < 22:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    inner = gray[:, max(1, width // 9): -max(1, width // 9)]
    # Vertical character strokes give horizontal gradient energy in either text band,
    # regardless of whether the characters are lighter or darker than the plate.
    energy = np.mean(np.abs(cv2.Sobel(inner, cv2.CV_32F, 1, 0)), axis=1)
    energy = np.convolve(energy, np.ones(3) / 3, mode="same")
    start, end = round(0.37 * height), round(0.63 * height)
    split = start + int(np.argmin(energy[start:end]))
    upper = float(np.percentile(energy[height // 10:split], 75))
    lower = float(np.percentile(energy[split:height - height // 10], 75))
    if layout == "auto" and (min(upper, lower) < 12 or energy[split] > 0.65 * min(upper, lower)):
        return None
    return image[:split], image[split:]


def recognize_layout(models, image, layout):
    rows = split_rows(image, layout)
    if rows is None:
        return models.recognize([image])[0]
    top, bottom = models.recognize(list(rows))
    if len(top[0]) >= 2 and len(bottom[0]) >= 2 and min(top[1], bottom[1]) >= 0.5:
        return top[0] + bottom[0], min(top[1], bottom[1])
    if layout == "double":
        return "", 0.0
    return models.recognize([image])[0]


def read_crop(models, image, layout):
    value, confidence = recognize_layout(models, image, layout)
    if confidence < 0.80:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if np.median(gray) < 105:
            inverted, inverted_score = recognize_layout(models, cv2.bitwise_not(image), layout)
            if inverted_score > confidence:
                return inverted, inverted_score
    return value, confidence


def fuse_crops(crops):
    """Register a few samples to the best crop before blending and mild sharpening."""
    if len(crops) < 2:
        return None
    reference = crops[0].image
    h, w = reference.shape[:2]
    guide = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    average = reference.astype(np.float32)
    weights = np.ones((h, w), dtype=np.float32)
    accepted = 0
    for crop in crops[1:]:
        source = cv2.resize(crop.image, (w, h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            similarity, warp = cv2.findTransformECC(
                guide, gray, warp, cv2.MOTION_EUCLIDEAN,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 16, 0.001),
            )
        except cv2.error:
            continue
        angle = abs(math.atan2(float(warp[1, 0]), float(warp[0, 0])))
        if similarity < 0.82 or angle > 0.14 or abs(warp[0, 2]) > 0.12 * w or abs(warp[1, 2]) > 0.18 * h:
            continue
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        aligned = cv2.warpAffine(source, warp, (w, h), flags=flags)
        mask = cv2.warpAffine(np.ones((h, w), dtype=np.float32), warp, (w, h), flags=flags)
        weight = 0.65 * similarity * math.exp(0.25 * (crop.quality - crops[0].quality))
        # Ignore extrapolated edge pixels rather than creating dark outlines.
        contribution = weight * (mask > 0.99)
        average += aligned * contribution[..., None]
        weights += contribution
        accepted += 1
    if not accepted:
        return None
    blended = (average / weights[..., None]).astype(np.uint8)
    smooth = cv2.GaussianBlur(blended, (0, 0), 0.9)
    return cv2.addWeighted(blended, 1.3, smooth, -0.3, 0)


@dataclass
class Track:
    id: int
    detection: Detection
    first: float
    last: float
    eligible: float | None = None
    crops: list = field(default_factory=list)
    votes: dict = field(default_factory=lambda: defaultdict(list))
    emitted: bool = False
    has_plate: bool = False
    result: str | None = None
    vote_records: list = field(default_factory=list)
    diagnostics: Counter | None = None


class Tracker:
    def __init__(self, min_iou):
        self.tracks = {}
        self.next_id = 1
        self.min_iou = min_iou

    def expire(self, now, gap):
        expired = [t for t in self.tracks.values() if now - t.last > gap]
        for track in expired:
            del self.tracks[track.id]
        return expired

    def update(self, detections, now):
        pairs = []
        for track in self.tracks.values():
            old = track.detection
            for idx, detection in enumerate(detections):
                if old.vehicle_id is not None and detection.vehicle_id is not None and old.vehicle_id != detection.vehicle_id:
                    continue
                overlap = old.box.iou(detection.box)
                if overlap >= self.min_iou:
                    same_car = old.vehicle_id is not None and old.vehicle_id == detection.vehicle_id
                    pairs.append((overlap + 0.25 * same_car, track.id, idx))

        matched = {}
        used_tracks = set()
        for _, track_id, idx in sorted(pairs, reverse=True):
            if track_id in used_tracks or idx in matched:
                continue
            track = self.tracks[track_id]
            if detections[idx].vehicle_id is None:
                detections[idx].vehicle_id = track.detection.vehicle_id
            track.detection = detections[idx]
            track.last = now
            used_tracks.add(track_id)
            matched[idx] = track

        for idx, detection in enumerate(detections):
            if idx in matched:
                continue
            track = Track(self.next_id, detection, now, now)
            self.tracks[track.id] = matched[idx] = track
            self.next_id += 1
        return list(matched.values())


class Pipeline:
    def __init__(self, args, models, emit, defer_recovery=None):
        self.args = args
        self.models = models
        self.emit = emit
        self.defer_recovery = defer_recovery
        self.plate_diagnostics = getattr(args, "plate_diagnostics", False)
        self.allowlist = read_allowlist(args.allowlist)
        self.plates = Tracker(0.18)
        self.vehicles = Tracker(0.24)
        self.steps = 0
        self.counts = Counter()
        self.decision_ms = deque(maxlen=4096)

    def step(self, frame, now, index, recv_at, clock_origin, *, source_offset=(0, 0)):
        gap = self.args.track_ms / 1000
        for track in self.plates.expire(now, gap):
            self.finish(track, now, index, recv_at, clock_origin, trigger="track_expiry")
        for track in self.vehicles.expire(now, gap):
            self.finish_vehicle(track, now, index, recv_at, clock_origin)

        if not self.args.plates_only and self.steps % self.args.vehicle_every == 0:
            self.vehicles.update(self.models.detect(frame, vehicles=True), now)
        self.steps += 1
        detections = self.models.detect(frame, vehicles=False)
        for det in detections:
            matching = [t for t in self.vehicles.tracks.values() if t.detection.box.contains(det.box)]
            if len(matching) == 1:
                det.vehicle_id = matching[0].id

        for track in self.plates.update(detections, now):
            vehicle = self.vehicles.tracks.get(track.detection.vehicle_id)
            if vehicle is not None:
                vehicle.has_plate = True
            if track.emitted:
                if vehicle is not None and vehicle.result is None:
                    vehicle.result = track.result
                continue
            if track.eligible is not None:
                if self.decision_time(now, recv_at, clock_origin) - track.eligible >= self.args.deadline_ms / 1000:
                    self.finish(track, now, index, recv_at, clock_origin, trigger="deadline")
                    continue
            if self.plate_diagnostics:
                if track.diagnostics is None:
                    track.diagnostics = Counter()
                track.diagnostics["observations_assessed"] += 1
                crop = plate_crop(frame, track.detection.box, self.args.min_plate_width,
                                  diagnostics=track.diagnostics)
            else:
                crop = plate_crop(frame, track.detection.box, self.args.min_plate_width)
            if crop is None:
                continue
            if track.diagnostics is not None:
                track.diagnostics["ocr_attempts"] += 1
            if track.eligible is None:
                track.eligible = now
            track.crops.append(crop)
            track.crops.sort(key=lambda c: c.quality, reverse=True)
            del track.crops[4:]
            value, confidence = read_crop(self.models, crop.image, self.args.layout)
            effective_time = self.decision_time(now, recv_at, clock_origin)
            if confidence >= self.args.min_confidence and 3 <= len(value) <= 18:
                # Each step receives a distinct decoded frame. A fused image is never a vote.
                track.votes[value].append(confidence)
                if self.args.vote_evidence and len(track.vote_records) < MAX_VOTE_EVIDENCE:
                    region = crop.region
                    left, top = source_offset
                    track.vote_records.append((value, {
                        "frame": index,
                        "source_time_ms": now * 1000,
                        "ocr_score": float(confidence),
                        "crop_xyxy": [region.x1 + left, region.y1 + top,
                                      region.x2 + left, region.y2 + top] if region else None,
                        "crop_sha256": crop_pixel_sha256(
                            frame[region.y1:region.y2, region.x1:region.x2]) if region else None,
                    }))
            if effective_time - track.eligible >= self.args.deadline_ms / 1000:
                self.finish(track, now, index, recv_at, clock_origin, trigger="deadline")
            elif len(track.votes.get(value, ())) >= self.args.agree and len(track.votes) == 1:
                if vehicle is not None and vehicle.result not in (None, value):
                    self.finish(track, now, index, recv_at, clock_origin, trigger="vehicle_conflict")
                    continue
                track.result = value
                if vehicle is not None and vehicle.result == value:
                    track.emitted = True
                    track.crops.clear()
                    track.vote_records.clear()
                    track.diagnostics = None
                    continue
                if vehicle is not None:
                    vehicle.result = value
                self.finish(track, now, index, recv_at, clock_origin)

        for track in self.plates.tracks.values():
            if not track.emitted and track.eligible is not None and now - track.eligible >= self.args.deadline_ms / 1000:
                self.finish(track, now, index, recv_at, clock_origin, trigger="deadline")

    @staticmethod
    def decision_time(now, recv_at, clock_origin):
        # In live mode now is the decode-complete timestamp relative to clock_origin.
        return now if clock_origin is None else time.perf_counter() - clock_origin

    def timing(self, track, now, recv_at, clock_origin):
        end = self.decision_time(now, recv_at, clock_origin)
        timing = {
            "source_time_ms": round(now * 1000, 1),
            "elapsed_from_detection_ms": round((end - track.first) * 1000, 1),
        }
        if clock_origin is not None:
            timing["event_time_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            timing["current_frame_decode_to_event_ms"] = round((time.perf_counter() - recv_at) * 1000, 1)
        if track.eligible is not None:
            timing["from_first_eligible_crop_ms"] = round((end - track.eligible) * 1000, 1)
        return timing

    def finish(self, track, now, index, recv_at, clock_origin, *, trigger=None):
        if track.emitted:
            return
        track.emitted = True
        value = track.result
        event = {
            "status": "confirmed" if value else "unreadable",
            "plate": value,
            "plate_track_id": track.id,
            "vehicle_track_id": track.detection.vehicle_id,
            "vehicle_type": None,
            "frame": index,
        }
        vehicle = self.vehicles.tracks.get(track.detection.vehicle_id)
        if vehicle is not None:
            event["vehicle_type"] = vehicle.detection.label
        if value:
            event["agreeing_frames"] = len(track.votes[value])
            event["ocr_score"] = round(min(track.votes[value]), 3)
            if self.args.vote_evidence:
                records = [record for text, record in track.vote_records if text == value]
                event["vote_evidence"] = {
                    "votes": records,
                    "omitted": event["agreeing_frames"] - len(records),
                }
        elif self.args.fusion and self.defer_recovery is None:
            image = fuse_crops(track.crops)
            if image is not None:
                candidate, confidence = read_crop(self.models, image, self.args.layout)
                if 3 <= len(candidate) <= 18 and confidence >= self.args.min_confidence:
                    event["recovery_candidate"] = candidate
                    event["recovery_score"] = round(confidence, 3)
        if not value and track.diagnostics is not None:
            event["plate_diagnostics"] = {
                "schema_version": 1,
                "finish_trigger": trigger,
                **{key: track.diagnostics[key] for key in
                   ("observations_assessed", "too_small", "rejected_quality", "ocr_attempts")},
                "qualifying_votes": sum(map(len, track.votes.values())),
                "distinct_qualifying_strings": len(track.votes),
            }
        track.diagnostics = None
        event.update(self.timing(track, now, recv_at, clock_origin))
        if value:
            self.decision_ms.append(event["from_first_eligible_crop_ms"])
        if self.allowlist is not None:
            event["allowlist_match"] = value is not None and value in self.allowlist
        crops = tuple(track.crops) if self.defer_recovery and self.args.fusion and not value else ()
        track.crops.clear()
        track.vote_records.clear()
        self.counts[event["status"]] += 1
        self.emit(event)
        if len(crops) >= 2:
            self.defer_recovery(track.id, crops)

    def finish_vehicle(self, track, now, index, recv_at, clock_origin):
        if not track.has_plate and track.last > track.first:
            event = {
                "status": "unreadable",
                "reason": "no_associated_plate",
                "plate": None,
                "plate_track_id": None,
                "vehicle_track_id": track.id,
                "vehicle_type": track.detection.label,
                "frame": index,
            }
            if self.allowlist is not None:
                event["allowlist_match"] = False
            event.update(self.timing(track, now, recv_at, clock_origin))
            self.counts[event["status"]] += 1
            self.emit(event)

    def flush(self, now, index, recv_at, clock_origin):
        for track in self.plates.tracks.values():
            self.finish(track, now, index, recv_at, clock_origin, trigger="replay_end")
        for track in self.vehicles.tracks.values():
            self.finish_vehicle(track, now, index, recv_at, clock_origin)


class LiveFrames:
    """One frame slot keeps the inference queue from aging during traffic spikes."""

    def __init__(self, source):
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest = None
        self.done = False
        self.error = None
        self.t0 = time.perf_counter()
        self.thread = threading.Thread(target=self.capture, args=(source,), daemon=True)

    def capture(self, source):
        capture = None
        try:
            if isinstance(source, str):
                capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
                ])
            else:
                capture = cv2.VideoCapture(source)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                raise RuntimeError("Could not open the live camera source.")
            index = 0
            while not self.stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Camera stream ended or timed out.")
                received_at = time.perf_counter()
                with self.condition:
                    self.latest = index, received_at - self.t0, received_at, frame
                    self.condition.notify()
                index += 1
        except (RuntimeError, cv2.error) as error:
            self.error = error
        finally:
            if capture is not None:
                capture.release()
            with self.condition:
                self.done = True
                self.condition.notify_all()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=1)

    def __iter__(self):
        seen = -1
        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.done or (self.latest is not None and self.latest[0] != seen)
                )
                current = self.latest
                done = self.done
            if current is not None and current[0] != seen:
                seen = current[0]
                yield current
            elif done:
                if self.error is not None:
                    raise RuntimeError(str(self.error)) from self.error
                return


def read_video(capture, fps):
    previous_time = -1
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        received_at = time.perf_counter()
        now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(now) or now <= previous_time:
            now = max(index / fps, previous_time + 1 / fps)
        yield index, now, received_at, frame
        previous_time = now
        index += 1


def lane_crop(frame, roi):
    if roi is None:
        return frame, 0, 0
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi
    left, right = min(w - 1, round(x1 * w)), min(w, max(1, round(x2 * w)))
    top, bottom = min(h - 1, round(y1 * h)), min(h, max(1, round(y2 * h)))
    if right <= left or bottom <= top:
        raise ValueError("Lane ROI is smaller than a pixel at the input resolution.")
    return frame[top:bottom, left:right], left, top


def annotate(frame, pipeline, now, left, top):
    for tracks, color in ((pipeline.vehicles.tracks, (255, 170, 50)),
                          (pipeline.plates.tracks, (35, 220, 75))):
        for track in tracks.values():
            if now - track.last > 0.15:
                continue
            box = track.detection.box
            label = f"#{track.id} {track.detection.label}"
            if tracks is pipeline.plates.tracks:
                label = f"P{track.id} {track.result or ('unreadable' if track.emitted else 'reading')}"
            cv2.rectangle(frame, (box.x1 + left, box.y1 + top),
                          (box.x2 + left, box.y2 + top), color, 2)
            cv2.putText(frame, label, (box.x1 + left, max(18, box.y1 + top - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def percentile(values):
    return round(float(np.percentile(values, 95)), 1) if values else None


def process(args, pipeline, frames, fps, clock_origin, metrics):
    writer = None
    last = None
    start = time.perf_counter()
    work = deque(maxlen=4096)
    decode_age = deque(maxlen=4096)
    processed = 0
    skipped = 0
    previous = -1
    try:
        for index, now, received_at, frame in frames:
            last = now, index, received_at, clock_origin
            skipped += index - previous - 1
            previous = index
            proc_start = time.perf_counter()
            lane, left, top = lane_crop(frame, args.roi)
            pipeline.step(lane, now, index, received_at, clock_origin, source_offset=(left, top))
            work.append(1000 * (time.perf_counter() - proc_start))
            decode_age.append(1000 * (proc_start - received_at))
            if args.annotated is not None:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(args.annotated), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError("Could not create the annotated video.")
                annotate(frame, pipeline, now, left, top)
                writer.write(frame)
            processed += 1
            if args.max_frames is not None and processed >= args.max_frames:
                break
    finally:
        if writer is not None:
            writer.release()
        if last is not None:
            pipeline.flush(*last)
        metrics.update({
            "processed_frames": processed,
            "skipped_decoded_frames": skipped,
            "processed_fps": round(processed / max(0.001, time.perf_counter() - start), 1),
            "processing_p95_ms": percentile(work),
            "decode_to_processing_p95_ms": percentile(decode_age),
            "confirmed_from_first_eligible_crop_p95_ms": percentile(pipeline.decision_ms),
            "confirmed": pipeline.counts["confirmed"],
            "unreadable": pipeline.counts["unreadable"],
        })
    if processed == 0:
        raise RuntimeError("The source produced no decodable frames.")


def parse_roi(value):
    try:
        x1, y1, x2, y2 = map(float, value.split(","))
        if 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1:
            return x1, y1, x2, y2
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected x1,y1,x2,y2 as increasing values between 0 and 1.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Replay a local video in timestamp order.")
    source.add_argument("--live", help="Camera index such as 0, or an RTSP/HTTP stream URL.")
    source.add_argument("--check-models", action="store_true", help="Download and warm up all models.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--ocr-device", choices=("cpu", "same"), default="cpu")
    parser.add_argument("--threads", type=int, default=2, help="ORT CPU threads per model.")
    parser.add_argument("--plate-model", default="yolo-v9-t-384-license-plate-end2end")
    parser.add_argument("--vehicle-model", default="yolox-nano")
    parser.add_argument("--ocr-model", default="cct-s-v2-global-model")
    parser.add_argument("--ocr-onnx", type=Path, help="Optional custom FastPlateOCR ONNX model.")
    parser.add_argument("--ocr-config", type=Path, help="Configuration for the custom OCR model.")
    parser.add_argument("--plates-only", action="store_true")
    parser.add_argument("--vehicle-every", type=int, default=2)
    parser.add_argument("--plate-detection", type=float, default=0.40, help="Plate box score threshold.")
    parser.add_argument("--min-plate-width", type=int, default=48, help="Minimum plate width in source pixels.")
    parser.add_argument("--min-confidence", type=float, default=0.75, help="Heuristic OCR score threshold.")
    parser.add_argument("--agree", type=int, default=2, help="Independent matching frames required.")
    parser.add_argument("--track-ms", type=int, default=700, help="Expire after this gap between detections.")
    parser.add_argument("--deadline-ms", type=int, default=450, help="Decision limit after the first eligible crop.")
    parser.add_argument("--layout", choices=("auto", "single", "double"), default="auto")
    parser.add_argument("--no-fusion", action="store_false", dest="fusion",
                        help="Disable the optional recovery candidate.")
    parser.add_argument("--roi", type=parse_roi, help="Lane bounds, normalized x1,y1,x2,y2.")
    parser.add_argument("--allowlist", type=Path, help="Optional text file with one permitted plate per line.")
    parser.add_argument("--annotated", type=Path, help="Optional MP4 overlay for video replay.")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--vote-evidence", action="store_true", help="Include supporting crop coordinates in confirmed video events")
    parser.add_argument("--plate-diagnostics", action="store_true",
                        help="Explain unreadable plate tracks during offline video replay.")
    args = parser.parse_args(argv)
    numbers = (args.threads, args.vehicle_every, args.min_plate_width, args.track_ms, args.deadline_ms)
    if any(number < 1 for number in numbers) or (args.max_frames is not None and args.max_frames < 1):
        parser.error("Frame counts, widths, times and thread counts must be positive.")
    if args.agree < 2 or not (0 < args.plate_detection <= 1 and 0 < args.min_confidence <= 1):
        parser.error("Use at least two agreeing frames and score thresholds in (0, 1].")
    if (args.ocr_onnx is None) != (args.ocr_config is None):
        parser.error("A custom OCR model requires both --ocr-onnx and --ocr-config.")
    if args.vote_evidence and args.video is None:
        parser.error("--vote-evidence requires --video.")
    if args.plate_diagnostics and args.video is None:
        parser.error("--plate-diagnostics requires --video.")
    if args.annotated is not None:
        if args.video is None or args.annotated.suffix.lower() != ".mp4":
            parser.error("--annotated requires --video and an .mp4 output.")
        if args.video.resolve() == args.annotated.resolve():
            parser.error("The annotation output must differ from the input.")
    return args


def main(argv=None):
    args = parse_args(argv)
    cv2.setNumThreads(1)
    metrics = {}
    try:
        models = Models(args)
        metrics["providers"] = models.active_providers
        if args.check_models:
            return 0

        def emit(event):
            print(json.dumps(event), flush=True)

        pipeline = Pipeline(args, models, emit)
        if args.live is not None:
            source = int(args.live) if args.live.isdecimal() else args.live
            with LiveFrames(source) as frames:
                process(args, pipeline, frames, 30, frames.t0, metrics)
        else:
            capture = cv2.VideoCapture(str(args.video))
            try:
                if not capture.isOpened():
                    raise RuntimeError("Could not open the video file.")
                fps = capture.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    fps = 30
                process(args, pipeline, read_video(capture, fps), fps, None, metrics)
            finally:
                capture.release()
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, ValueError, OSError, ImportError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if metrics:
            print(json.dumps({"summary": metrics}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
