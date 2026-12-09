"""Object detectors and per-class tracking for Vision Workbench."""

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from plate_poc import Box, CPU, CUDA, Detection, YoloXNano

COCO = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,"
    "fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,"
    "elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,"
    "skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,"
    "surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,"
    "apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,"
    "potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,"
    "cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,"
    "teddy bear,hair drier,toothbrush"
).split(",")


class GeneralDetector:
    def __init__(self, device, threads):
        import onnxruntime as ort

        if device == "cuda":
            if CUDA not in ort.get_available_providers():
                raise RuntimeError("Install the CUDA wheel or launch with --device cpu.")
            ort.preload_dlls(directory="")
        provider = CUDA if device == "cuda" else CPU
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.runner = YoloXNano(ort, options, [provider, CPU] if provider == CUDA else [CPU])
        if provider not in self.runner.model.get_providers():
            raise RuntimeError("The CUDA provider failed to load for general detection.")
        self.detect(np.zeros((360, 640, 3), np.uint8))

    def detect(self, frame):
        return self.runner.predict(frame, dict(enumerate(COCO)))


def resize_width(image, max_width):
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    return cv2.resize(image, (max_width, max(1, round(height * max_width / width))),
                      interpolation=cv2.INTER_AREA)


@dataclass
class Reference:
    crop: np.ndarray
    frame_width: int
    context: np.ndarray | None = None
    prompt_box: tuple[int, int, int, int] | None = None


@dataclass
class CustomClass:
    name: str
    threshold: float
    references: list[Reference]
    negatives: list[Reference] = field(default_factory=list)
    visual_threshold: float = 0.30


class ExemplarDetector:
    """Multi-instance matching for repeatable views of physical parts."""

    search_width = 576
    scales = (0.82, 1.0, 1.22)

    def __init__(self):
        self.signature = None
        self.templates = []

    def detect(self, frame, classes, revision, full_width=None):
        if not classes:
            return []
        canvas = resize_width(frame, self.search_width)
        h, w = canvas.shape[:2]
        effective_width = w * (full_width or frame.shape[1]) / frame.shape[1]
        signature = (revision, w, h, effective_width)
        if signature != self.signature:
            self.templates = self.build_templates(classes, w, h, effective_width)
            self.signature = signature
        height, width = frame.shape[:2]
        sx, sy = width / w, height / h
        matches_by_class = {}
        for name, threshold, tile in self.templates:
            th, tw = tile.shape[:2]
            scores = cv2.matchTemplate(canvas, tile, cv2.TM_CCOEFF_NORMED)
            # Keep local peaks before cross-scale suppression. Each part appears once.
            local = cv2.dilate(scores, np.ones((7, 7), np.uint8))
            ys, xs = np.where((scores >= threshold) & (scores >= local))
            values = scores[ys, xs]
            best = np.argsort(values)[-40:]
            for i in best:
                x, y = int(xs[i]), int(ys[i])
                box = Box(round(x * sx), round(y * sy), round((x + tw) * sx), round((y + th) * sy))
                matches_by_class.setdefault(name, []).append(Detection(box, float(values[i]), name))

        detections = []
        for matches in matches_by_class.values():
            boxes = [[d.box.x1, d.box.y1, d.box.width, d.box.height] for d in matches]
            scores = [d.score for d in matches]
            keep = cv2.dnn.NMSBoxes(boxes, scores, 0.01, 0.32, top_k=90)
            detections.extend(matches[i] for i in np.asarray(keep).ravel())
        return detections

    def build_templates(self, classes, width, height, effective_width):
        templates = []
        for group in classes:
            for sample in group.references:
                rh, rw = sample.crop.shape[:2]
                for scale in self.scales:
                    ratio = effective_width / sample.frame_width * scale
                    size = round(rw * ratio), round(rh * ratio)
                    if not (9 <= size[0] < width and 9 <= size[1] < height):
                        continue
                    tile = cv2.resize(sample.crop, size, interpolation=cv2.INTER_AREA
                                      if ratio < 1 else cv2.INTER_LINEAR)
                    templates.append((group.name, group.threshold, tile))
        return templates


@dataclass
class ObjectTrack:
    id: int
    detection: Detection
    last: float
    vx: float = 0
    vy: float = 0
    hits: int = 1

    def predicted(self, now):
        elapsed = min(0.30, max(0, now - self.last))
        dx, dy = round(self.vx * elapsed), round(self.vy * elapsed)
        b = self.detection.box
        return Box(b.x1 + dx, b.y1 + dy, b.x2 + dx, b.y2 + dy)


class ObjectTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def expire(self, now):
        self.tracks = {key: t for key, t in self.tracks.items() if now - t.last < 0.65}

    def associate(self, indices, detections, now, used, assigned, recovery=False):
        candidates = []
        for track in self.tracks.values():
            if track.id in used or (recovery and track.hits < 2):
                continue
            prediction = track.predicted(now)
            px, py = prediction.center
            for index in indices:
                det = detections[index]
                if det.label != track.detection.label:
                    continue
                x, y = det.box.center
                distance = math.hypot(x - px, y - py) / max(20, min(prediction.width, prediction.height))
                ratio = (det.box.width * det.box.height) / (prediction.width * prediction.height)
                overlap = prediction.iou(det.box)
                if overlap >= (0.22 if recovery else 0.10) or (not recovery and distance < 0.8 and 0.5 <= ratio <= 2.0):
                    candidates.append((overlap + 0.4 * max(0, 1 - distance), track.id, index))
        entered = []
        for _, key, index in sorted(candidates, reverse=True):
            if key in used or index in assigned:
                continue
            t, det = self.tracks[key], detections[index]
            x, y = det.box.center
            old_x, old_y = t.detection.box.center
            interval = max(0.001, now - t.last)
            t.vx = 0.45 * t.vx + 0.55 * (x - old_x) / interval
            t.vy = 0.45 * t.vy + 0.55 * (y - old_y) / interval
            t.detection, t.last = det, now
            t.hits += 1
            if t.hits == 2:
                entered.append(t)
            used.add(key)
            assigned.add(index)
        return entered

    def update(self, detections, now, thresholds=None):
        self.expire(now)
        if thresholds is None:
            high, low = range(len(detections)), ()
        else:
            high, low = [], []
            for index, detection in enumerate(detections):
                bucket = high if detection.score >= thresholds[detection.label] else low
                bucket.append(index)
        used, assigned = set(), set()
        entered = self.associate(high, detections, now, used, assigned)
        # Weaker boxes can recover established tracks without creating new IDs.
        self.associate(low, detections, now, used, assigned, recovery=True)
        for index in high:
            if index not in assigned:
                self.tracks[self.next_id] = ObjectTrack(self.next_id, detections[index], now)
                self.next_id += 1
        return entered

    def visible(self, now):
        self.expire(now)
        return [item for item in self.tracks.values() if item.hits >= 2 and now - item.last <= 0.30]


def demo_parts(frame_number):
    for slot, offset in enumerate((95, 350, 600)):
        x = (offset + frame_number * 3) % 960 - 80
        y = 174 if slot % 2 == 0 else 277
        yield slot, x, y


def factory_frame(frame_number):
    """Moving shapes for an offline, reproducible practice session."""
    canvas = np.full((450, 800, 3), (23, 30, 35), np.uint8)
    cv2.rectangle(canvas, (0, 96), (799, 358), (38, 48, 53), -1)
    for y in (105, 348):
        cv2.line(canvas, (0, y), (799, y), (85, 118, 123), 2)
    for x in range(-70 + (frame_number * 3) % 80, 800, 80):
        cv2.line(canvas, (x, 111), (x, 343), (44, 55, 61), 1)
    for _, x, y in demo_parts(frame_number):
        cv2.rectangle(canvas, (x - 38, y - 27), (x + 38, y + 27), (57, 143, 221), -1)
        cv2.rectangle(canvas, (x - 34, y - 23), (x + 34, y + 23), (83, 175, 240), 2)
        for dx in (-22, 22):
            for dy in (-14, 14):
                cv2.circle(canvas, (x + dx, y + dy), 5, (35, 46, 53), -1)
        cv2.circle(canvas, (x, y), 11, (53, 78, 91), -1)
        cv2.circle(canvas, (x, y), 6, (125, 212, 255), 2)
    for offset in (240, 485, 735):
        x = (offset + frame_number * 3) % 960 - 80
        y = 252 if offset == 485 else 208
        cv2.ellipse(canvas, (x, y), (30, 21), 0, 0, 360, (159, 168, 80), -1)
        cv2.ellipse(canvas, (x, y), (15, 10), 0, 0, 360, (38, 48, 53), -1)
    return canvas
