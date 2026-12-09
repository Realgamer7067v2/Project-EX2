"""Shared custom detection, verification, and directional counting."""

from collections import Counter
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from plate_poc import Box, Detection, lane_crop
from vision import ExemplarDetector, ObjectTracker


@dataclass(frozen=True)
class CountingLine:
    a: tuple[float, float]
    b: tuple[float, float]
    direction: str = "both"

    def signed_distance(self, point):
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        return (dx * (point[1] - self.a[1]) - dy * (point[0] - self.a[0])) / math.hypot(dx, dy)

    def crossing(self, old, new):
        before, after = self.signed_distance(old), self.signed_distance(new)
        if before * after >= 0:
            return None
        ratio = before / (before - after)
        x = old[0] + ratio * (new[0] - old[0])
        y = old[1] + ratio * (new[1] - old[1])
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        along = ((x - self.a[0]) * dx + (y - self.a[1]) * dy) / (dx * dx + dy * dy)
        flow = "negative_to_positive" if before < 0 else "positive_to_negative"
        if 0 <= along <= 1 and self.direction in ("both", flow):
            return flow
        return None


class LineCounter:
    dead_band = 0.006

    def __init__(self, line):
        self.line = line
        self.last_side = {}
        self.crossed = set()
        self.totals = Counter()

    def update(self, tracks, now, shape):
        if self.line is None:
            return []
        alive = set(tracks)
        self.last_side = {i: value for i, value in self.last_side.items() if i in alive}
        self.crossed.intersection_update(alive)
        height, width = shape[:2]
        events = []
        for track in tracks.values():
            if track.last != now or track.id in self.crossed:
                continue
            cx, cy = track.detection.box.center
            point = (cx / width, cy / height)
            if abs(self.line.signed_distance(point)) < self.dead_band:
                continue
            prior = self.last_side.get(track.id)
            if track.hits >= 2 and prior is not None:
                flow = self.line.crossing(prior, point)
                if flow:
                    self.crossed.add(track.id)
                    name = track.detection.label
                    self.totals[name] += 1
                    events.append((track, flow, self.totals[name]))
                    continue
            self.last_side[track.id] = point
        return events


def crop_feature(crop):
    tile = cv2.resize(crop, (48, 40), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    gray = smooth.astype(np.float32)
    gray -= gray.mean()
    gray /= max(1.0, float(np.linalg.norm(gray)))
    # Softening edges permits small registration errors on the detector's box.
    edge = cv2.GaussianBlur(cv2.Canny(smooth, 40, 100), (5, 5), 1).astype(np.float32)
    edge /= max(1.0, float(np.linalg.norm(edge)))
    color = tile.mean(axis=(0, 1)) / 255
    return gray, edge, color


def feature_similarity(one, two):
    gray = float(np.sum(one[0] * two[0]))
    edge = float(np.sum(one[1] * two[1]))
    color = 1.0 - float(np.mean(np.abs(one[2] - two[2])))
    return 0.57 * gray + 0.33 * edge + 0.10 * color


class ExampleReview:
    def __init__(self, groups):
        self.features = {}
        for group in groups:
            if group.references and group.negatives:
                self.features[group.name] = (
                    [crop_feature(r.crop) for r in group.references],
                    [crop_feature(r.crop) for r in group.negatives],
                )

    def rejects(self, frame, detection):
        matching = self.features.get(detection.label)
        if matching is None:
            return False
        b = detection.box
        feature = crop_feature(frame[b.y1:b.y2, b.x1:b.x2])
        good, bad = matching
        positive = max(feature_similarity(feature, example) for example in good)
        negative = max(feature_similarity(feature, example) for example in bad)
        return negative >= 0.62 and negative - positive >= 0.055


class FactoryPipeline:
    """The same detector and tracker are used by the dashboard and offline comparison."""

    def __init__(self, visual):
        self.visual = visual
        self.templates = ExemplarDetector()
        self.tracker = ObjectTracker()
        self.config_key = None
        self.line = None
        self.counter = LineCounter(None)
        self.thresholds = {}
        self.groups = []
        self.low_groups = []
        self.review = ExampleReview([])
        self.mode = "template"
        self.roi = None

    def configure(self, groups, revision, mode, roi, line):
        if line != self.line:
            self.line = line
            self.counter = LineCounter(line)
        key = revision, mode, roi
        if key == self.config_key:
            return
        if self.config_key is None or key[1:] != self.config_key[1:]:
            self.tracker.tracks.clear()
            self.counter.last_side.clear()
        self.config_key = key
        self.mode, self.roi = mode, roi
        self.groups = [group for group in groups if group.references]
        active = {group.name for group in self.groups}
        self.tracker.tracks = {key: t for key, t in self.tracker.tracks.items()
                               if t.detection.label in active}
        self.thresholds = {g.name: g.visual_threshold if mode == "visual" else g.threshold
                           for g in self.groups}
        self.low_groups = [replace(g, threshold=max(0.48, g.threshold - 0.12)) for g in self.groups]
        self.review = ExampleReview(self.groups)

    def step(self, frame, now):
        if not self.groups:
            self.tracker.update([], now)
            return [], [], 0
        lane, left, top = lane_crop(frame, self.roi)
        if self.mode == "visual":
            if self.visual is None:
                raise RuntimeError("Start the dashboard with --visual-python to use visual examples.")
            self.visual.configure(self.groups, self.config_key[0])
            found = self.visual.detect(lane)
        else:
            found = self.templates.detect(lane, self.low_groups, self.config_key,
                                          full_width=frame.shape[1])
        detections = []
        rejected = 0
        for detection in found:
            if detection.label not in self.thresholds:
                continue
            if self.review.rejects(lane, detection):
                rejected += 1
                continue
            b = detection.box
            detections.append(Detection(Box(b.x1 + left, b.y1 + top, b.x2 + left, b.y2 + top),
                                        detection.score, detection.label))
        entered = self.tracker.update(detections, now, self.thresholds)
        crossings = self.counter.update(self.tracker.tracks, now, frame.shape)
        return entered, crossings, rejected
