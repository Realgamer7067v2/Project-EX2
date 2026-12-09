"""Measure eligible crop opportunity using generated frames and fake detections."""

from collections import Counter, defaultdict
from dataclasses import replace
import json
import math

import numpy as np

from plate_poc import Box, Detection, Pipeline, Tracker, parse_args, plate_crop


RATES = (24, 30, 60)
TARGETS = (4, 7, 12, 24, 36)


class ReplayModels:
    def __init__(self):
        self.detections = []
        self.ocr_calls = 0

    def detect(self, frame, vehicles=False):
        return [replace(det) for _, det in self.detections]

    def recognize(self, crops):
        self.ocr_calls += len(crops)
        return [("", 0)] * len(crops)


def generated_pass(fps, scenario):
    duration = {"long-clean": 1.4, "fast-pass": 0.32, "degraded": 1.4,
                "track-expiry": 1.4, "two-cars": 0.6}[scenario]
    for index in range(math.ceil(duration * fps)):
        now = index / fps
        failures = Counter()
        if scenario == "degraded" and index % 5 == 2:
            yield now, None, [], Counter(mailbox_drop=1)
            continue
        frame = np.zeros((144, 960, 3), np.uint8)
        detections = []
        if scenario == "track-expiry" and 0.28 <= now < 1.10:
            yield now, frame, detections, Counter(detector_gap=1)
            continue
        cars = [(0, round(20 + (1800 if scenario == "fast-pass" else 540) * now), 24)]
        if scenario == "two-cars":
            cars.append((1, round(520 - 540 * now), 86))
        for car, x, y in cars:
            narrow = scenario == "degraded" and index % 7 == 3
            smeared = scenario == "degraded" and index % 9 == 4
            width = 40 if narrow else 64
            box = Box(x, y, x + width, y + 24)
            patch = frame[y:y + 24, x:x + width]
            if smeared:
                # Represents a crop flattened by extreme exposure smear.
                patch[:] = 120
            else:
                patch[:] = np.where(np.arange(width) % 7 < 3, 30, 215)[None, :, None]
            detections.append((car, Detection(box, 0.99, "plate")))
            if narrow:
                failures["below_min_width"] += 1
            elif smeared:
                failures["flattened_crop"] += 1
        yield now, frame, detections, failures


def measure(fps, scenario):
    args = parse_args(["--check-models", "--device", "cpu", "--plates-only", "--no-fusion"])
    deadline = args.deadline_ms / 1000
    models = ReplayModels()
    pipeline = Pipeline(args, models, lambda event: None)
    shadow = Tracker(pipeline.plates.min_iou)
    eligibility, before_deadline, identities = defaultdict(list), Counter(), defaultdict(set)
    counts = Counter()
    for index, (stamp, frame, detections, failures) in enumerate(generated_pass(fps, scenario)):
        counts["decoded_frames"] += 1
        counts.update(failures)
        if frame is None:
            continue
        models.detections = detections
        pipeline.step(frame, stamp, index, stamp, None)
        shadow.expire(stamp, args.track_ms / 1000)
        boxes = [replace(det) for _, det in detections]
        tracks = {id(track.detection): track.id for track in shadow.update(boxes, stamp)}
        counts["inference_frames"] += 1
        counts["plate_observations"] += len(boxes)
        for (car, _), det in zip(detections, boxes):
            tid = tracks[id(det)]
            identities[tid].add(car)
            if plate_crop(frame, det.box, args.min_plate_width) is None:
                counts["crop_rejected"] += 1
                continue
            counts["eligible_crops"] += 1
            stamps = eligibility[tid]
            stamps.append(stamp)
            if stamp - stamps[0] < deadline:
                before_deadline[tid] += 1

    clean_tracks = [tid for tid, cars in identities.items() if len(cars) == 1]
    rows = {target: {
        "minimum_ideal_span_ms": round((target - 1) / fps * 1000, 1),
        "tracks_reaching_before_deadline": sum(before_deadline[tid] >= target for tid in clean_tracks),
        "tracks_reaching_before_exit": sum(len(eligibility[tid]) >= target for tid in clean_tracks),
        "earliest_observed_span_ms": min(
            (round((eligibility[tid][target - 1] - eligibility[tid][0]) * 1000, 1)
             for tid in clean_tracks if len(eligibility[tid]) >= target), default=None),
    } for target in TARGETS}
    return {
        "scenario": scenario, "fps": fps, "raw_deadline_ms": args.deadline_ms,
        "ideal_frames_in_raw_window": math.ceil(deadline * fps),
        "track_expiry_ms": args.track_ms, **counts,
        "raw_ocr_calls": models.ocr_calls, "shadow_before_deadline": sum(before_deadline.values()),
        "mixed_tracks": len(identities) - len(clean_tracks), "track_count": len(identities),
        "max_before_deadline": max((before_deadline[tid] for tid in clean_tracks), default=0),
        "max_before_exit": max((len(eligibility[tid]) for tid in clean_tracks), default=0),
        "targets": rows,
    }


if __name__ == "__main__":
    print(json.dumps([measure(fps, scenario) for fps in RATES for scenario in
                      ("long-clean", "fast-pass", "degraded", "track-expiry", "two-cars")], indent=2))
