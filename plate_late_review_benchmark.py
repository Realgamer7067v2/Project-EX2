"""Compare decision-time recovery with bounded late review on synthetic tracks."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path
from time import process_time

import cv2
import numpy as np

from plate_long_burst_demo import WorkbenchCCT
from plate_poc import Box, Pipeline, parse_args, plate_crop, read_crop
from plate_width_benchmark import FPS, Case, OracleBoxes, observations


HORIZON = 27  # 900 ms at 30 fps
MAX_GAP = 3  # 100 ms, including the interval between observations
MAX_CROPS = 4
SEEDS = (22493, 36721, 40813, 53719, 66943, 90281)
CONDITIONS = (
    "too_late", "approach", "clear", "no_detail", "one_frame",
    "takeover", "isolated_foreign", "gap", "box_jump", "past_horizon",
)


@dataclass(frozen=True)
class Observation:
    index: int
    track_id: int
    box: Box


def continuous(previous, current):
    old, new = previous.box, current.box
    return (
        current.track_id == previous.track_id
        and 0 < current.index - previous.index <= MAX_GAP
        and 0.8 <= new.width / old.width <= 1.25
        and 0.8 <= new.height / old.height <= 1.25
        and old.iou(new) >= 0.45
        and abs(new.x1 + new.x2 - old.x1 - old.x2) <= old.width * 0.5
        and abs(new.y1 + new.y2 - old.y1 - old.y2) <= old.height * 0.7
    )


class LateReview:
    def __init__(self, event, anchor):
        self.decision = event["frame"]
        self.previous = anchor
        self.frames = []
        self.votes = Counter()
        self.window_frames = 0
        self.elapsed_ms = 0.0
        self.stopped = "clip_end"
        self.closed = event["status"] != "unreadable"
        if self.closed:
            self.stopped = "already_confirmed"

    def step(self, index, observation, frame, models, args):
        if self.closed:
            return
        delta = index - self.decision
        if delta <= 0:
            return
        start = process_time()
        self.window_frames = min(delta, HORIZON)
        if delta > HORIZON:
            self.stopped = "horizon"
            self.closed = True
        elif index - self.previous.index > MAX_GAP:
            self.stopped = "gap"
            self.closed = True
        elif observation is not None:
            if not continuous(self.previous, observation):
                self.stopped = "continuity"
                self.closed = True
            else:
                self.previous = observation
                crop = plate_crop(frame, observation.box, args.min_plate_width)
                if crop is not None:
                    self.frames.append(index)
                    value, confidence = read_crop(models, crop.image, args.layout)
                    if confidence >= args.min_confidence and 3 <= len(value) <= 18:
                        self.votes[value] += 1
                    if len(self.frames) == MAX_CROPS:
                        self.stopped = "crop_limit"
                        self.closed = True
        self.elapsed_ms += (process_time() - start) * 1000

    def candidate(self):
        # A broken association invalidates the collected evidence as well.
        if self.stopped in ("gap", "continuity") or len(self.votes) != 1:
            return None
        value, count = next(iter(self.votes.items()))
        return value if count >= 2 else None


class SnapshotPipeline(Pipeline):
    def __init__(self, args, models, emit):
        super().__init__(args, models, emit)
        self.anchor = None
        self.finish_ms = 0.0
        self.early_model_calls = 0

    def finish(self, track, *args, **kwargs):
        if track.emitted:
            return
        before = self.models.model_calls
        start = process_time()
        super().finish(track, *args, **kwargs)
        self.early_model_calls = self.models.model_calls - before
        self.finish_ms = (process_time() - start) * 1000
        self.anchor = Observation(round(track.last * FPS), track.id, track.detection.box)


def fixture(seed, truth, foreign, condition):
    # Reuse the width benchmark renderer for physically small and degraded crops.
    for i in range(46):
        width, form = 42, "clean"
        text = truth
        if i < 4 or condition == "clear":
            width, form = 56, "degraded" if condition != "clear" else "clean"
        if condition in ("too_late", "takeover", "isolated_foreign", "gap", "box_jump") and i >= 17:
            width = 52
        if condition == "approach" and i >= 15:
            width = min(60, 42 + 2 * (i - 15))
        if condition == "one_frame" and i == 18:
            width = 49
        if condition == "past_horizon" and i >= 42:
            width = 52
        if (condition == "takeover" and i >= 17) or (condition == "isolated_foreign" and i == 18):
            text = foreign
        case = Case(seed + i, width, max(12, round(width / 3.1)), form, text, 4)
        phase = i % 4
        frame, box = next(islice(observations(case), phase, None))
        if i < 4 and condition != "clear":
            x1, y1, x2, y2 = box
            frame[y1:y2, x1:x2] = cv2.blur(frame[y1:y2, x1:x2], (13, 1))
        # Separate sequential samples have subpixel-render/noise or photometric changes.
        frame = np.clip(frame.astype(np.int16) + i % 5, 0, 255).astype(np.uint8)
        if condition == "gap" and 15 <= i <= 18:
            box = None
        if condition == "box_jump" and i >= 17:
            frame = np.roll(frame, 27, axis=1)
            x1, y1, x2, y2 = box
            box = (x1 + 27, y1, x2 + 27, y2)
        yield i, frame, box


def classify(value, truth, foreign):
    if not value:
        return "abstained"
    if value == truth:
        return "exact"
    return "foreign" if value == foreign else "other_wrong"


def replay(seed, condition, recognize, truth, foreign, args):
    def measured_recognize(crops):
        model.model_calls += len(crops)
        return recognize(crops)

    model = OracleBoxes(measured_recognize)
    model.model_calls = 0
    events = []
    pipeline = SnapshotPipeline(args, model, events.append)
    late = None
    for index, frame, box in fixture(seed, truth, foreign, condition):
        model.box = box
        now = index / FPS
        pipeline.step(frame, now, index, 0, None)
        if late is None and events:
            event = events[0]
            late = LateReview(event, pipeline.anchor)
            early_ms = pipeline.finish_ms
            early_calls = pipeline.early_model_calls
        if late is not None:
            track = pipeline.plates.tracks.get(late.previous.track_id)
            current = None
            if track is not None and track.last == now:
                current = Observation(index, track.id, track.detection.box)
            late.step(index, current, frame, model, args)
    if late is None:
        raise ValueError("Fixture did not reach its normal decision before replay ended.")
    early = event.get("recovery_candidate")
    candidate = late.candidate()
    return {
        "seed": seed, "condition": condition, "decision_status": event["status"],
        "decision_frame": event["frame"], "truth": truth, "foreign_truth": foreign,
        "early_review": early, "late_review": candidate,
        "early_outcome": classify(early, truth, foreign),
        "late_outcome": classify(candidate, truth, foreign),
        "late_frames": late.frames, "late_attempts": len(late.frames),
        "late_window_ms": round(late.window_frames * 1000 / FPS, 3), "late_stop": late.stopped,
        "early_model_inputs": early_calls, "early_finish_cpu_ms": round(early_ms, 3), "late_cpu_path_ms": round(late.elapsed_ms, 3),
    }


def benchmark(recognize):
    args = parse_args(["--video", "synthetic", "--device", "cpu", "--plates-only", "--layout", "single"])
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        truth = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ"), 3))
        truth += "".join(rng.choice(list("0123456789"), 3))
        replacement = "D" if truth[1] == "B" else "B"
        foreign = truth[0] + replacement + truth[2:]
        for condition in CONDITIONS:
            rows.append(replay(seed, condition, recognize, truth, foreign, args))
    eligible = [row for row in rows if row["decision_status"] == "unreadable"]
    return {
        "schema_version": 1, "horizon_ms": 900, "gap_ms": 100, "max_crops": MAX_CROPS,
        "unreadable_tracks": len(eligible), "confirmed_tracks": len(rows) - len(eligible),
        "outcomes": {method: dict(Counter(row[f"{method}_outcome"] for row in eligible))
                     for method in ("early", "late")},
        "cases": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        reader = WorkbenchCCT.from_directory(args.model_dir)
        report = benchmark(reader.recognize)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    report["ocr"] = reader.metadata
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
