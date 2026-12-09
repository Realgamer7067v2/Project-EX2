"""Evaluate a body-only appearance veto on an offline late-review benchmark."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import process_time

import cv2
import numpy as np

from plate_late_review_benchmark import SEEDS, classify, fixture, replay
from plate_long_burst_demo import WorkbenchCCT
from plate_poc import parse_args


BODY = (17, 56, 127, 92)
CALIBRATION = (1021, 2053, 3067, 4091)
BODY_SEEDS = (11003, 22003, 33013, 44017, 55021, 66029)
EXPERIMENTS = {
    "too_late": "same",
    "approach": "posed",
    "takeover_distinct": "distinct",
    "takeover_identical": "identical",
    "missing": "missing",
    "flat": "flat",
    "gap": "same",
    "box_jump": "same",
}
GEOMETRY_CASE = {
    "takeover_distinct": "takeover", "takeover_identical": "takeover",
    "missing": "too_late", "flat": "too_late",
}


def descriptor(frame, body, plate):
    """Use only an interior body patch, rejecting overlap with a padded plate."""
    if body is None or plate is None:
        return None
    x1, y1, x2, y2 = body
    px1, py1, px2, py2 = plate
    height, width = frame.shape[:2]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    if x2 - x1 < 30 or y2 - y1 < 18:
        return None
    if x1 < px2 + 4 and x2 > px1 - 4 and y1 < py2 + 4 and y2 > py1 - 4:
        return None
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    cells = cv2.resize(gray.astype(np.float32), (12, 6), interpolation=cv2.INTER_AREA)
    spread = float(cells.std())
    if spread < 4:
        return None
    return (cells - cells.mean()) / spread


def panel(seed):
    """Same nominal paint and layout, with subtle, independently seeded trim."""
    rng = np.random.default_rng(seed)
    width, height = BODY[2] - BODY[0], BODY[3] - BODY[1]
    image = np.full((height, width), 122, np.uint8)
    cv2.rectangle(image, (9, 7), (100, 28), 113, -1)
    cv2.rectangle(image, (7, 13), (23, 18), 144, -1)
    cv2.rectangle(image, (86, 13), (102, 18), 144, -1)
    for column in (29, 47, 65, 83):
        x = column + int(rng.integers(-3, 4))
        y = int(rng.integers(9, 23))
        cv2.rectangle(image, (x - 4, y - 3), (x + 4, y + 3), int(rng.integers(79, 109)), -1)
    return image


def context_frame(frame, seed, index, scenario, late):
    if scenario == "missing" and late:
        return frame, None
    image = panel(seed + 101 if scenario == "distinct" and late else seed)
    if late and scenario == "posed":
        matrix = cv2.getRotationMatrix2D((55, 18), 2.0, 0.98)
        matrix[:, 2] += [1, -1]
        image = cv2.warpAffine(image, matrix, (110, 36), borderMode=cv2.BORDER_REPLICATE)
    if late and scenario == "flat":
        image.fill(122)
    gain = 0.75 if late and scenario == "posed" else 1.0
    image = np.clip(image * gain + 13 * late + index % 3, 0, 255).astype(np.uint8)
    x1, y1, x2, y2 = BODY
    output = frame.copy()
    output[y1:y2, x1:x2] = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return output, BODY


def distance(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def calibrate():
    """Choose a threshold solely from a separate synthetic body set."""
    frame = np.zeros((96, 144, 3), dtype=np.uint8)
    plate = (22, 26, 78, 44)
    same, others = [], []
    for seed in CALIBRATION:
        early, _ = context_frame(frame, seed, 0, "same", False)
        pose, _ = context_frame(frame, seed, 18, "posed", True)
        other, _ = context_frame(frame, seed, 18, "distinct", True)
        reference = descriptor(early, BODY, plate)
        same.append(distance(reference, descriptor(pose, BODY, plate)))
        others.append(distance(reference, descriptor(other, BODY, plate)))
    return (max(same) + min(others)) / 2, same, others


def veto(early, late, threshold):
    if len(early) < 2 or len(late) < 2:
        return "missing_context", []
    if any(item is None for item in (*early, *late)):
        return "missing_context", []
    anchor = np.mean(early, axis=0)
    if any(distance(anchor, item) > threshold for item in early):
        return "unstable_reference", []
    distances = [distance(anchor, item) for item in late]
    return ("appearance_mismatch" if max(distances) > threshold else "passed"), distances


def compare(seed, body_seed, condition, recognize, args, threshold):
    rng = np.random.default_rng(seed)
    truth = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ"), 3))
    truth += "".join(rng.choice(list("0123456789"), 3))
    foreign = truth[0] + ("D" if truth[1] == "B" else "B") + truth[2:]
    geometry = GEOMETRY_CASE.get(condition, condition)
    baseline = replay(seed, geometry, recognize, truth, foreign, args)
    # The veto reads only the geometry-selected frame indices. Candidate text
    # and labels are used below solely for scoring the completed decisions.
    early, late = [], []
    elapsed = 0.0
    reference_indices = (0, 1, 2)
    late_indices = set(baseline["late_frames"])
    for index, frame, plate in fixture(seed, truth, foreign, geometry):
        if index not in reference_indices and index not in late_indices:
            continue
        start = process_time()
        is_late = index in late_indices
        scene, body = context_frame(frame, body_seed, index, EXPERIMENTS[condition], is_late)
        result = descriptor(scene, body, plate)
        (late if is_late else early).append(result)
        elapsed += (process_time() - start) * 1000
    start = process_time()
    guard, distances = veto(early, late, threshold)
    elapsed += (process_time() - start) * 1000
    candidate = baseline["late_review"] if guard == "passed" else None
    return {
        "seed": seed, "body_seed": body_seed, "condition": condition,
        "baseline_outcome": baseline["late_outcome"], "guarded_outcome": classify(candidate, truth, foreign),
        "geometry_stop": baseline["late_stop"], "late_attempts": baseline["late_attempts"],
        "guard": guard, "distances": [round(value, 4) for value in distances],
        "descriptor_cpu_ms": round(elapsed, 4),
    }


def benchmark(recognize):
    threshold, same, others = calibrate()
    args = parse_args(["--video", "synthetic", "--device", "cpu", "--plates-only", "--layout", "single"])
    rows = [compare(seed, body_seed, condition, recognize, args, threshold)
            for seed, body_seed in zip(SEEDS, BODY_SEEDS, strict=True) for condition in EXPERIMENTS]
    return {
        "schema_version": 1, "threshold": threshold,
        "calibration": {"seeds": CALIBRATION, "same_vehicle": same, "distinct_vehicle": others},
        "outcomes": {key: dict(Counter(row[key] for row in rows))
                     for key in ("baseline_outcome", "guarded_outcome", "guard")},
        "cases": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        model = WorkbenchCCT.from_directory(args.model_dir)
        report = benchmark(model.recognize)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    report["ocr"] = model.metadata
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
