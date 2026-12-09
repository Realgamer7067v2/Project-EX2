"""Offline comparison of a local temporal continuity veto on fictitious plates."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import time

import cv2
import numpy as np

from plate_affine_demo import acceptable_affine, measure
from plate_contamination_demo import PAIRS, synthetic_track
from plate_long_burst_demo import WorkbenchCCT


HOLDOUT = (
    (71431, "J8P2KF", "J8R2KF"), (63049, "U6R3NX", "U6R3MX"),
    (82907, "E5T7AC", "E5T7AG"), (92821, "P3X9DV", "P3K9DV"),
    (51977, "H6Z4NP", "X2W8FR"), (37523, "M8K2TE", "D5P7HZ"),
    (26417, "A3V6XJ", "W7T9KP"), (18233, "Z2F8HG", "Y4K7RA"),
)
SCENARIOS = {
    "clean": (), "gain": (), "mild_pose": (), "gain_and_pose": (),
    "isolated": (3, 8), "balanced_takeover": tuple(range(6, 12)), "severe": (),
}
CORE = np.s_[20:62, 42:248]
MAX_LOCAL_DIFFERENCE = 0.12
MIN_HORIZONTAL_DETAIL = 0.25


def veto(crops):
    """Return diagnostic evidence or abstain; never select either identity."""
    half_images = [measure(window, True, False) for window in (crops[:6], crops[6:])]
    if any(stats["accepted_non_guide"] < 2 for _, stats in half_images):
        return "insufficient_registration", None, None
    early, late = [image.astype(np.float32) / 255 for image, _ in half_images]
    detail = min(float(np.std(cv2.Sobel(image, cv2.CV_32F, 1, 0)[CORE])) for image in (early, late))
    if detail < MIN_HORIZONTAL_DETAIL:
        return "insufficient_detail", None, detail
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 0.0001)
    try:
        correlation, warp = cv2.findTransformECC(
            early, late, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION, criteria)
    except cv2.error:
        return "registration_failed", None, detail
    try:
        score, refined = cv2.findTransformECC(early, late, warp.copy(), cv2.MOTION_AFFINE, criteria)
        if acceptable_affine(refined) and np.isfinite(score) and score >= correlation:
            correlation, warp = score, refined
    except cv2.error:
        pass
    height, width = early.shape
    center = np.array([width / 2, height / 2])
    shift = warp[:, :2] @ center + warp[:, 2] - center
    if (not np.isfinite(correlation) or correlation < 0.88 or not np.isfinite(warp).all()
            or abs(shift[0]) > 0.10 * width or abs(shift[1]) > 0.15 * height):
        return "registration_failed", None, detail
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    later = cv2.warpAffine(late, warp, (width, height), flags=flags)
    coverage = cv2.warpAffine(np.ones_like(late), warp, (width, height), flags=flags)
    if not np.all(coverage[CORE] > 0.99):
        return "partial_glyph_area", None, detail
    difference = np.abs(early[CORE] - later[CORE])
    pooled = cv2.boxFilter(difference, -1, (25, 19))[9:-9, 12:-12]
    local = float(pooled.max())
    return ("local_change" if local > MAX_LOCAL_DIFFERENCE else "no_veto"), local, detail


def make_case(seed, target, foreign, scenario):
    _, normal = synthetic_track(seed, target, severe=scenario == "severe")
    _, other = synthetic_track(seed, foreign)
    rng = np.random.default_rng(seed + 210_000)
    crops = []
    for i, crop in enumerate(normal):
        image = other[i] if i in SCENARIOS[scenario] else crop
        if i >= 6 and scenario in ("mild_pose", "gain_and_pose"):
            height, width = image.shape
            center = (width / 2, height / 2)
            warp = cv2.getRotationMatrix2D(center, rng.uniform(1.2, 2.8), rng.uniform(0.97, 1.035))
            image = cv2.warpAffine(image, warp, (width, height), borderMode=cv2.BORDER_REPLICATE)
        if i >= 6 and scenario in ("gain", "gain_and_pose"):
            image = np.uint8(np.clip(image.astype(np.float32) * rng.uniform(0.62, 0.80) + 8, 0, 255))
        crops.append(image)
    return crops


def category(read, target, foreign):
    if read == target:
        return "target_exact"
    if read == foreign:
        return "foreign_exact"
    return "other_wrong" if read else "blank"


def run(reader, pairs):
    cv2.setNumThreads(1)
    rows = []
    for seed, target, foreign in pairs:
        for scenario in SCENARIOS:
            crops = make_case(seed, target, foreign, scenario)
            start = time.perf_counter()
            reason, local, detail = veto(crops)
            elapsed = (time.perf_counter() - start) * 1000
            image, _ = measure(crops, True, False)
            read = reader(image)
            rows.append(dict(seed=seed, scenario=scenario, reason=reason, local=local, detail=detail,
                             diagnostic_ocr=read, baseline=category(read, target, foreign),
                             gated=category(read, target, foreign) if reason == "no_veto" else "abstain",
                             accepted_id=None, veto_ms=round(elapsed, 3)))
    return rows


def summarize(rows):
    by_scenario = {}
    for scenario in SCENARIOS:
        cases = [row for row in rows if row["scenario"] == scenario]
        by_scenario[scenario] = {
            "baseline": dict(Counter(row["baseline"] for row in cases)),
            "gated": dict(Counter(row["gated"] for row in cases)),
            "abstentions": sum(row["gated"] == "abstain" for row in cases),
            "blocked_correct": sum(row["baseline"] == "target_exact" and row["gated"] == "abstain" for row in cases),
            "median_veto_ms": round(median(row["veto_ms"] for row in cases), 2),
        }
    return by_scenario


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "holdout"))
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    reader = WorkbenchCCT.from_directory(args.model_dir) if args.model_dir else WorkbenchCCT.from_cache()
    rows = run(reader, PAIRS if args.split == "development" else HOLDOUT)
    print(json.dumps(dict(split=args.split, ocr=reader.metadata, summary=summarize(rows), cases=rows), indent=2))
