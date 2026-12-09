"""Compare bounded affine refinement against the unchanged translation default."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import time

import cv2
import numpy as np

from burst_recovery import aligned_mean, deblur_horizontal, recover
from plate_burst_demo import distance
from plate_long_burst_demo import CONDITIONS, SEEDS, WorkbenchCCT, fixture

DEV_SEEDS = (12203, 22481, 30557, 40763)
HOLDOUT_SEEDS = (51517, 60373, 72493, 83557, 94019, 15761, 26387, 37409)


def acceptable_affine(warp):
    if not np.isfinite(warp).all():
        return False
    linear = warp[:, :2]
    scales = np.linalg.svd(linear, compute_uv=False)
    return (np.linalg.det(linear) > 0 and scales.min() >= 0.88 and scales.max() <= 1.12
            and max(abs(linear[0, 1]), abs(linear[1, 0])) <= 0.16)


def mild_pose(seed):
    truth, _, source = fixture(seed, "mixed")
    rng = np.random.default_rng(seed + 100_000)
    crops = []
    for index in np.linspace(0, 35, 12, dtype=int):
        crop = source[index]
        height, width = crop.shape
        center = np.array([width / 2, height / 2])
        warp = cv2.getRotationMatrix2D(tuple(center), rng.uniform(-3, 3), rng.uniform(0.965, 1.035))
        warp[0, 1] += rng.uniform(-0.045, 0.045)
        warp[:, 2] = center - warp[:, :2] @ center
        crops.append(cv2.warpAffine(crop, warp, (width, height), borderMode=cv2.BORDER_REPLICATE))
    return truth, crops


def measure(crops, refine, shared, *, accepted_indices=None):
    residuals = defaultdict(list)
    accepted_by_guide = {} if accepted_indices is not None else None
    attempts = 0

    def affine(guide, crop, initial):
        nonlocal attempts
        attempts += 1
        try:
            score, warp = cv2.findTransformECC(
                guide, crop, initial.copy(), cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.0001))
        except cv2.error:
            return None
        return (score, warp) if acceptable_affine(warp) else None

    def align(normalized, best):
        indices = None
        if accepted_by_guide is not None:
            indices = accepted_by_guide[best] = [best]
        return aligned_mean(normalized, best, refine=affine if refine else None,
                            residuals=residuals[best], accepted_indices=indices)

    start = time.perf_counter()
    burst = recover(crops, offline=True, align=align)
    if accepted_indices is not None:
        accepted_indices.extend(accepted_by_guide[burst.best_index])
    image = deblur_horizontal(burst.mean, 9) if shared else burst.mean
    return image, {
        "accepted_non_guide": burst.accepted - 1,
        "rejected_non_guide": len(crops) - burst.accepted,
        "translation_attempts": burst.registrations,
        "affine_attempts": attempts,
        "median_residual": median(residuals[burst.best_index]) if residuals[burst.best_index] else None,
        "image_ms": round(1000 * (time.perf_counter() - start), 3),
    }


def run(reader, seeds):
    cv2.setNumThreads(1)
    rows = []
    for condition in (*CONDITIONS, "mild_pose"):
        for seed in (seeds if condition == "mild_pose" else SEEDS):
            if condition == "mild_pose":
                truth, crops = mild_pose(seed)
            else:
                truth, _, crops = fixture(seed, condition)
            for mode in ("translation", "bounded_affine"):
                image, stats = measure(crops, mode == "bounded_affine", condition == "shared")
                rows.append(dict(condition=condition, seed=seed, truth=truth, mode=mode,
                                 diagnostic_ocr=reader(image), **stats))
    return rows


def summarize(rows):
    summary = {}
    for condition in (*CONDITIONS, "mild_pose"):
        summary[condition] = {}
        for mode in ("translation", "bounded_affine"):
            cases = [r for r in rows if r["condition"] == condition and r["mode"] == mode]
            residuals = [r["median_residual"] for r in cases if r["median_residual"] is not None]
            summary[condition][mode] = {
                "cases": len(cases),
                "exact": sum(r["diagnostic_ocr"] == r["truth"] for r in cases),
                "wrong_nonempty": sum(bool(r["diagnostic_ocr"]) and r["diagnostic_ocr"] != r["truth"] for r in cases),
                "blank": sum(not r["diagnostic_ocr"] for r in cases),
                "cer": round(sum(distance(r["diagnostic_ocr"], r["truth"]) for r in cases)
                             / sum(len(r["truth"]) for r in cases), 4),
                "accepted": sum(r["accepted_non_guide"] for r in cases),
                "rejected": sum(r["rejected_non_guide"] for r in cases),
                "median_residual": round(median(residuals), 5) if residuals else None,
                "median_image_ms": round(median(r["image_ms"] for r in cases), 2),
            }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "holdout"))
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    reader = WorkbenchCCT.from_directory(args.model_dir) if args.model_dir else WorkbenchCCT.from_cache()
    rows = run(reader, DEV_SEEDS if args.split == "development" else HOLDOUT_SEEDS)
    print(json.dumps(dict(split=args.split, ocr=reader.metadata, summary=summarize(rows), cases=rows), indent=2))
