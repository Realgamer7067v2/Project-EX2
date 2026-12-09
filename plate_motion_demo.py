"""Measure physically linked exposure smear on synthetic tracked plate crops."""

import json
import statistics
import time

import cv2
import numpy as np

from burst_recovery import deblur_horizontal, estimate_smear, recover
from plate_burst_demo import distance, ocr, synthetic_burst


def replay(rng, truth, smear, *, brightness=False, noise=None, direction=0, acceleration=0):
    if noise is None:
        noise = 6 if brightness else 2
    exposure = 0.008
    scale = 0.8
    t = np.cumsum(np.r_[0, rng.uniform(0.030, 0.036, 6)])
    speed = smear / (exposure * scale)

    def centers(times):
        distance = speed * times + 0.5 * acceleration * times ** 2
        return np.stack((600 + distance, 250 + direction * distance), axis=-1)

    original, _ = synthetic_burst(rng, truth, 1, identical=True)
    height, width = original.shape
    track = centers(t) + rng.normal(0, 0.30, (len(t), 2))
    frames = []
    for stamp in t:
        center = centers(stamp)
        # Integrate uniformly spaced subexposures along the same path as the track.
        shifts = (centers(stamp + exposure * (np.arange(41) + 0.5) / 41 - exposure / 2)
                  - center) * scale
        crop_offset = rng.uniform([-2.5, -1.5], [2.5, 1.5])
        integrated = np.zeros_like(original, dtype=np.float32)
        for dx, dy in shifts + crop_offset:
            integrated += cv2.warpAffine(original, np.float32([[1, 0, dx], [0, 1, dy]]),
                                         (width, height), borderMode=cv2.BORDER_REPLICATE)
        gain = rng.uniform(0.68, 1.1) if brightness else 1
        perturbation = rng.normal(0, noise, original.shape)
        frames.append(np.uint8(np.clip(integrated / len(shifts) * gain + perturbation, 0, 255)))
    return original, frames, np.column_stack((t + 37.0, track)), exposure, scale


def run():
    cv2.setNumThreads(1)
    rng = np.random.default_rng(49121)
    cases = [
        ("normal-7", 7), ("normal-9", 9), ("normal-13", 13),
        ("brightness-7", 7), ("brightness-11", 11), ("brightness-15", 15),
        ("wrong exposure", 9), ("slow", 1), ("severe same smear", 81),
        ("diagonal", 9), ("accelerating", 9), ("missing exposure", 9),
        ("sparse", 9),
    ]
    rows = []
    for name, smear in cases:
        truth = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), 6))
        _, crops, track, exposure, scale = replay(
            rng, truth, smear, brightness=name.startswith("brightness"),
            direction=0.35 if name == "diagonal" else 0,
            acceleration=2500 if name == "accelerating" else 0)
        recorded = np.full(len(track), exposure)
        if name == "wrong exposure":
            recorded[3] *= 2
        if name == "sparse":
            track, recorded = track[:3], recorded[:3]
        burst = recover(crops)
        start = time.perf_counter()
        kernel, reason = estimate_smear(track, None if name == "missing exposure" else exposure,
                                        scale, recorded)
        processed = deblur_horizontal(burst.mean, kernel) if kernel is not None else None
        overhead = 1000 * (time.perf_counter() - start)
        reads = {"best": ocr(burst.best), "mean": ocr(burst.mean),
                 "estimated": ocr(processed) if processed is not None else None,
                 "oracle": ocr(deblur_horizontal(burst.mean, smear))
                 if smear >= 3 and name not in ("diagonal", "accelerating") else None}
        rows.append(dict(case=name, truth=truth, measured_kernel=kernel, oracle_kernel=smear,
                         abstention=reason, reads=reads, estimate_and_deblur_ms=round(overhead, 3)))
    positives = rows[:6]
    scores = {}
    for method in ("best", "mean", "estimated", "oracle"):
        reads = [(row["reads"][method], row["truth"]) for row in positives]
        scores[method] = {
            "exact": sum(value == truth for value, truth in reads),
            "wrong_nonempty": sum(bool(value) and value != truth for value, truth in reads),
            "empty_or_abstained": sum(not value for value, _ in reads),
            "cer": round(sum(distance(value or "", truth) for value, truth in reads) / 36, 4),
        }
    return dict(seed=49121, positive_cases=len(positives), scores=scores,
                median_estimate_and_deblur_ms=statistics.median(
                    row["estimate_and_deblur_ms"] for row in positives), cases=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
