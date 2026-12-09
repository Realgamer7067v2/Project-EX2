"""Controlled OCR ablation for gain and noise on synthetic plate bursts."""

import argparse
import json
from statistics import median
import time

import cv2
import numpy as np

from burst_recovery import deblur_horizontal, estimate_smear, recover
from plate_burst_demo import distance, ocr
from plate_motion_demo import replay


CONDITIONS = {
    "blur_only": (False, 0),
    "gain_only": (True, 0),
    "noise_only": (False, 9),
    "gain_and_noise": (True, 9),
    "severe": (False, 0),
}


def noise_regularization(image):
    # Robust fine-scale residual. The median limits the influence of text edges.
    residual = image.astype(np.float32) - cv2.medianBlur(image, 3)
    sigma = float(np.median(np.abs(residual - np.median(residual)))) / 0.6745
    return min(0.06, 0.012 + 0.0015 * sigma ** 2)


def evaluate(seed, count):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    truths = ["".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), 6))
              for _ in range(count)]
    rows = []
    for index, truth in enumerate(truths):
        case_seed = int(rng.integers(2**32))
        for condition, (gain, noise) in CONDITIONS.items():
            smear = 81 if condition == "severe" else (7, 9, 11, 13, 15)[index % 5]
            clean, crops, track, exposure, scale = replay(
                np.random.default_rng(case_seed), truth, smear, brightness=gain, noise=noise)
            burst = recover(crops)
            kernel, reason = estimate_smear(track, exposure, scale, np.full(len(track), exposure))
            reads = {"clean": ocr(clean), "best": ocr(burst.best), "mean": ocr(burst.mean)}
            elapsed = {}
            if kernel is not None:
                start = time.perf_counter()
                baseline = deblur_horizontal(burst.mean, kernel)
                reads["baseline"] = ocr(baseline)
                elapsed["baseline"] = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                reads["regularization"] = ocr(deblur_horizontal(
                    burst.mean, kernel, noise_regularization(burst.mean)))
                elapsed["regularization"] = (time.perf_counter() - start) * 1000
                start = time.perf_counter()
                reads["threshold"] = ocr(baseline, binarize=True)
                elapsed["threshold"] = (time.perf_counter() - start) * 1000
            rows.append(dict(truth=truth, condition=condition, accepted_frames=burst.accepted,
                             kernel=kernel, abstention=reason, reads=reads, elapsed_ms=elapsed))
    return rows


def summarize(rows):
    summary = {}
    for condition in CONDITIONS:
        cases = [row for row in rows if row["condition"] == condition]
        scores = {}
        for method in cases[0]["reads"]:
            pairs = [(row["reads"][method], row["truth"]) for row in cases]
            scores[method] = dict(
                exact=sum(read == truth for read, truth in pairs),
                cer=round(sum(distance(read, truth) for read, truth in pairs)
                          / sum(len(truth) for _, truth in pairs), 4))
        times = {
            method: round(median(row["elapsed_ms"][method] for row in cases), 2)
            for method in cases[0]["elapsed_ms"]
        }
        summary[condition] = dict(
            cases=len(cases), scores=scores, accepted_frames=sum(row["accepted_frames"] for row in cases),
            abstentions=sum(row["kernel"] is None for row in cases), median_wall_ms=times)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "holdout"))
    args = parser.parse_args()
    seed, count = (11776, 3) if args.split == "development" else (80329, 6)
    rows = evaluate(seed, count)
    print(json.dumps(dict(seed=seed, summary=summarize(rows), cases=rows), indent=2))
