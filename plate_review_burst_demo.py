"""Offline comparison of production plate fusion under a fixed job byte cap."""

import json
from statistics import median
import time

import cv2
import numpy as np

from plate_burst_demo import synthetic_burst
from plate_long_burst_demo import WorkbenchCCT
from plate_poc import Box, fuse_crops, parse_args, plate_crop, read_crop


CAP_BYTES = 512 * 1024
LIMITS = (4, 8, 12)
CONDITIONS = ("steady", "mixed_smear", "pose_and_gain", "corrupted", "heavy_mixed", "severe")
SEEDS = (71863, 82091, 30917, 66791)


def bounded_crops(crops, limit):
    """Select by the production crop quality ranking, trimming to the byte cap."""
    ranked = sorted(crops, key=lambda crop: crop.quality, reverse=True)[:limit]
    used = sum(crop.image.nbytes for crop in ranked)
    while ranked and used > CAP_BYTES:
        used -= ranked.pop().image.nbytes
    return ranked, used


def fixture(seed, condition, min_width):
    rng = np.random.default_rng(seed)
    truth = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), 6))
    template, _ = synthetic_burst(rng, truth, 1, identical=True)
    width = 140 if seed in SEEDS[:2] else 290
    height = round(width * template.shape[0] / template.shape[1])
    template = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA)
    # Supply 12 observations at 30 fps, all within the 450 ms window.
    crops = []
    for index in range(12):
        smear = 7
        if condition == "mixed_smear":
            smear = (13, 11, 7, 5)[index % 4]
        if condition == "heavy_mixed":
            smear = (21, 25, 29, 35)[index % 4]
        if condition == "severe":
            smear = 81
        blur = max(1, round(smear * width / 290))
        frame = cv2.blur(template, (blur, 1))
        if condition in ("pose_and_gain", "corrupted"):
            rotation = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-5, 5), 1)
            rotation[:, 2] += rng.uniform(-2.5, 2.5, 2)
            frame = cv2.warpAffine(frame, rotation, (width, height), borderMode=cv2.BORDER_REPLICATE)
            frame = np.uint8(np.clip(frame * rng.uniform(0.62, 1.12), 0, 255))
        if condition == "corrupted" and index in (0, 4, 7):
            frame[height // 4:height * 3 // 4, width // 3:width * 2 // 3] = 250
        if condition != "severe":
            frame = np.uint8(np.clip(frame + rng.normal(0, 4, frame.shape), 0, 255))
        frame = cv2.copyMakeBorder(frame, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
        crop = plate_crop(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR),
                          Box(8, 8, width + 8, height + 8), min_width)
        if crop is not None:
            crops.append(crop)
    return truth, width, crops


def evaluate(reader):
    cv2.setNumThreads(1)
    args = parse_args(["--check-models", "--device", "cpu", "--plates-only"])
    rows = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            truth, width, crops = fixture(seed, condition, args.min_plate_width)
            for limit in LIMITS:
                selected, used = bounded_crops(crops, limit)
                start = time.perf_counter()
                image = fuse_crops(selected)
                aligned_at = time.perf_counter()
                value, confidence = read_crop(reader, image, args.layout) if image is not None else ("", 0)
                done = time.perf_counter()
                candidate = value if 3 <= len(value) <= 18 and confidence >= args.min_confidence else ""
                rows.append(dict(
                    condition=condition, seed=seed, width=width, truth=truth, limit=limit,
                    eligible=len(crops), submitted=len(selected), bytes=used,
                    full_count_fit=len(selected) == limit, fused=image is not None,
                    raw_ocr=value, confidence=round(confidence, 4), review_candidate=candidate,
                    fusion_ms=round(1000 * (aligned_at - start), 3),
                    ocr_ms=round(1000 * (done - aligned_at), 3),
                ))
    return rows


def summarize(rows):
    summary = []
    for condition in CONDITIONS:
        for limit in LIMITS:
            cases = [row for row in rows if row["condition"] == condition and row["limit"] == limit]
            block = dict(condition=condition, limit=limit, cases=len(cases),
                         full_count_fit=sum(row["full_count_fit"] for row in cases),
                         submitted=[row["submitted"] for row in cases],
                         max_bytes=max(row["bytes"] for row in cases),
                         median_fusion_ms=round(median(row["fusion_ms"] for row in cases), 2),
                         median_ocr_ms=round(median(row["ocr_ms"] for row in cases), 2))
            for key in ("raw_ocr", "review_candidate"):
                block[key] = dict(
                    exact=sum(row[key] == row["truth"] for row in cases),
                    wrong=sum(bool(row[key]) and row[key] != row["truth"] for row in cases),
                    blank=sum(not row[key] for row in cases),
                )
            summary.append(block)
    return summary


if __name__ == "__main__":
    reader = WorkbenchCCT.from_cache()
    rows = evaluate(reader)
    print(json.dumps(dict(ocr=reader.metadata, crop_cap_bytes=CAP_BYTES, seeds=SEEDS,
                          summary=summarize(rows), cases=rows), indent=2))
