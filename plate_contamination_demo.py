"""Measure cross-plate contamination in offline synthetic crop fusion."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from plate_affine_demo import measure
from plate_burst_demo import synthetic_burst
from plate_long_burst_demo import WorkbenchCCT


# Freeze strings, seeds, and switch positions before scoring with OCR.
PAIRS = (
    (62101, "N4K7PX", "N4K7RX"),
    (78259, "K2MV8D", "K2MV8B"),
    (47319, "T9UH2K", "W3FX9Z"),
    (52823, "V7CZ2J", "H8QM4P"),
)
SCENARIOS = {
    "clean_burst": (),
    "isolated_one": (5,),
    "isolated_three": (3, 7, 11),
    "takeover_three": (9, 10, 11),
    "takeover_six": tuple(range(6, 12)),
    "severe_control": (),
}
MODES = ("translation", "bounded_affine")


def synthetic_track(seed, truth, severe=False):
    rng = np.random.default_rng(seed)
    clean, first = synthetic_burst(rng, truth, 81 if severe else 7, identical=severe)
    _, second = synthetic_burst(rng, truth, 81 if severe else 9, identical=severe)
    return clean, (first + second)[:12]


def run(reader):
    cv2.setNumThreads(1)
    rows, clean_reference = [], []
    for seed, target, foreign in PAIRS:
        target_clean, target_crops = synthetic_track(seed, target)
        foreign_clean, foreign_crops = synthetic_track(seed, foreign)
        clean_reference.append({"seed": seed, "target_truth": target, "foreign_truth": foreign,
                                "target_read": reader(target_clean), "foreign_read": reader(foreign_clean)})
        for scenario, foreign_indices in SCENARIOS.items():
            if scenario == "severe_control":
                _, crops = synthetic_track(seed, target, severe=True)
            else:
                crops = [foreign_crops[i] if i in foreign_indices else crop
                         for i, crop in enumerate(target_crops)]
            for mode in MODES:
                accepted = []
                output, _ = measure(crops, mode == "bounded_affine", False, accepted_indices=accepted)
                read = reader(output)
                if read == target:
                    category = "target_exact"
                elif read == foreign:
                    category = "foreign_exact"
                else:
                    category = "other_wrong" if read else "blank"
                rows.append({"seed": seed, "scenario": scenario, "mode": mode,
                             "diagnostic_ocr": read, "category": category, "accepted_id": None,
                             "foreign_inputs": len(foreign_indices),
                             "foreign_registered": sum(i in foreign_indices for i in accepted[1:]),
                             "foreign_guide": accepted[0] in foreign_indices,
                             "accepted_indices": accepted})
    return rows, clean_reference


def summarize(rows):
    summary = {}
    for scenario in SCENARIOS:
        summary[scenario] = {}
        for mode in MODES:
            group = [row for row in rows if row["scenario"] == scenario and row["mode"] == mode]
            scores = Counter(row["category"] for row in group)
            summary[scenario][mode] = dict(
                **{key: scores[key] for key in ("target_exact", "foreign_exact", "other_wrong", "blank")},
                foreign_inputs=sum(row["foreign_inputs"] for row in group),
                foreign_registered=sum(row["foreign_registered"] for row in group),
                foreign_guides=sum(row["foreign_guide"] for row in group),
            )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    reader = WorkbenchCCT.from_directory(args.model_dir) if args.model_dir else WorkbenchCCT.from_cache()
    rows, references = run(reader)
    print(json.dumps(dict(ocr=reader.metadata, clean_reference=references,
                          summary=summarize(rows), cases=rows), indent=2))
