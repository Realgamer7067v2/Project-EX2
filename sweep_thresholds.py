"""Compare template thresholds on a fully labeled recording without editing the station profile."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2

from compare import evaluate, load_labels
from profiles import Profile


def sweep(profile, video, labels, class_name, thresholds, frames, every):
    if not 1 <= len(thresholds) <= 6 or len(set(thresholds)) != len(thresholds):
        raise ValueError("Provide one to six distinct threshold values.")
    if not all(0.10 <= value <= 0.98 for value in thresholds):
        raise ValueError("Use thresholds from 0.10 to 0.98.")
    if frames < 1 or every < 1 or frames * len(thresholds) > 1800:
        raise ValueError("Use positive frame intervals and at most 1,800 total replay frames across candidates.")
    group = profile.groups.get(class_name)
    if group is None or not group.references:
        raise ValueError("Choose an existing class with at least one positive example.")
    if profile.line is None:
        raise ValueError("The station profile must have a counting line.")
    if not labels:
        raise ValueError("Provide labeled frames, including empty lists for frames with no target.")

    cv2.setNumThreads(1)
    candidates = []
    for threshold in sorted(thresholds):
        groups = [replace(item, threshold=threshold) if item.name == class_name else item
                  for item in profile.groups.values()]
        result = evaluate("template", video, labels, groups, profile.roi, profile.line, None, frames, every)
        if result["labeled_frames"] != result["frames"]:
            raise ValueError("Label every decoded frame in the replay window; use an empty list for negatives.")
        expected = result["expected_crossings"]
        missed = result["missed_crossings"]
        candidates.append({
            "threshold": threshold,
            "frames": result["frames"],
            "labeled_frames": result["labeled_frames"],
            "expected_crossings": expected,
            "correct_crossings": expected - missed,
            "false_crossings": result["other_crossing_events"],
            "missed_crossings": missed,
            "duplicate_crossings": result["double_counts"],
            "crossing_recall": (expected - missed) / expected if expected else None,
        })
    return {"class": class_name, "score_scope": "all_profile_classes",
            "saved_threshold": group.threshold, "every": every,
            "frame_limit_per_candidate": frames, "candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--class", required=True, dest="class_name")
    parser.add_argument("--threshold", required=True, action="append", type=float)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--every", type=int, default=2)
    args = parser.parse_args()
    try:
        labels = load_labels(json.loads(args.labels.read_text(encoding="utf-8")))
        report = sweep(Profile(args.profile), args.video, labels, args.class_name,
                       args.threshold, args.frames, args.every)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
