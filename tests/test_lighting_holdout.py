"""Generated CPU template holdout with changing illumination and a wrong part."""

from collections import Counter
import json

import cv2
import numpy as np
import pytest

from compare import demo_labels, demo_setup, run_comparison
from plate_poc import Box
from vision import demo_parts, factory_frame


@pytest.mark.parametrize("glare", [105, 215], ids=["reflection", "saturation"])
def test_lighting_holdout(tmp_path, glare):
    groups, roi, line = demo_setup()
    video = tmp_path / "lighting.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (800, 450))
    assert writer.isOpened()
    labels, edge_boxes, negatives = {}, {}, {}
    negative = factory_frame(0)[147:202, 482:559].copy()
    for hole_y in (13, 41):
        cv2.circle(negative, (16, hole_y), 5, (57, 143, 221), -1)
    try:
        for index in range(150):
            source = index + 30
            frame = factory_frame(source)
            labels[index] = demo_labels(source)
            edge_boxes[index] = [
                Box(max(0, x - 38), y - 27, min(800, x + 39), y + 28)
                for _, x, y in demo_parts(source)
                if x + 39 > 0 and x - 38 < 800 and (x - 38 < 0 or x + 39 > 800)
            ]

            # A moving plate missing two drill holes occupies a separate lane.
            x, y = 155 + 3 * index, 330
            frame[y - 27:y + 28, x - 38:x + 39] = negative
            negatives[index] = Box(x - 38, y - 27, x + 39, y + 28)

            gain = 1.2 - 0.65 * (1 - abs(index - 75) / 75)
            frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            if 35 <= index <= 65:
                # A bright reflection crosses the center of the inspection area.
                stripe = frame[:, 365:475]
                stripe[:] = cv2.add(stripe, (glare, glare, glare, 0))
            writer.write(frame)
    finally:
        writer.release()

    result = run_comparison(video, labels, groups, roi, line, None, len(labels), 2)["template"]
    edge_matches = lookalike_matches = 0
    misses_by_phase = Counter()
    for error in result["frame_errors"]:
        index = error["frame"]
        phase = "glare" if 35 <= index <= 65 else "outside_glare"
        misses_by_phase[phase] += len(error["missed_ids"])
        for track in error["unmatched_tracks"]:
            box = Box(*track["box"])
            if any(box.iou(edge) >= 0.5 for edge in edge_boxes[index]):
                edge_matches += 1
            if box.iou(negatives[index]) >= 0.5:
                lookalike_matches += 1

    tp = result["frame_true_positives"]
    fp = result["frame_wrong_matches"]
    fn = result["frame_misses"]
    counted = sum(result["crossings"].values())
    expected = result["expected_crossings"]
    credited = expected - result["missed_crossings"]
    print(json.dumps({
        "glare_offset": glare, "frames": result["labeled_frames"],
        "misses_by_phase": dict(misses_by_phase), "matched_boxes": tp,
        "unmatched_boxes": fp, "missed_boxes": fn, "unscored_edge_matches": edge_matches,
        "lookalike_matches": lookalike_matches,
        "box_precision_excluding_edges": round(tp / (tp + fp - edge_matches), 4),
        "box_recall": round(tp / (tp + fn), 4),
        "crossings_expected": expected, "crossings_counted": counted,
        "crossings_credited": credited, "crossing_precision": round(credited / counted, 4) if counted else None,
        "crossing_recall": round(credited / expected, 4),
        "other_crossings": result["other_crossing_events"], "double_counts": result["double_counts"],
    }, indent=2))
    assert result["labeled_frames"] == 150
    assert expected == 2
    assert tp + fn == sum(map(len, labels.values()))
    assert counted == credited + result["other_crossing_events"] + result["double_counts"]
    assert credited == 2
    assert edge_matches + lookalike_matches <= fp
