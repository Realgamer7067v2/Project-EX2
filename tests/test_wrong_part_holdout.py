"""Measure the dashboard's Wrong part workflow on independent generated replays."""

from dataclasses import replace
import json
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np

from compare import demo_labels, demo_setup, run_comparison
from profiles import Profile
from vision import factory_frame
from workbench import Workbench, arguments, create_app


def wrong_part(other_side=False):
    crop = factory_frame(0)[147:202, 482:559].copy()
    for hole_y in (13, 41):
        cv2.circle(crop, (60 if other_side else 16, hole_y), 5, (57, 143, 221), -1)
    return crop


def calibrate(tmp_path, monkeypatch):
    path = tmp_path / "station.json"
    _, roi, line = demo_setup()
    Profile(path).save({}, roi, line)
    # Use a separate calibration scene and exercise the dashboard's freeze/save API.
    image = factory_frame(0)
    image[303:358, 262:339] = wrong_part()

    def calibration_frames(studio, source, session):
        yield 0, 0, time.perf_counter(), None, image

    monkeypatch.setattr(Workbench, "frames", calibration_frames)
    app = create_app(arguments(["--device", "cpu", "--profile", str(path)]))
    with TestClient(app, base_url="http://localhost") as client:
        deadline = time.monotonic() + 3
        while (preview := client.get("/api/frame")).status_code != 200:
            assert time.monotonic() < deadline, preview.text
            time.sleep(0.02)
        frame = int(preview.headers["X-Frame-Id"])
        for negative, box in ((False, (482, 147, 559, 202)), (True, (262, 303, 339, 358))):
            frozen = client.post("/api/freeze", json={"frame": frame})
            assert frozen.is_success
            result = client.post("/api/examples", json={
                "frame": frozen.json()["frame"], "name": "Mounting plate", "negative": negative,
                "roi": [box[0] / 800, box[1] / 450, box[2] / 800, box[3] / 450],
            })
            assert result.is_success, result.text
            if not negative:
                baseline, = Profile(path).groups.values()
    reviewed, = Profile(path).groups.values()
    assert len(reviewed.negatives) == 1
    return baseline, reviewed, roi, line


def make_holdout(path, scene):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24, (800, 450))
    assert writer.isOpened()
    labels = {}
    negative = wrong_part(other_side=scene == "opposite_holes")
    try:
        for index in range(150):
            frame = factory_frame(index + 30)
            labels[index] = demo_labels(index + 30)
            if scene == "negative_only":
                frame[120:344] = (38, 48, 53)
                labels[index] = []
            if scene != "clean":
                x, y = 155 + 3 * index, 322 if scene == "opposite_holes" else 330
                frame[y - 27:y + 28, x - 38:x + 39] = negative
            if scene in ("reflection", "saturation"):
                gain = 1.2 - 0.65 * (1 - abs(index - 75) / 75)
                frame = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
                if 35 <= index <= 65:
                    offset = 105 if scene == "reflection" else 215
                    stripe = frame[:, 365:475]
                    stripe[:] = cv2.add(stripe, (offset, offset, offset, 0))
            writer.write(frame)
    finally:
        writer.release()
    return labels


def test_wrong_part_operator_workflow(tmp_path, monkeypatch):
    baseline, reviewed, roi, line = calibrate(tmp_path, monkeypatch)
    methods = {"default": baseline, "threshold_0.80": replace(baseline, threshold=0.80),
               "wrong_part": reviewed}
    scores = {}
    for scene in ("reflection", "saturation", "clean", "opposite_holes", "negative_only"):
        path = tmp_path / f"{scene}.avi"
        labels = make_holdout(path, scene)
        scores[scene] = {}
        for name, group in methods.items():
            result = run_comparison(path, labels, [group], roi, line, None, len(labels), 2)["template"]
            scores[scene][name] = {
                "expected": result["expected_crossings"], "counted": sum(result["crossings"].values()),
                "missed": result["missed_crossings"], "other": result["other_crossing_events"],
                "doubled": result["double_counts"], "rejections": result["rejected_by_reviews"],
                "detector_p95_ms": result["processing_p95_ms"],
            }
            assert result["labeled_frames"] == 150
            assert result["expected_crossings"] == (0 if scene == "negative_only" else 2)
    print(json.dumps(scores, indent=2))
    for scene, methods in scores.items():
        assert all(row["missed"] == row["doubled"] == 0 for row in methods.values())
        assert methods["default"]["other"] == (scene != "clean")
        assert methods["threshold_0.80"]["other"] == 0
        assert methods["wrong_part"]["other"] == (scene == "opposite_holes")
