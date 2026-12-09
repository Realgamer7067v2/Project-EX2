import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
from fastapi.testclient import TestClient

from compare import demo_labels, demo_setup
from profiles import Profile
from vision import factory_frame
from workbench import arguments, create_app


def test_held_out_recording_through_cli_and_dashboard(tmp_path):
    profile = tmp_path / "station.json"
    groups, roi, line = demo_setup()  # Calibration uses frame zero only.
    Profile(profile).save({group.name: group for group in groups}, roi, line)
    video = tmp_path / "holdout.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (800, 450))
    assert writer.isOpened()
    labels = {}
    try:
        for index in range(60):
            source_index = index + 30
            writer.write(factory_frame(source_index))
            labels[str(index)] = [
                {"id": obj.ident, "class": obj.label,
                 "box": [obj.box.x1, obj.box.y1, obj.box.x2, obj.box.y2]}
                for obj in demo_labels(source_index)
            ]
    finally:
        writer.release()
    truth = {"frames": labels}
    label_path = tmp_path / "truth.json"
    label_path.write_text(json.dumps(truth))
    cli = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "compare.py"),
                          "--video", str(video), "--labels", str(label_path), "--profile",
                          str(profile), "--frames", "60"], capture_output=True, text=True, check=True)
    result = json.loads(cli.stdout)["template"]
    assert result["labeled_frames"] == 60
    expected = json.loads(Path(__file__).with_name("cpu_holdout_score.json").read_text())
    for key, value in expected["template"].items():
        if key != "processing_p95_ms":
            assert result[key] == value, key
    assert result["expected_crossings"] == 1
    assert result["missed_crossings"] == result["double_counts"] == result["other_crossing_events"] == 0

    app = create_app(arguments(["--device", "cpu", "--profile", str(profile)]))
    with TestClient(app, base_url="http://localhost") as client:
        with video.open("rb") as stream:
            assert client.post("/api/upload", files={"file": (video.name, stream)}).is_success
        assert client.post("/api/benchmark", json={"max_frames": 60, "labels": truth}).is_success
        deadline = time.monotonic() + 30
        while True:
            job = client.get("/api/state").json()["comparison"]
            if job["status"] != "running":
                break
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert job["status"] == "done", job
        assert list(job["results"]) == ["template"]
        dashboard = job["results"]["template"]
        for key in result.keys() - {"processing_p95_ms"}:
            assert dashboard[key] == result[key]


def test_crossings_with_partial_occlusion_and_empty_belt(tmp_path):
    from compare import run_comparison

    groups, roi, line = demo_setup()
    for blank in (False, True):
        video = tmp_path / ("empty.avi" if blank else "occluded.avi")
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 24, (800, 450))
        assert writer.isOpened()
        labels = {}
        try:
            for index in range(30 if blank else 150):
                source_index = index + 30
                frame = factory_frame(source_index)
                if blank:
                    frame[111:344] = (38, 48, 53)
                elif 132 <= source_index <= 140:
                    # Stationary obstruction clips the upper edge of the part
                    # on the far lane as its center crosses the counting line.
                    cv2.rectangle(frame, (377, 145), (467, 153), (38, 48, 53), -1)
                labels[index] = [] if blank else demo_labels(source_index)
                writer.write(frame)
        finally:
            writer.release()

        score = run_comparison(video, labels, groups, roi, line, None, len(labels), 2)["template"]
        errors = score["frame_errors"]
        assert sum(len(item["unmatched_tracks"]) for item in errors) == score["frame_wrong_matches"]
        assert sum(len(item["missed_ids"]) for item in errors) == score["frame_misses"]
        if not blank:
            assert errors[0] == {"frame": 0, "missed_ids": ["0/0", "1/0", "2/0"], "unmatched_tracks": []}
            assert any(item["frame"] == 108 and "0/0" in item["missed_ids"] for item in errors)
        else:
            assert errors == []
        expected = 0 if blank else 2
        assert score["labeled_frames"] == len(labels)
        assert score["expected_crossings"] == sum(score["crossings"].values()) == expected
        assert score["missed_crossings"] == score["double_counts"] == score["other_crossing_events"] == 0
        if blank:
            assert score["frame_wrong_matches"] == 0


def test_cancel_benchmark_keeps_cleanup_blocked_until_worker_exits(tmp_path, monkeypatch):
    import threading
    import workbench

    started, cancelled, release = (threading.Event() for _ in range(3))
    actual = workbench.run_comparison

    def slow_comparison(*args, **kwargs):
        started.set()
        deadline = time.monotonic() + 5
        while not kwargs["cancelled"]():
            if time.monotonic() > deadline:
                raise RuntimeError("Cancellation timed out")
            time.sleep(0.01)
        cancelled.set()
        release.wait(5)
        raise RuntimeError("Comparison stopped.")

    monkeypatch.setattr(workbench, "run_comparison", slow_comparison)
    app = create_app(arguments(["--device", "cpu", "--profile", str(tmp_path / "profile.json")]))
    with TestClient(app, base_url="http://localhost") as client:
        url = "/api/benchmark"

        def wait_for(status):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                job = client.get("/api/state").json()["comparison"]
                if job["status"] == status:
                    return job
                time.sleep(0.02)
            raise AssertionError(job)

        try:
            assert client.post(url, json={"max_frames": 12}).is_success
            assert started.wait(2)
            assert client.delete(url).json()["comparison"]["cancelling"]
            assert cancelled.wait(2)
            assert client.delete("/api/uploads/inactive").status_code == 409
            assert client.post(url, json={"max_frames": 12}).status_code == 400
        finally:
            release.set()

        assert "results" not in wait_for("cancelled")
        monkeypatch.setattr(workbench, "run_comparison", actual)
        assert client.post(url, json={"max_frames": 12}).is_success
        assert wait_for("done")["results"]["template"]["frames"] == 12
