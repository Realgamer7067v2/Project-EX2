from threading import Event

from fastapi.testclient import TestClient
import numpy as np

import plate_poc
import plate_review
from workbench import arguments, create_app, Workbench


def track(value=None):
    detection = plate_poc.Detection(plate_poc.Box(0, 0, 50, 20), 1.0, "plate")
    item = plate_poc.Track(1, detection, 0, 0, eligible=0, result=value)
    item.crops.extend(plate_poc.Crop(np.zeros((20, 50, 3), np.uint8), 1) for _ in range(2))
    if value:
        item.votes[value].extend([0.99, 0.98])
    return item


def test_confirmed_results_do_not_enter_recovery():
    args = plate_poc.parse_args(["--check-models", "--plates-only", "--device", "cpu"])
    default, background = [], []
    first = plate_poc.Pipeline(args, None, default.append)

    def unexpected(*args):
        raise AssertionError("Confirmed read entered recovery")

    second = plate_poc.Pipeline(args, None, background.append, unexpected)
    for pipeline in (first, second):
        pipeline.finish(track("T7TEST"), 0.2, 4, 0, None)
    assert default == background
    assert background[0]["status"] == "confirmed"


def test_background_review_order_overload_and_session_fencing(tmp_path, monkeypatch):
    started, release = Event(), Event()
    finished = Event()

    def slow_read(*args):
        started.set()
        assert release.wait(5)
        return "X2TEST", 0.99

    def notify(self, *args):
        original(self, *args)
        finished.set()

    original = Workbench.publish_plate_review
    monkeypatch.setattr(Workbench, "publish_plate_review", notify)
    monkeypatch.setattr("workbench.CPUReader", lambda model: object())
    monkeypatch.setattr(plate_review, "fuse_crops", lambda crops: crops[0].image)
    monkeypatch.setattr(plate_review, "read_crop", slow_read)
    args = arguments(["--device", "cpu", "--background-plate-review",
                      "--profile", str(tmp_path / "profile.json")])
    app = create_app(args)
    with TestClient(app, base_url="http://localhost") as client:
        studio = app.state.studio
        worker = studio.plate_review
        source = studio.session
        plate_args = plate_poc.parse_args(["--check-models", "--plates-only", "--device", "cpu"])
        crops = tuple(track().crops)
        pipeline = plate_poc.Pipeline(
            plate_args, None, lambda event: studio.event(source, "plate", **event),
            lambda track_id, samples: worker.submit(source, track_id, samples, "single", 0.8))
        try:
            pipeline.finish(track(), 0.2, 4, 0, None)
            assert started.wait(2)
            events = client.get("/api/state").json()["events"]
            assert [event["status"] for event in events] == ["unreadable"]
            assert worker.submit(source, 2, crops, "single", 0.8)
            assert worker.submit(source, 3, crops, "single", 0.8)
            assert not worker.submit(source, 4, crops, "single", 0.8)
            assert client.post("/api/source", json={"mode": "demo"}).is_success
            release.set()
            assert finished.wait(2)
            worker.jobs.join()
            assert client.get("/api/state").json()["events"] == []

            finished.clear()
            assert worker.submit(studio.session, 1, crops, "single", 0.8)
            assert finished.wait(2)
            candidate, = client.get("/api/state").json()["events"]
            assert candidate["session"] == studio.session
            assert candidate["plate_track_id"] == 1
            assert candidate["kind"] == "plate_review"
            assert "X2TEST" not in client.get("/api/events").text

            started.clear()
            release.clear()
            assert worker.submit(studio.session, 5, crops, "single", 0.8)
            assert started.wait(2)
            studio.shutdown.set()
            release.set()
            worker.close()
            assert [event["plate_track_id"] for event in studio.plate_reviews] == [1]
            assert not worker.thread.is_alive()
        finally:
            release.set()
