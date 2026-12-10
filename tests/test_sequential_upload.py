import json
from threading import Event, Thread
import time

from fastapi.testclient import TestClient
import pytest

import plate_poc
import workbench
from test_plate_vote_evidence import generated_clip


class Reader:
    active_providers = {}

    def __init__(self, args):
        assert args.plates_only and args.device == "cpu"

    def detect(self, frame, vehicles=False):
        assert not vehicles
        return [plate_poc.Detection(plate_poc.Box(30, 24, 90, 48), 0.99, "plate")]


@pytest.fixture
def station(monkeypatch):
    monkeypatch.setattr(plate_poc, "Models", Reader)
    monkeypatch.setattr(plate_poc, "read_crop", lambda *args: ("N4TEST", 0.95))
    app = workbench.create_app(workbench.arguments(["--device", "cpu"]))
    with TestClient(app, base_url="http://localhost") as client:
        yield app.state.studio, client


def wait(probe):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        value = probe()
        if value:
            return value
        time.sleep(0.02)
    pytest.fail("Timed out waiting for sequential analysis")


def upload(client, video, **params):
    with video.open("rb") as clip:
        return client.post("/api/upload", params={"analyze": "true", **params},
                           files={"file": (video.name, clip)})


def state(client, expected):
    current = client.get("/api/state").json()
    return current if current["status"] == expected else None


def test_sequential_upload_matches_cli_vote_records(tmp_path, station, capsys, monkeypatch):
    video, original = generated_clip(tmp_path, 8)
    studio, client = station
    seen = []
    step = plate_poc.Pipeline.step

    def observe(self, image, now, index, *args, **kwargs):
        seen.append(index)
        return step(self, image, now, index, *args, **kwargs)

    monkeypatch.setattr(plate_poc.Pipeline, "step", observe)
    assert upload(client, video, loop="true").status_code == 400
    assert not list(studio.uploads.iterdir())
    assert upload(client, video).is_success
    finished = wait(lambda: state(client, "Finished"))
    assert seen == list(range(len(original)))
    assert finished["stats"]["frame"] == 8
    assert client.get("/api/frame").headers["content-type"] == "image/jpeg"
    online, = map(json.loads, client.get("/api/events").text.splitlines())
    assert online["status"] == "confirmed"
    assert not list(studio.uploads.iterdir())
    assert not studio.capture_paths
    assert plate_poc.main(["--video", str(video), "--device", "cpu", "--plates-only", "--vote-evidence"]) == 0
    offline, = map(json.loads, capsys.readouterr().out.splitlines())
    assert online["vote_evidence"] == offline["vote_evidence"]
    assert online["plate"] == offline["plate"] == "N4TEST"


@pytest.mark.parametrize("stop", ["cancel", "switch"])
def test_sequential_stop_fences_current_inference_and_releases_file(tmp_path, station, monkeypatch, stop):
    video, _ = generated_clip(tmp_path, 8)
    studio, client = station
    entered, release = Event(), Event()
    calls = 0

    def delayed(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            entered.set()
            assert release.wait(4)
        return "N4TEST", 0.95

    monkeypatch.setattr(plate_poc, "read_crop", delayed)
    assert upload(client, video).is_success
    try:
        assert entered.wait(3)
        current = client.get("/api/state").json()
        assert current["stats"]["frame"] == 1
        assert client.delete("/api/analysis", params={"session": current["session"] - 1}).status_code == 409
        assert client.delete("/api/uploads/inactive").json() == {"removed": 0}
        if stop == "cancel":
            result = client.delete("/api/analysis", params={"session": current["session"]})
            assert result.json()["status"] == "Cancelling"
        else:
            assert client.post("/api/source", json={"mode": "demo"}).is_success
    finally:
        release.set()
    wait(lambda: state(client, "Cancelled" if stop == "cancel" else "Running"))
    assert client.get("/api/events").text == ""
    assert not list(studio.uploads.iterdir())
    assert not studio.capture_paths


@pytest.mark.parametrize("mode,expected", [
    ("broken", "Source error"), ("missing_model", "Model unavailable"),
    ("limit", "Limit reached"), ("premature", "Incomplete"), ("single", "Finished"),
])
def test_sequential_terminal_states(tmp_path, station, monkeypatch, mode, expected):
    studio, client = station
    video, _ = generated_clip(tmp_path, 1 if mode == "single" else 6)
    if mode == "broken":
        video.write_bytes(b"corrupt container")
    if mode == "missing_model":
        def load(_):
            raise RuntimeError("test provider unavailable")
        monkeypatch.setattr(plate_poc, "Models", load)
    if mode == "limit":
        monkeypatch.setattr(workbench, "MAX_ANALYSIS_FRAMES", 1)
    if mode == "premature":
        read = plate_poc.read_video

        def shortened(capture, fps):
            yield next(read(capture, fps))

        monkeypatch.setattr(plate_poc, "read_video", shortened)
    assert upload(client, video).is_success
    result = wait(lambda: state(client, expected))
    assert result["message"]
    assert not list(studio.uploads.iterdir())
    assert not studio.capture_paths
    assert not any(json.loads(line)["status"] == "confirmed"
                   for line in client.get("/api/events").text.splitlines())

def test_shutdown_releases_sequential_capture(tmp_path, monkeypatch):
    video, _ = generated_clip(tmp_path, 8)
    entered, release = Event(), Event()
    monkeypatch.setattr(plate_poc, "Models", Reader)

    def delayed(*args):
        entered.set()
        assert release.wait(4)
        return "N4TEST", 0.95

    monkeypatch.setattr(plate_poc, "read_crop", delayed)
    app = workbench.create_app(workbench.arguments(["--device", "cpu"]))
    with TestClient(app, base_url="http://localhost") as client:
        studio = app.state.studio
        assert upload(client, video).is_success
        assert entered.wait(3)

        def release_on_shutdown():
            studio.shutdown.wait(4)
            release.set()

        monitor = Thread(target=release_on_shutdown)
        monitor.start()
    monitor.join(1)
    assert not monitor.is_alive()
    assert not studio.worker.is_alive()
    assert not studio.capture_paths
    assert not studio.uploads.exists()


def test_cancel_analysis_during_model_initialization(tmp_path, monkeypatch):
    video, _ = generated_clip(tmp_path, 3)
    entered, release = Event(), Event()

    def load(_):
        entered.set()
        assert release.wait(4)
        raise OSError("test models unavailable")

    monkeypatch.setattr(plate_poc, "Models", load)
    app = workbench.create_app(workbench.arguments(["--device", "cpu"]))
    with TestClient(app, base_url="http://localhost") as client:
        accepted = upload(client, video)
        assert accepted.is_success
        try:
            assert entered.wait(2)
            pending = client.get("/api/state").json()
            assert pending["status"] == "Starting" and pending["ocr_status"] == "loading"
            response = client.delete("/api/analysis", params={"session": pending["session"]})
            assert response.json()["status"] == "Cancelling"
        finally:
            release.set()
        cancelled = wait(lambda: state(client, "Cancelled"))
        assert not cancelled["events"]
        assert not list(app.state.studio.uploads.iterdir())
        assert client.post("/api/source", json={"mode": "demo"}).is_success
        fresh = wait(lambda: state(client, "Running"))
        assert fresh["ocr_status"] == "off" and not fresh["layer_errors"]
