import json
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

import plate_poc
import workbench
from test_plate_vote_evidence import generated_clip


def wait_until(probe):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        value = probe()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for the local dashboard")


def test_demo_then_upload_through_plate_dashboard(tmp_path, monkeypatch):
    video, _ = generated_clip(tmp_path, 8)
    loads = []

    class Reader:
        def __init__(self, args):
            assert args.plates_only and args.device == "cpu"
            loads.append(args.device)

        def detect(self, frame, vehicles=False):
            assert not vehicles and frame.shape == (96, 160, 3)
            return [plate_poc.Detection(plate_poc.Box(30, 24, 90, 48), 0.99, "plate")]

    monkeypatch.setattr(plate_poc, "Models", Reader)
    monkeypatch.setattr(plate_poc, "read_crop", lambda *args: ("N4TEST", 0.95))
    with TestClient(workbench.create_app(workbench.arguments(["--device", "cpu"])),
                    base_url="http://localhost") as client:
        assert "Plate recognition" in client.get("/").text
        assert client.get("/api/labels").status_code == 404
        assert client.post("/api/examples", json={}).status_code == 404
        assert client.post("/api/source", json={"mode": "camera", "value": "bad"}).status_code == 400
        frame = wait_until(lambda: (response if (response := client.get("/api/frame")).status_code == 200 else None))
        assert not loads
        assert cv2.imdecode(np.frombuffer(frame.content, np.uint8), cv2.IMREAD_COLOR).shape == (360, 640, 3)
        response = client.post("/api/freeze", json={"frame": int(frame.headers["X-Frame-Id"])})
        assert response.is_success
        assert client.get("/api/frozen", params={"frame": response.json()["frame"]}).is_success
        assert client.delete("/api/freeze").status_code == 204
        with video.open("rb") as clip:
            assert client.post("/api/upload", files={"file": (video.name, clip)}).is_success
        wait_until(lambda: client.get("/api/state").json()["status"] == "Finished")
        event, = map(json.loads, client.get("/api/events").text.splitlines())
        assert event["status"] == "confirmed" and event["plate"] == "N4TEST"
        assert event["agreeing_frames"] == 2 and loads == ["cpu"]
        assert client.post("/api/source", json={"mode": "demo"}).is_success
        assert client.get("/api/events").text == ""
