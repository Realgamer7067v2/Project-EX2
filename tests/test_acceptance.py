import time

from fastapi.testclient import TestClient

from compare import demo_setup, evaluate
from workbench import Workbench, arguments, create_app


def test_template_counts_labeled_conveyor():
    groups, roi, line = demo_setup()
    result = evaluate("template", None, None, groups, roi, line, None, 120, 2)
    assert result["frames"] == 120
    assert result["objects_missed"] == 0
    assert result["expected_crossings"] > 0
    assert result["missed_crossings"] == 0
    assert result["double_counts"] == 0
    assert result["other_crossing_events"] == 0


def test_dashboard_entrypoint_and_camera_recovery(tmp_path, monkeypatch):
    real_frames = Workbench.frames
    attempts = []

    def frames(studio, source, session):
        if source.kind == "live":
            attempts.append(session)
            if len(attempts) == 1:
                raise RuntimeError("camera offline")
            # Exercise the real frame worker using a deterministic camera substitute.
            source = type(source)("demo", None, "test camera")
        yield from real_frames(studio, source, session)

    monkeypatch.setattr(Workbench, "frames", frames)
    app = create_app(arguments(["--device", "cpu", "--profile", str(tmp_path / "profile.json")]))
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/").status_code == 200
        assert client.get("/health/live").status_code == 200

        def wait_until_ready():
            deadline = time.monotonic() + 6
            while time.monotonic() < deadline:
                if client.get("/health/ready").status_code == 200:
                    return
                time.sleep(0.02)
            raise AssertionError(client.get("/api/state").json())

        wait_until_ready()
        frame = client.get("/api/frame")
        assert frame.headers["content-type"] == "image/jpeg"
        assert frame.content.startswith(b"\xff\xd8")
        stats = client.get("/api/state").json()["stats"]
        assert stats["source_frame"] >= stats["frame"] - 1
        assert stats["source_to_preview_ms"] >= 0
        assert client.post("/api/source", json={"mode": "camera", "value": "0"}).is_success
        deadline = time.monotonic() + 0.8
        while client.get("/api/state").json()["status"] != "Reconnecting":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert client.get("/health/ready").status_code == 503
        client.patch("/api/settings", json={"general": False, "plates": False})
        wait_until_ready()
        assert len(attempts) == 2
        assert attempts[1] == attempts[0] + 1
