from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import pytest

import workbench


@pytest.mark.parametrize("limit", ["bytes", "files"])
def test_upload_quota_preserves_active_clip(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(workbench, "MAX_UPLOAD_STORAGE", 6 if limit == "bytes" else 1024)
    monkeypatch.setattr(workbench, "MAX_UPLOAD_FILES", 2 if limit == "files" else 32)
    # Pause decoding while exercising concurrent upload requests and source changes.
    monkeypatch.setattr(workbench.Workbench, "run_source",
                        lambda studio, source, session: studio.shutdown.wait(0.05))
    local = tmp_path / "local.avi"
    local.write_bytes(b"operator file")
    app = workbench.create_app(workbench.arguments(
        ["--device", "cpu", "--video", str(local), "--profile", str(tmp_path / "profile.json")]))
    with TestClient(app, base_url="http://localhost") as client:
        def upload(name, data=b"abc"):
            return client.post("/api/upload", files={"file": (name, data)})

        assert upload("empty.avi", b"").status_code == 400
        assert upload("first.avi").is_success
        first = app.state.studio.source.value
        assert client.post("/api/source", json={"mode": "demo"}).is_success
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(upload, ("second.avi", "third.avi")))
        assert sorted(response.status_code for response in responses) == [200, 507]
        active = next(response.json()["source"] for response in responses if response.is_success)
        rejected = upload("fourth.avi")
        assert rejected.status_code == 507
        assert "storage is full" in rejected.json()["detail"]
        assert client.get("/api/state").json()["source"] == active
        clips = list(app.state.studio.uploads.iterdir())
        assert len(clips) == 2
        assert sum(clip.stat().st_size for clip in clips) == 6
        assert any(str(clip) == first for clip in clips)
        assert all(clip.read_bytes() == b"abc" for clip in clips)
    assert local.read_bytes() == b"operator file"


def test_clear_inactive_protects_benchmark_capture_and_current(tmp_path, monkeypatch):
    from pathlib import Path
    from threading import Event
    import time

    from compare import demo_setup
    from profiles import Profile

    capture_started, release_capture = Event(), Event()
    benchmark_started, release_benchmark = Event(), Event()
    observed = []

    def frames(studio, source, session):
        if source.kind == "video" and source.name == "first.avi":
            capture_started.set()
            release_capture.wait(5)
            observed.append(Path(source.value).read_bytes())
        yield from ()

    def benchmark(video, *args, **kwargs):
        benchmark_started.set()
        release_benchmark.wait(5)
        observed.append(Path(video).read_bytes())
        return {}

    monkeypatch.setattr(workbench.Workbench, "frames", frames)
    monkeypatch.setattr(workbench, "run_comparison", benchmark)
    profile = tmp_path / "profile.json"
    groups, roi, line = demo_setup()
    Profile(profile).save({group.name: group for group in groups}, roi, line)
    app = workbench.create_app(workbench.arguments(["--device", "cpu", "--profile", str(profile)]))
    with TestClient(app, base_url="http://localhost") as client:
        try:
            assert client.post("/api/upload", files={"file": ("first.avi", b"one")}).is_success
            assert capture_started.wait(2)
            assert client.post("/api/benchmark", json={"max_frames": 12}).is_success
            assert benchmark_started.wait(2)
            assert client.post("/api/upload", files={"file": ("second.avi", b"two")}).is_success
            url = "/api/uploads/inactive"
            assert client.delete(url).status_code == 409
            release_benchmark.set()
            deadline = time.monotonic() + 2
            while client.get("/api/state").json()["comparison"]["status"] == "running":
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert client.delete(url).json() == {"removed": 0}
            release_capture.set()
            studio = app.state.studio
            deadline = time.monotonic() + 2
            while True:
                with studio.lock:
                    first_still_open = any(path.read_bytes() == b"one" for path in studio.capture_paths.values())
                if not first_still_open:
                    break
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert client.delete(url).json() == {"removed": 1}
            assert [path.read_bytes() for path in studio.uploads.iterdir()] == [b"two"]
            assert observed == [b"one", b"one"]
        finally:
            release_capture.set()
            release_benchmark.set()
