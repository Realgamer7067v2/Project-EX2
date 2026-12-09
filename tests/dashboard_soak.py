"""Measure the local CPU dashboard against a simulated conveyor and camera outage."""

import argparse
import json
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from compare import demo_setup
from profiles import Profile
from workbench import Source, Workbench, arguments, create_app


def rss_mib():
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    return None


def run(seconds):
    original = Workbench.frames
    attempts = []

    def frames(studio, source, session):
        if source.kind == "live":
            attempts.append(session)
            if len(attempts) == 1:
                raise RuntimeError("Simulated camera outage")
            source = Source("demo", None, "Simulated live conveyor")
        yield from original(studio, source, session)

    def request(client, method, url, **kwargs):
        response = client.request(method, url, **kwargs)
        response.raise_for_status()
        return response

    def phase(client, studio, response, name):
        started = time.monotonic()
        previous_id = None
        reconnect_seen = False
        samples = []
        expected_session = response["session"] + (name == "camera_retry")
        while not samples or time.monotonic() - started < seconds:
            health = client.get("/health/ready")
            reconnect_seen |= health.json()["source_status"] == "Reconnecting"
            state = request(client, "GET", "/api/state").json()
            if health.is_success and state["session"] == expected_session and state["stats"]:
                preview = request(client, "GET", "/api/frame")
                frame_id = int(preview.headers["x-frame-id"])
                if frame_id != previous_id:
                    assert preview.headers["content-type"] == "image/jpeg"
                    assert cv2.imdecode(np.frombuffer(preview.content, np.uint8), cv2.IMREAD_COLOR) is not None
                    previous_id = frame_id
                    with studio.lock:
                        raw_count, event_count = len(studio.recent_raw), len(studio.events)
                    stats = state["stats"]
                    samples.append((time.monotonic() - started, health.json()["frame_age_seconds"],
                                    stats["source_to_preview_ms"], stats["frame"],
                                    stats["source_frame"] + 1, raw_count, event_count,
                                    rss_mib(), threading.active_count()))
                assert not state["layer_errors"], state["layer_errors"]
            if not samples and time.monotonic() - started > 8:
                raise RuntimeError(f"{name} failed readiness: {state['status']}")
            time.sleep(0.1)
        assert len(samples) >= 2
        assert samples[-1][0] - samples[0][0] >= seconds - 2
        assert name != "camera_retry" or reconnect_seen
        rss = [row[7] for row in samples if row[7] is not None]
        previewed, source_frames = samples[-1][3:5]
        return {
            "first_preview_ms": round(1000 * samples[0][0], 1),
            "sampled_jpegs": len(samples),
            "preview_age_max_ms": round(1000 * max(row[1] for row in samples), 1),
            "source_to_preview_p95_ms": round(float(np.percentile([row[2] for row in samples], 95)), 1),
            "source_frames": source_frames,
            "previewed": previewed,
            "frames_not_previewed": source_frames - previewed,
            "max_cached_raw_frames": max(row[5] for row in samples),
            "max_events": max(row[6] for row in samples),
            "rss_mib_first_last_peak": [rss[0], rss[-1], max(rss)] if rss else None,
            "max_threads": max(row[8] for row in samples),
        }

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "station.json"
        groups, roi, line = demo_setup()
        Profile(path).save({group.name: group for group in groups}, roi, line)
        app = create_app(arguments(["--device", "cpu", "--profile", str(path)]))
        with patch.object(Workbench, "frames", frames), TestClient(app, base_url="http://localhost") as client:
            studio = app.state.studio
            state = request(client, "GET", "/api/state").json()
            scores = {"initial_demo": phase(client, studio, state, "initial_demo")}
            state = request(client, "POST", "/api/source", json={"mode": "camera", "value": "0"}).json()
            # The first simulated open always fails before generating frames.
            request(client, "PATCH", "/api/settings", json={"general": False, "plates": False})
            scores["camera_retry"] = phase(client, studio, state, "camera_retry")
            state = request(client, "POST", "/api/source", json={"mode": "demo"}).json()
            scores["return_to_demo"] = phase(client, studio, state, "return_to_demo")
            assert len(attempts) == 2
            return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds-per-phase", type=int, default=20)
    args = parser.parse_args()
    if args.seconds_per_phase < 4:
        parser.error("Use at least four seconds per phase.")
    print(json.dumps(run(args.seconds_per_phase), indent=2))
