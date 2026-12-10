import hashlib
import os
from pathlib import Path
import subprocess
import sys
import json

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from export_measured_plate_replay import export
from plate_long_burst_demo import WorkbenchCCT, fixture
import workbench
from workbench import arguments, create_app


def station(tmp_path, bundle=None):
    options = ["--device", "cpu"]
    if bundle is not None:
        options += ["--measured-plate-replay", str(bundle)]
    return TestClient(create_app(arguments(options)), base_url="http://localhost")


def test_replay_is_opt_in_and_missing_bundle_does_not_disable_dashboard(tmp_path):
    with station(tmp_path) as client:
        assert 'href="/measured-plate-replay"' not in client.get("/").text
        assert client.get("/measured-plate-replay").status_code == 404
    with station(tmp_path, tmp_path / "absent") as client:
        assert 'href="/measured-plate-replay"' in client.get("/").text
        assert client.get("/api/measured-replay").status_code == 503
        assert client.get("/health/live").is_success
        assert client.get("/api/state").json()["kind"] == "demo"


def forbid_station(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Replay-only must not construct a station, open capture, or load a model.")

    for name in ("Workbench", "CPUReader"):
        monkeypatch.setattr(workbench, name, unexpected)
    monkeypatch.setattr(workbench.plate_poc, "Models", unexpected)
    monkeypatch.setattr(cv2, "VideoCapture", unexpected)


@pytest.mark.parametrize("malformed", [False, True])
def test_replay_only_has_no_station_or_fallback(tmp_path, monkeypatch, malformed):
    forbid_station(monkeypatch)
    bundle = tmp_path / "bundle"
    if malformed:
        bundle.mkdir()
        (bundle / "manifest.json").write_text("invalid")
    args = arguments(["--replay-only", "--measured-plate-replay", str(bundle)])
    with TestClient(create_app(args), base_url="http://localhost") as client:
        page = client.get("/")
        assert page.is_success
        assert "<h1>Measured plate replay</h1>" in page.text
        assert "← Vision Workbench" not in page.text
        assert "connect-src 'self'" in page.headers["Content-Security-Policy"]
        assert client.get("/measured-plate-replay").text == page.text
        assert client.get("/api/measured-replay").status_code == 503
        assert "Generate a valid bundle" in client.get("/api/measured-replay").json()["detail"]
        assert client.get("/api/measured-replay/image/recovery-raw-00").status_code == 404
        for path in ("/api/state", "/health/ready", "/assets/index.html", "/assets/app.js"):
            assert client.get(path).status_code == 404
        assert client.post("/api/source", json={}).status_code == 404
        assert client.get("/assets/measured-replay.js").is_success
        assert client.get("/", headers={"Host": "external.invalid"}).status_code == 400


@pytest.mark.parametrize(("opts", "message"), [
    ([], "requires --measured-plate-replay"),
    (["--camera", "0"], "cannot be combined with --camera or --video"),
    (["--video", "clip.avi"], "cannot be combined with --camera or --video"),
    (["--host", "0.0.0.0"], "requires loopback"),
    (["--preflight"], "cannot be combined"),
    (["--background-plate-review"], "cannot be combined"),
])
def test_replay_only_rejects_incompatible_options(opts, message, capsys):
    bundle = ["--measured-plate-replay", "bundle"] if opts else []
    with pytest.raises(SystemExit, match="2"):
        arguments(["--replay-only", *bundle, *opts])
    assert message in capsys.readouterr().err


def test_exported_replay_serves_real_pixels_and_rejects_unlisted_assets(tmp_path, monkeypatch):
    explicit = os.getenv("VISION_REPLAY_TEST_MODEL_DIR")
    model_dir = Path(explicit) if explicit else None
    try:
        WorkbenchCCT.from_cache() if model_dir is None else WorkbenchCCT.from_directory(model_dir)
    except (ImportError, FileNotFoundError):
        if model_dir is not None:
            raise
        pytest.skip("Official pinned CCT cache is optional.")
    bundle = tmp_path / "replay"
    export(bundle, model_dir)

    def unexpected(*args):
        raise AssertionError("The replay server must not load the model.")

    monkeypatch.setattr(WorkbenchCCT, "from_cache", unexpected)
    with station(tmp_path, bundle) as client:
        page = client.get("/measured-plate-replay")
        assert page.is_success
        assert "Reconstruction from first 7 crops" in page.text
        assert "Reconstruction from all 36 crops" in page.text
        assert "connect-src 'self'" in page.headers["Content-Security-Policy"]
        report = client.get("/api/measured-replay").json()
        assert report["supported_cases_searched"] == 9
        assert report["supported_improvements"] == 2
        recovery, severe = (report["cases"][key] for key in ("recovery", "severe"))
        assert recovery["methods"]["first7"]["ocr"] == "FAB11DD"
        assert recovery["methods"]["offline_all"]["ocr"] == recovery["truth"] == "FABIBD"
        assert severe["methods"]["offline_all"]["ocr"] == "7111"
        assert severe["verdict"] == "unreadable"
        for case in (recovery, severe):
            assert case["accepted_id"] is None
            raw_asset = case["raw_crops"][12]
            result = client.get(f"/api/measured-replay/image/{raw_asset}")
            assert result.headers["content-type"] == "image/png"
            assert hashlib.sha256(result.content).hexdigest() == report["images"][raw_asset]
            image = cv2.imdecode(np.frombuffer(result.content, np.uint8), cv2.IMREAD_GRAYSCALE)
            _, _, raw = fixture(case["seed"], case["condition"])
            np.testing.assert_array_equal(image, raw[12])
            for method in case["methods"].values():
                payload = client.get(f"/api/measured-replay/image/{method['asset']}").content
                assert hashlib.sha256(payload).hexdigest() == report["images"][method["asset"]]
                assert cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE).shape == (82, 290)
        (bundle / "unlisted.png").write_bytes(result.content)
        assert client.get("/api/measured-replay/image/unlisted").status_code == 404
        assert client.get("/api/measured-replay/image/%2e%2e%2fmanifest.json").status_code == 404

    with monkeypatch.context() as replay_only:
        forbid_station(replay_only)
        args = arguments(["--replay-only", "--measured-plate-replay", str(bundle)])
        with TestClient(create_app(args), base_url="http://localhost") as client:
            assert client.get("/api/measured-replay").json() == report
            for asset in report["images"]:
                data = client.get(f"/api/measured-replay/image/{asset}").content
                assert hashlib.sha256(data).hexdigest() == report["images"][asset]

    # A malicious manifest cannot cause a path outside the bundle to be read.
    path = bundle / "manifest.json"
    original = path.read_bytes()
    report["cases"]["recovery"]["methods"]["first7"]["asset"] = "../outside"
    path.write_text(json.dumps(report))
    with station(tmp_path, bundle) as client:
        assert client.get("/api/measured-replay").status_code == 503

    path.write_bytes(original)
    (bundle / "recovery-first7.png").write_bytes(b"invalid")
    with station(tmp_path, bundle) as client:
        assert client.get("/api/measured-replay").status_code == 503
        assert client.get("/api/state").is_success


def test_cct_default_and_explicit_model_directory(tmp_path, monkeypatch):
    import fast_plate_ocr.inference.hub as hub
    from plate_long_burst_demo import CCT_HASHES, CCT_MODEL

    monkeypatch.setattr(hub, "MODEL_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(WorkbenchCCT, "__init__", lambda self, *files: setattr(self, "files", files))
    for directory in (hub.MODEL_CACHE_DIR / CCT_MODEL, tmp_path / "portable"):
        directory.mkdir(parents=True)
        for name in CCT_HASHES:
            (directory / name).touch()
    assert WorkbenchCCT.from_cache().files == tuple(hub.MODEL_CACHE_DIR / CCT_MODEL / n for n in CCT_HASHES)
    assert WorkbenchCCT.from_directory(tmp_path / "portable").files == tuple(
        tmp_path / "portable" / n for n in CCT_HASHES)


@pytest.mark.parametrize("wrong_hash", [False, True])
def test_export_cli_rejects_invalid_model_directory(tmp_path, wrong_hash):
    from plate_long_burst_demo import CCT_HASHES

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    if wrong_hash:
        for name in CCT_HASHES:
            (model_dir / name).write_bytes(b"incorrect file")
    output = tmp_path / "replay"
    script = Path(__file__).resolve().parents[1] / "export_measured_plate_replay.py"
    result = subprocess.run([sys.executable, str(script), str(output), "--model-dir", str(model_dir)],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 2
    assert ("differs from the pinned release" if wrong_hash else "Missing pinned CCT file") in result.stderr
    assert not output.exists()
