from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from test_plate_vote_evidence import SMALL_SOURCE, generated_clip, run_cli


@pytest.fixture
def evidence(tmp_path, monkeypatch, capsys):
    video, decoded = generated_clip(tmp_path, 4)
    reads = [("Q9WRNG", 0.3), ("N4TEST", 0.91), ("N4TEST", 0.84)]
    event, = run_cli(monkeypatch, capsys, video, decoded, reads, True, large_first=True)
    return video, decoded, event


def invoke(tmp_path, video, events, *, output=None):
    source = tmp_path / "events.jsonl"
    source.write_text("".join(json.dumps(event) + "\n" for event in events))
    output = output or tmp_path / "vote-crops"
    script = Path(__file__).resolve().parents[1] / "export_plate_vote_crops.py"
    return subprocess.run([sys.executable, str(script), "--video", str(video),
                           "--events", str(source), "--track-id", "1", "--output", str(output)],
                          capture_output=True, text=True, timeout=20), output


def test_export_cli_roundtrip_uses_only_original_supporting_crop_pixels(tmp_path, evidence):
    video, decoded, event = evidence
    result, output = invoke(tmp_path, video, [{**event, "plate_track_id": 9}, event])
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["omitted"] == 0
    assert [vote["frame"] for vote in manifest["votes"]] == [1, 2]
    assert sorted(path.name for path in output.iterdir()) == ["manifest.json", "vote-01.png", "vote-02.png"]
    for vote in manifest["votes"]:
        assert vote["crop_xyxy"] == SMALL_SOURCE
        crop = cv2.imread(str(output / vote["png"]), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(crop, decoded[vote["frame"]][3][24:45, 84:140])
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    repeated, _ = invoke(tmp_path, video, [event], output=output)
    assert repeated.returncode == 2 and "already exists" in repeated.stderr
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
    assert "N4TEST" not in (output / "manifest.json").read_text()


@pytest.mark.parametrize("case, message", [
    ("old", "Rerun plate_poc.py"),
    ("bad_box", "crop rectangle"),
    ("outside_frame", "bounds exceed"),
    ("duplicate_vote", "duplicate vote"),
    ("ambiguous", "More than one confirmed"),
    ("unreadable", "No confirmed"),
    ("missing_track", "No confirmed"),
    ("late_digest_mismatch", "digest mismatch at frame 2"),
    ("different_video", "digest mismatch"),
    ("truncated", "ended before requested vote frame 2"),
])
def test_export_fails_closed_without_output(tmp_path, evidence, case, message):
    video, _, original = evidence
    event = deepcopy(original)
    votes = event["vote_evidence"]["votes"]
    events = [event]
    if case == "old":
        votes[0].pop("crop_sha256")
    elif case == "bad_box":
        votes[0]["crop_xyxy"] = [90, 24, 80, 45]
    elif case == "outside_frame":
        votes[1]["crop_xyxy"][2] = 161
    elif case == "duplicate_vote":
        votes[1]["frame"] = votes[0]["frame"]
    elif case == "ambiguous":
        events.append(event)
    elif case == "unreadable":
        event.update(status="unreadable", plate=None, recovery_candidate="N4TEST")
    elif case == "missing_track":
        event["plate_track_id"] = 9
    elif case == "late_digest_mismatch":
        votes[1]["crop_sha256"] = "0" * 64
    elif case in ("different_video", "truncated"):
        directory = tmp_path / "alternate"
        directory.mkdir()
        video, _ = generated_clip(directory, 2 if case == "truncated" else 4,
                                  offset=10 if case == "different_video" else 0)
    result, output = invoke(tmp_path, video, events)
    assert result.returncode == 2
    assert message in result.stderr
    assert not output.exists()


def test_export_preserves_producer_omission_count(tmp_path, monkeypatch, capsys):
    video, decoded = generated_clip(tmp_path, 34)
    event, = run_cli(monkeypatch, capsys, video, decoded, [("N4TEST", 0.9)] * 34, True,
                     options=("--agree", "34", "--deadline-ms", "2000"))
    result, output = invoke(tmp_path, video, [event])
    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["omitted"] == 2
    assert len(list(output.glob("*.png"))) == 32
    assert [row["frame"] for row in manifest["votes"]] == list(range(32))


def test_export_uses_unresized_pixels_for_large_ocr_crop(tmp_path, monkeypatch, capsys):
    import plate_poc

    video = tmp_path / "wide.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (400, 72))
    assert writer.isOpened()
    gray = np.tile(np.uint8(30 + (np.arange(400) % 8 < 4) * 180), (72, 1))
    try:
        for image in (gray, np.roll(gray, 1, axis=1)):
            writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()

    class FakeModels:
        active_providers = {}

        def detect(self, _frame, vehicles=False):
            return [plate_poc.Detection(plate_poc.Box(10, 10, 355, 40), 0.99, "plate")]

    def read(_models, image, _layout):
        assert image.shape[1] == 320
        return "N4TEST", 0.95

    monkeypatch.setattr(plate_poc, "Models", lambda _: FakeModels())
    monkeypatch.setattr(plate_poc, "read_crop", read)
    assert plate_poc.main(["--video", str(video), "--device", "cpu", "--plates-only", "--vote-evidence"]) == 0
    event = json.loads(capsys.readouterr().out)
    result, output = invoke(tmp_path, video, [event])
    assert result.returncode == 0, result.stderr
    capture = cv2.VideoCapture(str(video))
    try:
        for png in ("vote-01.png", "vote-02.png"):
            ok, frame = capture.read()
            assert ok
            actual = cv2.imread(str(output / png))
            assert actual.shape[1] == 349
            np.testing.assert_array_equal(actual, frame[8:42, 8:357])
    finally:
        capture.release()
