import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

import export_plate_vote_clip as clip
from test_plate_vote_evidence import generated_clip, run_cli


def produce(tmp_path, monkeypatch, capsys, length):
    video, decoded = generated_clip(tmp_path, length)
    reads = [("Q9WRNG", 0.3), ("N4TEST", 0.91), ("N4TEST", 0.84)]
    event, = run_cli(monkeypatch, capsys, video, decoded, reads, True, large_first=True)
    return video, decoded, event


def command(tmp_path, video, event):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(event) + "\n")
    return ["--video", str(video), "--events", str(events), "--track-id", "1",
            "--output", str(tmp_path / "review.mp4")]


def invoke(args):
    script = Path(__file__).resolve().parents[1] / "export_plate_vote_clip.py"
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, timeout=30)


def decoded_frames(path):
    capture = cv2.VideoCapture(str(path))
    output = []
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(30)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            output.append(frame)
    finally:
        capture.release()
    return output


@pytest.mark.parametrize("length,context", [(4, 4), (22, 18)])
def test_cli_review_uses_exact_vote_frames_and_original_crops(tmp_path, monkeypatch, capsys, length, context):
    video, decoded, event = produce(tmp_path, monkeypatch, capsys, length)
    original = video.read_bytes()
    args = command(tmp_path, video, event)
    result = invoke(args)
    assert result.returncode == 0, result.stderr
    path = tmp_path / "review.mp4"
    images = decoded_frames(path)
    assert len(images) == context + 60
    assert images[0].shape == (360, 640, 3)
    for i, image in enumerate(images[:context]):
        sample = image[128:148, 10:70].astype(float)
        expected = decoded[i][3][64:84, 10:70].astype(float)
        assert np.mean(np.abs(sample - expected)) < 6
        patch = image[91:105, 83:86].astype(int)
        green_box = np.mean(patch[:, :, 1] - patch[:, :, 2]) > 25
        assert bool(green_box) == (i in (1, 2))
        assert np.max(image[5:54, :550]) > 190
    card = images[context]
    for column, index in enumerate((1, 2)):
        x = (16, 328)[column]
        crop = decoded[index][3][24:45, 84:140]
        tile = cv2.resize(crop, (296, 111), interpolation=cv2.INTER_NEAREST)
        actual = card[139:250, x:x + 296]
        assert np.mean(np.abs(actual[3:-3, 3:-3].astype(float) - tile[3:-3, 3:-3])) < 8
    assert np.max(card[15:125, :550]) > 190
    assert video.read_bytes() == original
    assert cv2.imwrite(str(tmp_path / "inspected-card.png"), card)

    rendered = path.read_bytes()
    repeated = invoke(args)
    assert repeated.returncode == 2 and "new .mp4" in repeated.stderr
    assert path.read_bytes() == rendered


@pytest.mark.parametrize("case,message", [
    ("old", "Rerun plate_poc.py"), ("review_only", "No confirmed"),
    ("other_video", "digest mismatch"), ("truncated", "before all requested votes"),
    ("encoder", "Could not open the local MP4 encoder"),
    ("empty_encoding", "complete playable clip"),
])
def test_clip_cli_failure_leaves_no_deliverable(tmp_path, monkeypatch, capsys, case, message):
    video, _, event = produce(tmp_path, monkeypatch, capsys, 4)
    if case == "old":
        event["vote_evidence"]["votes"][0].pop("crop_sha256")
    elif case == "review_only":
        event.update(status="unreadable", plate=None, recovery_candidate="N4TEST")
    elif case in ("other_video", "truncated"):
        other = tmp_path / "other"
        other.mkdir()
        video, _ = generated_clip(other, 2 if case == "truncated" else 4,
                                  offset=10 if case == "other_video" else 0)
    args = command(tmp_path, video, event)
    if case in ("encoder", "empty_encoding"):
        class BrokenWriter:
            def isOpened(self):
                return case == "empty_encoding"

            def write(self, _image):
                pass

            def release(self):
                pass

        monkeypatch.setattr(clip.cv2, "VideoWriter", lambda *args: BrokenWriter())
        with pytest.raises(SystemExit, match="2"):
            clip.main(args)
        assert message in capsys.readouterr().err
    else:
        result = invoke(args)
        assert result.returncode == 2
        assert message in result.stderr
    assert not (tmp_path / "review.mp4").exists()
    assert not list(tmp_path.glob(".plate-review-*"))
