import json

import cv2
import numpy as np
import pytest

import plate_poc


SMALL = plate_poc.Box(45, 0, 100, 20)
LARGE = plate_poc.Box(8, 0, 100, 32)
SMALL_SOURCE = [84, 24, 140, 45]
LARGE_SOURCE = [46, 24, 140, 58]


def generated_clip(tmp_path, length, *, offset=0):
    video = tmp_path / "generated.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 96))
    assert writer.isOpened()
    yy, xx = np.indices((96, 160))
    try:
        for i in range(length):
            gray = np.uint8(30 + (xx % 8 < 4) * 150 + (yy + i * 3 + offset) % 45)
            writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(video))
    try:
        decoded = list(plate_poc.read_video(capture, 30))
    finally:
        capture.release()
    assert len(decoded) == length
    return video, decoded


def run_cli(monkeypatch, capsys, video, decoded, reads, evidence, *,
            options=(), recovery=None, large_first=False):
    def prepare(_args):
        class FakeModels:
            active_providers = {}
            index = -1

            def detect(self, _frame, vehicles=False):
                assert not vehicles
                self.index += 1
                box = LARGE if large_first and self.index == 0 else SMALL
                return [plate_poc.Detection(box, 0.99, "plate")]

        return FakeModels()

    def read(models, image, _layout):
        if image is recovery:
            return "Z9FAKE", 0.95
        assert models.index < len(reads), "Already-emitted tracks must stop voting"
        rectangle = LARGE_SOURCE if large_first and models.index == 0 else SMALL_SOURCE
        x1, y1, x2, y2 = rectangle
        np.testing.assert_array_equal(image, decoded[models.index][3][y1:y2, x1:x2])
        return reads[models.index]

    monkeypatch.setattr(plate_poc, "Models", prepare)
    monkeypatch.setattr(plate_poc, "read_crop", read)
    monkeypatch.setattr(plate_poc, "fuse_crops", lambda _: recovery)
    command = ["--video", str(video), "--device", "cpu", "--plates-only",
               "--roi", ".25,.25,.875,.875", *options]
    if evidence:
        command.append("--vote-evidence")
    assert plate_poc.main(command) == 0
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_cli_uses_actual_votes_and_source_pixels_not_largest_crop(tmp_path, monkeypatch, capsys):
    video, decoded = generated_clip(tmp_path, 4)
    reads = [("Q9WRNG", 0.3), ("N4TEST", 0.91), ("N4TEST", 0.84)]
    default, = run_cli(monkeypatch, capsys, video, decoded, reads, False, large_first=True)
    exported, = run_cli(monkeypatch, capsys, video, decoded, reads, True, large_first=True)
    evidence = exported.pop("vote_evidence")
    assert exported == default
    assert exported["status"] == "confirmed"
    assert exported["frame"] == 2
    assert exported["vehicle_track_id"] is None
    assert exported["agreeing_frames"] == 2
    assert evidence == {"omitted": 0, "votes": [
        {"frame": i, "source_time_ms": decoded[i][1] * 1000,
         "ocr_score": reads[i][1], "crop_xyxy": SMALL_SOURCE,
         "crop_sha256": plate_poc.crop_pixel_sha256(decoded[i][3][24:45, 84:140])} for i in (1, 2)
    ]}


def test_conflicting_votes_finish_unreadable_without_recovery_evidence(tmp_path, monkeypatch, capsys):
    video, decoded = generated_clip(tmp_path, 3)
    reads = [("N4TEST", 0.9), ("N4SWAP", 0.9), ("N4TEST", 0.9)]
    recovery = np.zeros((20, 55, 3), np.uint8)
    default, = run_cli(monkeypatch, capsys, video, decoded, reads, False, recovery=recovery)
    event, = run_cli(monkeypatch, capsys, video, decoded, reads, True, recovery=recovery)
    assert event == default
    assert event["status"] == "unreadable"
    assert event["frame"] == 2
    assert event["plate"] is None
    assert event["recovery_candidate"] == "Z9FAKE"
    assert "vote_evidence" not in event


def test_cli_reports_evidence_omitted_under_cap(tmp_path, monkeypatch, capsys):
    video, decoded = generated_clip(tmp_path, 34)
    event, = run_cli(monkeypatch, capsys, video, decoded, [("N4TEST", 0.9)] * 34, True,
                     options=("--agree", "34", "--deadline-ms", "2000"))
    assert event["frame"] == 33
    assert event["agreeing_frames"] == 34
    assert event["vote_evidence"]["omitted"] == 2
    assert [r["frame"] for r in event["vote_evidence"]["votes"]] == list(range(32))


@pytest.mark.parametrize("source", [("--live", "0"), ("--check-models",)])
def test_non_video_mode_rejects_evidence_before_model_load(source, monkeypatch, capsys):
    monkeypatch.setattr(plate_poc, "Models", lambda _: pytest.fail("Unexpected model load"))
    with pytest.raises(SystemExit, match="2"):
        plate_poc.main([*source, "--vote-evidence"])
    assert "--vote-evidence requires --video" in capsys.readouterr().err
