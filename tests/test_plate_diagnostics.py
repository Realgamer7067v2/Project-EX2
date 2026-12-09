import json

import cv2
import numpy as np
import pytest

import plate_poc


NORMAL = (30, 24, 90, 48)
NARROW = (38, 24, 80, 48)
SHORT = (30, 29, 90, 39)
SECOND = (96, 24, 156, 48)
GOOD = ("N4TEST", 0.91)
OTHER = ("N4SWAP", 0.92)
LOW = ("Q9WRNG", 0.30)
INVALID = ("X", 0.98)


@pytest.mark.parametrize(
    "boxes,flat_frames,reads,options,expected",
    [
        ([NARROW, SHORT, NORMAL], (2,), [], (), ("replay_end", 3, 2, 1, 0, 0, 0)),
        ([NORMAL] * 3, (), [LOW, INVALID, LOW], (), ("replay_end", 3, 0, 0, 3, 0, 0)),
        ([NORMAL, NARROW, NORMAL], (), [GOOD, LOW], (), ("replay_end", 3, 1, 0, 2, 1, 1)),
        ([NORMAL] * 3, (), [GOOD, OTHER, GOOD], (), ("replay_end", 3, 0, 0, 3, 3, 2)),
        ([NORMAL] * 3, (), [GOOD, GOOD], (), None),
        ([NORMAL] * 3, (), [GOOD, LOW], ("--deadline-ms", "50"), ("deadline", 2, 0, 0, 2, 1, 1)),
        ([NORMAL, None, None], (), [GOOD], ("--deadline-ms", "50"), ("deadline", 1, 0, 0, 1, 1, 1)),
        ([NARROW, None, None], (), [], ("--track-ms", "50"), ("track_expiry", 1, 1, 0, 0, 0, 0)),
        ([None] * 3, (), [], (), None),
        ([None] * 3, (), [], ("--vehicle-every", "1"), None),
        ([NORMAL, NORMAL, SECOND, SECOND], (), [GOOD, GOOD, OTHER, OTHER],
         ("--vehicle-every", "1"), ("vehicle_conflict", 2, 0, 0, 2, 2, 1)),
    ],
    ids=("size-and-quality", "ocr-rejection", "one-vote", "conflicting-with-recovery", "confirmed",
         "deadline-on-detection", "deadline-without-detection", "expiry", "no-box",
         "vehicle-without-plate", "vehicle-conflict"),
)
def test_offline_cli_diagnostic_parity(tmp_path, monkeypatch, capsys, boxes, flat_frames, reads,
                                       options, expected):
    video = tmp_path / "diagnostics.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 96))
    assert writer.isOpened()
    textured = np.tile(np.where(np.arange(160) % 8 < 4, 200, 40).astype(np.uint8), (96, 1))
    for i in range(len(boxes)):
        gray = np.full_like(textured, 96) if i in flat_frames else textured
        writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    writer.release()
    recovery = object()
    calls = []

    class FakeModels:
        active_providers = {}
        index = -1

        def __init__(self, _args):
            pass

        def detect(self, _frame, vehicles=False):
            if vehicles:
                return [plate_poc.Detection(plate_poc.Box(0, 0, 160, 96), 0.99, "car")]
            self.index += 1
            box = boxes[self.index]
            return [plate_poc.Detection(plate_poc.Box(*box), 0.99, "plate")] if box else []

    def read(_models, image, _layout):
        if image is recovery:
            calls.append(None)
            return "Z9FAKE", 0.95
        result = reads[len(calls)]
        calls.append(result)
        return result

    monkeypatch.setattr(plate_poc, "Models", FakeModels)
    monkeypatch.setattr(plate_poc, "read_crop", read)
    monkeypatch.setattr(plate_poc, "fuse_crops", lambda _: recovery if reads == [GOOD, OTHER, GOOD] else None)
    command = ["--video", str(video), "--device", "cpu", *options]
    if "--vehicle-every" not in options:
        command.append("--plates-only")
    runs = []
    for extra in ([], ["--plate-diagnostics"]):
        calls.clear()
        assert plate_poc.main(command + extra) == 0
        runs.append([json.loads(line) for line in capsys.readouterr().out.splitlines()])
        assert [item for item in calls if item is not None] == reads
        assert calls.count(None) == (reads == [GOOD, OTHER, GOOD])

    baseline, diagnostic = runs
    if expected is None:
        assert diagnostic == baseline
        if reads:
            confirmed, = diagnostic
            assert confirmed["status"] == "confirmed"
            assert "plate_diagnostics" not in confirmed
        elif "--vehicle-every" in options:
            vehicle, = diagnostic
            assert vehicle["reason"] == "no_associated_plate"
            assert "plate_diagnostics" not in vehicle
        else:
            assert not diagnostic
        return

    event, = [item for item in diagnostic if item["status"] == "unreadable"]
    fields = event.pop("plate_diagnostics")
    assert diagnostic == baseline
    assert event["status"] == "unreadable" and event["plate"] is None
    if reads == [GOOD, OTHER, GOOD]:
        assert event["recovery_candidate"] == "Z9FAKE"
    keys = ("finish_trigger", "observations_assessed", "too_small", "rejected_quality",
            "ocr_attempts", "qualifying_votes", "distinct_qualifying_strings")
    assert fields == {"schema_version": 1, **dict(zip(keys, expected, strict=True))}
    assert fields["observations_assessed"] == sum(
        fields[key] for key in ("too_small", "rejected_quality", "ocr_attempts")
    )


@pytest.mark.parametrize("source", [("--live", "0"), ("--check-models",)])
def test_diagnostics_reject_non_video_modes_before_model_load(source, monkeypatch, capsys):
    monkeypatch.setattr(plate_poc, "Models", lambda _: pytest.fail("Unexpected model load"))
    with pytest.raises(SystemExit, match="2"):
        plate_poc.main([*source, "--plate-diagnostics"])
    assert "--plate-diagnostics requires --video" in capsys.readouterr().err
