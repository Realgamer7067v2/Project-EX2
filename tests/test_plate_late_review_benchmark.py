from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from plate_late_review_benchmark import LateReview, Observation, replay
from plate_poc import Box, parse_args


ARGS = parse_args(["--video", "synthetic", "--plates-only", "--layout", "single"])
BOX = Box(0, 0, 64, 20)


@pytest.mark.parametrize("sequence,expected,stop,attempts", [
    ([(15, 1, "A1TEST"), (16, 1, "A1TEST"), (17, 1, "A1TEST"), (18, 1, "A1TEST")],
     "A1TEST", "crop_limit", 4),
    ([(15, 1, "A1TEST"), (16, 1, "A1TEST"), (17, 1, "B1TEST")], None, "clip_end", 3),
    ([(15, 1, "A1TEST"), (16, 1, "A1TEST"), (17, 2, "A1TEST")], None, "continuity", 2),
    ([(15, 1, "A1TEST"), (19, 1, "A1TEST")], None, "gap", 1),
    ([(42, 1, "A1TEST")], None, "horizon", 0),
    ([(14, 1, "A1TEST"), (15, 1, "A1TEST")], None, "clip_end", 1),
    ([(15, 1, "B1TEST"), (16, 1, "B1TEST")], "B1TEST", "clip_end", 2),
    ([], None, "clip_end", 0),
])
def test_late_evidence_bounds_and_conflict(sequence, expected, stop, attempts):
    event = {"frame": 14, "status": "unreadable", "plate": None}
    late = LateReview(event, Observation(14, 1, BOX))
    gray = np.uint8(np.indices((24, 72))[1] % 8 < 4) * 160 + 70
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for index, track, text in sequence:
        model = SimpleNamespace(recognize=lambda crops: [(text, 0.95)])
        late.step(index, Observation(index, track, BOX), frame, model, ARGS)
    assert late.candidate() == expected
    assert late.stopped == stop
    assert len(late.frames) == attempts
    assert event == {"frame": 14, "status": "unreadable", "plate": None}


def test_already_confirmed_never_runs_late_ocr():
    report = replay(22493, "clear", lambda crops: [("A1TEST", 0.95)], "A1TEST", "B1TEST", ARGS)
    assert report["decision_status"] == "confirmed"
    assert report["decision_frame"] == 1
    assert report["late_attempts"] == 0
    assert report["late_review"] is None


def test_incompatible_box_change_breaks_same_id_continuity():
    late = LateReview({"frame": 14, "status": "unreadable"}, Observation(14, 1, BOX))
    late.step(15, Observation(15, 1, Box(28, 0, 92, 20)), None, None, ARGS)
    assert late.stopped == "continuity"
    assert late.frames == []
    assert late.candidate() is None
