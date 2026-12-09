import numpy as np

from plate_vehicle_context_benchmark import BODY, calibrate, context_frame, descriptor, veto


FRAME = np.zeros((96, 144, 3), dtype=np.uint8)
PLATE = (22, 26, 78, 44)


def feature(seed, mode="same", late=False):
    scene, region = context_frame(FRAME, seed, 18 if late else 0, mode, late)
    return descriptor(scene, region, PLATE)


def test_plate_and_background_excluded_from_descriptor():
    scene, region = context_frame(FRAME, 11003, 0, "same", False)
    pixels = scene.copy()
    pixels[:50] = 255
    pixels[:, :10] = 240
    np.testing.assert_array_equal(descriptor(scene, region, PLATE), descriptor(pixels, region, PLATE))
    assert descriptor(scene, (17, 40, 127, 90), PLATE) is None
    assert descriptor(scene, (17, 46, 127, 90), PLATE) is None
    assert descriptor(scene, BODY, None) is None


def test_exposure_pose_and_missing_context():
    threshold, _, _ = calibrate()
    early = [feature(11003)] * 3
    assert veto(early, [feature(11003, "posed", True)] * 4, threshold)[0] == "passed"
    assert veto(early, [feature(11003, "missing", True)] * 4, threshold)[0] == "missing_context"
    assert veto(early, [feature(11003, "flat", True)] * 4, threshold)[0] == "missing_context"
    assert veto(early, [feature(11003)], threshold)[0] == "missing_context"


def test_lookalike_veto_and_indistinguishable_counterexample():
    threshold, _, _ = calibrate()
    early = [feature(11003)] * 3
    assert veto(early, [feature(11003, "distinct", True)] * 4, threshold)[0] == "appearance_mismatch"
    np.testing.assert_array_equal(feature(11003, "identical", True), feature(11003, "same", True))
    assert veto(early, [feature(11003, "identical", True)] * 4, threshold)[0] == "passed"
