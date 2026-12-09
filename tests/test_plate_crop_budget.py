import pytest

import plate_crop_budget as budget


@pytest.mark.parametrize("fps,cap,long_exit,fast,stressed", [
    (24, 11, 34, 1, (6, 6)),
    (30, 14, 42, 1, (7, 20)),
    (60, 27, 84, 20, (17, 51)),
])
def test_crop_opportunity_uses_real_pipeline_deadline_and_shadow(fps, cap, long_exit, fast, stressed):
    clean = budget.measure(fps, "long-clean")
    assert clean["ideal_frames_in_raw_window"] == clean["max_before_deadline"] == cap
    assert clean["max_before_exit"] == long_exit
    assert clean["targets"][36]["tracks_reaching_before_deadline"] == 0
    assert clean["targets"][36]["tracks_reaching_before_exit"] == int(fps != 24)

    short = budget.measure(fps, "fast-pass")
    assert short["max_before_deadline"] == short["max_before_exit"] == fast

    degraded = budget.measure(fps, "degraded")
    assert (degraded["max_before_deadline"], degraded["max_before_exit"]) == stressed
    assert degraded["decoded_frames"] == degraded["inference_frames"] + degraded["mailbox_drop"]
    assert degraded["plate_observations"] == degraded["eligible_crops"] + degraded["crop_rejected"]
    assert degraded["crop_rejected"] == degraded["below_min_width"] + degraded["flattened_crop"]

    expiry = budget.measure(fps, "track-expiry")
    assert expiry["track_count"] == 2
    assert expiry["max_before_exit"] < expiry["eligible_crops"]

    two = budget.measure(fps, "two-cars")
    assert two["mixed_tracks"] == 0
    assert two["track_count"] == 2
    assert two["max_before_exit"] * 2 == two["eligible_crops"]

    for row in (clean, short, degraded, expiry, two):
        assert row["raw_ocr_calls"] == row["shadow_before_deadline"]


def test_tracks_with_mixed_car_truth_do_not_count_as_burst_opportunities(monkeypatch):
    original = budget.generated_pass

    def mislabeled(fps, scenario):
        for index, (stamp, image, detections, failures) in enumerate(original(fps, scenario)):
            yield stamp, image, [(int(index > 0), det) for _, det in detections], failures

    monkeypatch.setattr(budget, "generated_pass", mislabeled)
    row = budget.measure(30, "long-clean")
    assert row["mixed_tracks"] == 1
    assert row["eligible_crops"] == 42
    assert row["max_before_exit"] == 0
    assert row["targets"][36]["tracks_reaching_before_exit"] == 0
