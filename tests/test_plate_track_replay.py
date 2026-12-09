import pytest

from plate_track_replay import measure, scenarios


@pytest.mark.parametrize("name,frames", list(scenarios()))
def test_conservative_review_motion_replay(name, frames):
    iou = measure(frames, False)
    motion = measure(frames, True)
    assert motion["cross_car_ids"] == 0
    if name.startswith("single"):
        assert iou == {"fragments": 2, "longest_same_id_crops": 3, "cross_car_ids": 0}
        assert motion == {"fragments": 1, "longest_same_id_crops": 6, "cross_car_ids": 0}
    elif name == "opposing":
        assert iou["fragments"] == 4
        assert motion["fragments"] == 2
        assert motion["longest_same_id_crops"] == 6
    else:
        # Review tracks must end rather than absorbing the ambiguous observation.
        assert motion["fragments"] >= 2
        assert motion["longest_same_id_crops"] <= 2
