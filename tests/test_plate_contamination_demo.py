import numpy as np
import pytest

from plate_affine_demo import measure
from plate_contamination_demo import PAIRS, SCENARIOS, synthetic_track


@pytest.mark.parametrize("refine", [False, True])
def test_observing_admitted_crop_indices_does_not_change_fusion(refine):
    seed, target, foreign = PAIRS[0]
    _, target_crops = synthetic_track(seed, target)
    _, foreign_crops = synthetic_track(seed, foreign)
    foreign_indices = SCENARIOS["takeover_six"]
    crops = [foreign_crops[i] if i in foreign_indices else crop
             for i, crop in enumerate(target_crops)]
    expected, _ = measure(crops, refine, False)
    accepted = []
    actual, stats = measure(crops, refine, False, accepted_indices=accepted)

    np.testing.assert_array_equal(actual, expected)
    assert len(set(accepted)) == len(accepted) == stats["accepted_non_guide"] + 1
    assert all(0 <= i < len(crops) for i in accepted)
    assert set(accepted) & set(foreign_indices)
    assert set(accepted) - set(foreign_indices)
