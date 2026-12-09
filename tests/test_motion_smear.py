import shutil

import numpy as np
import pytest

from burst_recovery import estimate_smear
from plate_motion_demo import run


def test_smear_uses_source_velocity_exposure_and_crop_scale():
    t = np.arange(7) / 30
    track = np.column_stack((t, 50 + 1250 * t, np.full(len(t), 20)))
    track[3, 1] += 5
    exposure = np.full(len(t), 0.008)
    assert estimate_smear(track, 0.008, 0.9, exposure) == (9, None)
    assert estimate_smear(track, 0.016, 0.9, exposure) == (None, "exposure or timing mismatch")
    track[1, 0] = track[0, 0]
    assert estimate_smear(track, 0.008, 0.9, exposure) == (None, "exposure or timing mismatch")


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is optional")
def test_motion_experiment_abstains_on_unsupported_controls():
    result = run()
    for row in result["cases"][:6]:
        assert row["measured_kernel"] == row["oracle_kernel"]
        assert row["reads"]["estimated"] == row["reads"]["oracle"]
    expected_reasons = {
        "wrong exposure": "exposure or timing mismatch",
        "slow": "too little smear",
        "severe same smear": "severe smear outside supported range",
        "diagonal": "unsupported direction",
        "accelerating": "unstable or accelerating track",
        "missing exposure": "missing exposure",
        "sparse": "sparse or invalid track",
    }
    for row in result["cases"][6:]:
        assert row["abstention"] == expected_reasons[row["case"]]
        assert row["reads"]["estimated"] is None
