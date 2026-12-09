import shutil

import numpy as np
import pytest

from burst_recovery import recover
from plate_burst_demo import run, synthetic_burst


def test_registration_rejects_unrelated_crop_and_preserves_raw_best():
    rng = np.random.default_rng(12)
    _, crops = synthetic_burst(rng, "F7Z4DU", 7, noisy=True)
    unrelated = rng.integers(0, 256, crops[0].shape, dtype=np.uint8)
    burst = recover([*crops, unrelated])
    assert 4 <= burst.accepted <= 7
    assert burst.best_index < len(crops)
    np.testing.assert_array_equal(burst.best, crops[burst.best_index])
    assert not np.shares_memory(burst.best, crops[burst.best_index])


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is optional")
def test_cpu_ocr_demo_and_severe_control(tmp_path):
    sheet = tmp_path / "contact.png"
    rows = run(sheet)
    assert len({row["truth"] for row in rows}) == 8
    assert sum(row["exposure_noise"] for row in rows) == 3
    assert any(row["reads"]["oracle"] == row["truth"] for row in rows[:-1])
    assert rows[-1]["severe"]
    assert rows[-1]["agreed_read"] is None
    assert all(value != rows[-1]["truth"] for value in rows[-1]["reads"].values())
    assert sheet.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
