import numpy as np
import pytest

from burst_recovery import recover
from plate_long_burst_demo import fixture, select


def test_selection_is_bounded_and_spans_the_burst():
    _, _, crops = fixture(31051, "corrupted")
    indices = select(crops)
    assert len(indices) == len(set(indices)) == 7
    assert all(index in bucket for index, bucket in zip(indices, np.array_split(np.arange(36), 7)))
    burst = recover([crops[index] for index in indices])
    assert 1 <= burst.accepted <= 7
    assert 6 <= burst.registrations <= 42


def test_offline_control_remains_bounded():
    _, _, crops = fixture(31051, "severe")
    assert all(np.array_equal(crops[0], crop) for crop in crops)
    with pytest.raises(ValueError, match="12 crops"):
        recover(crops)
    burst = recover(crops, offline=True)
    assert 35 <= burst.registrations <= 105
    with pytest.raises(ValueError, match="36 crops"):
        recover([*crops, crops[-1]], offline=True)


def test_workbench_cct_adapter_uses_normalized_single_line_prediction():
    from types import SimpleNamespace
    from plate_long_burst_demo import WorkbenchCCT

    crop = np.full((82, 290), 226, dtype=np.uint8)

    class Reader:
        config = SimpleNamespace(image_color_mode="grayscale")

        def run(self, inputs, return_confidence):
            assert return_confidence
            assert len(inputs) == 1
            np.testing.assert_array_equal(inputs[0], crop)
            return [SimpleNamespace(plate="a7-b 01", char_probs=np.ones(8))]

    adapter = WorkbenchCCT.__new__(WorkbenchCCT)
    adapter.ocr = Reader()
    assert adapter(crop) == "A7B01"


def test_cct_rejects_unpinned_weights(tmp_path):
    from plate_long_burst_demo import WorkbenchCCT

    model = tmp_path / "cct_s_v2_global.onnx"
    config = tmp_path / "cct_s_v2_global_plate_config.yaml"
    model.write_bytes(b"wrong weights")
    config.write_text("wrong config")
    with pytest.raises(ValueError, match="pinned release"):
        WorkbenchCCT(model, config)
